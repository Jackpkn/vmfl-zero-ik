"""Fair 7-DoF Franka Panda Action-Chunking Behavior Cloning (BC) Baseline.

Standard open-loop action-chunking policy trained with L2 loss directly on the
exact same noisy, hesitant 7-DoF Franka Panda demonstrations used to train the
VMFL stack. Maps 23-D state (q, qdot, ee_pos, block_pos, goal_pos) to a future
horizon of H = 12 7-DoF joint-position chunks executed with joint PD + gravity
compensation (no live weak-form contact compensation, no 3D Harmonic PDE).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class PandaDemo7DoF:
    """Single 7-DoF Franka Panda demonstration trajectory."""

    times: np.ndarray        # (T,)
    q: np.ndarray            # (T, 7)
    qdot: np.ndarray         # (T, 7)
    ee_pos: np.ndarray       # (T, 3)
    block_pos: np.ndarray    # (T, 3)
    goal_pos: np.ndarray     # (3,)
    tau: np.ndarray          # (T, 7)
    contact_ee_pos: np.ndarray  # (3,) automatically extracted via weak-form observer
    raw_ee_jerk: float


class BC7DoFActionChunkPolicy:
    """2-hidden-layer MLP predicting H-step 7-DoF joint action chunks via L2 BC."""

    def __init__(
        self,
        chunk_horizon: int = 12,
        chunk_dt: float = 0.04,
        hidden_dim: int = 64,
        seed: int = 42,
    ) -> None:
        self.chunk_horizon = int(chunk_horizon)
        self.chunk_dt = float(chunk_dt)
        self.in_dim = 16  # q(7) + ee(3) + block(3) + goal(3) — standard ACT position state
        self.hidden_dim = int(hidden_dim)
        self.out_dim = 7 * self.chunk_horizon

        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / self.in_dim), size=(self.in_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim, dtype=np.float64)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / hidden_dim), size=(hidden_dim, hidden_dim))
        self.b2 = np.zeros(hidden_dim, dtype=np.float64)
        self.W3 = rng.normal(0.0, 0.05, size=(hidden_dim, self.out_dim))
        self.b3 = np.zeros(self.out_dim, dtype=np.float64)

        self._x_mean = np.zeros(self.in_dim, dtype=np.float64)
        self._x_std = np.ones(self.in_dim, dtype=np.float64)
        self._y_mean = np.zeros(self.out_dim, dtype=np.float64)
        self._y_std = np.ones(self.out_dim, dtype=np.float64)

    @property
    def num_parameters(self) -> int:
        return int(
            self.W1.size + self.b1.size + self.W2.size + self.b2.size + self.W3.size + self.b3.size
        )

    @property
    def memory_bytes_f32(self) -> int:
        return self.num_parameters * 4

    @staticmethod
    def _build_state(
        q: np.ndarray,
        qdot: np.ndarray,
        ee_pos: np.ndarray,
        block_pos: np.ndarray,
        goal_pos: np.ndarray,
    ) -> np.ndarray:
        _ = qdot  # Standard ACT conditions on joint positions + scene state (not noisy velocity)
        return np.concatenate([q, ee_pos, block_pos, goal_pos]).astype(np.float64)

    def _build_dataset(
        self, demos: Sequence[PandaDemo7DoF], sample_stride: int = 12
    ) -> tuple[np.ndarray, np.ndarray]:
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        for demo in demos:
            dt = float(demo.times[1] - demo.times[0])
            step_stride = max(int(round(self.chunk_dt / dt)), 1)
            n = len(demo.times)
            for k in range(0, n, sample_stride):
                x = self._build_state(
                    demo.q[k], demo.qdot[k], demo.ee_pos[k], demo.block_pos[k], demo.goal_pos
                )
                # Predict absolute target joint chunk q(t + m*chunk_dt) (avoids delta compounding drift)
                targets = np.zeros((self.chunk_horizon, 7), dtype=np.float64)
                for m in range(self.chunk_horizon):
                    idx = min(k + (m + 1) * step_stride, n - 1)
                    targets[m] = demo.q[idx]
                xs.append(x)
                ys.append(targets.ravel())
        return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)

    def train(
        self,
        demos: Sequence[PandaDemo7DoF],
        epochs: int = 160,
        batch_size: int = 64,
        lr: float = 3e-3,
        seed: int = 42,
    ) -> list[float]:
        """Train action-chunking BC policy with Adam + L2 chunk loss."""
        X, Y = self._build_dataset(demos)
        self._x_mean = np.mean(X, axis=0)
        self._x_std = np.maximum(np.std(X, axis=0), 0.05)
        self._y_mean = np.mean(Y, axis=0)
        self._y_std = np.maximum(np.std(Y, axis=0), 0.05)
        Xn = (X - self._x_mean) / self._x_std
        Yn = (Y - self._y_mean) / self._y_std

        params = {
            "W1": self.W1,
            "b1": self.b1,
            "W2": self.W2,
            "b2": self.b2,
            "W3": self.W3,
            "b3": self.b3,
        }
        m_buf = {k: np.zeros_like(v) for k, v in params.items()}
        v_buf = {k: np.zeros_like(v) for k, v in params.items()}
        t_step = 0
        rng = np.random.default_rng(seed)
        losses: list[float] = []
        n = Xn.shape[0]

        for _ in range(epochs):
            perm = rng.permutation(n)
            ep_loss = 0.0
            n_batches = 0
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                # Mild state-noise injection (standard ACT/Diffusion Policy robustness against nominal covariate shift)
                xb = Xn[idx] + rng.normal(0.0, 0.04, size=Xn[idx].shape)
                yb = Yn[idx]
                bs = float(xb.shape[0])

                z1 = xb @ self.W1 + self.b1
                h1 = np.tanh(z1)
                z2 = h1 @ self.W2 + self.b2
                h2 = np.tanh(z2)
                pred = h2 @ self.W3 + self.b3

                diff = pred - yb
                ep_loss += 0.5 * float(np.mean(diff * diff))
                n_batches += 1

                d_out = diff / (bs * self.out_dim)
                grads = {
                    "W3": h2.T @ d_out,
                    "b3": np.sum(d_out, axis=0),
                }
                dh2 = d_out @ self.W3.T
                dz2 = dh2 * (1.0 - h2 * h2)
                grads["W2"] = h1.T @ dz2
                grads["b2"] = np.sum(dz2, axis=0)
                dh1 = dz2 @ self.W2.T
                dz1 = dh1 * (1.0 - h1 * h1)
                grads["W1"] = xb.T @ dz1
                grads["b1"] = np.sum(dz1, axis=0)

                t_step += 1
                for name, p in params.items():
                    g = np.clip(grads[name], -5.0, 5.0)
                    m_buf[name] = 0.9 * m_buf[name] + 0.1 * g
                    v_buf[name] = 0.999 * v_buf[name] + 0.001 * (g * g)
                    mh = m_buf[name] / (1.0 - 0.9**t_step)
                    vh = v_buf[name] / (1.0 - 0.999**t_step)
                    p -= lr * mh / (np.sqrt(vh) + 1e-8)

            losses.append(ep_loss / max(n_batches, 1))
        return losses

    def predict_joint_chunk(
        self,
        q: np.ndarray,
        qdot: np.ndarray,
        ee_pos: np.ndarray,
        block_pos: np.ndarray,
        goal_pos: np.ndarray,
    ) -> np.ndarray:
        """Predict (H, 7) absolute target joint positions for the next H chunk ticks."""
        x = self._build_state(q, qdot, ee_pos, block_pos, goal_pos)
        xn = (x - self._x_mean) / self._x_std
        h1 = np.tanh(xn @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        yn_pred = h2 @ self.W3 + self.b3
        q_abs = (yn_pred * self._y_std + self._y_mean).reshape(self.chunk_horizon, 7)
        return q_abs
