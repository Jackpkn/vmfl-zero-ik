"""Standard Behavior Cloning / Action-Chunking Policy Baseline (ACT/Diffusion-style).

Fair supervised imitation baseline trained on the EXACT SAME noisy demonstrations
as VMFL using standard L2 action-chunking loss:
  - Input:  [pusher_x, pusher_y, pusher_vx, pusher_vy, cube_x, cube_y, goal_x, goal_y] (8D)
  - Output: open-loop kinematic action chunk of H=16 future (dx, dy) target offsets
            at 20 Hz (50 ms/step -> 0.80 s horizon), replanned every 8 steps!
  - Execution: fixed-gain PD position tracker (standard position-chunk execution,
               no live weak-form contact force compensation, no harmonic PDE).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from vmfl_lab.inverse_measure_trainer import DemoTrajectory


class BCActionChunkPolicy:
    """Compact MLP action-chunking policy trained with standard L2 imitation loss."""

    def __init__(
        self,
        *,
        chunk_horizon: int = 16,
        chunk_dt: float = 0.04,
        hidden_dim: int = 64,
        seed: int = 42,
    ) -> None:
        self.chunk_horizon = chunk_horizon
        self.chunk_dt = chunk_dt
        self.in_dim = 8
        self.out_dim = 2 * chunk_horizon
        self.hidden_dim = hidden_dim

        rng = np.random.default_rng(seed)
        s1 = np.sqrt(2.0 / self.in_dim)
        s2 = np.sqrt(2.0 / hidden_dim)
        self.params: dict[str, np.ndarray] = {
            "W1": rng.normal(0.0, s1 * 0.5, size=(self.in_dim, hidden_dim)),
            "b1": np.zeros(hidden_dim, dtype=np.float64),
            "W2": rng.normal(0.0, s2 * 0.5, size=(hidden_dim, hidden_dim)),
            "b2": np.zeros(hidden_dim, dtype=np.float64),
            "W3": rng.normal(0.0, 0.05, size=(hidden_dim, self.out_dim)),
            "b3": np.zeros(self.out_dim, dtype=np.float64),
        }
        self._m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._t = 0

        self.x_mean = np.zeros(self.in_dim, dtype=np.float64)
        self.x_std = np.ones(self.in_dim, dtype=np.float64)

    @property
    def num_parameters(self) -> int:
        return int(sum(p.size for p in self.params.values()))

    @property
    def memory_bytes_f32(self) -> int:
        return self.num_parameters * 4

    def _build_dataset(
        self, demos: Sequence[DemoTrajectory]
    ) -> tuple[np.ndarray, np.ndarray]:
        X_list: list[np.ndarray] = []
        Y_list: list[np.ndarray] = []
        for demo in demos:
            stride = max(1, int(round(self.chunk_dt / demo.dt)))
            n_steps = len(demo.times)
            for k in range(0, n_steps - stride * self.chunk_horizon, max(1, stride // 2)):
                state = np.concatenate(
                    [demo.pusher_xy[k], demo.pusher_vel[k], demo.cube_xy[k], demo.goal_xy]
                )
                future_idx = [k + (h + 1) * stride for h in range(self.chunk_horizon)]
                # Target action chunk: relative target offsets from current pusher position
                chunk = (demo.pusher_xy[future_idx] - demo.pusher_xy[k][None, :]).reshape(-1)
                X_list.append(state)
                Y_list.append(chunk)
        return np.array(X_list, dtype=np.float64), np.array(Y_list, dtype=np.float64)

    def _forward(self, Xn: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        h1 = np.tanh(Xn @ self.params["W1"] + self.params["b1"])
        h2 = np.tanh(h1 @ self.params["W2"] + self.params["b2"])
        out = h2 @ self.params["W3"] + self.params["b3"]
        return out, (Xn, h1, h2)

    def train(
        self,
        demos: Sequence[DemoTrajectory],
        *,
        epochs: int = 180,
        batch_size: int = 64,
        lr: float = 4e-3,
        seed: int = 42,
    ) -> list[float]:
        """Train action-chunking policy with standard L2 Behavior Cloning loss."""
        X, Y = self._build_dataset(demos)
        self.x_mean = np.mean(X, axis=0)
        self.x_std = np.std(X, axis=0) + 1e-4
        Xn = (X - self.x_mean) / self.x_std

        rng = np.random.default_rng(seed)
        n = len(Xn)
        losses: list[float] = []

        for _ in range(epochs):
            perm = rng.permutation(n)
            ep_loss = 0.0
            n_batches = 0
            for s in range(0, n, batch_size):
                idx = perm[s : s + batch_size]
                xb = Xn[idx]
                yb = Y[idx]
                pred, (x_c, h1, h2) = self._forward(xb)
                diff = pred - yb
                ep_loss += float(np.mean(diff**2))
                n_batches += 1

                g_out = (2.0 / len(xb)) * diff
                gW3 = h2.T @ g_out
                gb3 = np.sum(g_out, axis=0)
                gh2 = g_out @ self.params["W3"].T
                gz2 = gh2 * (1.0 - h2**2)
                gW2 = h1.T @ gz2
                gb2 = np.sum(gz2, axis=0)
                gh1 = gz2 @ self.params["W2"].T
                gz1 = gh1 * (1.0 - h1**2)
                gW1 = x_c.T @ gz1
                gb1 = np.sum(gz1, axis=0)

                grads = {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2, "W3": gW3, "b3": gb3}
                self._t += 1
                for k_name, g in grads.items():
                    self._m[k_name] = 0.9 * self._m[k_name] + 0.1 * g
                    self._v[k_name] = 0.999 * self._v[k_name] + 0.001 * (g**2)
                    m_hat = self._m[k_name] / (1.0 - 0.9**self._t)
                    v_hat = self._v[k_name] / (1.0 - 0.999**self._t)
                    self.params[k_name] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

            losses.append(ep_loss / max(n_batches, 1))
        return losses

    def predict_chunk(
        self,
        pusher_xy: np.ndarray,
        pusher_vel: np.ndarray,
        cube_xy: np.ndarray,
        goal_xy: np.ndarray,
    ) -> np.ndarray:
        """Return absolute waypoint chunk of shape (chunk_horizon, 2)."""
        state = np.concatenate([pusher_xy, pusher_vel, cube_xy, goal_xy])
        xn = (state - self.x_mean) / self.x_std
        raw, _ = self._forward(xn[None, :])
        offsets = raw[0].reshape(self.chunk_horizon, 2)
        return pusher_xy[None, :] + offsets
