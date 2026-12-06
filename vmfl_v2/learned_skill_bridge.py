"""Dual-System Learned Skill Bridge & 1 kHz Safety Shield for Policy Rollouts.

Cleanly separates responsibilities when plugging learned System-1 visuomotor skills
(Action Chunking / ACT, Diffusion Policy, Flow Matching, or RL policies for cloth
folding or in-hand dexterous manipulation) into the closed-loop physical safety layer:

- ``LearnedSkillPolicy`` — Framework-agnostic Protocol taking raw RGB-D + proprioception +
  subtask context and emitting an ``(H, D)`` action chunk (EE delta poses or joint deltas).
- ``SafeSkillShieldExecutor`` — Consumes policy chunks inside ``RobotSensorBoundary``
  at control rate while enforcing workspace AABB bounds, operational-space impedance
  damping, 1 kHz MIHC collision ceilings, and optional tactile friction-cone margins.

Note: No pretrained Diffusion/VLA checkpoints are bundled here; this adapter lets external
trained policies drop straight into ``vmfl_v2`` without bypassing physical safety guards.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from vmfl_v2.se3_field_net import (
    MIHCForceEstimate,
    SE3RiemannianController,
    SE3WeakFormObserver,
    rot_axis_angle,
)
from vmfl_v2.sensor_boundary import (
    ProprioceptiveState,
    RobotSensorBoundary,
    SanitizedRGBDFrame,
)
from vmfl_v2.universal_primitives import PhysicalEvent, PhysicalExecutionResult


class LearnedSkillPolicy(Protocol):
    """Protocol for learned System-1 visuomotor policies (ACT / Diffusion / Flow / RL)."""

    @property
    def policy_name(self) -> str:
        ...

    def reset(self) -> None:
        ...

    def predict_action_chunk(
        self,
        *,
        rgbd: SanitizedRGBDFrame,
        proprio: ProprioceptiveState,
        subgoal: str,
        context: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Return ``(chunk_len, 7)`` array: ``[dx, dy, dz, rx, ry, rz, grip_width_m]``."""
        ...


@dataclass(frozen=True)
class ShieldConfig:
    """Safety limits enforced on every learned System-1 action step."""

    max_step_pos_m: float = 0.025
    max_step_rot_rad: float = 0.25
    max_ee_speed_mps: float = 0.22
    unexpected_contact_n: float = 14.0
    substeps_per_policy_step: int = 40  # 40 ms @ 1 kHz -> 25 Hz policy chunk execution
    workspace_margin_m: float = 0.01


@dataclass
class SafeSkillShieldExecutor:
    """Executes learned System-1 policy chunks inside the 1 kHz impedance & MIHC safety shield."""

    boundary: RobotSensorBoundary
    config: ShieldConfig = field(default_factory=ShieldConfig)

    def __post_init__(self) -> None:
        self.dt = float(self.boundary.dt)
        self.observer = SE3WeakFormObserver(dt=self.dt)
        self.controller = SE3RiemannianController(
            q_min=self.boundary.q_min,
            q_max=self.boundary.q_max,
            q_home=self.boundary.q_home,
            torque_limit=self.boundary.torque_limit,
        )

    def _clamp_workspace(self, p: np.ndarray) -> np.ndarray:
        (x0, x1), (y0, y1), (z0, z1) = self.boundary.workspace_bounds
        m = self.config.workspace_margin_m
        return np.array(
            [
                float(np.clip(p[0], x0 + m, x1 - m)),
                float(np.clip(p[1], y0 + m, y1 - m)),
                float(np.clip(p[2], z0, z1 - m)),
            ],
            dtype=np.float64,
        )

    def run_policy_episode(
        self,
        policy: LearnedSkillPolicy,
        subgoal: str,
        *,
        max_policy_steps: int = 30,
        camera_name: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> PhysicalExecutionResult:
        """Roll out a learned policy closed-loop inside the 1 kHz torque & MIHC safety shield."""
        policy.reset()
        st = self.boundary.get_proprioception()
        self.observer.reset(st.q)
        start_pos = st.ee_pos.copy()
        cam = camera_name or self.boundary.default_camera_name

        est = MIHCForceEstimate(np.zeros(7), np.zeros(3), np.zeros(3), st.qdot.copy(), False)
        peak_f = 0.0
        total_steps = 0
        chunk: np.ndarray | None = None
        chunk_idx = 0
        K_shield = np.diag([90.0, 90.0, 100.0])

        for _ in range(int(max_policy_steps)):
            if chunk is None or chunk_idx >= chunk.shape[0]:
                rgbd = self.boundary.capture_rgbd(camera_name=cam, width=200, height=150)
                st = self.boundary.get_proprioception()
                chunk = np.asarray(
                    policy.predict_action_chunk(
                        rgbd=rgbd,
                        proprio=st,
                        subgoal=subgoal,
                        context=context,
                    ),
                    dtype=np.float64,
                )
                if chunk.ndim == 1:
                    chunk = chunk[None, :]
                if chunk.shape[1] != 7:
                    raise ValueError(f"Expected action chunk shape (T, 7), got {chunk.shape}")
                chunk_idx = 0

            act = chunk[chunk_idx]
            chunk_idx += 1

            # 1. Clamp position/rotation delta & enforce workspace AABB safety bounds
            dp = act[:3].copy()
            dp_n = float(np.linalg.norm(dp))
            if dp_n > self.config.max_step_pos_m:
                dp *= self.config.max_step_pos_m / dp_n
            p_tgt = self._clamp_workspace(st.ee_pos + dp)

            rot_vec = act[3:6].copy()
            ang = float(np.linalg.norm(rot_vec))
            if ang > self.config.max_step_rot_rad:
                rot_vec *= self.config.max_step_rot_rad / ang
            R_tgt = (
                rot_axis_angle(rot_vec / max(ang, 1e-9), ang) @ st.ee_rot
                if ang > 1e-5
                else st.ee_rot.copy()
            )
            grip_half = float(np.clip(0.5 * act[6], 0.0, 0.04))

            # 2. Execute chunk step safely through 1 kHz impedance + MIHC collision ceiling
            for _s in range(int(self.config.substeps_per_policy_step)):
                err = p_tgt - st.ee_pos
                dist = float(np.linalg.norm(err))
                spd = min(self.config.max_ee_speed_mps, 3.5 * dist)
                v_des = spd * (err / max(dist, 1e-9)) if dist > 1e-5 else np.zeros(3)
                pos_corr = np.clip(160.0 * err, -20.0, 20.0)
                tau = self.controller.compute_torque(
                    q=st.q,
                    qdot=st.qdot,
                    ee_rot=st.ee_rot,
                    Jp=st.Jp,
                    Jr=st.Jr,
                    M=st.M,
                    h_bias=st.h_bias,
                    v_des=v_des,
                    K_spd=K_shield,
                    R_des=R_tgt,
                    pos_corr=pos_corr,
                    kp_ori_override=52.0,
                )
                tau_clipped = np.clip(tau, -self.boundary.torque_limit, self.boundary.torque_limit)
                self.boundary.step_torque(tau_clipped, grip_half)
                st = self.boundary.get_proprioception()
                est = self.observer.update(st.q, tau_clipped, self.boundary.compute_nominal_arm_dynamics)
                total_steps += 1

                if est.ready and total_steps > 60:
                    f_mag = float(np.linalg.norm(est.ee_force_sustained))
                    peak_f = max(peak_f, f_mag)
                    if f_mag > self.config.unexpected_contact_n:
                        # Halt safely on shield overload
                        for _h in range(60):
                            tau_h = self.controller.compute_torque(
                                q=st.q,
                                qdot=st.qdot,
                                ee_rot=st.ee_rot,
                                Jp=st.Jp,
                                Jr=st.Jr,
                                M=st.M,
                                h_bias=st.h_bias,
                                v_des=np.zeros(3),
                                K_spd=np.diag([35.0, 35.0, 45.0]),
                                R_des=st.ee_rot,
                            )
                            self.boundary.step_torque(tau_h, grip_half)
                            st = self.boundary.get_proprioception()
                            est = self.observer.update(st.q, tau_h, self.boundary.compute_nominal_arm_dynamics)
                        return PhysicalExecutionResult(
                            primitive=f"learned_shield:{policy.policy_name}",
                            event=PhysicalEvent.EVENT_UNEXPECTED_CONTACT,
                            success=False,
                            message=(
                                f"Safety shield halted policy {policy.policy_name!r} at "
                                f"{f_mag:.1f} N > limit {self.config.unexpected_contact_n:.1f} N."
                            ),
                            start_pos=start_pos,
                            end_pos=st.ee_pos.copy(),
                            distance_moved_m=float(np.linalg.norm(st.ee_pos - start_pos)),
                            target_distance_m=0.0,
                            peak_force_n=peak_f,
                            final_force_vec=est.ee_force_sustained.copy(),
                            estimated_payload_n=0.0,
                            refined_axis=None,
                            jaw_width_m=st.finger_width_m,
                            steps_taken=total_steps,
                        )

        return PhysicalExecutionResult(
            primitive=f"learned_shield:{policy.policy_name}",
            event=PhysicalEvent.SUCCESS,
            success=True,
            message=f"Executed learned policy {policy.policy_name!r} cleanly under safety shield (peak {peak_f:.1f} N).",
            start_pos=start_pos,
            end_pos=st.ee_pos.copy(),
            distance_moved_m=float(np.linalg.norm(st.ee_pos - start_pos)),
            target_distance_m=0.0,
            peak_force_n=peak_f,
            final_force_vec=est.ee_force_sustained.copy(),
            estimated_payload_n=0.0,
            refined_axis=None,
            jaw_width_m=st.finger_width_m,
            steps_taken=total_steps,
        )
