"""Plant-vs-Model Dynamics Mismatch: +-20% Mass, Friction Perturbation & Actuator Delay."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import mujoco
import numpy as np


@dataclass(frozen=True)
class PhysicsMismatchConfig:
    """Real-world dynamics mismatch profile applied ONLY to the plant model."""

    link_mass_scale_range: tuple[float, float] = (1.0, 1.0)
    joint_frictionloss_nm: float = 0.0
    joint_damping_add: float = 0.0
    table_friction_scale: float = 1.0
    object_friction_scale: float = 1.0
    actuator_delay_ms: int = 0


@dataclass(frozen=True)
class PhysicsMismatchReport:
    """Summary of exact perturbations injected into the simulator plant."""

    link_mass_scales: dict[str, float] = field(default_factory=dict)
    added_frictionloss_nm: float = 0.0
    added_damping: float = 0.0
    table_friction_scale: float = 1.0
    object_friction_scale: float = 1.0
    actuator_delay_steps: int = 0


class ActuatorDelayBuffer:
    """Fixed-step FIFO queue modeling real low-level motor command delay (e.g. 3 ms)."""

    def __init__(self, delay_ms: int = 0, dt_s: float = 0.001, default_grip: float = 0.04) -> None:
        self.delay_steps = max(0, int(round(max(0.0, float(delay_ms)) / max(float(dt_s) * 1000.0, 1e-6))))
        self.default_grip = float(default_grip)
        self._buf: deque[tuple[np.ndarray, float]] = deque()
        self.reset()

    def reset(self) -> None:
        self._buf.clear()
        for _ in range(self.delay_steps):
            self._buf.append((np.zeros(7, dtype=np.float64), self.default_grip))

    def push_and_pop(self, tau_arm: np.ndarray, gripper_half: float) -> tuple[np.ndarray, float]:
        cmd = (np.asarray(tau_arm, dtype=np.float64).copy(), float(gripper_half))
        if self.delay_steps == 0:
            return cmd
        self._buf.append(cmd)
        return self._buf.popleft()


def apply_physics_mismatch(
    model: mujoco.MjModel,
    cfg: PhysicsMismatchConfig,
    *,
    rng: np.random.Generator,
) -> PhysicsMismatchReport:
    """Apply link mass/inertia errors, unmodeled joint stiction/damping, and surface friction scaling."""
    lo, hi = float(cfg.link_mass_scale_range[0]), float(cfg.link_mass_scale_range[1])
    scales: dict[str, float] = {}
    if abs(lo - 1.0) > 1e-6 or abs(hi - 1.0) > 1e-6:
        for bname in ("link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand"):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid >= 0:
                s = float(rng.uniform(min(lo, hi), max(lo, hi)))
                model.body_mass[bid] *= s
                model.body_inertia[bid] *= s
                scales[bname] = s

    if cfg.joint_frictionloss_nm > 0.0 or cfg.joint_damping_add > 0.0:
        for i in range(1, 8):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}")
            if jid >= 0:
                dof = int(model.jnt_dofadr[jid])
                model.dof_frictionloss[dof] += float(cfg.joint_frictionloss_nm)
                model.dof_damping[dof] += float(cfg.joint_damping_add)

    arm_bodies = {"link0", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand", "left_finger", "right_finger"}
    for gid in range(model.ngeom):
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[gid])) or ""
        if gname == "table_top" and abs(cfg.table_friction_scale - 1.0) > 1e-6:
            model.geom_friction[gid, 0] *= float(cfg.table_friction_scale)
        elif bname not in arm_bodies and bname != "world" and abs(cfg.object_friction_scale - 1.0) > 1e-6:
            if model.geom_contype[gid] > 0:
                model.geom_friction[gid, 0] *= float(cfg.object_friction_scale)

    delay_steps = max(0, int(round(max(0.0, float(cfg.actuator_delay_ms)) / max(float(model.opt.timestep) * 1000.0, 1e-6))))
    return PhysicsMismatchReport(
        link_mass_scales=scales,
        added_frictionloss_nm=float(cfg.joint_frictionloss_nm),
        added_damping=float(cfg.joint_damping_add),
        table_friction_scale=float(cfg.table_friction_scale),
        object_friction_scale=float(cfg.object_friction_scale),
        actuator_delay_steps=delay_steps,
    )
