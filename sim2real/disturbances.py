"""Dynamic Mid-Episode Physical Disturbances (Arm Push, Target Shift, Drawer Jam)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import mujoco
import numpy as np


@dataclass(frozen=True)
class DisturbanceEvent:
    """Structured record of an injected physical disturbance."""

    step: int
    kind: str
    detail: str


class PhysicalDisturbance(Protocol):
    def reset(self) -> None:
        ...

    def step(self, model: mujoco.MjModel, data: mujoco.MjData, step_idx: int) -> DisturbanceEvent | None:
        ...


@dataclass
class ArmImpulsePush:
    """Applies an unexpected external wrench on an arm body (e.g. human bump) during transit."""

    trigger_step: int
    duration_steps: int = 80
    body_name: str = "hand"
    force_world_n: tuple[float, float, float] = (0.0, 18.0, 0.0)
    _fired: bool = field(default=False, init=False, repr=False)

    def reset(self) -> None:
        self._fired = False

    def step(self, model: mujoco.MjModel, data: mujoco.MjData, step_idx: int) -> DisturbanceEvent | None:
        if self.trigger_step <= step_idx < self.trigger_step + self.duration_steps:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.body_name)
            if bid >= 0:
                data.xfrc_applied[bid, :3] += np.asarray(self.force_world_n, dtype=np.float64)
                if not self._fired:
                    self._fired = True
                    return DisturbanceEvent(
                        step=step_idx,
                        kind="arm_impulse_push",
                        detail=f"Pushed {self.body_name} with F={list(self.force_world_n)} N",
                    )
        return None


@dataclass
class TargetShiftDisturbance:
    """Slides a target body mid-episode on step or height trigger (R4_MidShift equivalent)."""

    body_name: str
    delta_xy: tuple[float, float]
    trigger_step: int | None = None
    trigger_ee_below_z: float | None = None
    _fired: bool = field(default=False, init=False, repr=False)

    def reset(self) -> None:
        self._fired = False

    def step(self, model: mujoco.MjModel, data: mujoco.MjData, step_idx: int) -> DisturbanceEvent | None:
        if self._fired:
            return None
        should_fire = False
        if self.trigger_step is not None and step_idx >= self.trigger_step:
            should_fire = True
        elif self.trigger_ee_below_z is not None:
            ee_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_tip")
            if ee_sid >= 0 and float(data.site_xpos[ee_sid][2]) <= float(self.trigger_ee_below_z):
                should_fire = True
        if not should_fire:
            return None

        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.body_name)
        if bid < 0:
            return None
        mocap_id = int(model.body_mocapid[bid])
        if mocap_id >= 0:
            data.mocap_pos[mocap_id, 0] += float(self.delta_xy[0])
            data.mocap_pos[mocap_id, 1] += float(self.delta_xy[1])
        else:
            j_adr = int(model.body_jntadr[bid])
            if j_adr >= 0 and int(model.jnt_type[j_adr]) == int(mujoco.mjtJoint.mjJNT_FREE):
                q_adr = int(model.jnt_qposadr[j_adr])
                v_adr = int(model.jnt_dofadr[j_adr])
                data.qpos[q_adr] += float(self.delta_xy[0])
                data.qpos[q_adr + 1] += float(self.delta_xy[1])
                data.qvel[v_adr : v_adr + 6] = 0.0
        mujoco.mj_forward(model, data)
        self._fired = True
        return DisturbanceEvent(
            step=step_idx,
            kind="target_shift",
            detail=f"Shifted {self.body_name} by delta_xy={list(self.delta_xy)}",
        )


@dataclass
class BlockedDrawerDisturbance:
    """Dynamically engages high-friction jam on a drawer slide joint past a travel fraction."""

    joint_name: str
    stop_fraction: float = 0.40
    max_slide_m: float = 0.16
    jam_frictionloss_nm: float = 65.0
    _engaged: bool = field(default=False, init=False, repr=False)
    _orig_frictionloss: float | None = field(default=None, init=False, repr=False)

    def reset(self) -> None:
        self._engaged = False

    def step(self, model: mujoco.MjModel, data: mujoco.MjData, step_idx: int) -> DisturbanceEvent | None:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, self.joint_name)
        if jid < 0:
            return None
        q_adr = int(model.jnt_qposadr[jid])
        d_adr = int(model.jnt_dofadr[jid])
        if self._orig_frictionloss is None:
            self._orig_frictionloss = float(model.dof_frictionloss[d_adr])
        elif not self._engaged:
            model.dof_frictionloss[d_adr] = self._orig_frictionloss

        if (not self._engaged) and float(data.qpos[q_adr]) >= float(self.stop_fraction) * float(self.max_slide_m):
            model.dof_frictionloss[d_adr] = float(self.jam_frictionloss_nm)
            self._engaged = True
            return DisturbanceEvent(
                step=step_idx,
                kind="blocked_drawer_jam",
                detail=f"Jammed {self.joint_name} at qpos={float(data.qpos[q_adr]):.3f} m",
            )
        return None


class DisturbanceManager:
    """Coordinates scheduled and triggered mid-episode physical disturbances."""

    def __init__(self, disturbances: list[PhysicalDisturbance] | None = None) -> None:
        self.disturbances: list[PhysicalDisturbance] = list(disturbances or [])
        self.events: list[DisturbanceEvent] = []
        self.active_count: int = 0

    def reset(self) -> None:
        self.events.clear()
        self.active_count = 0
        for d in self.disturbances:
            d.reset()

    def apply_step(self, model: mujoco.MjModel, data: mujoco.MjData, step_idx: int) -> None:
        data.xfrc_applied[:] = 0.0
        for d in self.disturbances:
            ev = d.step(model, data, step_idx)
            if ev is not None:
                self.events.append(ev)
                self.active_count += 1
