"""7-DoF Franka Emika Panda rigid-body kinematics & inertia dynamics backend.

Uses MuJoCo's Composite Rigid-Body Algorithm (`mj_crb` + `mj_fullM`) and exact
body Jacobians (`mj_jacBody`) on the Franka Panda MJCF model so that exact
forward kinematics x(q), world-aligned Jacobian J(q), and symmetric
positive-definite kinetic-energy inertia matrix M(q) are computed locally with
zero external solver or inverse-kinematics dependencies.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

DEFAULT_PANDA_XML = (
    Path(__file__).resolve().parent.parent
    / "learning"
    / "assets"
    / "franka_emika_panda"
    / "panda.xml"
)
ARM_JOINT_NAMES = tuple(f"joint{i}" for i in range(1, 8))
PANDA_NEUTRAL_Q = np.array(
    [0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853], dtype=np.float64
)


class PandaDynamics:
    """Exact 7-DoF Franka Panda forward kinematics, Jacobian J(q), and inertia M(q)."""

    def __init__(
        self,
        xml_path: str | Path = DEFAULT_PANDA_XML,
        ee_body_name: str = "hand",
        include_armature: bool = False,
    ) -> None:
        self.xml_path = Path(xml_path)
        if not self.xml_path.exists():
            raise FileNotFoundError(f"Panda MJCF model not found: {self.xml_path}")

        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)
        self._scratch = mujoco.MjData(self.model)

        self.ee_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, ee_body_name
        )
        if self.ee_body_id < 0:
            raise ValueError(f"End-effector body '{ee_body_name}' not found in {self.xml_path}")

        self.qpos_ids = np.array(
            [self.model.joint(name).qposadr[0] for name in ARM_JOINT_NAMES], dtype=int
        )
        self.dof_ids = np.array(
            [self.model.joint(name).dofadr[0] for name in ARM_JOINT_NAMES], dtype=int
        )
        if not include_armature:
            # Match pure rigid-body CRBA inertia M(q) (without MJCF simulation armature)
            self.model.dof_armature[self.dof_ids] = 0.0
        self.nq = 7
        self.q_min = np.array(
            [self.model.joint(name).range[0] for name in ARM_JOINT_NAMES], dtype=np.float64
        )
        self.q_max = np.array(
            [self.model.joint(name).range[1] for name in ARM_JOINT_NAMES], dtype=np.float64
        )
        self.q_mid = 0.5 * (self.q_min + self.q_max)
        self.q_neutral = PANDA_NEUTRAL_Q.copy()

        self._jacp_buf = np.zeros((3, self.model.nv), dtype=np.float64)
        self._m_full_buf = np.zeros((self.model.nv, self.model.nv), dtype=np.float64)

    def _set_q(self, data: mujoco.MjData, q: np.ndarray) -> None:
        data.qpos[:] = 0.0
        data.qpos[self.qpos_ids] = q
        data.qvel[:] = 0.0

    def fk_position(self, q: np.ndarray) -> np.ndarray:
        """Return world-frame 3D position of the end-effector body."""
        self._set_q(self.data, q)
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.xpos[self.ee_body_id].copy()

    def jacobian_position(self, q: np.ndarray, *, use_scratch: bool = False) -> np.ndarray:
        """Return world-aligned 3x7 translational Jacobian J(q) = dx/dq."""
        data = self._scratch if use_scratch else self.data
        self._set_q(data, q)
        mujoco.mj_kinematics(self.model, data)
        mujoco.mj_comPos(self.model, data)
        self._jacp_buf.fill(0.0)
        mujoco.mj_jacBody(self.model, data, self._jacp_buf, None, self.ee_body_id)
        return self._jacp_buf[:, self.dof_ids].copy()

    def inertia_matrix(self, q: np.ndarray) -> np.ndarray:
        """Return 7x7 symmetric positive-definite kinetic-energy metric M(q)."""
        self._set_q(self.data, q)
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_crb(self.model, self.data)
        self._m_full_buf.fill(0.0)
        mujoco.mj_fullM(self.model, self.data, self._m_full_buf)
        M = self._m_full_buf[np.ix_(self.dof_ids, self.dof_ids)]
        return 0.5 * (M + M.T)

    def state_kinematics_and_inertia(
        self, q: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute (x(q), J(q), M(q)) in a single kinematics + CRBA pass."""
        self._set_q(self.data, q)
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_crb(self.model, self.data)

        x = self.data.xpos[self.ee_body_id].copy()
        self._jacp_buf.fill(0.0)
        mujoco.mj_jacBody(self.model, self.data, self._jacp_buf, None, self.ee_body_id)
        J = self._jacp_buf[:, self.dof_ids].copy()

        self._m_full_buf.fill(0.0)
        mujoco.mj_fullM(self.model, self.data, self._m_full_buf)
        M = self._m_full_buf[np.ix_(self.dof_ids, self.dof_ids)]
        M = 0.5 * (M + M.T)
        return x, J, M
