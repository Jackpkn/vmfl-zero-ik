"""7-DoF Franka Panda Tabletop Manipulation Workcell with Native C RGB-D Camera.

Builds a torque-controlled 7-DoF Franka Panda arm (reusing the official link
meshes and exact inertial parameters) on a tabletop with colored movable blocks,
colored target zones, and optional 3D fragile/rigid obstacles.

Provides a headless, zero-OpenGL RGB-D camera backed by MuJoCo's native C
``mj_multiRay`` engine, returning shaded RGB images, metric depth maps, exact
back-projected 3D point clouds, and pure-Python PNG encoding for VLM APIs and
visual reports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import struct
from typing import Sequence
import zlib

import mujoco
import numpy as np


_REPO_ROOT = Path(__file__).resolve().parent.parent
_PANDA_ASSET_DIR = _REPO_ROOT / "learning" / "assets" / "franka_emika_panda" / "assets"


@dataclass(frozen=True)
class ObstacleSpec3D:
    """3D axis-aligned obstacle box placed in the Panda tabletop workspace."""

    name: str
    center: tuple[float, float, float]
    half_extents: tuple[float, float, float]
    rgba: tuple[float, float, float, float] = (0.08, 0.82, 0.88, 1.0)
    material_tag: str = "fragile"


@dataclass(frozen=True)
class BlockSpec:
    """Movable rigid tabletop block manipulated by the 7-DoF Franka Panda."""

    name: str
    color_name: str
    pos: tuple[float, float, float]
    half_size: float = 0.035
    mass: float = 0.55
    friction: float = 0.22
    rgba: tuple[float, float, float, float] = (0.90, 0.14, 0.14, 1.0)


@dataclass(frozen=True)
class ZoneSpec:
    """Painted tabletop target zone."""

    name: str
    color_name: str
    pos: tuple[float, float]
    half_size: float = 0.065
    rgba: tuple[float, float, float, float] = (0.14, 0.78, 0.24, 1.0)


@dataclass(frozen=True)
class WorkcellConfig:
    """Full configuration for a 7-DoF Franka Panda tabletop scenario."""

    blocks: tuple[BlockSpec, ...] = field(
        default_factory=lambda: (
            BlockSpec(
                name="red_block",
                color_name="red",
                pos=(0.48, 0.00, 0.035),
                mass=0.55,
                friction=0.22,
                rgba=(0.90, 0.14, 0.14, 1.0),
            ),
            BlockSpec(
                name="blue_block",
                color_name="blue",
                pos=(0.61, 0.00, 0.035),
                mass=0.55,
                friction=0.22,
                rgba=(0.12, 0.36, 0.92, 1.0),
            ),
        )
    )
    zones: tuple[ZoneSpec, ...] = field(
        default_factory=lambda: (
            ZoneSpec(
                name="green_zone",
                color_name="green",
                pos=(0.48, 0.22),
                rgba=(0.14, 0.78, 0.24, 1.0),
            ),
            ZoneSpec(
                name="yellow_zone",
                color_name="yellow",
                pos=(0.61, 0.22),
                rgba=(0.94, 0.80, 0.10, 1.0),
            ),
        )
    )
    obstacles: tuple[ObstacleSpec3D, ...] = ()
    timestep: float = 0.001
    joint_armature: float = 0.02
    joint_damping: float = 0.0


@dataclass
class RGBDFrame:
    """Calibrated RGB-D camera capture from MuJoCo ``mj_multiRay``."""

    rgb: np.ndarray            # (H, W, 3) uint8
    depth: np.ndarray          # (H, W) float64 metric ray distance (m)
    points_world: np.ndarray   # (H, W, 3) float64 exact 3D world coordinates
    valid_mask: np.ndarray     # (H, W) bool
    geom_ids: np.ndarray       # (H, W) int32
    cam_pos: np.ndarray        # (3,) float64
    cam_mat: np.ndarray        # (3, 3) float64
    fovy_deg: float
    camera_name: str


def encode_rgb_png(rgb: np.ndarray) -> bytes:
    """Encode an (H, W, 3) uint8 array into a standard PNG byte stream (stdlib only)."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"Expected (H, W, 3) uint8 RGB image, got {rgb.shape} {rgb.dtype}")
    h, w, _ = rgb.shape

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    # Prepend filter byte 0 (None) to each scanline
    raw_rows = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + _chunk(b"IEND", b"")
    )


def build_panda_workcell_xml(config: WorkcellConfig) -> str:
    """Generate standalone 7-DoF Franka Panda + tabletop workcell MJCF XML."""
    meshdir = str(_PANDA_ASSET_DIR.resolve())

    block_xml_parts: list[str] = []
    for blk in config.blocks:
        r, g, b, a = blk.rgba
        bx, by, bz = blk.pos
        hs = blk.half_size
        block_xml_parts.append(
            f'    <body name="{blk.name}" pos="{bx:.4f} {by:.4f} {bz:.4f}">\n'
            f'      <freejoint name="{blk.name}_free"/>\n'
            f'      <geom name="{blk.name}_geom" type="box" size="{hs:.4f} {hs:.4f} {hs:.4f}" '
            f'mass="{blk.mass:.4f}" friction="{blk.friction:.4f} 0.005 0.001" '
            f'rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}" contype="1" conaffinity="1" '
            f'solref="0.004 1.0" solimp="0.95 0.99 0.001" group="1"/>\n'
            f'    </body>'
        )

    zone_xml_parts: list[str] = []
    for zn in config.zones:
        r, g, b, a = zn.rgba
        zx, zy = zn.pos
        hs = zn.half_size
        zone_xml_parts.append(
            f'    <geom name="{zn.name}_geom" type="box" '
            f'pos="{zx:.4f} {zy:.4f} 0.0008" size="{hs:.4f} {hs:.4f} 0.0008" '
            f'rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}" contype="0" conaffinity="0" group="1"/>'
        )

    obs_xml_parts: list[str] = []
    for obs in config.obstacles:
        r, g, b, a = obs.rgba
        cx, cy, cz = obs.center
        hx, hy, hz = obs.half_extents
        obs_xml_parts.append(
            f'    <body name="{obs.name}_body" mocap="true" pos="{cx:.4f} {cy:.4f} {cz:.4f}">\n'
            f'      <geom name="{obs.name}" type="box" pos="0 0 0" size="{hx:.4f} {hy:.4f} {hz:.4f}" '
            f'rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}" contype="1" conaffinity="3" group="1"/>\n'
            f'    </body>'
        )

    blocks_xml = "\n".join(block_xml_parts)
    zones_xml = "\n".join(zone_xml_parts)
    obstacles_xml = "\n".join(obs_xml_parts)

    return f"""<mujoco model="vmfl_panda_workcell">
  <compiler angle="radian" meshdir="{meshdir}" autolimits="true"/>
  <option timestep="{config.timestep:.6f}" gravity="0 0 -9.81" integrator="implicitfast" impratio="10"/>

  <default>
    <default class="panda">
      <material specular="0.4" shininess="0.25"/>
      <joint armature="{config.joint_armature:.4f}" damping="{config.joint_damping:.4f}" axis="0 0 1" range="-2.8973 2.8973"/>
      <default class="panda/visual">
        <geom type="mesh" contype="0" conaffinity="0" group="2"/>
      </default>
      <default class="panda/collision">
        <geom type="mesh" contype="2" conaffinity="1" group="3"/>
      </default>
    </default>
  </default>

  <asset>
    <material class="panda" name="white" rgba="0.96 0.96 0.96 1"/>
    <material class="panda" name="off_white" rgba="0.88 0.88 0.87 1"/>
    <material class="panda" name="dark_grey" rgba="0.24 0.25 0.28 1"/>

    <!-- Collision meshes -->
    <mesh name="link0_c" file="link0.stl"/>
    <mesh name="link1_c" file="link1.stl"/>
    <mesh name="link2_c" file="link2.stl"/>
    <mesh name="link3_c" file="link3.stl"/>
    <mesh name="link4_c" file="link4.stl"/>
    <mesh name="link5_c0" file="link5_collision_0.obj"/>
    <mesh name="link5_c1" file="link5_collision_1.obj"/>
    <mesh name="link5_c2" file="link5_collision_2.obj"/>
    <mesh name="link6_c" file="link6.stl"/>
    <mesh name="link7_c" file="link7.stl"/>

    <!-- Visual meshes -->
    <mesh file="link0_0.obj"/><mesh file="link0_1.obj"/><mesh file="link0_2.obj"/>
    <mesh file="link0_3.obj"/><mesh file="link0_4.obj"/><mesh file="link0_5.obj"/>
    <mesh file="link0_7.obj"/><mesh file="link0_8.obj"/><mesh file="link0_9.obj"/>
    <mesh file="link0_10.obj"/><mesh file="link0_11.obj"/>
    <mesh file="link1.obj"/><mesh file="link2.obj"/>
    <mesh file="link3_0.obj"/><mesh file="link3_1.obj"/><mesh file="link3_2.obj"/><mesh file="link3_3.obj"/>
    <mesh file="link4_0.obj"/><mesh file="link4_1.obj"/><mesh file="link4_2.obj"/><mesh file="link4_3.obj"/>
    <mesh file="link5_0.obj"/><mesh file="link5_1.obj"/><mesh file="link5_2.obj"/>
    <mesh file="link6_0.obj"/><mesh file="link6_1.obj"/><mesh file="link6_2.obj"/><mesh file="link6_3.obj"/>
    <mesh file="link6_4.obj"/><mesh file="link6_5.obj"/><mesh file="link6_6.obj"/><mesh file="link6_7.obj"/>
    <mesh file="link6_8.obj"/><mesh file="link6_9.obj"/><mesh file="link6_10.obj"/><mesh file="link6_11.obj"/>
    <mesh file="link6_12.obj"/><mesh file="link6_13.obj"/><mesh file="link6_14.obj"/><mesh file="link6_15.obj"/>
    <mesh file="link6_16.obj"/>
    <mesh file="link7_0.obj"/><mesh file="link7_1.obj"/><mesh file="link7_2.obj"/><mesh file="link7_3.obj"/>
    <mesh file="link7_4.obj"/><mesh file="link7_5.obj"/><mesh file="link7_6.obj"/><mesh file="link7_7.obj"/>
  </asset>

  <worldbody>
    <light pos="0.5 0.0 1.8" dir="0 0 -1"/>
    <!-- Front-overhead gantry RGB-D camera (unoccluded view of full tabletop & barriers) -->
    <camera name="overhead_cam" pos="0.76 0.16 1.02" xyaxes="-0.0361 0.9871 -0.1559 -0.9746 -0.0000 0.2241" fovy="44"/>
    <!-- Angled front-side camera for 3D scene visualization -->
    <camera name="front_cam" pos="1.18 -0.45 0.58" xyaxes="0.55 0.835 0 -0.35 0.23 0.91" fovy="40"/>

    <!-- Neutral tabletop surface at z = 0.0 (low base friction so each block's mu sets exact contact friction) -->
    <geom name="table_top" type="box" pos="0.50 0.0 -0.025" size="0.48 0.48 0.025"
          rgba="0.86 0.86 0.84 1" friction="0.01 0.005 0.001" contype="1" conaffinity="1" group="0"/>

    <!-- Target zones -->
{zones_xml}

    <!-- Obstacles / Fragile barriers -->
{obstacles_xml}

    <!-- Movable rigid blocks -->
{blocks_xml}

    <!-- 7-DoF Franka Emika Panda arm mounted at (0, 0, 0) -->
    <body name="link0" childclass="panda" pos="0 0 0">
      <inertial mass="0.629769" pos="-0.041018 -0.00014 0.049974"
        fullinertia="0.00315 0.00388 0.004285 8.2904e-7 0.00015 8.2299e-6"/>
      <geom mesh="link0_0" material="off_white" class="panda/visual"/>
      <geom mesh="link0_1" material="dark_grey" class="panda/visual"/>
      <geom mesh="link0_2" material="off_white" class="panda/visual"/>
      <geom mesh="link0_3" material="dark_grey" class="panda/visual"/>
      <geom mesh="link0_4" material="off_white" class="panda/visual"/>
      <geom mesh="link0_5" material="dark_grey" class="panda/visual"/>
      <geom mesh="link0_7" material="white" class="panda/visual"/>
      <geom mesh="link0_8" material="white" class="panda/visual"/>
      <geom mesh="link0_9" material="dark_grey" class="panda/visual"/>
      <geom mesh="link0_10" material="off_white" class="panda/visual"/>
      <geom mesh="link0_11" material="white" class="panda/visual"/>
      <geom mesh="link0_c" class="panda/collision"/>
      <body name="link1" pos="0 0 0.333">
        <inertial mass="4.970684" pos="0.003875 0.002081 -0.04762"
          fullinertia="0.70337 0.70661 0.0091170 -0.00013900 0.0067720 0.019169"/>
        <joint name="joint1"/>
        <geom material="white" mesh="link1" class="panda/visual"/>
        <geom mesh="link1_c" class="panda/collision"/>
        <body name="link2" quat="1 -1 0 0">
          <inertial mass="0.646926" pos="-0.003141 -0.02872 0.003495"
            fullinertia="0.0079620 2.8110e-2 2.5995e-2 -3.925e-3 1.0254e-2 7.04e-4"/>
          <joint name="joint2" range="-1.7628 1.7628"/>
          <geom material="white" mesh="link2" class="panda/visual"/>
          <geom mesh="link2_c" class="panda/collision"/>
          <body name="link3" pos="0 -0.316 0" quat="1 1 0 0">
            <joint name="joint3"/>
            <inertial mass="3.228604" pos="2.7518e-2 3.9252e-2 -6.6502e-2"
              fullinertia="3.7242e-2 3.6155e-2 1.083e-2 -4.761e-3 -1.1396e-2 -1.2805e-2"/>
            <geom mesh="link3_0" material="white" class="panda/visual"/>
            <geom mesh="link3_1" material="white" class="panda/visual"/>
            <geom mesh="link3_2" material="white" class="panda/visual"/>
            <geom mesh="link3_3" material="dark_grey" class="panda/visual"/>
            <geom mesh="link3_c" class="panda/collision"/>
            <body name="link4" pos="0.0825 0 0" quat="1 1 0 0">
              <inertial mass="3.587895" pos="-5.317e-2 1.04419e-1 2.7454e-2"
                fullinertia="2.5853e-2 1.9552e-2 2.8323e-2 7.796e-3 -1.332e-3 8.641e-3"/>
              <joint name="joint4" range="-3.0718 -0.0698"/>
              <geom mesh="link4_0" material="white" class="panda/visual"/>
              <geom mesh="link4_1" material="white" class="panda/visual"/>
              <geom mesh="link4_2" material="dark_grey" class="panda/visual"/>
              <geom mesh="link4_3" material="white" class="panda/visual"/>
              <geom mesh="link4_c" class="panda/collision"/>
              <body name="link5" pos="-0.0825 0.384 0" quat="1 -1 0 0">
                <inertial mass="1.225946" pos="-1.1953e-2 4.1065e-2 -3.8437e-2"
                  fullinertia="3.5549e-2 2.9474e-2 8.627e-3 -2.117e-3 -4.037e-3 2.29e-4"/>
                <joint name="joint5"/>
                <geom mesh="link5_0" material="dark_grey" class="panda/visual"/>
                <geom mesh="link5_1" material="white" class="panda/visual"/>
                <geom mesh="link5_2" material="white" class="panda/visual"/>
                <geom mesh="link5_c0" class="panda/collision"/>
                <geom mesh="link5_c1" class="panda/collision"/>
                <geom mesh="link5_c2" class="panda/collision"/>
                <body name="link6" quat="1 1 0 0">
                  <inertial mass="1.666555" pos="6.0149e-2 -1.4117e-2 -1.0517e-2"
                    fullinertia="1.964e-3 4.354e-3 5.433e-3 1.09e-4 -1.158e-3 3.41e-4"/>
                  <joint name="joint6" range="-0.0175 3.7525"/>
                  <geom mesh="link6_0" material="off_white" class="panda/visual"/>
                  <geom mesh="link6_1" material="white" class="panda/visual"/>
                  <geom mesh="link6_2" material="dark_grey" class="panda/visual"/>
                  <geom mesh="link6_3" material="white" class="panda/visual"/>
                  <geom mesh="link6_4" material="white" class="panda/visual"/>
                  <geom mesh="link6_5" material="white" class="panda/visual"/>
                  <geom mesh="link6_6" material="white" class="panda/visual"/>
                  <geom mesh="link6_7" material="off_white" class="panda/visual"/>
                  <geom mesh="link6_8" material="off_white" class="panda/visual"/>
                  <geom mesh="link6_9" material="dark_grey" class="panda/visual"/>
                  <geom mesh="link6_10" material="dark_grey" class="panda/visual"/>
                  <geom mesh="link6_11" material="white" class="panda/visual"/>
                  <geom mesh="link6_12" material="off_white" class="panda/visual"/>
                  <geom mesh="link6_13" material="white" class="panda/visual"/>
                  <geom mesh="link6_14" material="dark_grey" class="panda/visual"/>
                  <geom mesh="link6_15" material="dark_grey" class="panda/visual"/>
                  <geom mesh="link6_16" material="white" class="panda/visual"/>
                  <geom mesh="link6_c" class="panda/collision"/>
                  <body name="link7" pos="0.088 0 0" quat="1 1 0 0">
                    <inertial mass="7.35522e-01" pos="1.0517e-2 -4.252e-3 6.1597e-2"
                      fullinertia="1.2516e-2 1.0027e-2 4.815e-3 -4.28e-4 -1.196e-3 -7.41e-4"/>
                    <joint name="joint7"/>
                    <geom mesh="link7_0" material="white" class="panda/visual"/>
                    <geom mesh="link7_1" material="dark_grey" class="panda/visual"/>
                    <geom mesh="link7_2" material="dark_grey" class="panda/visual"/>
                    <geom mesh="link7_3" material="dark_grey" class="panda/visual"/>
                    <geom mesh="link7_4" material="dark_grey" class="panda/visual"/>
                    <geom mesh="link7_5" material="dark_grey" class="panda/visual"/>
                    <geom mesh="link7_6" material="dark_grey" class="panda/visual"/>
                    <geom mesh="link7_7" material="white" class="panda/visual"/>
                    <geom mesh="link7_c" class="panda/collision"/>
                    <!-- Rigid end-effector wrist palm + flat dual-finger pusher paddle -->
                    <body name="ee_body" pos="0 0 0.107">
                      <inertial mass="0.30" pos="0 0 0.04" diaginertia="0.0005 0.0005 0.0003"/>
                      <geom name="ee_shaft" type="cylinder" pos="0 0 0.032" size="0.014 0.032"
                            rgba="0.24 0.25 0.28 1" contype="0" conaffinity="0" group="2"/>
                      <geom name="ee_pusher" type="box" pos="0 0 0.072" size="0.038 0.014 0.018"
                            rgba="0.22 0.24 0.28 1" friction="0.60 0.005 0.001"
                            solref="0.004 1.0" solimp="0.95 0.99 0.001"
                            contype="1" conaffinity="3" group="1"/>
                      <site name="ee_tip" pos="0 0 0.072" size="0.006" rgba="0.2 0.8 1 0.5"/>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
    <motor name="torque1" joint="joint1" ctrlrange="-87 87"/>
    <motor name="torque2" joint="joint2" ctrlrange="-87 87"/>
    <motor name="torque3" joint="joint3" ctrlrange="-87 87"/>
    <motor name="torque4" joint="joint4" ctrlrange="-87 87"/>
    <motor name="torque5" joint="joint5" ctrlrange="-12 12"/>
    <motor name="torque6" joint="joint6" ctrlrange="-12 12"/>
    <motor name="torque7" joint="joint7" ctrlrange="-12 12"/>
  </actuator>

  <contact>
    <exclude body1="link0" body2="link1"/>
    <exclude body1="link0" body2="world"/>
  </contact>
</mujoco>
"""


class PandaWorkcellEnv:
    """7-DoF Franka Panda MuJoCo workcell with exact dynamics & RGB-D raycast camera."""

    # Home posture placing ee_tip near (0.483, -0.264, 0.080) — tabletop height, high manipulability (0.166)
    HOME_Q: np.ndarray = np.array(
        [-0.50, 0.50, 0.00, -2.20, 0.00, 2.70, 0.30], dtype=np.float64
    )

    def __init__(self, config: WorkcellConfig | None = None) -> None:
        self.config = config or WorkcellConfig()
        self.xml = build_panda_workcell_xml(self.config)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.dyn_data = mujoco.MjData(self.model)  # Dedicated scratch MjData for observer/controller

        self.arm_joint_ids = np.array(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}") for i in range(1, 8)],
            dtype=int,
        )
        self.arm_qpos_adr = np.array([self.model.jnt_qposadr[j] for j in self.arm_joint_ids], dtype=int)
        self.arm_dof_adr = np.array([self.model.jnt_dofadr[j] for j in self.arm_joint_ids], dtype=int)
        self.q_min = self.model.jnt_range[self.arm_joint_ids, 0].copy()
        self.q_max = self.model.jnt_range[self.arm_joint_ids, 1].copy()
        self.torque_limit = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0], dtype=np.float64)

        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_tip")
        self.ee_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ee_pusher")
        self.arm_geom_ids = self._collect_arm_geom_ids()
        self.obs_geom_ids = {
            obs.name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, obs.name)
            for obs in self.config.obstacles
        }
        self.obs_mocap_ids = {
            obs.name: int(
                self.model.body_mocapid[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"{obs.name}_body")
                ]
            )
            for obs in self.config.obstacles
        }
        self.block_body_ids = {
            blk.name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, blk.name)
            for blk in self.config.blocks
        }
        self.block_dof_adrs = {
            blk.name: int(
                self.model.jnt_dofadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{blk.name}_free")
                ]
            )
            for blk in self.config.blocks
        }
        self.block_geom_ids = {
            blk.name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{blk.name}_geom")
            for blk in self.config.blocks
        }
        self.dt = float(self.model.opt.timestep)

        # Preallocated dynamics buffers (7x7 / 3xnv)
        self._m_full_buf = np.zeros((self.model.nv, self.model.nv), dtype=np.float64)
        self._jacp_buf = np.zeros((3, self.model.nv), dtype=np.float64)
        self._jacr_buf = np.zeros((3, self.model.nv), dtype=np.float64)
        self._rne_buf = np.zeros(self.model.nv, dtype=np.float64)

        self.reset()

    def _collect_arm_geom_ids(self) -> set[int]:
        arm_bodies = {"link1", "link2", "link3", "link4", "link5", "link6", "link7", "ee_body"}
        ids: set[int] = set()
        for gid in range(self.model.ngeom):
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[gid])
            if bname in arm_bodies and self.model.geom_contype[gid] > 0:
                ids.add(gid)
        return ids

    def reset(self, q_init: np.ndarray | None = None) -> None:
        """Reset workcell state cleanly to Home posture with blocks resting on table."""
        mujoco.mj_resetData(self.model, self.data)
        q0 = self.HOME_Q if q_init is None else np.asarray(q_init, dtype=np.float64)
        self.data.qpos[self.arm_qpos_adr] = q0
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    @property
    def q(self) -> np.ndarray:
        return self.data.qpos[self.arm_qpos_adr].copy()

    @property
    def qdot(self) -> np.ndarray:
        return self.data.qvel[self.arm_dof_adr].copy()

    @property
    def ee_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.ee_site_id].copy()

    @property
    def ee_rot(self) -> np.ndarray:
        return self.data.site_xmat[self.ee_site_id].reshape(3, 3).copy()

    def block_pos(self, block_name: str) -> np.ndarray:
        return self.data.xpos[self.block_body_ids[block_name]].copy()

    def set_obstacle_pos(self, obs_name: str, xyz: Sequence[float]) -> None:
        """Smoothly move a mocap 3D obstacle to a new world coordinate mid-episode."""
        mid = self.obs_mocap_ids[obs_name]
        self.data.mocap_pos[mid] = np.asarray(xyz, dtype=np.float64)

    def apply_block_impulse(self, block_name: str, delta_vel_xyz: Sequence[float]) -> None:
        """Apply a physical external velocity impulse (m/s) to a free-sliding block."""
        adr = self.block_dof_adrs[block_name]
        self.data.qvel[adr : adr + 3] += np.asarray(delta_vel_xyz, dtype=np.float64)

    def obstacle_contact_force_n(self) -> float:
        """Return peak Euclidean contact force (Newtons) between arm and any obstacle."""
        obs_ids = set(self.obs_geom_ids.values())
        peak = 0.0
        buf = np.zeros(6, dtype=np.float64)
        for ci in range(self.data.ncon):
            g1, g2 = int(self.data.contact[ci].geom1), int(self.data.contact[ci].geom2)
            if (g1 in self.arm_geom_ids and g2 in obs_ids) or (g2 in self.arm_geom_ids and g1 in obs_ids):
                mujoco.mj_contactForce(self.model, self.data, ci, buf)
                peak = max(peak, float(np.linalg.norm(buf[:3])))
        return peak

    def compute_arm_dynamics(
        self, q: np.ndarray, qdot: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute exact 7-DoF rigid-body kinematics & dynamics at arbitrary (q, qdot).

        Returns:
            (ee_pos (3,), ee_rot (3,3), J_pos (3,7), J_rot (3,7), M (7,7), h_bias (7,))
        """
        self.dyn_data.qpos[:] = self.data.qpos
        self.dyn_data.qvel[:] = 0.0
        self.dyn_data.qpos[self.arm_qpos_adr] = q
        self.dyn_data.qvel[self.arm_dof_adr] = qdot

        mujoco.mj_kinematics(self.model, self.dyn_data)
        mujoco.mj_comPos(self.model, self.dyn_data)
        mujoco.mj_comVel(self.model, self.dyn_data)
        mujoco.mj_crb(self.model, self.dyn_data)
        mujoco.mj_fullM(self.model, self.dyn_data, self._m_full_buf)

        mujoco.mj_rne(self.model, self.dyn_data, 0, self._rne_buf)
        mujoco.mj_jacSite(self.model, self.dyn_data, self._jacp_buf, self._jacr_buf, self.ee_site_id)

        idx = self.arm_dof_adr
        M = self._m_full_buf[np.ix_(idx, idx)].copy()
        h = self._rne_buf[idx].copy()
        Jp = self._jacp_buf[:, idx].copy()
        Jr = self._jacr_buf[:, idx].copy()
        ee_p = self.dyn_data.site_xpos[self.ee_site_id].copy()
        ee_r = self.dyn_data.site_xmat[self.ee_site_id].reshape(3, 3).copy()
        return ee_p, ee_r, Jp, Jr, M, h

    def step_torque(self, tau: np.ndarray) -> dict[str, bool]:
        """Apply clipped 7-DoF joint torques and step MuJoCo physics by 1 ms."""
        tau_c = np.clip(np.asarray(tau, dtype=np.float64), -self.torque_limit, self.torque_limit)
        self.data.ctrl[:7] = tau_c
        mujoco.mj_step(self.model, self.data)

        obs_ids = set(self.obs_geom_ids.values())
        hit_obstacle = False
        block_contacts: dict[str, bool] = {blk.name: False for blk in self.config.blocks}
        for ci in range(self.data.ncon):
            g1, g2 = int(self.data.contact[ci].geom1), int(self.data.contact[ci].geom2)
            if (g1 in self.arm_geom_ids and g2 in obs_ids) or (g2 in self.arm_geom_ids and g1 in obs_ids):
                hit_obstacle = True
            for bname, bgid in self.block_geom_ids.items():
                if (g1 == self.ee_geom_id and g2 == bgid) or (g2 == self.ee_geom_id and g1 == bgid):
                    block_contacts[bname] = True

        return {"hit_obstacle": hit_obstacle, **{f"contact_{k}": v for k, v in block_contacts.items()}}

    def capture_rgbd(
        self,
        camera_name: str = "overhead_cam",
        width: int = 128,
        height: int = 96,
        max_range: float = 4.0,
    ) -> RGBDFrame:
        """Render a calibrated RGB-D frame + 3D point cloud via MuJoCo C ``mj_multiRay``."""
        mujoco.mj_forward(self.model, self.data)
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if cam_id < 0:
            raise ValueError(f"Unknown camera: {camera_name}")

        cam_pos = self.data.cam_xpos[cam_id].copy()
        cam_mat = self.data.cam_xmat[cam_id].reshape(3, 3).copy()
        fovy_deg = float(self.model.cam_fovy[cam_id])
        fovy_rad = np.deg2rad(fovy_deg)
        fy = (height / 2.0) / np.tan(fovy_rad / 2.0)
        fx = fy

        u = (np.arange(width, dtype=np.float64) + 0.5 - width / 2.0) / fx
        v = -(np.arange(height, dtype=np.float64) + 0.5 - height / 2.0) / fy
        uu, vv = np.meshgrid(u, v)
        dirs_cam = np.stack([uu, vv, -np.ones_like(uu)], axis=-1).reshape(-1, 3)
        dirs_cam /= np.linalg.norm(dirs_cam, axis=-1, keepdims=True)
        dirs_world = (dirs_cam @ cam_mat.T).astype(np.float64)

        n_rays = width * height
        geomid = np.full(n_rays, -1, dtype=np.int32)
        dist = np.full(n_rays, -1.0, dtype=np.float64)
        # Include groups 0 (table), 1 (blocks/zones/obstacles/ee_pusher), 2 (Panda visuals); hide group 3 (collision STL)
        geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
        mujoco.mj_multiRay(
            self.model,
            self.data,
            cam_pos,
            dirs_world.ravel(),
            geomgroup,
            1,
            -1,
            geomid,
            dist,
            None,
            n_rays,
            max_range,
        )

        valid = (geomid >= 0) & (dist > 0.0)
        pts = np.zeros((n_rays, 3), dtype=np.float64)
        pts[valid] = cam_pos[None, :] + dist[valid, None] * dirs_world[valid]
        pts_img = pts.reshape(height, width, 3)
        depth_img = np.where(valid, dist, max_range).reshape(height, width)
        valid_img = valid.reshape(height, width)
        gid_img = geomid.reshape(height, width)

        # Base albedo from MuJoCo material or geom rgba
        base_rgb = np.full((n_rays, 3), 0.14, dtype=np.float64)
        if np.any(valid):
            hit_g = geomid[valid]
            rgba = self.model.geom_rgba[hit_g, :3].copy()
            mat_ids = self.model.geom_matid[hit_g]
            has_mat = mat_ids >= 0
            if np.any(has_mat):
                rgba[has_mat] = self.model.mat_rgba[mat_ids[has_mat], :3]
            base_rgb[valid] = rgba

        # Crisp depth-derived Lambertian shading so RGB image reveals 3D edges/height to VLMs
        rgb_float = base_rgb.reshape(height, width, 3)
        dx_p = np.zeros_like(pts_img)
        dy_p = np.zeros_like(pts_img)
        dx_p[:, 1:-1] = pts_img[:, 2:] - pts_img[:, :-2]
        dy_p[1:-1, :] = pts_img[2:, :] - pts_img[:-2, :]
        normals = np.cross(dx_p, dy_p)
        n_norm = np.linalg.norm(normals, axis=-1, keepdims=True)
        normals = np.where(n_norm > 1e-8, normals / np.maximum(n_norm, 1e-8), np.array([0.0, 0.0, 1.0]))
        # Flip normals to face camera
        cam_dir = cam_pos[None, None, :] - pts_img
        flip = np.sum(normals * cam_dir, axis=-1, keepdims=True) < 0.0
        normals = np.where(flip, -normals, normals)
        light_dir = np.array([-0.25, -0.20, 0.946], dtype=np.float64)
        shade = 0.58 + 0.42 * np.clip(np.sum(normals * light_dir[None, None, :], axis=-1), 0.0, 1.0)
        # Gentle height highlight so elevated objects/barriers stand out visually
        shade = np.clip(shade + 0.08 * np.clip(pts_img[:, :, 2] / 0.15, 0.0, 1.0), 0.45, 1.05)
        rgb_shaded = np.where(valid_img[:, :, None], rgb_float * shade[:, :, None], 0.12)
        rgb_u8 = np.clip(np.round(rgb_shaded * 255.0), 0, 255).astype(np.uint8)

        return RGBDFrame(
            rgb=rgb_u8,
            depth=depth_img,
            points_world=pts_img,
            valid_mask=valid_img,
            geom_ids=gid_img,
            cam_pos=cam_pos,
            cam_mat=cam_mat,
            fovy_deg=fovy_deg,
            camera_name=camera_name,
        )
