"""7-DoF Franka Panda Actuated 2-Finger Gripper + Upright Cup + Clutter Workcell.

Standalone MuJoCo workcell reusing the official Franka Panda arm, hand, and
parallel-jaw finger meshes with:
  - 7 pure torque-controlled arm joints (zero position-servo cheating)
  - Real actuated parallel-jaw 2-finger gripper (finger_joint1/2 + split tendon)
    grasping objects strictly via real MuJoCo Coulomb + torsional friction (zero
    fake weld or magnetic constraints!)
  - Realistic 3D upright coffee/ceramic cup (configurable unknown empty vs heavy
    filled mass) with exact cup tilt & table touch-down force telemetry
  - Blocking clutter cube sitting on the target coaster + discard tray + fragile
    glass divider
  - Native C headless ``mj_multiRay`` RGB-D camera for zero-ground-truth VLM /
    RGB-D scene grounding and mid-episode verification
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import mujoco
import numpy as np

from vmfl_stack.workcell_env import BlockSpec, ObstacleSpec3D, RGBDFrame, ZoneSpec


_REPO_ROOT = Path(__file__).resolve().parent.parent
_PANDA_ASSET_DIR = _REPO_ROOT / "learning" / "assets" / "franka_emika_panda" / "assets"


@dataclass(frozen=True)
class CupSpec:
    """3D upright graspable cup/mug resting on the tabletop."""

    name: str = "blue_cup"
    color_name: str = "blue"
    pos: tuple[float, float, float] = (0.46, -0.17, 0.040)
    radius: float = 0.026
    half_height: float = 0.040
    mass: float = 0.52  # Heavy filled cup (~5.1 N unknown payload!)
    friction: float = 0.45
    rgba: tuple[float, float, float, float] = (0.10, 0.40, 0.94, 1.0)
    material_tag: str = "fragile_filled"


@dataclass(frozen=True)
class CupWorkcellConfig:
    """Full configuration for the 5-step long-horizon upright cup & clutter workcell."""

    cup: CupSpec = field(default_factory=CupSpec)
    blocks: tuple[BlockSpec, ...] = field(
        default_factory=lambda: (
            # Blocking clutter cube sitting directly on top of the green coaster!
            BlockSpec(
                name="red_blocker",
                color_name="red",
                pos=(0.48, 0.18, 0.028),
                half_size=0.028,
                mass=0.35,
                friction=0.40,
                rgba=(0.90, 0.14, 0.14, 1.0),
            ),
        )
    )
    zones: tuple[ZoneSpec, ...] = field(
        default_factory=lambda: (
            ZoneSpec(
                name="green_coaster",
                color_name="green",
                pos=(0.48, 0.18),
                half_size=0.062,
                rgba=(0.14, 0.78, 0.24, 1.0),
            ),
            ZoneSpec(
                name="yellow_tray",
                color_name="yellow",
                pos=(0.60, 0.14),
                half_size=0.055,
                rgba=(0.94, 0.80, 0.10, 1.0),
            ),
        )
    )
    obstacles: tuple[ObstacleSpec3D, ...] = field(
        default_factory=lambda: (
            # Fragile cyan glass divider separating the cup from the coaster!
            ObstacleSpec3D(
                name="glass_divider",
                center=(0.46, -0.02, 0.055),
                half_extents=(0.072, 0.012, 0.055),
                rgba=(0.08, 0.82, 0.88, 1.0),
                material_tag="fragile",
            ),
        )
    )
    timestep: float = 0.001
    joint_armature: float = 0.02


def build_panda_gripper_cup_xml(config: CupWorkcellConfig) -> str:
    """Generate standalone 7-DoF Franka Panda + Official 2-Finger Gripper + Cup MJCF XML."""
    meshdir = str(_PANDA_ASSET_DIR.resolve())

    cup = config.cup
    cr, cg, cb, ca = cup.rgba
    cx, cy, cz = cup.pos
    cup_xml = (
        f'    <body name="{cup.name}" pos="{cx:.4f} {cy:.4f} {cz:.4f}">\n'
        f'      <freejoint name="{cup.name}_free"/>\n'
        f'      <inertial pos="0 0 -0.006" mass="{cup.mass:.4f}" '
        f'diaginertia="{cup.mass * 0.00055:.6f} {cup.mass * 0.00055:.6f} {cup.mass * 0.00038:.6f}"/>\n'
        f'      <geom name="{cup.name}_geom" type="cylinder" size="{cup.radius:.4f} {cup.half_height:.4f}" '
        f'mass="0" friction="{cup.friction:.3f} 0.04 0.01" condim="4" '
        f'rgba="{cr:.3f} {cg:.3f} {cb:.3f} {ca:.3f}" contype="1" conaffinity="1" '
        f'solref="0.006 1.0" solimp="0.95 0.99 0.001" group="1"/>\n'
        f'      <geom name="{cup.name}_liquid" type="cylinder" pos="0 0 {cup.half_height - 0.002:.4f}" '
        f'size="{cup.radius * 0.82:.4f} 0.0025" rgba="0.22 0.12 0.06 1.0" '
        f'contype="0" conaffinity="0" group="1"/>\n'
        f'      <geom name="{cup.name}_handle" type="box" pos="-{cup.radius + 0.007:.4f} 0 0.004" '
        f'size="0.008 0.004 0.020" rgba="{cr:.3f} {cg:.3f} {cb:.3f} {ca:.3f}" '
        f'contype="0" conaffinity="0" group="1"/>\n'
        f'    </body>'
    )

    block_xml_parts: list[str] = []
    for blk in config.blocks:
        r, g, b, a = blk.rgba
        bx, by, bz = blk.pos
        hs = blk.half_size
        block_xml_parts.append(
            f'    <body name="{blk.name}" pos="{bx:.4f} {by:.4f} {bz:.4f}">\n'
            f'      <freejoint name="{blk.name}_free"/>\n'
            f'      <geom name="{blk.name}_geom" type="box" size="{hs:.4f} {hs:.4f} {hs:.4f}" '
            f'mass="{blk.mass:.4f}" friction="{blk.friction:.3f} 0.04 0.01" condim="4" '
            f'rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}" contype="1" conaffinity="1" '
            f'solref="0.006 1.0" solimp="0.95 0.99 0.001" group="1"/>\n'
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
        ox, oy, oz = obs.center
        hx, hy, hz = obs.half_extents
        obs_xml_parts.append(
            f'    <body name="{obs.name}_body" mocap="true" pos="{ox:.4f} {oy:.4f} {oz:.4f}">\n'
            f'      <geom name="{obs.name}" type="box" pos="0 0 0" size="{hx:.4f} {hy:.4f} {hz:.4f}" '
            f'rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}" contype="1" conaffinity="3" group="1"/>\n'
            f'    </body>'
        )

    return f"""<mujoco model="vmfl_panda_gripper_cup">
  <compiler angle="radian" meshdir="{meshdir}" autolimits="true"/>
  <option timestep="{config.timestep:.6f}" gravity="0 0 -9.81" integrator="implicitfast" impratio="10"/>

  <default>
    <default class="panda">
      <material specular="0.4" shininess="0.25"/>
      <joint armature="{config.joint_armature:.4f}" damping="0.0" axis="0 0 1" range="-2.8973 2.8973"/>
      <default class="panda/visual">
        <geom type="mesh" contype="0" conaffinity="0" group="2"/>
      </default>
      <default class="panda/collision">
        <geom type="mesh" contype="2" conaffinity="2" group="3"/>
      </default>
      <default class="finger">
        <joint axis="0 1 0" type="slide" range="0 0.04" armature="0.01" damping="1.5"/>
      </default>
    </default>
  </default>

  <asset>
    <material class="panda" name="white" rgba="0.96 0.96 0.97 1"/>
    <material class="panda" name="off_white" rgba="0.88 0.90 0.92 1"/>
    <material class="panda" name="black" rgba="0.22 0.23 0.25 1"/>
    <material class="panda" name="green" rgba="0.1 0.85 0.2 1"/>
    <material class="panda" name="light_blue" rgba="0.04 0.54 0.78 1"/>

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
    <mesh name="hand_c" file="hand.stl"/>

    <mesh file="link0_0.obj"/>
    <mesh file="link0_1.obj"/>
    <mesh file="link0_2.obj"/>
    <mesh file="link0_3.obj"/>
    <mesh file="link0_4.obj"/>
    <mesh file="link0_5.obj"/>
    <mesh file="link0_7.obj"/>
    <mesh file="link0_8.obj"/>
    <mesh file="link0_9.obj"/>
    <mesh file="link0_10.obj"/>
    <mesh file="link0_11.obj"/>
    <mesh file="link1.obj"/>
    <mesh file="link2.obj"/>
    <mesh file="link3_0.obj"/>
    <mesh file="link3_1.obj"/>
    <mesh file="link3_2.obj"/>
    <mesh file="link3_3.obj"/>
    <mesh file="link4_0.obj"/>
    <mesh file="link4_1.obj"/>
    <mesh file="link4_2.obj"/>
    <mesh file="link4_3.obj"/>
    <mesh file="link5_0.obj"/>
    <mesh file="link5_1.obj"/>
    <mesh file="link5_2.obj"/>
    <mesh file="link6_0.obj"/>
    <mesh file="link6_1.obj"/>
    <mesh file="link6_2.obj"/>
    <mesh file="link6_3.obj"/>
    <mesh file="link6_4.obj"/>
    <mesh file="link6_5.obj"/>
    <mesh file="link6_6.obj"/>
    <mesh file="link6_7.obj"/>
    <mesh file="link6_8.obj"/>
    <mesh file="link6_9.obj"/>
    <mesh file="link6_10.obj"/>
    <mesh file="link6_11.obj"/>
    <mesh file="link6_12.obj"/>
    <mesh file="link6_13.obj"/>
    <mesh file="link6_14.obj"/>
    <mesh file="link6_15.obj"/>
    <mesh file="link6_16.obj"/>
    <mesh file="link7_0.obj"/>
    <mesh file="link7_1.obj"/>
    <mesh file="link7_2.obj"/>
    <mesh file="link7_3.obj"/>
    <mesh file="link7_4.obj"/>
    <mesh file="link7_5.obj"/>
    <mesh file="link7_6.obj"/>
    <mesh file="link7_7.obj"/>
    <mesh file="hand_0.obj"/>
    <mesh file="hand_1.obj"/>
    <mesh file="hand_2.obj"/>
    <mesh file="hand_3.obj"/>
    <mesh file="hand_4.obj"/>
    <mesh file="finger_0.obj"/>
    <mesh file="finger_1.obj"/>
  </asset>

  <worldbody>
    <light pos="0.45 0.0 1.6" dir="0 0 -1" directional="true"/>
    <geom name="table_top" type="plane" pos="0.50 0.0 0.0" size="1.4 1.4 0.05"
          rgba="0.80 0.82 0.85 1" friction="0.45 0.02 0.01" condim="4"
          contype="1" conaffinity="1" group="0"/>

    <!-- Calibrated High Front-Overhead Gantry Camera (minimal oblique parallax, zero self-occlusion) -->
    <camera name="overhead_cam" pos="0.66 0.04 1.16" mode="fixed" fovy="44"
            xyaxes="0 1 0 -0.985 0 0.172"/>

    <!-- 3/4 Front Perspective Camera for visual inspection -->
    <camera name="front_cam" pos="1.12 -0.52 0.56" mode="fixed" fovy="42"
            xyaxes="0.62 0.78 0 -0.35 0.28 0.89"/>

    <body name="link0" pos="0 0 0" childclass="panda">
      <inertial mass="0.629769" pos="-0.041018 -0.00014 0.049974"
                fullinertia="0.00315 0.00388 0.004285 8.2904e-7 0.00015 8.2299e-6"/>
      <geom mesh="link0_0" material="off_white" class="panda/visual"/>
      <geom mesh="link0_1" material="black" class="panda/visual"/>
      <geom mesh="link0_2" material="off_white" class="panda/visual"/>
      <geom mesh="link0_3" material="black" class="panda/visual"/>
      <geom mesh="link0_4" material="off_white" class="panda/visual"/>
      <geom mesh="link0_5" material="black" class="panda/visual"/>
      <geom mesh="link0_7" material="white" class="panda/visual"/>
      <geom mesh="link0_8" material="white" class="panda/visual"/>
      <geom mesh="link0_9" material="black" class="panda/visual"/>
      <geom mesh="link0_10" material="off_white" class="panda/visual"/>
      <geom mesh="link0_11" material="white" class="panda/visual"/>
      <geom mesh="link0_c" class="panda/collision"/>
      <body name="link1" pos="0 0 0.333">
        <inertial mass="4.970684" pos="0.003875 0.002081 -0.04762"
                  fullinertia="0.70337 0.70661 0.009117 -0.000139 0.006772 0.019169"/>
        <joint name="joint1"/>
        <geom material="white" mesh="link1" class="panda/visual"/>
        <geom mesh="link1_c" class="panda/collision"/>
        <body name="link2" quat="1 -1 0 0">
          <inertial mass="0.646926" pos="-0.003141 -0.02872 0.003495"
                    fullinertia="0.007962 0.02811 0.025995 -0.003925 0.010254 0.000704"/>
          <joint name="joint2" range="-1.7628 1.7628"/>
          <geom material="white" mesh="link2" class="panda/visual"/>
          <geom mesh="link2_c" class="panda/collision"/>
          <body name="link3" pos="0 -0.316 0" quat="1 1 0 0">
            <joint name="joint3"/>
            <inertial mass="3.228604" pos="0.027518 0.039252 -0.066502"
                      fullinertia="0.037242 0.036155 0.01083 -0.004761 -0.011396 -0.012805"/>
            <geom mesh="link3_0" material="white" class="panda/visual"/>
            <geom mesh="link3_1" material="white" class="panda/visual"/>
            <geom mesh="link3_2" material="white" class="panda/visual"/>
            <geom mesh="link3_3" material="black" class="panda/visual"/>
            <geom mesh="link3_c" class="panda/collision"/>
            <body name="link4" pos="0.0825 0 0" quat="1 1 0 0">
              <inertial mass="3.587895" pos="-0.05317 0.104419 0.027454"
                        fullinertia="0.025853 0.019552 0.028323 0.007796 -0.001332 0.008641"/>
              <joint name="joint4" range="-3.0718 -0.0698"/>
              <geom mesh="link4_0" material="white" class="panda/visual"/>
              <geom mesh="link4_1" material="white" class="panda/visual"/>
              <geom mesh="link4_2" material="black" class="panda/visual"/>
              <geom mesh="link4_3" material="white" class="panda/visual"/>
              <geom mesh="link4_c" class="panda/collision"/>
              <body name="link5" pos="-0.0825 0.384 0" quat="1 -1 0 0">
                <inertial mass="1.225946" pos="-0.011953 0.041065 -0.038437"
                          fullinertia="0.035549 0.029474 0.008627 -0.002117 -0.004037 0.000229"/>
                <joint name="joint5"/>
                <geom mesh="link5_0" material="black" class="panda/visual"/>
                <geom mesh="link5_1" material="white" class="panda/visual"/>
                <geom mesh="link5_2" material="white" class="panda/visual"/>
                <geom mesh="link5_c0" class="panda/collision"/>
                <geom mesh="link5_c1" class="panda/collision"/>
                <geom mesh="link5_c2" class="panda/collision"/>
                <body name="link6" quat="1 1 0 0">
                  <inertial mass="1.666555" pos="0.060149 -0.014117 -0.010517"
                            fullinertia="0.001964 0.004354 0.005433 0.000109 -0.001158 0.000341"/>
                  <joint name="joint6" range="-0.0175 3.7525"/>
                  <geom mesh="link6_0" material="off_white" class="panda/visual"/>
                  <geom mesh="link6_1" material="white" class="panda/visual"/>
                  <geom mesh="link6_2" material="black" class="panda/visual"/>
                  <geom mesh="link6_3" material="white" class="panda/visual"/>
                  <geom mesh="link6_4" material="white" class="panda/visual"/>
                  <geom mesh="link6_5" material="white" class="panda/visual"/>
                  <geom mesh="link6_6" material="white" class="panda/visual"/>
                  <geom mesh="link6_7" material="light_blue" class="panda/visual"/>
                  <geom mesh="link6_8" material="light_blue" class="panda/visual"/>
                  <geom mesh="link6_9" material="black" class="panda/visual"/>
                  <geom mesh="link6_10" material="black" class="panda/visual"/>
                  <geom mesh="link6_11" material="white" class="panda/visual"/>
                  <geom mesh="link6_12" material="green" class="panda/visual"/>
                  <geom mesh="link6_13" material="white" class="panda/visual"/>
                  <geom mesh="link6_14" material="black" class="panda/visual"/>
                  <geom mesh="link6_15" material="black" class="panda/visual"/>
                  <geom mesh="link6_16" material="white" class="panda/visual"/>
                  <geom mesh="link6_c" class="panda/collision"/>
                  <body name="link7" pos="0.088 0 0" quat="1 1 0 0">
                    <inertial mass="0.735522" pos="0.010517 -0.004252 0.061597"
                              fullinertia="0.012516 0.010027 0.004815 -0.000428 -0.001196 -0.000741"/>
                    <joint name="joint7"/>
                    <geom mesh="link7_0" material="white" class="panda/visual"/>
                    <geom mesh="link7_1" material="black" class="panda/visual"/>
                    <geom mesh="link7_2" material="black" class="panda/visual"/>
                    <geom mesh="link7_3" material="black" class="panda/visual"/>
                    <geom mesh="link7_4" material="black" class="panda/visual"/>
                    <geom mesh="link7_5" material="black" class="panda/visual"/>
                    <geom mesh="link7_6" material="black" class="panda/visual"/>
                    <geom mesh="link7_7" material="white" class="panda/visual"/>
                    <geom mesh="link7_c" class="panda/collision"/>
                    <body name="hand" pos="0 0 0.107" quat="0.9238795 0 0 -0.3826834">
                      <inertial mass="0.73" pos="-0.01 0 0.03" diaginertia="0.001 0.0025 0.0017"/>
                      <geom mesh="hand_0" material="off_white" class="panda/visual"/>
                      <geom mesh="hand_1" material="black" class="panda/visual"/>
                      <geom mesh="hand_2" material="black" class="panda/visual"/>
                      <geom mesh="hand_3" material="white" class="panda/visual"/>
                      <geom mesh="hand_4" material="off_white" class="panda/visual"/>
                      <geom mesh="hand_c" class="panda/collision"/>
                      <site name="ee_tip" pos="0 0 0.103" size="0.005" rgba="0.2 0.8 1 0.35"/>
                      <body name="left_finger" pos="0 0 0.0584">
                        <inertial mass="0.025" pos="0 0.004 0.03" diaginertia="2.4e-6 2.4e-6 1.0e-6"/>
                        <joint name="finger_joint1" class="finger"/>
                        <geom mesh="finger_0" material="off_white" class="panda/visual"/>
                        <geom mesh="finger_1" material="black" class="panda/visual"/>
                        <geom name="left_finger_pad" type="box" size="0.011 0.004 0.018" pos="0 0.004 0.044"
                              condim="4" friction="2.6 0.05 0.01" rgba="0.22 0.24 0.28 1"
                              contype="1" conaffinity="3" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
                      </body>
                      <body name="right_finger" pos="0 0 0.0584" quat="0 0 0 1">
                        <inertial mass="0.025" pos="0 0.004 0.03" diaginertia="2.4e-6 2.4e-6 1.0e-6"/>
                        <joint name="finger_joint2" class="finger"/>
                        <geom mesh="finger_0" material="off_white" class="panda/visual"/>
                        <geom mesh="finger_1" material="black" class="panda/visual"/>
                        <geom name="right_finger_pad" type="box" size="0.011 0.004 0.018" pos="0 0.004 0.044"
                              condim="4" friction="2.6 0.05 0.01" rgba="0.22 0.24 0.28 1"
                              contype="1" conaffinity="3" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

{cup_xml}
{chr(10).join(block_xml_parts)}
{chr(10).join(zone_xml_parts)}
{chr(10).join(obs_xml_parts)}
  </worldbody>

  <tendon>
    <fixed name="split">
      <joint joint="finger_joint1" coef="0.5"/>
      <joint joint="finger_joint2" coef="0.5"/>
    </fixed>
  </tendon>

  <equality>
    <joint joint1="finger_joint1" joint2="finger_joint2" solimp="0.95 0.99 0.001" solref="0.004 1"/>
  </equality>

  <actuator>
    <motor name="tau1" joint="joint1" ctrlrange="-87 87"/>
    <motor name="tau2" joint="joint2" ctrlrange="-87 87"/>
    <motor name="tau3" joint="joint3" ctrlrange="-87 87"/>
    <motor name="tau4" joint="joint4" ctrlrange="-87 87"/>
    <motor name="tau5" joint="joint5" ctrlrange="-12 12"/>
    <motor name="tau6" joint="joint6" ctrlrange="-12 12"/>
    <motor name="tau7" joint="joint7" ctrlrange="-12 12"/>
    <!-- Actuated parallel-jaw gripper: ctrl = half-opening in meters [0.000 closed .. 0.040 open] -->
    <position name="gripper_act" tendon="split" kp="2400" kv="60" ctrlrange="0 0.04" forcerange="-100 100"/>
  </actuator>

  <contact>
    <exclude body1="link0" body2="link1"/>
    <exclude body1="hand" body2="left_finger"/>
    <exclude body1="hand" body2="right_finger"/>
    <exclude body1="left_finger" body2="right_finger"/>
  </contact>
</mujoco>
"""


class PandaGripperCupEnv:
    """7-DoF Franka Panda with Actuated 2-Finger Gripper + Upright Cup + Clutter Workcell."""

    # Elevated ready posture cleanly inside 3D PDE workspace (ee around x=0.45, y=0.00, z=0.31)
    HOME_Q = np.array([0.0, -0.05, 0.0, -2.35, 0.0, 2.30, 0.7854], dtype=np.float64)

    def __init__(self, config: CupWorkcellConfig | None = None) -> None:
        self.config = config or CupWorkcellConfig()
        self.xml = build_panda_gripper_cup_xml(self.config)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.dyn_data = mujoco.MjData(self.model)

        self.arm_joint_ids = np.array(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}") for i in range(1, 8)],
            dtype=int,
        )
        self.arm_qpos_adr = np.array([self.model.jnt_qposadr[j] for j in self.arm_joint_ids], dtype=int)
        self.arm_dof_adr = np.array([self.model.jnt_dofadr[j] for j in self.arm_joint_ids], dtype=int)
        self.finger_qpos_adr = np.array(
            [
                self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint1")],
                self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint2")],
            ],
            dtype=int,
        )
        self.q_min = self.model.jnt_range[self.arm_joint_ids, 0].copy()
        self.q_max = self.model.jnt_range[self.arm_joint_ids, 1].copy()
        self.torque_limit = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0], dtype=np.float64)

        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_tip")
        self.left_pad_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "left_finger_pad")
        self.right_pad_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "right_finger_pad")
        self.table_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
        self.arm_geom_ids = self._collect_arm_geom_ids()

        self.cup_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, self.config.cup.name)
        self.cup_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{self.config.cup.name}_geom")
        self.cup_dof_adr = int(
            self.model.jnt_dofadr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{self.config.cup.name}_free")
            ]
        )

        self.obs_geom_ids = {
            obs.name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, obs.name)
            for obs in self.config.obstacles
        }
        self.block_body_ids = {
            blk.name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, blk.name)
            for blk in self.config.blocks
        }
        self.block_geom_ids = {
            blk.name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{blk.name}_geom")
            for blk in self.config.blocks
        }
        self.dt = float(self.model.opt.timestep)

        self._m_full_buf = np.zeros((self.model.nv, self.model.nv), dtype=np.float64)
        self._jacp_buf = np.zeros((3, self.model.nv), dtype=np.float64)
        self._jacr_buf = np.zeros((3, self.model.nv), dtype=np.float64)
        self._rne_buf = np.zeros(self.model.nv, dtype=np.float64)

        self.reset()

    def _collect_arm_geom_ids(self) -> set[int]:
        arm_bodies = {"link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand", "left_finger", "right_finger"}
        ids: set[int] = set()
        for gid in range(self.model.ngeom):
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[gid])
            if bname in arm_bodies and self.model.geom_contype[gid] > 0:
                ids.add(gid)
        return ids

    def reset(self, q_init: np.ndarray | None = None, gripper_open: float = 0.04) -> None:
        mujoco.mj_resetData(self.model, self.data)
        q0 = self.HOME_Q if q_init is None else np.asarray(q_init, dtype=np.float64)
        self.data.qpos[self.arm_qpos_adr] = q0
        self.data.qpos[self.finger_qpos_adr] = float(np.clip(gripper_open, 0.0, 0.04))
        self.data.qvel[:] = 0.0
        self.data.ctrl[:7] = 0.0
        self.data.ctrl[7] = float(np.clip(gripper_open, 0.0, 0.04))
        mujoco.mj_forward(self.model, self.data)

    @property
    def q(self) -> np.ndarray:
        return self.data.qpos[self.arm_qpos_adr].copy()

    @property
    def qdot(self) -> np.ndarray:
        return self.data.qvel[self.arm_dof_adr].copy()

    @property
    def finger_width_m(self) -> float:
        """Full jaw opening width (m) between left and right fingers."""
        return float(np.sum(self.data.qpos[self.finger_qpos_adr]))

    @property
    def ee_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.ee_site_id].copy()

    @property
    def ee_rot(self) -> np.ndarray:
        return self.data.site_xmat[self.ee_site_id].reshape(3, 3).copy()

    @property
    def cup_pos(self) -> np.ndarray:
        return self.data.xpos[self.cup_body_id].copy()

    @property
    def cup_tilt_deg(self) -> float:
        """Angle (degrees) between cup upright axis and world +Z axis."""
        R = self.data.xmat[self.cup_body_id].reshape(3, 3)
        cos_a = float(np.clip(R[2, 2], -1.0, 1.0))
        return float(np.rad2deg(np.arccos(cos_a)))

    def block_pos(self, block_name: str) -> np.ndarray:
        return self.data.xpos[self.block_body_ids[block_name]].copy()

    def compute_arm_dynamics(
        self, q: np.ndarray, qdot: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Exact 7-DoF rigid-body dynamics M(q), h(q,qdot) & EE Jacobian at (q, qdot)."""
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
        return (
            self.dyn_data.site_xpos[self.ee_site_id].copy(),
            self.dyn_data.site_xmat[self.ee_site_id].reshape(3, 3).copy(),
            self._jacp_buf[:, idx].copy(),
            self._jacr_buf[:, idx].copy(),
            self._m_full_buf[np.ix_(idx, idx)].copy(),
            self._rne_buf[idx].copy(),
        )

    def step(self, tau_arm: np.ndarray, gripper_half_target: float) -> dict[str, float | bool]:
        """Step 7-DoF arm torque + parallel-jaw gripper actuation by 1 ms."""
        self.data.ctrl[:7] = np.clip(np.asarray(tau_arm, dtype=np.float64), -self.torque_limit, self.torque_limit)
        self.data.ctrl[7] = float(np.clip(gripper_half_target, 0.0, 0.04))
        mujoco.mj_step(self.model, self.data)

        obs_ids = set(self.obs_geom_ids.values())
        arm_hit_obs = False
        cup_hit_obs = False
        cup_table_force = 0.0
        left_cup = False
        right_cup = False
        buf = np.zeros(6, dtype=np.float64)

        for ci in range(self.data.ncon):
            g1, g2 = int(self.data.contact[ci].geom1), int(self.data.contact[ci].geom2)
            if (g1 in self.arm_geom_ids and g2 in obs_ids) or (g2 in self.arm_geom_ids and g1 in obs_ids):
                arm_hit_obs = True
            if (g1 == self.cup_geom_id and g2 in obs_ids) or (g2 == self.cup_geom_id and g1 in obs_ids):
                cup_hit_obs = True
            if (g1 == self.cup_geom_id and g2 == self.table_geom_id) or (
                g2 == self.cup_geom_id and g1 == self.table_geom_id
            ):
                mujoco.mj_contactForce(self.model, self.data, ci, buf)
                cup_table_force = max(cup_table_force, float(np.linalg.norm(buf[:3])))
            if (g1 == self.cup_geom_id and g2 == self.left_pad_id) or (
                g2 == self.cup_geom_id and g1 == self.left_pad_id
            ):
                left_cup = True
            if (g1 == self.cup_geom_id and g2 == self.right_pad_id) or (
                g2 == self.cup_geom_id and g1 == self.right_pad_id
            ):
                right_cup = True

        return {
            "arm_hit_obs": arm_hit_obs,
            "cup_hit_obs": cup_hit_obs,
            "cup_table_force_n": cup_table_force,
            "cup_grasped": bool(left_cup and right_cup),
        }

    def capture_rgbd(
        self,
        camera_name: str = "overhead_cam",
        width: int = 128,
        height: int = 96,
        max_range: float = 4.0,
    ) -> RGBDFrame:
        """Render calibrated RGB-D frame + exact 3D world point cloud via MuJoCo C ``mj_multiRay``."""
        mujoco.mj_forward(self.model, self.data)
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        cam_pos = self.data.cam_xpos[cam_id].copy()
        cam_mat = self.data.cam_xmat[cam_id].reshape(3, 3).copy()
        fovy_deg = float(self.model.cam_fovy[cam_id])
        fy = (height / 2.0) / np.tan(np.deg2rad(fovy_deg) / 2.0)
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
        geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
        mujoco.mj_multiRay(
            self.model, self.data, cam_pos, dirs_world.ravel(), geomgroup, 1, -1, geomid, dist, None, n_rays, max_range
        )

        valid = (geomid >= 0) & (dist > 0.0)
        pts = np.zeros((n_rays, 3), dtype=np.float64)
        pts[valid] = cam_pos[None, :] + dist[valid, None] * dirs_world[valid]
        pts_img = pts.reshape(height, width, 3)
        depth_img = np.where(valid, dist, max_range).reshape(height, width)
        valid_img = valid.reshape(height, width)
        gid_img = geomid.reshape(height, width)

        base_rgb = np.full((n_rays, 3), 0.14, dtype=np.float64)
        if np.any(valid):
            hit_g = geomid[valid]
            rgba = self.model.geom_rgba[hit_g, :3].copy()
            mat_ids = self.model.geom_matid[hit_g]
            has_mat = mat_ids >= 0
            if np.any(has_mat):
                rgba[has_mat] = self.model.mat_rgba[mat_ids[has_mat], :3]
            base_rgb[valid] = rgba

        rgb_float = base_rgb.reshape(height, width, 3)
        dx_p = np.zeros_like(pts_img)
        dy_p = np.zeros_like(pts_img)
        dx_p[:, 1:-1] = pts_img[:, 2:] - pts_img[:, :-2]
        dy_p[1:-1, :] = pts_img[2:, :] - pts_img[:-2, :]
        normals = np.cross(dx_p, dy_p)
        n_norm = np.linalg.norm(normals, axis=-1, keepdims=True)
        normals = np.where(n_norm > 1e-8, normals / np.maximum(n_norm, 1e-8), np.array([0.0, 0.0, 1.0]))
        cam_dir = cam_pos[None, None, :] - pts_img
        normals = np.where(np.sum(normals * cam_dir, axis=-1, keepdims=True) < 0.0, -normals, normals)
        light_dir = np.array([-0.25, -0.20, 0.946], dtype=np.float64)
        shade = 0.58 + 0.42 * np.clip(np.sum(normals * light_dir[None, None, :], axis=-1), 0.0, 1.0)
        shade = np.clip(shade + 0.08 * np.clip(pts_img[:, :, 2] / 0.15, 0.0, 1.0), 0.45, 1.05)
        rgb_u8 = np.clip(np.round(np.where(valid_img[:, :, None], rgb_float * shade[:, :, None], 0.12) * 255.0), 0, 255).astype(np.uint8)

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
