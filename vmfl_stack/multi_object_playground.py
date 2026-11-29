"""Zero-Shot Multi-Object, Multi-Turn 7-DoF Franka Panda Manipulation Playground.

A rich, persistent-state MuJoCo tabletop environment with:
  - 7-DoF torque-controlled Franka Panda + real actuated 2-finger parallel gripper
    (real Coulomb + torsional friction grasping; ZERO fake welds, ZERO F/T sensor, ZERO IK)
  - 5 distinct graspable objects with different geometries and UNKNOWN masses:
      1. ``blue_cup``      — upright cobalt-blue coffee cup (0.52 kg, r=26mm, h=80mm)
      2. ``orange_bottle`` — upright tall orange drink bottle (0.44 kg, r=23mm, h=92mm)
      3. ``red_cube``      — bright-red cube sitting on green coaster (0.35 kg, 52mm)
      4. ``purple_cube``   — vibrant-purple cube (0.28 kg, 52mm)
      5. ``pink_can``      — hot-pink cylindrical spice can (0.40 kg, r=23mm, h=68mm)
  - 3 tabletop target zones: ``green_coaster``, ``yellow_tray``, ``dark_mat``
  - 1 fragile cyan ``glass_divider`` separating pickup and serving zones

Provides ``ZeroShotMultiTurnAgent``, which executes arbitrary multi-turn English or
Hinglish instructions **zero-shot** on the SAME persistent world state across turns:
  - Place any object on any zone or custom (x, y) tabletop coordinate
  - Automatic precondition clearing if target destination is occupied
  - Physical cube/object **stacking** ("stack purple cube on red cube") via live
    RGB-D top-height grounding + sensorless MIHC soft touch-down
  - Multi-step **swapping** ("swap blue cup and orange bottle") via automatic staging
  - Live dynamic 3D Harmonic VMFL obstacle avoidance treating BOTH the fragile glass
    divider AND all stationary tabletop objects as live 3D obstacles!
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import time
from typing import Callable

import mujoco
import numpy as np

from vmfl_stack.mihc_7dof_observer import MIHC7DoFObserver
from vmfl_stack.rpfc_7dof_controller import RPFC7DoFController, RPFC7DoFGains
from vmfl_stack.vmfl_3d_field_net import (
    DifferentiableHarmonicPDE3D,
    NeuralFieldPredictor3D,
    ObstacleBox3D,
    box3d_sdf_and_normal,
)
from vmfl_stack.workcell_env import ObstacleSpec3D, RGBDFrame, ZoneSpec


_REPO_ROOT = Path(__file__).resolve().parent.parent
_PANDA_ASSET_DIR = _REPO_ROOT / "learning" / "assets" / "franka_emika_panda" / "assets"


@dataclass(frozen=True)
class PlaygroundObjectSpec:
    """Graspable 3D rigid tabletop object (cylinder or box) with unknown payload mass."""

    name: str
    color_tag: str              # "blue", "orange", "red", "purple", "pink"
    shape: str                  # "cylinder" or "box"
    pos: tuple[float, float, float]
    radius_or_half: float       # cylinder radius OR box half-width (m)
    half_height: float          # half height (m)
    mass: float
    rgba: tuple[float, float, float, float]
    keep_upright: bool = False
    has_coffee_top: bool = False
    has_cap: bool = False
    friction: float = 0.48


@dataclass(frozen=True)
class MultiObjectPlaygroundConfig:
    """5-object, 3-zone, fragile-divider multi-turn tabletop playground."""

    objects: tuple[PlaygroundObjectSpec, ...] = field(
        default_factory=lambda: (
            PlaygroundObjectSpec(
                name="blue_cup",
                color_tag="blue",
                shape="cylinder",
                pos=(0.45, -0.18, 0.040),
                radius_or_half=0.026,
                half_height=0.040,
                mass=0.52,
                rgba=(0.10, 0.40, 0.94, 1.0),
                keep_upright=True,
                has_coffee_top=True,
            ),
            PlaygroundObjectSpec(
                name="orange_bottle",
                color_tag="orange",
                shape="cylinder",
                pos=(0.56, -0.16, 0.046),
                radius_or_half=0.023,
                half_height=0.046,
                mass=0.44,
                rgba=(0.96, 0.46, 0.06, 1.0),
                keep_upright=True,
                has_cap=True,
            ),
            PlaygroundObjectSpec(
                name="red_cube",
                color_tag="red",
                shape="box",
                pos=(0.46, 0.18, 0.026),
                radius_or_half=0.026,
                half_height=0.026,
                mass=0.35,
                rgba=(0.90, 0.14, 0.14, 1.0),
            ),
            PlaygroundObjectSpec(
                name="purple_cube",
                color_tag="purple",
                shape="box",
                pos=(0.35, -0.15, 0.026),
                radius_or_half=0.026,
                half_height=0.026,
                mass=0.28,
                rgba=(0.58, 0.16, 0.88, 1.0),
            ),
            PlaygroundObjectSpec(
                name="pink_can",
                color_tag="pink",
                shape="cylinder",
                pos=(0.58, 0.02, 0.034),
                radius_or_half=0.023,
                half_height=0.034,
                mass=0.40,
                rgba=(0.92, 0.18, 0.62, 1.0),
                keep_upright=True,
            ),
        )
    )
    zones: tuple[ZoneSpec, ...] = field(
        default_factory=lambda: (
            ZoneSpec("green_coaster", "green", (0.46, 0.18), half_size=0.056, rgba=(0.14, 0.78, 0.24, 1.0)),
            ZoneSpec("yellow_tray", "yellow", (0.60, 0.16), half_size=0.055, rgba=(0.94, 0.80, 0.10, 1.0)),
            ZoneSpec("dark_mat", "dark", (0.35, 0.16), half_size=0.055, rgba=(0.24, 0.27, 0.33, 1.0)),
        )
    )
    obstacles: tuple[ObstacleSpec3D, ...] = field(
        default_factory=lambda: (
            ObstacleSpec3D(
                name="glass_divider",
                center=(0.45, -0.02, 0.055),
                half_extents=(0.072, 0.012, 0.055),
                rgba=(0.08, 0.82, 0.88, 1.0),
                material_tag="fragile",
            ),
        )
    )
    timestep: float = 0.001
    joint_armature: float = 0.02


def build_multi_object_playground_xml(config: MultiObjectPlaygroundConfig) -> str:
    """Build standalone 7-DoF Franka Panda + Official 2-Finger Gripper + 5-Object MJCF XML."""
    meshdir = str(_PANDA_ASSET_DIR.resolve())

    obj_xml_parts: list[str] = []
    for obj in config.objects:
        r, g, b, a = obj.rgba
        ox, oy, oz = obj.pos
        rad = obj.radius_or_half
        hh = obj.half_height
        extras = ""
        if obj.shape == "cylinder":
            geom_tag = (
                f'      <geom name="{obj.name}_geom" type="cylinder" size="{rad:.4f} {hh:.4f}" '
                f'mass="0" friction="{obj.friction:.3f} 0.05 0.01" condim="4" '
                f'rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}" contype="1" conaffinity="1" '
                f'solref="0.006 1.0" solimp="0.95 0.99 0.001" group="1"/>'
            )
            if obj.has_coffee_top:
                extras += (
                    f'\n      <geom name="{obj.name}_liquid" type="cylinder" pos="0 0 {hh - 0.002:.4f}" '
                    f'size="{rad * 0.80:.4f} 0.0025" rgba="0.22 0.12 0.06 1.0" contype="0" conaffinity="0" group="1"/>'
                    f'\n      <geom name="{obj.name}_handle" type="box" pos="-{rad + 0.007:.4f} 0 0.004" '
                    f'size="0.007 0.004 0.018" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}" contype="0" conaffinity="0" group="1"/>'
                )
            elif obj.has_cap:
                extras += (
                    f'\n      <geom name="{obj.name}_cap" type="cylinder" pos="0 0 {hh + 0.004:.4f}" '
                    f'size="{rad * 0.58:.4f} 0.005" rgba="0.96 0.96 0.96 1.0" contype="0" conaffinity="0" group="1"/>'
                )
        else:
            geom_tag = (
                f'      <geom name="{obj.name}_geom" type="box" size="{rad:.4f} {rad:.4f} {hh:.4f}" '
                f'mass="0" friction="{obj.friction:.3f} 0.05 0.01" condim="4" '
                f'rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}" contype="1" conaffinity="1" '
                f'solref="0.006 1.0" solimp="0.95 0.99 0.001" group="1"/>'
            )
        ixx = obj.mass * (0.25 * rad * rad + (1.0 / 3.0) * hh * hh)
        izz = obj.mass * 0.5 * rad * rad
        obj_xml_parts.append(
            f'    <body name="{obj.name}" pos="{ox:.4f} {oy:.4f} {oz:.4f}">\n'
            f'      <freejoint name="{obj.name}_free"/>\n'
            f'      <inertial pos="0 0 -0.004" mass="{obj.mass:.4f}" '
            f'diaginertia="{max(ixx, 1e-4):.6f} {max(ixx, 1e-4):.6f} {max(izz, 1e-4):.6f}"/>\n'
            f'{geom_tag}{extras}\n'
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

    return f"""<mujoco model="vmfl_panda_multi_object_playground">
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
    <light pos="0.48 0.0 1.7" dir="0 0 -1" directional="true"/>
    <geom name="table_top" type="plane" pos="0.50 0.0 0.0" size="1.5 1.5 0.05"
          rgba="0.82 0.84 0.87 1" friction="0.55 0.03 0.01" condim="4"
          contype="1" conaffinity="1" group="0"/>

    <camera name="overhead_cam" pos="0.72 -0.02 1.26" mode="fixed" fovy="46"
            xyaxes="0 1 0 -0.985 0 0.172"/>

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

{chr(10).join(obj_xml_parts)}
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


class MultiObjectPandaEnv:
    """Persistent-state 7-DoF Franka Panda + 2-Finger Gripper 5-Object Playground."""

    HOME_Q = np.array([0.16, -0.35, 0.0, -2.25, 0.0, 1.90, 0.945], dtype=np.float64)

    def __init__(self, config: MultiObjectPlaygroundConfig | None = None) -> None:
        self.config = config or MultiObjectPlaygroundConfig()
        self.xml = build_multi_object_playground_xml(self.config)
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
        self.arm_geom_ids = self._collect_arm_geom_ids()

        self.obj_specs = {o.name: o for o in self.config.objects}
        self.obj_body_ids = {
            o.name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, o.name) for o in self.config.objects
        }
        self.obj_geom_ids = {
            o.name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{o.name}_geom")
            for o in self.config.objects
        }
        self.obs_geom_ids = {
            o.name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, o.name) for o in self.config.obstacles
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

    def reset(self, q_init: np.ndarray | None = None) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.arm_qpos_adr] = self.HOME_Q if q_init is None else np.asarray(q_init, dtype=np.float64)
        self.data.qpos[self.finger_qpos_adr] = 0.04
        self.data.qvel[:] = 0.0
        self.data.ctrl[:7] = 0.0
        self.data.ctrl[7] = 0.04
        mujoco.mj_forward(self.model, self.data)

    @property
    def q(self) -> np.ndarray:
        return self.data.qpos[self.arm_qpos_adr].copy()

    @property
    def qdot(self) -> np.ndarray:
        return self.data.qvel[self.arm_dof_adr].copy()

    @property
    def finger_width_m(self) -> float:
        return float(np.sum(self.data.qpos[self.finger_qpos_adr]))

    @property
    def ee_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.ee_site_id].copy()

    def obj_pos(self, name: str) -> np.ndarray:
        return self.data.xpos[self.obj_body_ids[name]].copy()

    def obj_tilt_deg(self, name: str) -> float:
        R = self.data.xmat[self.obj_body_ids[name]].reshape(3, 3)
        return float(np.rad2deg(np.arccos(np.clip(R[2, 2], -1.0, 1.0))))

    def compute_arm_dynamics(self, q: np.ndarray, qdot: np.ndarray):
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

    def step(self, tau_arm: np.ndarray, gripper_half_target: float, held_obj_name: str | None = None) -> dict[str, bool]:
        self.data.ctrl[:7] = np.clip(np.asarray(tau_arm, dtype=np.float64), -self.torque_limit, self.torque_limit)
        self.data.ctrl[7] = float(np.clip(gripper_half_target, 0.0, 0.04))
        mujoco.mj_step(self.model, self.data)

        obs_ids = set(self.obs_geom_ids.values())
        held_gid = self.obj_geom_ids.get(held_obj_name, -999) if held_obj_name else -999
        arm_hit = False
        held_hit = False
        for ci in range(self.data.ncon):
            g1, g2 = int(self.data.contact[ci].geom1), int(self.data.contact[ci].geom2)
            if (g1 in self.arm_geom_ids and g2 in obs_ids) or (g2 in self.arm_geom_ids and g1 in obs_ids):
                arm_hit = True
            if (g1 == held_gid and g2 in obs_ids) or (g2 == held_gid and g1 in obs_ids):
                held_hit = True
        return {"arm_hit_divider": arm_hit, "held_hit_divider": held_hit}

    def capture_rgbd(self, camera_name: str = "overhead_cam", width: int = 160, height: int = 120) -> RGBDFrame:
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
            self.model, self.data, cam_pos, dirs_world.ravel(), geomgroup, 1, -1, geomid, dist, None, n_rays, 4.0
        )

        valid = (geomid >= 0) & (dist > 0.0)
        pts = np.zeros((n_rays, 3), dtype=np.float64)
        pts[valid] = cam_pos[None, :] + dist[valid, None] * dirs_world[valid]
        pts_img = pts.reshape(height, width, 3)
        depth_img = np.where(valid, dist, 4.0).reshape(height, width)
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
        return RGBDFrame(rgb_u8, depth_img, pts_img, valid_img, gid_img, cam_pos, cam_mat, fovy_deg, camera_name)


@dataclass(frozen=True)
class GroundedObject3D:
    name: str
    center: np.ndarray        # (3,) xyz
    half_extents: np.ndarray  # (3,)
    top_z: float
    bottom_z: float
    material_tag: str = "standard"


@dataclass
class PlaygroundSceneState:
    objects: dict[str, GroundedObject3D]
    zones: dict[str, np.ndarray]  # name -> (2,) xy
    obstacles: list[GroundedObject3D]


def ground_playground_rgbd(rgbd: RGBDFrame) -> PlaygroundSceneState:
    """Zero-ground-truth RGB-D perception grounding all 5 objects, 3 zones & glass divider."""
    pts = rgbd.points_world
    rgb = rgbd.rgb.astype(np.int32)
    val = rgbd.valid_mask
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    z = pts[:, :, 2]
    elev = val & (z > 0.015) & (z < 0.22)
    flat = val & (z <= 0.015)

    def _fit_obj(mask: np.ndarray, name: str, default_h: float, mat: str = "standard") -> GroundedObject3D | None:
        if int(np.sum(mask)) < 6:
            return None
        z_top = float(np.percentile(z[mask], 94))
        top_m = mask & (z >= z_top - 0.010)
        if int(np.sum(top_m)) < 4:
            top_m = mask
        p_t = pts[top_m]
        lo = np.percentile(p_t, 5, axis=0)
        hi = np.percentile(p_t, 95, axis=0)
        c_xy = 0.5 * (lo[:2] + hi[:2])
        h_xy = np.maximum(0.5 * (hi[:2] - lo[:2]), 0.018)
        # Estimate bottom_z cleanly (works even when stacked on top of another cube!)
        bottom_z = max(0.0, z_top - default_h)
        cz = 0.5 * (bottom_z + z_top)
        hz = max(0.5 * (z_top - bottom_z), 0.022)
        return GroundedObject3D(
            name=name,
            center=np.array([c_xy[0], c_xy[1], cz], dtype=np.float64),
            half_extents=np.array([h_xy[0], h_xy[1], hz], dtype=np.float64),
            top_z=z_top,
            bottom_z=bottom_z,
            material_tag=mat,
        )

    objects: dict[str, GroundedObject3D] = {}

    # 1. Blue cup (include dark coffee disk inside rim)
    m_blue = elev & (b > 115) & (b - r > 55) & (b - g > 20)
    m_coffee = elev & (r < 85) & (g < 65) & (b < 45) & (z > 0.065)
    if int(np.sum(m_blue)) >= 6 and int(np.sum(m_coffee)) >= 2:
        med = np.median(pts[m_blue, :2], axis=0)
        m_blue = m_blue | (m_coffee & (np.linalg.norm(pts[:, :, :2] - med[None, None, :], axis=-1) < 0.042))
    if (ob := _fit_obj(m_blue, "blue_cup", 0.080, "fragile_filled")) is not None:
        objects["blue_cup"] = ob

    # 2. Orange bottle (high R, medium G, low B — include white cap right above)
    m_org = elev & (r > 135) & (g > 55) & (g < 145) & (b < 55) & (r - g > 55)
    if (ob := _fit_obj(m_org, "orange_bottle", 0.092, "fragile_filled")) is not None:
        objects["orange_bottle"] = ob

    # 3. Red cube (high R, low G, low B)
    m_red = elev & (r > 125) & (g < 65) & (b < 65) & (r - g > 70) & (r - b > 70)
    if (ob := _fit_obj(m_red, "red_cube", 0.052, "standard")) is not None:
        objects["red_cube"] = ob

    # 4. Purple cube (high B, medium-high R, low G)
    m_pur = elev & (b > 110) & (r > 75) & (g < 65) & (b - g > 65) & (r - g > 35) & (b >= r - 15)
    if (ob := _fit_obj(m_pur, "purple_cube", 0.052, "standard")) is not None:
        objects["purple_cube"] = ob

    # 5. Pink/Magenta can (high R, medium-high B, low G, R > B + 20)
    m_pnk = elev & (r > 130) & (b > 75) & (g < 70) & (r - b > 20) & (b - g > 30)
    if (ob := _fit_obj(m_pnk, "pink_can", 0.068, "fragile_filled")) is not None:
        objects["pink_can"] = ob

    # Zones on flat tabletop
    zones: dict[str, np.ndarray] = {}
    m_grn = flat & (g > 100) & (g - r > 35) & (g - b > 25)
    if int(np.sum(m_grn)) >= 8:
        p = pts[m_grn, :2]
        zones["green_coaster"] = 0.5 * (np.percentile(p, 5, axis=0) + np.percentile(p, 95, axis=0))

    m_yel = flat & (r > 130) & (g > 110) & (b < 80) & (r - b > 70)
    if int(np.sum(m_yel)) >= 8:
        p = pts[m_yel, :2]
        zones["yellow_tray"] = 0.5 * (np.percentile(p, 5, axis=0) + np.percentile(p, 95, axis=0))

    m_drk = flat & (r < 95) & (g < 100) & (b < 110) & (pts[:, :, 0] > 0.25) & (pts[:, :, 0] < 0.70)
    if int(np.sum(m_drk)) >= 8:
        p = pts[m_drk, :2]
        zones["dark_mat"] = 0.5 * (np.percentile(p, 5, axis=0) + np.percentile(p, 95, axis=0))

    # Fragile cyan glass divider
    obstacles: list[GroundedObject3D] = []
    m_obs = elev & (b > 110) & (g > 105) & (r < 80)
    if int(np.sum(m_obs)) >= 8:
        p_o = pts[m_obs]
        lo = np.percentile(p_o, 3, axis=0)
        hi = np.percentile(p_o, 97, axis=0)
        zt = float(np.percentile(p_o[:, 2], 95))
        obstacles.append(
            GroundedObject3D(
                name="glass_divider",
                center=np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * zt], dtype=np.float64),
                half_extents=np.array(
                    [max(0.5 * (hi[0] - lo[0]), 0.025), max(0.5 * (hi[1] - lo[1]), 0.012), max(0.5 * zt, 0.03)],
                    dtype=np.float64,
                ),
                top_z=zt,
                bottom_z=0.0,
                material_tag="fragile",
            )
        )
    return PlaygroundSceneState(objects=objects, zones=zones, obstacles=obstacles)


@dataclass(frozen=True)
class AtomicSkillCommand:
    """Zero-shot compositional skill step compiled from natural language."""

    action: str                                # "place", "stack", "swap", "place_near"
    obj_a: str
    target_zone: str | None = None             # "green_coaster", "yellow_tray", "dark_mat"
    target_obj: str | None = None              # for "stack", "swap", or "place_near"
    target_xy: tuple[float, float] | None = None
    rel_dir: str | None = None                 # "left", "right", "front", "back", "near"


# Strictly ordered multi-word aliases first; all matched with word boundaries (\b...\b)!
_OBJ_ALIASES: dict[str, tuple[str, ...]] = {
    "blue_cup": ("blue cup", "blue mug", "coffee cup", "coffee mug", "coffee", "cup", "mug", "neela cup", "neela"),
    "orange_bottle": ("orange bottle", "orange mug", "bottle", "orange", "drink", "narangi"),
    "red_cube": ("red cube", "red block", "red box", "laal block", "laal cube", "laal", "blocker", "red"),
    "purple_cube": ("purple cube", "purple block", "purple box", "violet cube", "purple", "violet", "baingani"),
    "pink_can": ("pink can", "magenta can", "spice can", "tin can", "the can", "a can", "pink", "magenta", "gulabi", "tin"),
}

_ZONE_ALIASES: dict[str, tuple[str, ...]] = {
    "green_coaster": ("green coaster", "green pad", "green mat", "green zone", "coaster", "green", "hara"),
    "yellow_tray": ("yellow tray", "yellow pad", "yellow mat", "yellow zone", "tray", "yellow", "peela"),
    "dark_mat": ("dark mat", "black mat", "dark pad", "black pad", "slate mat", "dark zone", "dark", "black", "slate", "kala"),
}


def _find_word_matches(text: str, aliases: tuple[str, ...]) -> int | None:
    """Return earliest character index of any word-bounded alias match in ``text``."""
    best: int | None = None
    for al in aliases:
        m = re.search(rf"\b{re.escape(al)}\b", text)
        if m is not None and (best is None or m.start() < best):
            best = m.start()
    return best


def parse_multi_turn_instruction(
    instruction: str,
    last_object: str | None = None,
) -> tuple[list[AtomicSkillCommand], str | None]:
    """Parse single- or multi-clause English/Hinglish instruction into exact zero-shot atomic skills.

    Uses strict word-boundary matching (so 'can you', 'putting', 'centered' never false-trigger
    pink_can or red_cube!), supports multi-turn pronoun coreference ('it'/'that'/'usko'),
    relative placement ('next to'/'left of'/'right of'), and refuses ambiguous/unknown commands
    with a helpful message instead of silently guessing a random object or destination.
    """
    raw = instruction.strip()
    if not raw:
        return [], "Empty instruction."

    # Strip polite modal prefixes like "can you please ...", "could you ...", "please ..."
    cleaned = re.sub(
        r"^\s*(?:please\s+)?(?:(?:can|could|would|will)\s+(?:you|u)\s+)?(?:please\s+)?",
        "",
        raw,
        flags=re.IGNORECASE,
    ).strip()

    # Split multi-step clauses cleanly (including "and <action verb>")
    split_pat = (
        r"(?:\band\s+then\b|\bthen\b|\bafter\s+that\b|;|\bphir\b|\bfir\b|"
        r"\band\s+(?=(?:put|move|place|stack|swap|exchange|pick|take|shift|bring|rakh|rakho|uthao)\b)|"
        r",\s*(?=(?:put|move|place|stack|swap|exchange|pick|take|shift|bring|rakh|rakho|uthao|then)\b))"
    )
    clauses = [c.strip(" ,.") for c in re.split(split_pat, cleaned, flags=re.IGNORECASE) if c.strip(" ,.")]
    cmds: list[AtomicSkillCommand] = []
    active_obj = last_object

    for clause in clauses:
        low = clause.lower()
        # Strip any inner "can you" inside chained clauses
        low = re.sub(r"\b(?:can|could|would|will)\s+(?:you|u|it|we|i)\b", " ", low)

        # Find all objects mentioned in exact left-to-right word-bounded order
        found_objs: list[tuple[int, str]] = []
        for canonical, aliases in _OBJ_ALIASES.items():
            pos = _find_word_matches(low, aliases)
            if pos is not None:
                found_objs.append((pos, canonical))
        found_objs.sort(key=lambda x: x[0])
        ordered_objs = [o for _, o in found_objs]

        # Support multi-turn coreference ("move it to yellow tray" / "usko dark mat par rakho")
        if not ordered_objs and active_obj is not None:
            if re.search(r"\b(?:it|that|this|usko|ise|isko)\b", low):
                ordered_objs = [active_obj]

        # Find target zone (word-bounded!)
        found_zone: str | None = None
        for zname, zaliases in _ZONE_ALIASES.items():
            if _find_word_matches(low, zaliases) is not None:
                found_zone = zname
                break

        # Find explicit numeric tabletop coordinates like "0.54 0.10" or "(0.54, 0.10)"
        nums = re.findall(r"[-+]?\d*\.\d+", low)
        explicit_xy = (
            (float(np.clip(float(nums[0]), 0.33, 0.62)), float(np.clip(float(nums[1]), -0.23, 0.23)))
            if len(nums) >= 2
            else None
        )

        is_swap = bool(re.search(r"\b(?:swap|exchange|interchange|badlo)\b", low))
        is_stack = bool(re.search(r"\b(?:stack|on\s+top\s+of|ke\s+upar|upar)\b", low))
        is_near = bool(re.search(r"\b(?:next\s+to|beside|near|paas|bagal|left\s+of|right\s+of|behind|in\s+front\s+of)\b", low))

        if is_swap:
            if len(ordered_objs) < 2:
                return [], f"Swap needs two objects (e.g. 'swap blue cup and orange bottle'), got: {ordered_objs}"
            cmds.append(AtomicSkillCommand(action="swap", obj_a=ordered_objs[0], target_obj=ordered_objs[1]))
            active_obj = ordered_objs[0]
        elif is_stack:
            if len(ordered_objs) < 2:
                return [], f"Stack needs two objects (e.g. 'stack purple cube on red cube'), got: {ordered_objs}"
            cmds.append(AtomicSkillCommand(action="stack", obj_a=ordered_objs[0], target_obj=ordered_objs[1]))
            active_obj = ordered_objs[0]
        elif is_near and len(ordered_objs) >= 2:
            rel_dir = "near"
            if re.search(r"\bleft\s+of\b", low):
                rel_dir = "left"
            elif re.search(r"\bright\s+of\b", low):
                rel_dir = "right"
            elif re.search(r"\bbehind\b", low):
                rel_dir = "back"
            elif re.search(r"\bin\s+front\s+of\b", low):
                rel_dir = "front"
            cmds.append(
                AtomicSkillCommand(
                    action="place_near",
                    obj_a=ordered_objs[0],
                    target_obj=ordered_objs[1],
                    rel_dir=rel_dir,
                )
            )
            active_obj = ordered_objs[0]
        elif len(ordered_objs) >= 2 and found_zone is None and explicit_xy is None and re.search(r"\b(?:on|onto)\b", low):
            cmds.append(AtomicSkillCommand(action="stack", obj_a=ordered_objs[0], target_obj=ordered_objs[1]))
            active_obj = ordered_objs[0]
        elif ordered_objs:
            if explicit_xy is not None:
                cmds.append(AtomicSkillCommand(action="place", obj_a=ordered_objs[0], target_xy=explicit_xy))
            elif found_zone is not None:
                cmds.append(AtomicSkillCommand(action="place", obj_a=ordered_objs[0], target_zone=found_zone))
            elif re.search(r"\b(?:clear|remove|aside|hatao|side)\b", low):
                # Explicit "clear/remove red cube" -> move to free tray
                alt = "yellow_tray" if ordered_objs[0] == "red_cube" else "dark_mat"
                cmds.append(AtomicSkillCommand(action="place", obj_a=ordered_objs[0], target_zone=alt))
            elif re.search(r"\bleft\b", low):
                cmds.append(AtomicSkillCommand(action="place", obj_a=ordered_objs[0], target_zone="dark_mat"))
            elif re.search(r"\bright\b", low):
                cmds.append(AtomicSkillCommand(action="place", obj_a=ordered_objs[0], target_zone="yellow_tray"))
            elif re.search(r"\b(?:center|middle)\b", low):
                cmds.append(AtomicSkillCommand(action="place", obj_a=ordered_objs[0], target_zone="green_coaster"))
            else:
                return (
                    [],
                    f"Understood object '{ordered_objs[0]}', but no destination specified. "
                    "Please specify where (green coaster, yellow tray, dark mat, on <obj>, next to <obj>, or x y).",
                )
            active_obj = ordered_objs[0]
        else:
            return (
                [],
                f"Could not identify a table object in {clause!r}. "
                "Objects on table: blue cup, orange bottle, red cube, purple cube, pink can.",
            )

    return cmds, None


@dataclass
class TurnExecutionResult:
    """Quantitative telemetry of one zero-shot turn on the persistent playground."""

    instruction: str
    success: bool
    skills_executed: list[str]
    target_err_m: float
    stacked_z_ok: bool
    arm_hit_divider: bool
    held_hit_divider: bool
    max_upright_tilt_deg: float
    mihc_weights_n: dict[str, float]
    sim_duration_s: float
    parse_error: str | None = None


class ZeroShotMultiTurnAgent:
    """Zero-Shot Compositional Multi-Turn Agent keeping persistent physical world state across turns."""

    def __init__(self, env: MultiObjectPandaEnv, seed: int = 42) -> None:
        self.env = env
        self.rng = np.random.default_rng(seed)
        self.home_ee = env.ee_pos.copy()

        self.pde = DifferentiableHarmonicPDE3D(
            bounds=((0.24, 0.74), (-0.34, 0.34), (0.04, 0.42)),
            shape=(13, 15, 10),
            sigma_diag=(1.0, 1.0, 1.4),
            workspace_shell_rho=35.0,
        )
        self.field_net = NeuralFieldPredictor3D(pde=self.pde, hidden_dim=20, seed=seed)
        self.obs = MIHC7DoFObserver(dt=env.dt)
        _, _, _, _, M0, _ = env.compute_arm_dynamics(env.q, env.qdot)
        self.obs.reset(q_init=env.q, M_init=M0)

        self.ctrl = RPFC7DoFController(
            env.q_min,
            env.q_max,
            env.HOME_Q,
            env.torque_limit,
            gains=RPFC7DoFGains(kp_ori=46.0, kd_ori=8.0, k_null_pos=1.2, k_null_vel=2.5),
        )
        self.upright_R = np.diag([1.0, -1.0, -1.0])

        self._q_meas = env.q.copy()
        self._qd_filt = np.zeros(7, dtype=np.float64)
        self._grip_cmd = 0.04
        self._total_k = 0
        self._phase = "READY"
        self._held_obj: str | None = None
        self._turn_arm_hit = False
        self._turn_held_hit = False
        self._turn_max_tilt = 0.0
        self._last_object: str | None = None
        self._step_cb: Callable[[MultiObjectPandaEnv, int, str, float], None] | None = None

    def _step_ctrl(
        self,
        v_des: np.ndarray,
        K_spd: np.ndarray,
        grip_cmd: float | None = None,
        f_comp: np.ndarray | None = None,
        pos_corr: np.ndarray | None = None,
    ):
        if grip_cmd is not None:
            self._grip_cmd = float(grip_cmd)
        ee_p, ee_r, Jp, Jr, M, h = self.env.compute_arm_dynamics(self._q_meas, self._qd_filt)
        tau = self.ctrl.compute_torque(
            q=self._q_meas,
            qdot=self._qd_filt,
            ee_rot=ee_r,
            Jp=Jp,
            Jr=Jr,
            M=M,
            h_bias=h,
            v_des=v_des,
            K_spd=K_spd,
            f_comp=f_comp,
            pos_correction=pos_corr,
            R_des=self.upright_R,
        )
        info = self.env.step(tau, self._grip_cmd, held_obj_name=self._held_obj)
        self._total_k += 1
        if info["arm_hit_divider"]:
            self._turn_arm_hit = True
        if info["held_hit_divider"]:
            self._turn_held_hit = True
        if self._held_obj is not None and self.env.obj_specs[self._held_obj].keep_upright:
            self._turn_max_tilt = max(self._turn_max_tilt, self.env.obj_tilt_deg(self._held_obj))

        q_next = self.env.q + self.rng.normal(0.0, 4e-5, size=7)
        self._q_meas = q_next
        out = self.obs.update_from_env(
            q_meas=q_next, tau_applied=tau, compute_arm_dynamics=self.env.compute_arm_dynamics
        )
        self._qd_filt = 0.84 * self._qd_filt + 0.16 * out.qdot_enc
        if self._step_cb is not None:
            fz_live = float(out.ee_force_sustained[2]) if out.ready_smooth else 0.0
            self._step_cb(self.env, self._total_k, self._phase, fz_live)
        return ee_p, out, info

    def _build_dynamic_obstacles(
        self,
        scene: PlaygroundSceneState,
        *,
        exclude_names: set[str],
        carry_overhang_z: float = 0.0,
    ) -> list[ObstacleBox3D]:
        """Convert glass divider + all stationary tabletop objects into live 3D VMFL obstacles!"""
        obs_boxes: list[ObstacleBox3D] = []
        for o in scene.obstacles:
            cz = float(o.center[2]) + 0.5 * carry_overhang_z
            hz = float(o.half_extents[2]) + 0.042 + 0.5 * carry_overhang_z
            obs_boxes.append(
                (float(o.center[0]), float(o.center[1]), cz, float(o.half_extents[0]) + 0.052, float(o.half_extents[1]) + 0.038, hz, "fragile")
            )
        for name, ob in scene.objects.items():
            if name in exclude_names:
                continue
            cz = float(ob.center[2]) + 0.5 * carry_overhang_z
            hz = float(ob.half_extents[2]) + 0.032 + 0.5 * carry_overhang_z
            obs_boxes.append(
                (float(ob.center[0]), float(ob.center[1]), cz, float(ob.half_extents[0]) + 0.038, float(ob.half_extents[1]) + 0.038, hz, ob.material_tag)
            )
        return obs_boxes

    def _move_harmonic(
        self,
        goal_xyz: np.ndarray,
        infl_obs: list[ObstacleBox3D],
        *,
        max_ms: int = 2600,
        tol_m: float = 0.015,
        speed: float = 0.26,
        grip_cmd: float | None = None,
        carry_payload_n: float = 0.0,
        min_z_transit: float | None = None,
    ) -> bool:
        goal_xyz = np.asarray(goal_xyz, dtype=np.float64)
        _, _, u_grid = self.field_net.predict_density_fields(
            goal_xyz=goal_xyz, obstacles=infl_obs, is_target_heavy=(carry_payload_n > 3.0)
        )
        f_c = np.array([0.0, 0.0, carry_payload_n], dtype=np.float64)
        K_cur = np.diag([95.0, 95.0, 105.0])
        for step_i in range(max_ms):
            ee_p = self.env.ee_pos
            err = goal_xyz - ee_p
            dist = float(np.linalg.norm(err))
            if dist < tol_m:
                return True
            if step_i % 15 == 0:
                K_pred = self.field_net.predict_stiffness(
                    pt=ee_p, goal_xyz=goal_xyz, obstacles=infl_obs, is_target_heavy=(carry_payload_n > 3.0)
                )
                K_cur = 0.50 * K_pred + 0.50 * np.diag([95.0, 95.0, 110.0])

            if dist < 0.058:
                v_des = np.clip(5.0 * err, -0.22, 0.22)
            else:
                v_des = speed * self.pde.flow_direction(u_grid, ee_p)
                if infl_obs:
                    sd, nrm, _ = box3d_sdf_and_normal(ee_p[None, :], infl_obs)
                    if sd[0] < 0.055:
                        alpha = (0.055 - float(sd[0])) / 0.055
                        v_des = v_des + (0.30 * alpha) * np.array(
                            [0.2 * nrm[0, 0], 0.2 * nrm[0, 1], max(0.88, float(nrm[0, 2]))]
                        )
            if min_z_transit is not None and float(np.linalg.norm(err[:2])) > 0.045:
                if ee_p[2] < min_z_transit:
                    v_des[2] = max(v_des[2], 3.8 * (min_z_transit - ee_p[2]))
            pos_corr = np.clip(420.0 * err, -30.0, 30.0) if dist < 0.050 else None
            self._step_ctrl(v_des, K_cur, grip_cmd=grip_cmd, f_comp=f_c, pos_corr=pos_corr)
        return float(np.linalg.norm(goal_xyz - self.env.ee_pos)) < tol_m * 2.0

    def _move_precise(
        self,
        goal_xyz: np.ndarray,
        *,
        max_ms: int = 2000,
        tol_m: float = 0.005,
        max_v: float = 0.18,
        grip_cmd: float | None = None,
        carry_payload_n: float = 0.0,
    ) -> bool:
        goal_xyz = np.asarray(goal_xyz, dtype=np.float64)
        K_fine = np.diag([90.0, 90.0, 100.0])
        f_c = np.array([0.0, 0.0, carry_payload_n], dtype=np.float64)
        err_int = np.zeros(3, dtype=np.float64)
        for _ in range(max_ms):
            ee_p = self.env.ee_pos
            err = goal_xyz - ee_p
            dist = float(np.linalg.norm(err))
            if dist < tol_m:
                return True
            if dist < 0.04:
                err_int = np.clip(err_int + err * self.env.dt, -0.015, 0.015)
            v_des = np.clip(5.2 * err, -max_v, max_v)
            pos_corr = np.clip(750.0 * err + 1800.0 * err_int, -38.0, 38.0)
            self._step_ctrl(v_des, K_fine, grip_cmd=grip_cmd, f_comp=f_c, pos_corr=pos_corr)
        return float(np.linalg.norm(goal_xyz - self.env.ee_pos)) < tol_m * 2.5

    def _hold(
        self,
        hold_xyz: np.ndarray,
        grip_cmd: float,
        duration_ms: int = 300,
        carry_payload_n: float = 0.0,
    ) -> float:
        hold_xyz = np.asarray(hold_xyz, dtype=np.float64)
        K_hold = np.diag([95.0, 95.0, 105.0])
        f_c = np.array([0.0, 0.0, carry_payload_n], dtype=np.float64)
        fz_s: list[float] = []
        err_int = np.zeros(3, dtype=np.float64)
        for i in range(duration_ms):
            ee_p = self.env.ee_pos
            err = hold_xyz - ee_p
            err_int = np.clip(err_int + err * self.env.dt, -0.015, 0.015)
            v_des = np.clip(4.5 * err, -0.14, 0.14)
            pos_corr = np.clip(750.0 * err + 1800.0 * err_int, -38.0, 38.0)
            _, out, _ = self._step_ctrl(v_des, K_hold, grip_cmd=grip_cmd, f_comp=f_c, pos_corr=pos_corr)
            if i >= duration_ms // 2 and out.ready_smooth:
                fz_s.append(float(out.ee_force_sustained[2]))
        return float(np.median(fz_s)) if fz_s else 0.0

    def _ground_from_home(self) -> PlaygroundSceneState:
        """Retract cleanly above divider to unoccluded Home vantage and capture fresh live RGB-D."""
        if float(np.linalg.norm(self.env.ee_pos - self.home_ee)) > 0.045:
            lift_z = max(float(self.env.ee_pos[2]), 0.30)
            self._move_precise(np.array([self.env.ee_pos[0], self.env.ee_pos[1], lift_z]), grip_cmd=0.04, max_v=0.22)
            self._move_precise(self.home_ee, max_ms=1800, tol_m=0.025, max_v=0.28, grip_cmd=0.04)
        return ground_playground_rgbd(self.env.capture_rgbd("overhead_cam", width=160, height=120))

    def _find_free_spot(self, scene: PlaygroundSceneState, avoid_xy: list[np.ndarray]) -> np.ndarray:
        """Pick an unoccupied tabletop staging spot cleanly away from all objects & glass divider."""
        candidates = [
            np.array([0.60, 0.16]),   # yellow_tray (cleanly clear of divider!)
            np.array([0.35, 0.16]),   # dark_mat (cleanly clear of divider!)
            np.array([0.46, 0.18]),   # green_coaster
            np.array([0.35, -0.16]),  # front-left
            np.array([0.56, -0.16]),  # front-right
            np.array([0.59, 0.03]),   # far-right (clear of divider x <= 0.522)
        ]
        occupied = [o.center[:2] for o in scene.objects.values()] + avoid_xy
        # Prefer any safe zone with >= 9 cm clearance from all existing objects first
        for c in candidates:
            d = min((float(np.linalg.norm(c - p)) for p in occupied), default=1.0)
            if d >= 0.095:
                return c.copy()
        best_c = candidates[0]
        best_d = -1.0
        for c in candidates:
            d = min((float(np.linalg.norm(c - p)) for p in occupied), default=1.0)
            if d > best_d:
                best_d = d
                best_c = c
        return best_c.copy()

    def _execute_pick_and_place(
        self,
        obj_name: str,
        dest_xy: np.ndarray,
        *,
        support_top_z: float = 0.0,
        support_obj_name: str | None = None,
        mihc_weights_log: dict[str, float],
        skills_log: list[str],
    ) -> bool:
        """Zero-shot pick ``obj_name``, measure unknown weight via MIHC, carry over glass/objects, gentle place."""
        scene = self._ground_from_home()
        if obj_name not in scene.objects:
            return False

        # Auto-precondition: if placing on table (not stacking) and another object sits on dest_xy, clear it first!
        if support_obj_name is None:
            for other_name, other_ob in list(scene.objects.items()):
                if other_name == obj_name:
                    continue
                if float(np.linalg.norm(other_ob.center[:2] - dest_xy)) < 0.072:
                    free_xy = self._find_free_spot(scene, avoid_xy=[dest_xy, scene.objects[obj_name].center[:2]])
                    print(
                        f"    [Precondition] {other_name} is blocking target ({dest_xy[0]:.2f}, {dest_xy[1]:.2f}) "
                        f"-> moving {other_name} aside to ({free_xy[0]:.2f}, {free_xy[1]:.2f}) first!",
                        flush=True,
                    )
                    self._phase = f"AUTO-CLEAR: {other_name} -> ({free_xy[0]:.2f}, {free_xy[1]:.2f})"
                    self._execute_pick_and_place(
                        other_name,
                        free_xy,
                        support_top_z=0.0,
                        support_obj_name=None,
                        mihc_weights_log=mihc_weights_log,
                        skills_log=skills_log,
                    )
                    scene = self._ground_from_home()
                    break

        if obj_name not in scene.objects:
            return False
        ob = scene.objects[obj_name]
        obj_height = max(ob.top_z - ob.bottom_z, 0.048)
        cx, cy = float(ob.center[0]), float(ob.center[1])
        cz_grasp = float(ob.bottom_z) + 0.52 * obj_height

        # Re-read live support object height if stacking!
        if support_obj_name is not None and support_obj_name in scene.objects:
            sup_ob = scene.objects[support_obj_name]
            dest_xy = sup_ob.center[:2].copy()
            support_top_z = float(sup_ob.top_z)

        # Free-air MIHC baseline right before grasp
        free_fz_bias = self._hold(self.env.ee_pos, grip_cmd=0.04, duration_ms=140)

        # 1. Navigate collision-free high over glass divider, then lock directly above object before vertical descent!
        nav_obs = self._build_dynamic_obstacles(scene, exclude_names={obj_name}, carry_overhang_z=0.045)
        hover_z = max(ob.top_z + 0.175, 0.265)
        self._phase = f"NAVIGATE -> {obj_name}"
        self._move_harmonic(np.array([cx, cy, hover_z]), nav_obs, grip_cmd=0.04, min_z_transit=0.265)
        self._move_precise(np.array([cx, cy, hover_z]), max_ms=1400, tol_m=0.010, max_v=0.24, grip_cmd=0.04)

        # 2. Millimeter vertical descent + real 2-finger friction grasp + MIHC unknown payload weight ID!
        self._phase = f"GRASP + MIHC WEIGHT ID ({obj_name})"
        grasp_pt = np.array([cx, cy, cz_grasp], dtype=np.float64)
        lift_pt = np.array([cx, cy, max(hover_z + 0.02, 0.285)], dtype=np.float64)
        self._move_precise(grasp_pt, grip_cmd=0.04, max_v=0.14)
        self._hold(grasp_pt, grip_cmd=0.0, duration_ms=340)
        self._held_obj = obj_name

        self._move_precise(lift_pt, grip_cmd=0.0, max_v=0.15, carry_payload_n=0.0)
        lift_fz = self._hold(lift_pt, grip_cmd=0.0, duration_ms=300, carry_payload_n=0.0)
        est_w = max(-(lift_fz - free_fz_bias), 0.0)
        jaw_w = self.env.finger_width_m
        if est_w < 0.65 or jaw_w < 0.032 or jaw_w > 0.072:
            # Missed grasp fallback retry once after fresh RGB-D!
            self._held_obj = None
            self._hold(lift_pt, grip_cmd=0.04, duration_ms=160)
            scene2 = self._ground_from_home()
            if obj_name not in scene2.objects:
                return False
            ob2 = scene2.objects[obj_name]
            cx, cy = float(ob2.center[0]), float(ob2.center[1])
            cz_grasp = float(ob2.bottom_z) + 0.52 * max(ob2.top_z - ob2.bottom_z, 0.048)
            self._move_harmonic(np.array([cx, cy, hover_z]), nav_obs, grip_cmd=0.04, min_z_transit=0.265)
            self._move_precise(np.array([cx, cy, hover_z]), max_ms=1400, tol_m=0.010, max_v=0.24, grip_cmd=0.04)
            self._move_precise(np.array([cx, cy, cz_grasp]), grip_cmd=0.04, max_v=0.14)
            self._hold(np.array([cx, cy, cz_grasp]), grip_cmd=0.0, duration_ms=340)
            self._held_obj = obj_name
            self._move_precise(np.array([cx, cy, lift_pt[2]]), grip_cmd=0.0, max_v=0.15)
            lift_fz = self._hold(np.array([cx, cy, lift_pt[2]]), grip_cmd=0.0, duration_ms=300)
            est_w = max(-(lift_fz - free_fz_bias), 0.0)
            if est_w < 0.65:
                self._held_obj = None
                self._hold(self.env.ee_pos, grip_cmd=0.04, duration_ms=140)
                return False

        mihc_weights_log[obj_name] = est_w

        # 3. Carry upright high over glass divider & ALL other stationary objects via 3D Harmonic VMFL!
        gx, gy = float(dest_xy[0]), float(dest_xy[1])
        excl = {obj_name}
        if support_obj_name:
            excl.add(support_obj_name)
        carry_overhang = 0.55 * obj_height + 0.060
        carry_obs = self._build_dynamic_obstacles(scene, exclude_names=excl, carry_overhang_z=carry_overhang)
        carry_z = max(0.285, support_top_z + obj_height + 0.150)
        above_dest = np.array([gx, gy, carry_z], dtype=np.float64)
        self._phase = f"CARRY UPRIGHT: {obj_name} (MIHC={est_w:.2f}N)"
        self._move_harmonic(
            above_dest,
            carry_obs,
            max_ms=2800,
            tol_m=0.015,
            speed=0.24,
            grip_cmd=0.0,
            carry_payload_n=est_w,
            min_z_transit=max(0.275, carry_z - 0.01),
        )
        self._move_precise(above_dest, max_ms=1200, tol_m=0.010, max_v=0.20, grip_cmd=0.0, carry_payload_n=est_w)

        # 4. Sensorless MIHC Gentle Touch-Down (works identically on tabletop OR stacking atop another cube!)
        target_release_z = support_top_z + 0.52 * obj_height
        pre_place_z = target_release_z + 0.026
        self._phase = f"MIHC SOFT PLACE: {obj_name}" + (f" ON {support_obj_name}" if support_obj_name else "")
        self._move_precise(
            np.array([gx, gy, pre_place_z]),
            max_ms=2000,
            tol_m=0.007,
            max_v=0.14,
            grip_cmd=0.0,
            carry_payload_n=est_w,
        )
        air_fz_ref = self._hold(np.array([gx, gy, pre_place_z]), grip_cmd=0.0, duration_ms=160, carry_payload_n=est_w)

        K_place = np.diag([95.0, 95.0, 42.0])
        f_c_place = np.array([0.0, 0.0, est_w], dtype=np.float64)
        touchdown_thresh = max(0.35 * est_w, 0.65)
        min_z_stop = max(target_release_z - 0.004, 0.024)
        for p_step in range(1500):
            ee_p = self.env.ee_pos
            err_xy = np.array([gx - ee_p[0], gy - ee_p[1], 0.0], dtype=np.float64)
            v_des = np.array([4.0 * err_xy[0], 4.0 * err_xy[1], -0.026], dtype=np.float64)
            pos_corr = np.clip(360.0 * err_xy, -24.0, 24.0)
            _, out, _ = self._step_ctrl(v_des, K_place, grip_cmd=0.0, f_comp=f_c_place, pos_corr=pos_corr)
            if p_step >= 40 and out.ready_smooth:
                delta_fz = float(out.ee_force_sustained[2]) - air_fz_ref
                if delta_fz > touchdown_thresh or float(ee_p[2]) <= min_z_stop:
                    break

        # Release fingers softly, lift straight up clear of rim/stack, retract Home!
        rel_pt = self.env.ee_pos.copy()
        self._hold(rel_pt, grip_cmd=0.04, duration_ms=260, carry_payload_n=0.0)
        self._held_obj = None
        self._move_precise(np.array([gx, gy, max(target_release_z + 0.16, 0.27)]), max_ms=1600, tol_m=0.015, max_v=0.18, grip_cmd=0.04)
        self._move_harmonic(self.home_ee, nav_obs, max_ms=1800, tol_m=0.030, speed=0.28, grip_cmd=0.04, min_z_transit=0.265)

        tag = f"STACK({obj_name}->{support_obj_name})" if support_obj_name else f"PLACE({obj_name}->({gx:.2f},{gy:.2f}))"
        skills_log.append(tag)
        return True

    def execute_turn(
        self,
        instruction: str,
        step_callback: Callable[[MultiObjectPandaEnv, int, str, float], None] | None = None,
    ) -> TurnExecutionResult:
        """Execute one natural-language turn zero-shot on the current live world state."""
        self._step_cb = step_callback
        self._turn_arm_hit = False
        self._turn_held_hit = False
        self._turn_max_tilt = 0.0
        k_start = self._total_k

        cmds, parse_err = parse_multi_turn_instruction(instruction, last_object=self._last_object)
        if parse_err or not cmds:
            return TurnExecutionResult(
                instruction, False, [], float("inf"), False, False, False, 0.0, {}, 0.0, parse_error=parse_err or "Could not parse instruction."
            )

        # Print exact parsed intent BEFORE moving so user sees 100% transparency!
        plan_desc = []
        for c in cmds:
            if c.action == "place":
                dst = c.target_zone or (f"({c.target_xy[0]:.2f}, {c.target_xy[1]:.2f})" if c.target_xy else "?")
                plan_desc.append(f"PLACE({c.obj_a} -> {dst})")
            elif c.action == "place_near":
                plan_desc.append(f"PLACE_NEAR({c.obj_a} {c.rel_dir} {c.target_obj})")
            elif c.action == "stack":
                plan_desc.append(f"STACK({c.obj_a} ON {c.target_obj})")
            elif c.action == "swap":
                plan_desc.append(f"SWAP({c.obj_a} <-> {c.target_obj})")
        print(f"    [Parsed Plan] {' -> '.join(plan_desc)}", flush=True)

        mihc_weights: dict[str, float] = {}
        skills_log: list[str] = []
        all_ok = True
        last_err = 0.0
        stacked_z_ok = True

        for cmd in cmds:
            self._last_object = cmd.obj_a
            scene = self._ground_from_home()
            if cmd.action == "place":
                if cmd.target_xy is not None:
                    dest_xy = np.array(cmd.target_xy, dtype=np.float64)
                elif cmd.target_zone and cmd.target_zone in scene.zones:
                    dest_xy = scene.zones[cmd.target_zone].copy()
                else:
                    dest_xy = np.array([0.46, 0.18], dtype=np.float64)
                ok = self._execute_pick_and_place(
                    cmd.obj_a, dest_xy, mihc_weights_log=mihc_weights, skills_log=skills_log
                )
                all_ok = all_ok and ok
                last_err = float(np.linalg.norm(self.env.obj_pos(cmd.obj_a)[:2] - dest_xy))

            elif cmd.action == "place_near" and cmd.target_obj is not None:
                if cmd.target_obj not in scene.objects:
                    all_ok = False
                    continue
                ref_xy = scene.objects[cmd.target_obj].center[:2]
                dir_offsets = {
                    "left": [(-0.095, 0.0), (0.095, 0.0), (0.0, 0.095), (0.0, -0.095)],
                    "right": [(0.095, 0.0), (-0.095, 0.0), (0.0, 0.095), (0.0, -0.095)],
                    "back": [(0.0, 0.095), (0.095, 0.0), (-0.095, 0.0)],
                    "front": [(0.0, -0.095), (0.095, 0.0), (-0.095, 0.0)],
                    "near": [(0.095, 0.0), (-0.095, 0.0), (0.0, 0.095), (0.0, -0.095)],
                }
                chosen = None
                other_pts = [o.center[:2] for n, o in scene.objects.items() if n != cmd.obj_a]
                for dx, dy in dir_offsets.get(cmd.rel_dir or "near", dir_offsets["near"]):
                    cand = np.array([ref_xy[0] + dx, ref_xy[1] + dy], dtype=np.float64)
                    # Keep safely inside reachable tabletop & clear of glass divider y in [-0.06, +0.02]
                    if 0.34 <= cand[0] <= 0.61 and -0.22 <= cand[1] <= 0.22 and not (0.35 <= cand[0] <= 0.55 and -0.07 <= cand[1] <= 0.04):
                        if min((float(np.linalg.norm(cand - p)) for p in other_pts), default=1.0) >= 0.075:
                            chosen = cand
                            break
                dest_xy = chosen if chosen is not None else self._find_free_spot(scene, avoid_xy=[ref_xy])
                ok = self._execute_pick_and_place(
                    cmd.obj_a, dest_xy, mihc_weights_log=mihc_weights, skills_log=skills_log
                )
                all_ok = all_ok and ok
                last_err = float(np.linalg.norm(self.env.obj_pos(cmd.obj_a)[:2] - dest_xy))

            elif cmd.action == "stack" and cmd.target_obj is not None:
                if cmd.target_obj not in scene.objects:
                    all_ok = False
                    continue
                sup = scene.objects[cmd.target_obj]
                ok = self._execute_pick_and_place(
                    cmd.obj_a,
                    sup.center[:2].copy(),
                    support_top_z=float(sup.top_z),
                    support_obj_name=cmd.target_obj,
                    mihc_weights_log=mihc_weights,
                    skills_log=skills_log,
                )
                all_ok = all_ok and ok
                p_top = self.env.obj_pos(cmd.obj_a)
                p_bot = self.env.obj_pos(cmd.target_obj)
                last_err = float(np.linalg.norm(p_top[:2] - p_bot[:2]))
                stacked_z_ok = bool(p_top[2] > p_bot[2] + 0.032)

            elif cmd.action == "swap" and cmd.target_obj is not None:
                if cmd.obj_a not in scene.objects or cmd.target_obj not in scene.objects:
                    all_ok = False
                    continue
                pos_a0 = scene.objects[cmd.obj_a].center[:2].copy()
                pos_b0 = scene.objects[cmd.target_obj].center[:2].copy()
                stage_xy = self._find_free_spot(scene, avoid_xy=[pos_a0, pos_b0])
                ok1 = self._execute_pick_and_place(cmd.obj_a, stage_xy, mihc_weights_log=mihc_weights, skills_log=skills_log)
                ok2 = self._execute_pick_and_place(cmd.target_obj, pos_a0, mihc_weights_log=mihc_weights, skills_log=skills_log)
                ok3 = self._execute_pick_and_place(cmd.obj_a, pos_b0, mihc_weights_log=mihc_weights, skills_log=skills_log)
                all_ok = all_ok and ok1 and ok2 and ok3
                err_a = float(np.linalg.norm(self.env.obj_pos(cmd.obj_a)[:2] - pos_b0))
                err_b = float(np.linalg.norm(self.env.obj_pos(cmd.target_obj)[:2] - pos_a0))
                last_err = max(err_a, err_b)

        success = (
            all_ok
            and (last_err < 0.035)
            and stacked_z_ok
            and (not self._turn_arm_hit)
            and (not self._turn_held_hit)
            and (self._turn_max_tilt < 9.0)
        )
        return TurnExecutionResult(
            instruction=instruction,
            success=success,
            skills_executed=skills_log,
            target_err_m=last_err,
            stacked_z_ok=stacked_z_ok,
            arm_hit_divider=self._turn_arm_hit,
            held_hit_divider=self._turn_held_hit,
            max_upright_tilt_deg=self._turn_max_tilt,
            mihc_weights_n=mihc_weights,
            sim_duration_s=(self._total_k - k_start) * self.env.dt,
        )
