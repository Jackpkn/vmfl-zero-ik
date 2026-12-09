"""Reusable programmatic MuJoCo ``MjSpec`` scene builders and Panda tabletop base env."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import mujoco
import numpy as np

from vmfl_v2.kitchen_env import (
    _MJ_FULLM_TAKES_DATA,
    _MJ_MULTIRAY_HAS_NORMAL,
    RGBDFrameV2,
)

_PANDA_ASSET_DIR = (
    Path(__file__).resolve().parents[2]
    / "vmfl_v2"
    / "assets"
    / "franka_emika_panda"
    / "assets"
)
_SOLREF = [0.005, 1.0]
_SOLIMP = [0.95, 0.99, 0.001, 0.5, 2.0]


def _build_panda_base_xml(
    *,
    timestep: float = 0.001,
    joint_armature: float = 0.02,
    table_rgba: Sequence[float] = (0.83, 0.85, 0.88, 1.0),
) -> str:
    """Return clean Franka Panda + studio tabletop + calibrated cameras MJCF XML."""
    meshdir = str(_PANDA_ASSET_DIR.resolve())
    tr, tg, tb, ta = (float(c) for c in table_rgba)
    return f"""<mujoco model="mem_robot_panda_tabletop">
  <compiler angle="radian" meshdir="{meshdir}" autolimits="true"/>
  <option timestep="{float(timestep):.6f}" gravity="0 0 -9.81" integrator="implicitfast" impratio="10"/>

  <default>
    <default class="panda">
      <material specular="0.4" shininess="0.25"/>
      <joint armature="{float(joint_armature):.4f}" damping="0.0" axis="0 0 1" range="-2.8973 2.8973"/>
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
    <material class="panda" name="green" rgba="0.10 0.85 0.20 1"/>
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
    <mesh file="hand_0.obj"/><mesh file="hand_1.obj"/><mesh file="hand_2.obj"/><mesh file="hand_3.obj"/>
    <mesh file="hand_4.obj"/>
    <mesh file="finger_0.obj"/><mesh file="finger_1.obj"/>
  </asset>

  <worldbody>
    <light pos="0.48 0.0 1.8" dir="0 0 -1" directional="true" diffuse="0.85 0.85 0.85" ambient="0.30 0.30 0.30"/>
    <light pos="1.10 -0.45 1.15" dir="-0.60 0.35 -0.72" directional="true" castshadow="false" diffuse="0.45 0.45 0.45"/>
    <geom name="table_top" type="plane" pos="0.50 0.0 0.0" size="1.5 1.5 0.05"
          rgba="{tr:.3f} {tg:.3f} {tb:.3f} {ta:.3f}" friction="0.55 0.03 0.01" condim="4"
          contype="1" conaffinity="1" group="0"/>

    <camera name="overhead_cam" pos="0.72 0.00 1.28" mode="fixed" fovy="46"
            xyaxes="0 1 0 -0.985 0 0.172"/>
    <camera name="front_cam" pos="1.060 -0.340 0.460" mode="fixed" fovy="44"
            xyaxes="0.5204 0.8539 0.0000 -0.4021 0.2450 0.8822"/>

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
                      <camera name="wrist_cam" pos="0.048 0 0.020" mode="fixed" fovy="58"
                              xyaxes="0 1 0 0.96 0 -0.28"/>
                      <body name="left_finger" pos="0 0 0.0584">
                        <inertial mass="0.025" pos="0 0.004 0.03" diaginertia="2.4e-6 2.4e-6 1.0e-6"/>
                        <joint name="finger_joint1" class="finger"/>
                        <geom mesh="finger_0" material="off_white" class="panda/visual"/>
                        <geom mesh="finger_1" material="black" class="panda/visual"/>
                        <geom name="left_finger_pad" type="box" size="0.011 0.004 0.018" pos="0 0.004 0.044"
                              condim="4" friction="2.8 0.06 0.01" rgba="0.22 0.24 0.28 1"
                              contype="1" conaffinity="3" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
                      </body>
                      <body name="right_finger" pos="0 0 0.0584" quat="0 0 0 1">
                        <inertial mass="0.025" pos="0 0.004 0.03" diaginertia="2.4e-6 2.4e-6 1.0e-6"/>
                        <joint name="finger_joint2" class="finger"/>
                        <geom mesh="finger_0" material="off_white" class="panda/visual"/>
                        <geom mesh="finger_1" material="black" class="panda/visual"/>
                        <geom name="right_finger_pad" type="box" size="0.011 0.004 0.018" pos="0 0.004 0.044"
                              condim="4" friction="2.8 0.06 0.01" rgba="0.22 0.24 0.28 1"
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
    <position name="gripper_act" tendon="split" kp="2600" kv="65" ctrlrange="0 0.04" forcerange="-110 110"/>
  </actuator>

  <contact>
    <exclude body1="link0" body2="link1"/>
    <exclude body1="hand" body2="left_finger"/>
    <exclude body1="hand" body2="right_finger"/>
    <exclude body1="left_finger" body2="right_finger"/>
  </contact>
</mujoco>
"""


def build_panda_tabletop_spec(
    *,
    timestep: float = 0.001,
    joint_armature: float = 0.02,
    table_rgba: Sequence[float] = (0.83, 0.85, 0.88, 1.0),
    include_proxy_hand: bool = False,
) -> mujoco.MjSpec:
    """Create a clean Franka Panda + studio tabletop + dual/wrist camera ``MjSpec``."""
    spec = mujoco.MjSpec.from_string(
        _build_panda_base_xml(
            timestep=timestep,
            joint_armature=joint_armature,
            table_rgba=table_rgba,
        )
    )
    if include_proxy_hand:
        add_proxy_hand(spec)
    return spec


def add_hollow_stave_ring(
    body: Any,
    *,
    name_prefix: str,
    radius_mid: float,
    wall_half_thick: float,
    wall_height: float,
    z_base: float,
    n_staves: int,
    rgba: Sequence[float],
    friction: Sequence[float],
    flare_rad: float = 0.0,
) -> None:
    """Add a watertight ring of overlapping box staves onto ``body``."""
    chord_half = float(radius_mid) * math.tan(math.pi / max(int(n_staves), 4)) * 1.12
    hz = 0.5 * float(wall_height)
    cz = float(z_base) + hz
    for i in range(int(n_staves)):
        theta = 2.0 * math.pi * i / float(n_staves)
        px = float(radius_mid) * math.cos(theta)
        py = float(radius_mid) * math.sin(theta)
        c_t, s_t = math.cos(0.5 * theta), math.sin(0.5 * theta)
        c_f, s_f = math.cos(0.5 * float(flare_rad)), math.sin(0.5 * float(flare_rad))
        quat = [c_t * c_f, -s_t * s_f, c_t * s_f, s_t * c_f]
        body.add_geom(
            name=f"{name_prefix}_w{i}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[px, py, cz],
            quat=quat,
            size=[float(wall_half_thick), chord_half, hz],
            mass=0.0,
            friction=[float(v) for v in friction],
            condim=4,
            rgba=[float(v) for v in rgba],
            contype=1,
            conaffinity=1,
            solref=_SOLREF,
            solimp=_SOLIMP,
            group=1,
        )


def add_inverted_cup(
    spec: mujoco.MjSpec,
    name: str,
    pos_xy: Sequence[float],
    radius: float = 0.044,
    height: float = 0.075,
    rgba: Sequence[float] = (0.78, 0.36, 0.22, 1.0),
    *,
    mass_kg: float = 0.16,
    n_staves: int = 16,
    knob_width: float = 0.024,
    knob_height: float = 0.028,
) -> Any:
    """Add a watertight hollow open-bottom inverted cup with a top grasp knob.

    The bottom opening accepts a 3.2 cm target block comfortably while the top
    cap tapers cleanly onto a graspable knob for reliable 1 kHz ``lift_cover``.
    """
    r_outer = float(radius)
    h_cup = float(height)
    wall_half = 0.0028
    cap_thick = 0.005
    wall_h = max(0.030, h_cup - cap_thick)
    # Gentle inward flare narrows the upper cap to ~6.4 cm while keeping full 8.8 cm base span.
    flare_rad = -0.14
    r_mid_base = r_outer - wall_half
    r_mid_avg = r_mid_base + 0.5 * wall_h * math.sin(flare_rad)
    r_top_cap = max(0.028, r_outer + wall_h * math.sin(flare_rad))

    body = spec.worldbody.add_body(
        name=name,
        pos=[float(pos_xy[0]), float(pos_xy[1]), 0.0],
    )
    body.add_freejoint(name=f"{name}_free")
    body.mass = float(mass_kg)
    body.ipos = [0.0, 0.0, 0.44 * h_cup]
    ixx = max(float(mass_kg) * (0.5 * r_outer * r_outer + (1.0 / 12.0) * h_cup * h_cup), 2.4e-4)
    izz = max(float(mass_kg) * r_outer * r_outer, 2.8e-4)
    body.inertia = [ixx, ixx, izz]

    cup_rgba = [float(v) for v in rgba]
    cup_friction = [0.46, 0.03, 0.01]
    add_hollow_stave_ring(
        body,
        name_prefix=name,
        radius_mid=r_mid_avg,
        wall_half_thick=wall_half,
        wall_height=wall_h,
        z_base=0.0,
        n_staves=n_staves,
        rgba=cup_rgba,
        friction=cup_friction,
        flare_rad=flare_rad,
    )
    body.add_geom(
        name=f"{name}_cap",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, h_cup - 0.5 * cap_thick],
        size=[r_top_cap, 0.5 * cap_thick, 0.0],
        mass=0.0,
        friction=cup_friction,
        condim=4,
        rgba=cup_rgba,
        contype=1,
        conaffinity=1,
        solref=_SOLREF,
        solimp=_SOLIMP,
        group=1,
    )
    # Graspable top knob slightly darker terracotta with high friction for reliable pinch lift.
    knob_r = 0.5 * float(knob_width)
    knob_hz = 0.5 * float(knob_height)
    knob_rgba = [
        max(0.0, cup_rgba[0] - 0.08),
        max(0.0, cup_rgba[1] - 0.05),
        max(0.0, cup_rgba[2] - 0.03),
        cup_rgba[3],
    ]
    body.add_geom(
        name=f"{name}_knob",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, h_cup + knob_hz],
        size=[knob_r, knob_hz, 0.0],
        mass=0.0,
        friction=[2.2, 0.08, 0.015],
        condim=4,
        rgba=knob_rgba,
        contype=1,
        conaffinity=1,
        solref=_SOLREF,
        solimp=_SOLIMP,
        group=1,
    )
    body.add_site(
        name=f"{name}_knob_site",
        pos=[0.0, 0.0, h_cup + knob_hz],
        size=[0.005, 0.005, 0.005],
        rgba=[0.95, 0.25, 0.25, 0.35],
        group=4,
    )
    return body


def add_sliding_drawer(
    spec: mujoco.MjSpec,
    name: str,
    pos_xyz: Sequence[float],
    width: float = 0.14,
    depth: float = 0.15,
    height: float = 0.075,
    max_slide: float = 0.14,
    *,
    yaw_deg: float = 0.0,
    damping: float = 3.5,
    frictionloss: float = 2.0,
    tray_mass_kg: float = 0.45,
    rgba_cabinet: Sequence[float] = (0.36, 0.25, 0.17, 1.0),
    rgba_drawer: Sequence[float] = (0.56, 0.40, 0.27, 1.0),
    rgba_handle: Sequence[float] = (0.90, 0.72, 0.20, 1.0),
) -> Any:
    """Add an articulated sliding drawer cabinet opening along local ``-X`` with a brass handle."""
    w = float(width)
    d = float(depth)
    h = float(height)
    yaw_rad = math.radians(float(yaw_deg))
    cab = spec.worldbody.add_body(
        name=f"{name}_cabinet",
        pos=[float(pos_xyz[0]), float(pos_xyz[1]), float(pos_xyz[2])],
        quat=[math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)],
    )
    cab_rgba = [float(v) for v in rgba_cabinet]
    wall_t = 0.005
    # Recess outer cabinet walls slightly behind the drawer front panel so top-down
    # handle grasps have clean vertical finger clearance behind the protruding bar.
    cab_d = max(0.08, d - 0.016)
    cab_x_off = 0.5 * (d - cab_d)
    for gname, gpos, gsize in (
        (f"{name}_cab_back", [0.5 * d - 0.5 * wall_t, 0.0, 0.5 * h], [0.5 * wall_t, 0.5 * w, 0.5 * h]),
        (f"{name}_cab_left", [cab_x_off, 0.5 * w - 0.5 * wall_t, 0.5 * h], [0.5 * cab_d, 0.5 * wall_t, 0.5 * h]),
        (f"{name}_cab_right", [cab_x_off, -(0.5 * w - 0.5 * wall_t), 0.5 * h], [0.5 * cab_d, 0.5 * wall_t, 0.5 * h]),
        (f"{name}_cab_top", [cab_x_off, 0.0, h - 0.5 * wall_t], [0.5 * cab_d, 0.5 * w, 0.5 * wall_t]),
    ):
        cab.add_geom(
            name=gname,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=gpos,
            size=gsize,
            rgba=cab_rgba,
            contype=1,
            conaffinity=1,
            group=1,
        )

    tray = cab.add_body(name=f"{name}_tray", pos=[0.0, 0.0, 0.0])
    tray.add_joint(
        name=f"{name}_slide",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[-1.0, 0.0, 0.0],
        range=[0.0, float(max_slide)],
        damping=float(damping),
        frictionloss=float(frictionloss),
        armature=0.02,
    )
    tray.mass = float(tray_mass_kg)
    tray.ipos = [-0.01, 0.0, 0.42 * h]
    tray.inertia = [0.0012, 0.0012, 0.0018]

    tray_half_w = max(0.036, 0.5 * w - 0.009)
    tray_half_d = max(0.040, 0.5 * d - 0.010)
    tray_wall_h = max(0.032, h - 0.014)
    tray_rgba = [float(v) for v in rgba_drawer]
    for gname, gpos, gsize in (
        (f"{name}_bottom", [0.0, 0.0, 0.005], [tray_half_d, tray_half_w, 0.004]),
        (
            f"{name}_front",
            [-(tray_half_d - 0.004), 0.0, 0.5 * (h - 0.010)],
            [0.004, tray_half_w + 0.002, 0.5 * (h - 0.014)],
        ),
        (
            f"{name}_back",
            [tray_half_d - 0.004, 0.0, 0.5 * tray_wall_h],
            [0.004, tray_half_w, 0.5 * tray_wall_h - 0.002],
        ),
        (
            f"{name}_w_left",
            [0.0, tray_half_w - 0.004, 0.5 * tray_wall_h],
            [tray_half_d, 0.004, 0.5 * tray_wall_h - 0.002],
        ),
        (
            f"{name}_w_right",
            [0.0, -(tray_half_w - 0.004), 0.5 * tray_wall_h],
            [tray_half_d, 0.004, 0.5 * tray_wall_h - 0.002],
        ),
    ):
        tray.add_geom(
            name=gname,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=gpos,
            size=gsize,
            friction=[0.5, 0.02, 0.01],
            contype=1,
            conaffinity=1,
            rgba=tray_rgba,
            group=1,
        )

    # Protruding brass bar handle: <= 0.08 m wide, ~0.015 m thick, raised above table plane.
    handle_half_w = min(0.032, max(0.022, 0.21 * w))
    handle_half_t = 0.0075
    handle_half_h = 0.009
    handle_z = max(0.048, 0.68 * h)
    x_front_face = -tray_half_d
    x_bar = x_front_face - 0.036
    post_len_half = 0.5 * abs(x_bar - x_front_face)
    x_post = 0.5 * (x_bar + x_front_face)
    post_y = max(0.014, handle_half_w - 0.006)
    post_rgba = [0.52, 0.40, 0.16, 1.0]
    for s_tag, py in (("l", -post_y), ("r", post_y)):
        tray.add_geom(
            name=f"{name}_handle_post_{s_tag}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[x_post, py, handle_z],
            size=[post_len_half, 0.004, 0.0045],
            rgba=post_rgba,
            contype=1,
            conaffinity=1,
            group=1,
        )

    tray.add_geom(
        name=f"{name}_handle",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[x_bar, 0.0, handle_z],
        size=[handle_half_t, handle_half_w, handle_half_h],
        friction=[2.6, 0.08, 0.01],
        condim=4,
        rgba=[float(v) for v in rgba_handle],
        contype=1,
        conaffinity=1,
        solref=_SOLREF,
        solimp=_SOLIMP,
        group=1,
    )
    tray.add_site(
        name=f"{name}_handle_site",
        pos=[x_bar, 0.0, handle_z],
        size=[0.005, 0.005, 0.005],
        rgba=[0.95, 0.55, 0.15, 0.4],
        group=4,
    )
    tray.add_site(
        name=f"{name}_interior_site",
        pos=[0.0, 0.0, 0.012],
        size=[0.005, 0.005, 0.005],
        rgba=[0.15, 0.80, 0.85, 0.35],
        group=4,
    )
    spec.add_exclude(bodyname1=f"{name}_cabinet", bodyname2=f"{name}_tray")
    return cab


def add_sorting_bin(
    spec: mujoco.MjSpec,
    name: str,
    pos_xy: Sequence[float],
    size_xy: Sequence[float] = (0.14, 0.14),
    wall_h: float = 0.045,
    rgba: Sequence[float] = (0.82, 0.24, 0.20, 1.0),
) -> Any:
    """Add an open-top rectangular sorting tray/bin on the tabletop."""
    sx, sy = float(size_xy[0]), float(size_xy[1])
    hx, hy = 0.5 * sx, 0.5 * sy
    wh = float(wall_h)
    wall_half = 0.004
    base_half_z = 0.0025
    bin_rgba = [float(v) for v in rgba]
    friction = [0.55, 0.03, 0.01]

    body = spec.worldbody.add_body(
        name=name,
        pos=[float(pos_xy[0]), float(pos_xy[1]), 0.0],
    )
    body.add_geom(
        name=f"{name}_base",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, base_half_z],
        size=[hx, hy, base_half_z],
        friction=friction,
        condim=4,
        rgba=bin_rgba,
        contype=1,
        conaffinity=1,
        solref=_SOLREF,
        solimp=_SOLIMP,
        group=1,
    )
    wall_hz = 0.5 * max(0.012, wh - 2.0 * base_half_z)
    wall_cz = 2.0 * base_half_z + wall_hz
    for wname, wpos, wsize in (
        (f"{name}_front", [-(hx - wall_half), 0.0, wall_cz], [wall_half, hy, wall_hz]),
        (f"{name}_back", [hx - wall_half, 0.0, wall_cz], [wall_half, hy, wall_hz]),
        (f"{name}_left", [0.0, hy - wall_half, wall_cz], [hx - 2.0 * wall_half, wall_half, wall_hz]),
        (f"{name}_right", [0.0, -(hy - wall_half), wall_cz], [hx - 2.0 * wall_half, wall_half, wall_hz]),
    ):
        body.add_geom(
            name=wname,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=wpos,
            size=wsize,
            friction=friction,
            condim=4,
            rgba=bin_rgba,
            contype=1,
            conaffinity=1,
            solref=_SOLREF,
            solimp=_SOLIMP,
            group=1,
        )
    body.add_site(
        name=f"{name}_interior_site",
        pos=[0.0, 0.0, 2.0 * base_half_z + 0.004],
        size=[0.005, 0.005, 0.005],
        rgba=[0.15, 0.80, 0.85, 0.35],
        group=4,
    )
    return body


def add_proxy_hand(
    spec: mujoco.MjSpec,
    name: str = "proxy_hand",
    pos: Sequence[float] = (0.0, 0.0, -2.0),
    radius: float = 0.024,
    rgba: Sequence[float] = (0.92, 0.74, 0.58, 1.0),
) -> Any:
    """Add a non-colliding mocap proxy hand visible in demo phases and parkable off-screen."""
    body = spec.worldbody.add_body(
        name=name,
        pos=[float(pos[0]), float(pos[1]), float(pos[2])],
        mocap=True,
    )
    r = float(radius)
    body.add_geom(
        name=f"{name}_palm",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0.0, 0.0, 0.0],
        size=[r, 0.0, 0.0],
        rgba=[float(v) for v in rgba],
        contype=0,
        conaffinity=0,
        group=1,
    )
    body.add_geom(
        name=f"{name}_cuff",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 1.15 * r],
        size=[0.88 * r, 0.35 * r, 0.0],
        rgba=[0.24, 0.32, 0.44, 1.0],
        contype=0,
        conaffinity=0,
        group=1,
    )
    return body


class PandaTabletopEnvBase:
    """Shared compiled Franka Panda tabletop simulation environment.

    Satisfies the exact duck-typed contract expected by ``RealRobotSensorBoundary``.
    """

    HOME_Q = np.array([0.12, -0.36, 0.0, -2.26, 0.0, 1.90, 0.905], dtype=np.float64)
    CLEAR_Q = np.array([-0.55, -0.45, 0.0, -2.35, 0.0, 1.90, 0.905], dtype=np.float64)

    def __init__(
        self,
        spec: mujoco.MjSpec,
        *,
        initial_q: np.ndarray | None = None,
        settle_steps: int = 80,
    ) -> None:
        self.spec = spec
        self.model = spec.compile()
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
        self.dt = float(self.model.opt.timestep)

        self._arm_ix = np.ix_(self.arm_dof_adr, self.arm_dof_adr)
        self._m_full_buf = np.zeros((self.model.nv, self.model.nv), dtype=np.float64)
        self._jacp_buf = np.zeros((3, self.model.nv), dtype=np.float64)
        self._jacr_buf = np.zeros((3, self.model.nv), dtype=np.float64)
        self._rne_buf = np.zeros(self.model.nv, dtype=np.float64)
        self.reset(q_init=initial_q, settle_steps=settle_steps)

    def reset(self, q_init: np.ndarray | None = None, settle_steps: int = 80) -> None:
        """Reset simulation state, initialize arm joints, and settle contacts under gravity."""
        mujoco.mj_resetData(self.model, self.data)
        q0 = self.HOME_Q if q_init is None else np.asarray(q_init, dtype=np.float64)
        self.data.qpos[self.arm_qpos_adr] = q0
        self.data.qpos[self.finger_qpos_adr] = 0.04
        self.data.qvel[:] = 0.0
        self.data.ctrl[:7] = 0.0
        self.data.ctrl[7] = 0.04
        mujoco.mj_forward(self.model, self.data)
        self.hold_arm(q0, steps=int(settle_steps), gripper_half=0.04)

    def hold_arm(
        self,
        q_target: np.ndarray,
        steps: int = 1,
        *,
        gripper_half: float = 0.04,
    ) -> None:
        """Hold Panda arm at ``q_target`` with gravity-compensated PD while stepping physics."""
        q_des = np.asarray(q_target, dtype=np.float64)
        g_cmd = float(np.clip(gripper_half, 0.0, 0.04))
        for _ in range(max(0, int(steps))):
            _, _, _, _, _, h = self.compute_arm_dynamics(self.q, self.qdot)
            tau_hold = h + 140.0 * (q_des - self.q) - 24.0 * self.qdot
            self.data.ctrl[:7] = np.clip(tau_hold, -self.torque_limit, self.torque_limit)
            self.data.ctrl[7] = g_cmd
            mujoco.mj_step(self.model, self.data)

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

    @property
    def ee_rot(self) -> np.ndarray:
        return self.data.site_xmat[self.ee_site_id].reshape(3, 3).copy()

    def body_pos(self, name: str) -> np.ndarray:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            raise KeyError(f"Unknown body {name!r}")
        return self.data.xpos[bid].copy()

    def body_quat(self, name: str) -> np.ndarray:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            raise KeyError(f"Unknown body {name!r}")
        return self.data.xquat[bid].copy()

    def body_tilt_deg(self, name: str) -> float:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            raise KeyError(f"Unknown body {name!r}")
        R = self.data.xmat[bid].reshape(3, 3)
        return float(np.rad2deg(np.arccos(np.clip(R[2, 2], -1.0, 1.0))))

    def joint_qpos(self, name: str) -> float:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise KeyError(f"Unknown joint {name!r}")
        return float(self.data.qpos[int(self.model.jnt_qposadr[jid])])

    def set_freejoint_pose(
        self,
        joint_name: str,
        pos: Sequence[float],
        quat: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    ) -> None:
        """Set a freejoint body's world pose and zero its spatial velocity."""
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if jid < 0:
            raise KeyError(f"Unknown joint {joint_name!r}")
        qadr = int(self.model.jnt_qposadr[jid])
        dadr = int(self.model.jnt_dofadr[jid])
        self.data.qpos[qadr : qadr + 3] = [float(pos[0]), float(pos[1]), float(pos[2])]
        self.data.qpos[qadr + 3 : qadr + 7] = [float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])]
        self.data.qvel[dadr : dadr + 6] = 0.0

    def set_mocap_pose(
        self,
        body_name: str,
        pos: Sequence[float],
        quat: Sequence[float] | None = None,
    ) -> None:
        """Move a mocap body (such as ``proxy_hand``) to ``pos`` (and optional ``quat``)."""
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid < 0:
            raise KeyError(f"Unknown mocap body {body_name!r}")
        mid = int(self.model.body_mocapid[bid])
        if mid < 0:
            raise ValueError(f"Body {body_name!r} is not a mocap body")
        self.data.mocap_pos[mid] = np.asarray(pos, dtype=np.float64)
        if quat is not None:
            self.data.mocap_quat[mid] = np.asarray(quat, dtype=np.float64)

    def park_proxy_hand(self, body_name: str = "proxy_hand") -> None:
        """Park the mocap proxy hand out of camera view beneath the table plane."""
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid >= 0 and int(self.model.body_mocapid[bid]) >= 0:
            self.set_mocap_pose(body_name, (0.0, 0.0, -2.0))
            mujoco.mj_forward(self.model, self.data)

    def compute_arm_dynamics(self, q: np.ndarray, qdot: np.ndarray):
        """Compute Panda FK, Jacobians, inertia matrix ``M``, and bias torque ``h``."""
        self.dyn_data.qpos[self.arm_qpos_adr] = q
        self.dyn_data.qpos[self.finger_qpos_adr] = self.data.qpos[self.finger_qpos_adr]
        self.dyn_data.qvel[self.arm_dof_adr] = qdot
        mujoco.mj_kinematics(self.model, self.dyn_data)
        mujoco.mj_comPos(self.model, self.dyn_data)
        mujoco.mj_comVel(self.model, self.dyn_data)
        mujoco.mj_crb(self.model, self.dyn_data)
        if _MJ_FULLM_TAKES_DATA:
            mujoco.mj_fullM(self.model, self.dyn_data, self._m_full_buf)
        else:
            mujoco.mj_fullM(self.model, self._m_full_buf, self.dyn_data.qM)
        mujoco.mj_rne(self.model, self.dyn_data, 0, self._rne_buf)
        mujoco.mj_jacSite(self.model, self.dyn_data, self._jacp_buf, self._jacr_buf, self.ee_site_id)
        idx = self.arm_dof_adr
        return (
            self.dyn_data.site_xpos[self.ee_site_id].copy(),
            self.dyn_data.site_xmat[self.ee_site_id].reshape(3, 3).copy(),
            self._jacp_buf[:, idx].copy(),
            self._jacr_buf[:, idx].copy(),
            self._m_full_buf[self._arm_ix].copy(),
            self._rne_buf[idx].copy(),
        )

    def step(self, tau_arm: np.ndarray, gripper_half_target: float) -> dict[str, bool]:
        """Apply 7-DoF arm torques + parallel-jaw target and step MuJoCo physics."""
        self.data.ctrl[:7] = np.clip(np.asarray(tau_arm, dtype=np.float64), -self.torque_limit, self.torque_limit)
        self.data.ctrl[7] = float(np.clip(gripper_half_target, 0.0, 0.04))
        mujoco.mj_step(self.model, self.data)
        return {}

    def capture_rgbd(
        self,
        camera_name: str = "overhead_cam",
        width: int = 240,
        height: int = 180,
        u_crop: tuple[float, float] = (0.0, 1.0),
        v_crop: tuple[float, float] = (0.0, 1.0),
    ) -> RGBDFrameV2:
        """Render calibrated RGB-D + metric world point cloud via ``mj_multiRay``."""
        mujoco.mj_forward(self.model, self.data)
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if cam_id < 0:
            raise KeyError(f"Unknown camera {camera_name!r}")
        cam_pos = self.data.cam_xpos[cam_id].copy()
        cam_mat = self.data.cam_xmat[cam_id].reshape(3, 3).copy()
        fovy_deg = float(self.model.cam_fovy[cam_id])

        half_h_tan = math.tan(math.radians(fovy_deg) / 2.0)
        half_w_tan = half_h_tan * (float(width) / float(height))
        u_norm = np.linspace(u_crop[0], u_crop[1], width, dtype=np.float64)
        v_norm = np.linspace(v_crop[0], v_crop[1], height, dtype=np.float64)
        u_cam = (u_norm - 0.5) * 2.0 * half_w_tan
        v_cam = -(v_norm - 0.5) * 2.0 * half_h_tan
        uu, vv = np.meshgrid(u_cam, v_cam)
        dirs_cam = np.stack([uu, vv, -np.ones_like(uu)], axis=-1).reshape(-1, 3)
        dirs_cam /= np.linalg.norm(dirs_cam, axis=-1, keepdims=True)
        dirs_world = (dirs_cam @ cam_mat.T).astype(np.float64)

        n_rays = int(width) * int(height)
        geomid = np.full(n_rays, -1, dtype=np.int32)
        dist = np.full(n_rays, -1.0, dtype=np.float64)
        geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
        if _MJ_MULTIRAY_HAS_NORMAL:
            mujoco.mj_multiRay(
                self.model, self.data, cam_pos, dirs_world.ravel(), geomgroup, 1, -1, geomid, dist, None, n_rays, 4.0
            )
        else:
            mujoco.mj_multiRay(
                self.model, self.data, cam_pos, dirs_world.ravel(), geomgroup, 1, -1, geomid, dist, n_rays, 4.0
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
        shade = 0.74 + 0.26 * np.clip(np.sum(normals * light_dir[None, None, :], axis=-1), 0.0, 1.0)
        shade = np.clip(shade + 0.06 * np.clip(pts_img[:, :, 2] / 0.15, 0.0, 1.0), 0.65, 1.04)
        rgb_u8 = np.clip(
            np.round(np.where(valid_img[:, :, None], rgb_float * shade[:, :, None], 0.12) * 255.0),
            0,
            255,
        ).astype(np.uint8)
        return RGBDFrameV2(rgb_u8, depth_img, pts_img, valid_img, gid_img, cam_pos, cam_mat, fovy_deg, camera_name)

    def render_rgb(
        self,
        camera_name: str = "overhead_cam",
        width: int = 320,
        height: int = 240,
        u_crop: tuple[float, float] = (0.0, 1.0),
        v_crop: tuple[float, float] = (0.0, 1.0),
    ) -> np.ndarray:
        """Render an RGB uint8 image from ``camera_name``."""
        return self.capture_rgbd(
            camera_name=camera_name,
            width=width,
            height=height,
            u_crop=u_crop,
            v_crop=v_crop,
        ).rgb.copy()
