"""Standalone 6-DoF Articulated Kitchen & Physical Pouring 7-DoF Franka Panda Environment.

Features 100% real MuJoCo contact physics (ZERO fake welds, ZERO teleportation, ZERO F/T sensor):
  1. 7-DoF torque-controlled Franka Panda + official 2-finger parallel friction gripper
     (``condim=4``, Coulomb + torsional friction, smooth tendon actuation).
  2. Dual live cameras:
       - ``overhead_cam``: global tabletop RGB-D vantage.
       - ``wrist_cam``: hand-mounted eye-in-hand RGB-D camera looking straight between the jaws!
  3. Real hollow pourable ``blue_pitcher`` (12-stave circular wall + base disk, 0.22 kg)
     physically filled with **12 free rigid liquid beads** (``liquid_0..11``, 0.24 kg = 2.35 N
     total mobile liquid mass) that stay inside upright and physically pour out over the rim
     when tilted in SO(3) — producing a real measurable MIHC weight drop!
  4. Real hollow wide ``target_bowl`` (mocap-movable for live human disturbance tests!) that
     physically catches poured liquid beads inside its basin.
  5. Real articulated sliding ``drawer`` mounted inside a cabinet housing with a configurable
     (unknown-to-controller!) yaw angle ``drawer_yaw_deg`` and rail friction/damping, holding a
     free ``green_gem`` cube inside its compartment.
  6. Movable ``red_cube``, ``purple_can``, and fragile cyan ``glass_divider``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path

import mujoco
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PANDA_ASSET_DIR = Path(__file__).resolve().parent / "assets" / "franka_emika_panda" / "assets"

# MuJoCo 3.3.x vs 3.4+/3.17.x C-API compatibility flags (checked once at import, zero 1 kHz overhead)
_MJ_FULLM_TAKES_DATA = "d: mujoco" in (getattr(mujoco.mj_fullM, "__doc__", "") or "")
_MJ_MULTIRAY_HAS_NORMAL = "normal:" in (getattr(mujoco.mj_multiRay, "__doc__", "") or "")


@dataclass(frozen=True)
class RGBDFrameV2:
    """Calibrated RGB-D + metric world-space 3D point cloud from any MuJoCo camera."""

    rgb: np.ndarray           # (H, W, 3) uint8
    depth: np.ndarray         # (H, W) float64 meters along ray
    points_world: np.ndarray  # (H, W, 3) float64 metric world XYZ
    valid_mask: np.ndarray    # (H, W) bool
    geom_ids: np.ndarray      # (H, W) int32
    cam_pos: np.ndarray       # (3,)
    cam_mat: np.ndarray       # (3, 3)
    fovy_deg: float
    camera_name: str


@dataclass(frozen=True)
class SE3KitchenConfig:
    """Configurable 6-DoF articulated kitchen & pouring MuJoCo workcell."""

    # Pitcher + real physical liquid spheres
    pitcher_pos: tuple[float, float] = (0.45, -0.20)
    pitcher_empty_mass: float = 0.22
    n_liquid_beads: int = 12
    bead_mass: float = 0.020              # 12 * 0.020 = 0.24 kg (2.35 N liquid!)
    bead_radius: float = 0.0070

    # Hollow catching bowl (mocap so human disturbance tests can slide it live!)
    bowl_pos: tuple[float, float] = (0.58, 0.16)
    bowl_radius: float = 0.068
    bowl_height: float = 0.048

    # Articulated sliding drawer (cabinet center + unknown slide yaw + rail damping/friction)
    drawer_pos: tuple[float, float] = (0.33, 0.27)
    drawer_yaw_deg: float = 0.0           # 0 deg => opens straight along -Y; +18 deg => OOD rotated!
    drawer_frictionloss: float = 2.5      # N slide resistance (increase for OOD sticky rail)
    drawer_damping: float = 4.0           # N*s/m rail damping
    drawer_mass: float = 0.45
    drawer_max_slide: float = 0.16

    # Tabletop objects & fragile glass barrier
    red_cube_pos: tuple[float, float] = (0.36, -0.10)
    red_cube_mass: float = 0.34
    purple_can_pos: tuple[float, float] = (0.57, -0.17)
    purple_can_mass: float = 0.38
    divider_center: tuple[float, float, float] = (0.51, -0.03, 0.055)
    divider_half: tuple[float, float, float] = (0.058, 0.010, 0.055)

    timestep: float = 0.001
    joint_armature: float = 0.02


def _hollow_cylinder_staves_xml(
    prefix: str,
    *,
    radius_mid: float,
    wall_half_thick: float,
    wall_height: float,
    z_base: float,
    n_staves: int,
    rgba: tuple[float, float, float, float],
    friction: str,
    contype: int = 1,
    conaffinity: int = 1,
) -> str:
    """Build a watertight hollow cylindrical wall out of overlapping convex box staves."""
    r, g, b, a = rgba
    chord_half = radius_mid * math.tan(math.pi / n_staves) * 1.12
    hz = 0.5 * wall_height
    cz = z_base + hz
    lines: list[str] = []
    for i in range(n_staves):
        theta = 2.0 * math.pi * i / n_staves
        px = radius_mid * math.cos(theta)
        py = radius_mid * math.sin(theta)
        qw = math.cos(0.5 * theta)
        qz = math.sin(0.5 * theta)
        lines.append(
            f'      <geom name="{prefix}_w{i}" type="box" pos="{px:.5f} {py:.5f} {cz:.5f}" '
            f'quat="{qw:.5f} 0 0 {qz:.5f}" size="{wall_half_thick:.5f} {chord_half:.5f} {hz:.5f}" '
            f'mass="0" friction="{friction}" condim="4" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}" '
            f'contype="{contype}" conaffinity="{conaffinity}" '
            f'solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>'
        )
    return "\n".join(lines)


def build_se3_kitchen_xml(config: SE3KitchenConfig) -> str:
    """Generate complete standalone 7-DoF Panda + Wrist-Cam + Articulated Drawer + Hollow Pouring MJCF."""
    meshdir = str(_PANDA_ASSET_DIR.resolve())

    # 1. Hollow blue pitcher (r_inner=21.5mm, r_outer=27.5mm, h=76mm, open top for pouring!)
    px0, py0 = config.pitcher_pos
    pitcher_staves = _hollow_cylinder_staves_xml(
        "blue_pitcher",
        radius_mid=0.0245,
        wall_half_thick=0.0030,
        wall_height=0.070,
        z_base=0.006,
        n_staves=12,
        rgba=(0.10, 0.42, 0.94, 1.0),
        friction="0.58 0.06 0.01",
    )
    # Pitcher inertial centered slightly low for upright stability
    pm = config.pitcher_empty_mass
    p_ixx = max(pm * (0.5 * 0.025**2 + (1.0 / 12.0) * 0.076**2), 2e-4)
    p_izz = max(pm * (0.025**2), 1.5e-4)

    # 2. 12 physical free liquid spheres neatly layered inside the hollow pitcher cavity!
    bead_xml_list: list[str] = []
    br = config.bead_radius
    bm = config.bead_mass
    b_inert = max(0.4 * bm * br * br, 2e-6)
    offsets_4 = ((-0.0082, -0.0082), (0.0082, -0.0082), (-0.0082, 0.0082), (0.0082, 0.0082))
    for k in range(config.n_liquid_beads):
        layer = k // 4
        slot = k % 4
        # Slight angular twist per layer so spheres pack cleanly with zero initial penetration
        ang = 0.35 * layer
        ox_raw, oy_raw = offsets_4[slot]
        ox = ox_raw * math.cos(ang) - oy_raw * math.sin(ang)
        oy = ox_raw * math.sin(ang) + oy_raw * math.cos(ang)
        bz = 0.0145 + layer * (2.0 * br + 0.0012)
        bead_xml_list.append(
            f'    <body name="liquid_{k}" pos="{px0 + ox:.5f} {py0 + oy:.5f} {bz:.5f}">\n'
            f'      <freejoint name="liquid_{k}_free"/>\n'
            f'      <inertial pos="0 0 0" mass="{bm:.5f}" diaginertia="{b_inert:.7f} {b_inert:.7f} {b_inert:.7f}"/>\n'
            f'      <geom name="liquid_{k}_geom" type="sphere" size="{br:.5f}" '
            f'friction="0.05 0.004 0.001" condim="3" rgba="0.30 0.16 0.07 1.0" '
            f'contype="1" conaffinity="1" solref="0.006 1.0" solimp="0.93 0.98 0.001" group="1"/>\n'
            f'    </body>'
        )

    # 3. Hollow wide ceramic target bowl (mocap so human disturbance tests can move it mid-flight!)
    bx0, by0 = config.bowl_pos
    bowl_staves = _hollow_cylinder_staves_xml(
        "target_bowl",
        radius_mid=config.bowl_radius - 0.004,
        wall_half_thick=0.004,
        wall_height=config.bowl_height - 0.005,
        z_base=0.005,
        n_staves=16,
        rgba=(0.94, 0.80, 0.16, 1.0),
        friction="0.40 0.02 0.01",
    )

    # 4. Real articulated sliding kitchen drawer (rotatable by unknown drawer_yaw_deg!)
    dx0, dy0 = config.drawer_pos
    dyaw = math.radians(config.drawer_yaw_deg)
    dqw = math.cos(0.5 * dyaw)
    dqz = math.sin(0.5 * dyaw)
    # In cabinet local frame: drawer slides along local (0, -1, 0) from 0 (closed) to drawer_max_slide (open).
    # Cabinet walls enclose back (+Y), left (-X), right (+X), and a top lip (z=0.092), leaving front (-Y) open.
    # Drawer box local center sits at (0, 0, 0.032) when closed, front panel at y = -0.056,
    # handle bar protrudes at y = -0.080, z = 0.054 (width along X = 0.056m, thickness along Y = 0.010m).
    # Green gem cube sits inside drawer tray at local (0, 0.005, 0.030).
    gem_local = np.array([0.0, 0.005, 0.032], dtype=np.float64)
    rot_d = np.array([[math.cos(dyaw), -math.sin(dyaw)], [math.sin(dyaw), math.cos(dyaw)]])
    gem_world_xy = np.array([dx0, dy0]) + rot_d @ gem_local[:2]

    rx0, ry0 = config.red_cube_pos
    cx0, cy0 = config.purple_can_pos
    gx, gy, gz = config.divider_center
    ghx, ghy, ghz = config.divider_half

    return f"""<mujoco model="vmfl_v2_se3_kitchen">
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
    <light pos="0.48 0.0 1.8" dir="0 0 -1" directional="true"/>
    <geom name="table_top" type="plane" pos="0.50 0.0 0.0" size="1.5 1.5 0.05"
          rgba="0.83 0.85 0.88 1" friction="0.55 0.03 0.01" condim="4"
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
                      <!-- Live Eye-in-Hand Wrist RGB-D Camera looking straight down between fingers (+Z) -->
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

    <!-- Hollow Blue Coffee Pitcher (real hollow cavity holding 12 physical coffee beads!) -->
    <body name="blue_pitcher" pos="{px0:.4f} {py0:.4f} 0.0005">
      <freejoint name="blue_pitcher_free"/>
      <inertial pos="0 0 0.028" mass="{pm:.4f}" diaginertia="{p_ixx:.6f} {p_ixx:.6f} {p_izz:.6f}"/>
      <geom name="blue_pitcher_base" type="cylinder" pos="0 0 0.004" size="0.027 0.004"
            mass="0" friction="0.58 0.06 0.01" condim="4" rgba="0.08 0.36 0.88 1.0"
            contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
{pitcher_staves}
    </body>

    <!-- 12 Free Physical Coffee Spheres inside Blue Pitcher -->
{chr(10).join(bead_xml_list)}

    <!-- Hollow Ceramic Target Bowl (mocap for live human disturbance tests!) -->
    <body name="target_bowl" mocap="true" pos="{bx0:.4f} {by0:.4f} 0.0">
      <geom name="target_bowl_base" type="cylinder" pos="0 0 0.003" size="{config.bowl_radius:.4f} 0.003"
            friction="0.45 0.03 0.01" condim="4" rgba="0.94 0.80 0.16 1.0"
            contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
{bowl_staves}
    </body>

    <!-- Real Articulated Sliding Kitchen Drawer (unknown yaw & rail friction!) -->
    <body name="drawer_cabinet" pos="{dx0:.4f} {dy0:.4f} 0.0" quat="{dqw:.5f} 0 0 {dqz:.5f}">
      <!-- Outer wooden cabinet shell (back, left, right, top overhang) -->
      <geom name="cab_back" type="box" pos="0 0.072 0.048" size="0.080 0.006 0.048"
            rgba="0.52 0.36 0.22 1.0" contype="1" conaffinity="1" group="1"/>
      <geom name="cab_left" type="box" pos="-0.076 0.006 0.048" size="0.006 0.066 0.048"
            rgba="0.52 0.36 0.22 1.0" contype="1" conaffinity="1" group="1"/>
      <geom name="cab_right" type="box" pos="0.076 0.006 0.048" size="0.006 0.066 0.048"
            rgba="0.52 0.36 0.22 1.0" contype="1" conaffinity="1" group="1"/>
      <geom name="cab_top" type="box" pos="0 0.011 0.094" size="0.082 0.065 0.005"
            rgba="0.46 0.31 0.18 1.0" contype="1" conaffinity="1" group="1"/>

      <!-- Sliding drawer carriage (inner cavity 118mm x 108mm, ceiling clearance 79mm -> single cube fits, stacked cubes JAM!) -->
      <body name="drawer_box" pos="0 0 0">
        <joint name="drawer_slide" type="slide" axis="0 -1 0" range="0 {config.drawer_max_slide:.4f}"
               damping="{config.drawer_damping:.3f}" frictionloss="{config.drawer_frictionloss:.3f}" armature="0.02"/>
        <inertial pos="0 -0.01 0.032" mass="{config.drawer_mass:.4f}" diaginertia="0.0012 0.0012 0.0018"/>
        <!-- Drawer bottom & 4 walls -->
        <geom name="drawer_bottom" type="box" pos="0 0.002 0.006" size="0.064 0.058 0.004"
              rgba="0.72 0.56 0.38 1.0" friction="0.5 0.02 0.01" contype="1" conaffinity="1" group="1"/>
        <geom name="drawer_front" type="box" pos="0 -0.058 0.044" size="0.068 0.005 0.042"
              rgba="0.68 0.50 0.32 1.0" contype="1" conaffinity="1" group="1"/>
        <geom name="drawer_back" type="box" pos="0 0.058 0.030" size="0.064 0.004 0.026"
              rgba="0.72 0.56 0.38 1.0" contype="1" conaffinity="1" group="1"/>
        <geom name="drawer_w_left" type="box" pos="-0.063 0.0 0.030" size="0.004 0.058 0.026"
              rgba="0.72 0.56 0.38 1.0" contype="1" conaffinity="1" group="1"/>
        <geom name="drawer_w_right" type="box" pos="0.063 0.0 0.030" size="0.004 0.058 0.026"
              rgba="0.72 0.56 0.38 1.0" contype="1" conaffinity="1" group="1"/>
        <!-- Bright orange graspable horizontal handle bar protruding cleanly for 2-finger grasp -->
        <geom name="drawer_handle_post_l" type="box" pos="-0.022 -0.076 0.056" size="0.004 0.016 0.005"
              rgba="0.96 0.48 0.08 1.0" contype="1" conaffinity="1" group="1"/>
        <geom name="drawer_handle_post_r" type="box" pos="0.022 -0.076 0.056" size="0.004 0.016 0.005"
              rgba="0.96 0.48 0.08 1.0" contype="1" conaffinity="1" group="1"/>
        <geom name="drawer_handle" type="box" pos="0 -0.094 0.056" size="0.028 0.009 0.010"
              friction="2.6 0.08 0.01" condim="4" rgba="0.98 0.46 0.06 1.0"
              contype="1" conaffinity="1" solref="0.005 1.0" solimp="0.95 0.99 0.001" group="1"/>
        <site name="drawer_handle_site" pos="0 -0.094 0.056" size="0.005" rgba="1 0.5 0 0.4"/>
        <site name="drawer_interior_site" pos="0 0.0 0.012" size="0.005" rgba="0.2 1 0.2 0.4"/>
      </body>
    </body>

    <!-- Free Green Block (44mm) hiding inside the closed drawer compartment! -->
    <body name="green_gem" pos="{gem_world_xy[0]:.4f} {gem_world_xy[1]:.4f} 0.034">
      <freejoint name="green_gem_free"/>
      <inertial pos="0 0 0" mass="0.25" diaginertia="0.00014 0.00014 0.00014"/>
      <geom name="green_gem_geom" type="box" size="0.022 0.022 0.022"
            friction="0.55 0.04 0.01" condim="4" rgba="0.14 0.82 0.26 1.0"
            contype="1" conaffinity="1" solref="0.006 1.0" solimp="0.95 0.99 0.001" group="1"/>
    </body>

    <!-- Tabletop Red Cube (for pick/place/drawer-insertion) -->
    <body name="red_cube" pos="{rx0:.4f} {ry0:.4f} 0.024">
      <freejoint name="red_cube_free"/>
      <inertial pos="0 0 0" mass="{config.red_cube_mass:.4f}" diaginertia="0.00016 0.00016 0.00016"/>
      <geom name="red_cube_geom" type="box" size="0.024 0.024 0.024"
            friction="0.52 0.05 0.01" condim="4" rgba="0.90 0.14 0.14 1.0"
            contype="1" conaffinity="1" solref="0.006 1.0" solimp="0.95 0.99 0.001" group="1"/>
    </body>

    <!-- Tabletop Purple Spice Can (upright cylinder) -->
    <body name="purple_can" pos="{cx0:.4f} {cy0:.4f} 0.034">
      <freejoint name="purple_can_free"/>
      <inertial pos="0 0 -0.003" mass="{config.purple_can_mass:.4f}" diaginertia="0.00022 0.00022 0.00012"/>
      <geom name="purple_can_geom" type="cylinder" size="0.022 0.034"
            friction="0.52 0.05 0.01" condim="4" rgba="0.62 0.18 0.88 1.0"
            contype="1" conaffinity="1" solref="0.006 1.0" solimp="0.95 0.99 0.001" group="1"/>
    </body>

    <!-- Serving Mat (flat tabletop coaster on front-left for pitcher/object dropoff) -->
    <geom name="dark_coaster_geom" type="box" pos="0.34 -0.22 0.0008" size="0.050 0.050 0.0008"
          rgba="0.22 0.25 0.32 1.0" contype="0" conaffinity="0" group="1"/>

    <!-- Fragile Cyan Glass Divider separating pickup & pouring sides -->
    <body name="glass_divider_body" mocap="true" pos="{gx:.4f} {gy:.4f} {gz:.4f}">
      <geom name="glass_divider" type="box" pos="0 0 0" size="{ghx:.4f} {ghy:.4f} {ghz:.4f}"
            rgba="0.08 0.84 0.90 1.0" contype="1" conaffinity="3" group="1"/>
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
    <exclude body1="drawer_cabinet" body2="drawer_box"/>
  </contact>
</mujoco>
"""


class SE3KitchenEnv:
    """Standalone 7-DoF Franka Panda + Wrist-Cam + Articulated Drawer + Physical Pouring Env."""

    HOME_Q = np.array([0.12, -0.36, 0.0, -2.26, 0.0, 1.90, 0.905], dtype=np.float64)

    def __init__(self, config: SE3KitchenConfig | None = None) -> None:
        self.config = config or SE3KitchenConfig()
        self.xml = build_se3_kitchen_xml(self.config)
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
        self.drawer_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "drawer_slide")
        self.drawer_qpos_adr = int(self.model.jnt_qposadr[self.drawer_jnt_id])
        self.drawer_handle_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "drawer_handle_site")
        self.drawer_interior_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "drawer_interior_site")

        self.q_min = self.model.jnt_range[self.arm_joint_ids, 0].copy()
        self.q_max = self.model.jnt_range[self.arm_joint_ids, 1].copy()
        self.torque_limit = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0], dtype=np.float64)
        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_tip")
        self.arm_geom_ids = self._collect_arm_geom_ids()
        self.divider_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "glass_divider")

        self.pitcher_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "blue_pitcher")
        self.pitcher_geom_ids = self._collect_body_geom_ids("blue_pitcher")
        self.bowl_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target_bowl")
        self.bowl_mocap_id = int(self.model.body_mocapid[self.bowl_body_id])
        self.red_cube_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "red_cube")
        self.purple_can_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "purple_can")
        self.green_gem_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "green_gem")
        self.liquid_body_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"liquid_{k}")
            for k in range(self.config.n_liquid_beads)
        ]

        self.dt = float(self.model.opt.timestep)
        self.check_divider_contacts: bool = True
        self._arm_ix = np.ix_(self.arm_dof_adr, self.arm_dof_adr)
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

    def _collect_body_geom_ids(self, body_name: str) -> set[int]:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        return {gid for gid in range(self.model.ngeom) if int(self.model.geom_bodyid[gid]) == bid}

    def reset(self, q_init: np.ndarray | None = None, settle_steps: int = 80) -> None:
        mujoco.mj_resetData(self.model, self.data)
        q0 = self.HOME_Q if q_init is None else np.asarray(q_init, dtype=np.float64)
        self.data.qpos[self.arm_qpos_adr] = q0
        self.data.qpos[self.finger_qpos_adr] = 0.04
        self.data.qvel[:] = 0.0
        self.data.ctrl[:7] = 0.0
        self.data.ctrl[7] = 0.04
        mujoco.mj_forward(self.model, self.data)
        # Let liquid beads settle naturally on pitcher bottom under gravity while holding arm at HOME_Q
        for _ in range(settle_steps):
            _, _, _, _, _, h = self.compute_arm_dynamics(self.q, self.qdot)
            tau_hold = h + 140.0 * (q0 - self.q) - 24.0 * self.qdot
            self.data.ctrl[:7] = np.clip(tau_hold, -self.torque_limit, self.torque_limit)
            self.data.ctrl[7] = 0.04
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

    @property
    def drawer_open_m(self) -> float:
        return float(self.data.qpos[self.drawer_qpos_adr])

    @property
    def drawer_handle_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.drawer_handle_site_id].copy()

    @property
    def drawer_interior_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.drawer_interior_site_id].copy()

    @property
    def bowl_pos(self) -> np.ndarray:
        return self.data.xpos[self.bowl_body_id].copy()

    def move_bowl_human_disturbance(self, new_xy: tuple[float, float]) -> None:
        """Simulate a human sliding the target bowl mid-flight!"""
        self.data.mocap_pos[self.bowl_mocap_id] = np.array([new_xy[0], new_xy[1], 0.0], dtype=np.float64)
        mujoco.mj_forward(self.model, self.data)

    def body_pos(self, name: str) -> np.ndarray:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        return self.data.xpos[bid].copy()

    def body_tilt_deg(self, name: str) -> float:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        R = self.data.xmat[bid].reshape(3, 3)
        return float(np.rad2deg(np.arccos(np.clip(R[2, 2], -1.0, 1.0))))

    def count_liquid_states(self) -> dict[str, int]:
        """Count physical coffee beads currently inside pitcher, inside target bowl, or spilled."""
        p_pos = self.data.xpos[self.pitcher_body_id]
        p_rot = self.data.xmat[self.pitcher_body_id].reshape(3, 3)
        b_pos = self.bowl_pos
        in_pitcher = 0
        in_bowl = 0
        spilled = 0
        for bid in self.liquid_body_ids:
            pos = self.data.xpos[bid]
            # Check in pitcher local frame
            loc_p = p_rot.T @ (pos - p_pos)
            if math.hypot(loc_p[0], loc_p[1]) < 0.025 and 0.002 <= loc_p[2] <= 0.080:
                in_pitcher += 1
            elif math.hypot(pos[0] - b_pos[0], pos[1] - b_pos[1]) < (self.config.bowl_radius - 0.004) and 0.002 <= pos[2] <= (self.config.bowl_height + 0.025):
                in_bowl += 1
            else:
                spilled += 1
        return {"in_pitcher": in_pitcher, "in_bowl": in_bowl, "spilled": spilled, "total": len(self.liquid_body_ids)}

    check_divider_contacts: bool = True

    def compute_arm_dynamics(self, q: np.ndarray, qdot: np.ndarray):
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
        arm_ix = getattr(self, "_arm_ix", None)
        if arm_ix is None:
            arm_ix = np.ix_(idx, idx)
            self._arm_ix = arm_ix
        return (
            self.dyn_data.site_xpos[self.ee_site_id].copy(),
            self.dyn_data.site_xmat[self.ee_site_id].reshape(3, 3).copy(),
            self._jacp_buf[:, idx].copy(),
            self._jacr_buf[:, idx].copy(),
            self._m_full_buf[arm_ix].copy(),
            self._rne_buf[idx].copy(),
        )

    def step(self, tau_arm: np.ndarray, gripper_half_target: float) -> dict[str, bool]:
        self.data.ctrl[:7] = np.clip(np.asarray(tau_arm, dtype=np.float64), -self.torque_limit, self.torque_limit)
        self.data.ctrl[7] = float(np.clip(gripper_half_target, 0.0, 0.04))
        mujoco.mj_step(self.model, self.data)
        if not self.check_divider_contacts:
            return {"arm_hit_divider": False, "pitcher_hit_divider": False}

        arm_hit = False
        pitcher_hit = False
        for ci in range(self.data.ncon):
            g1, g2 = int(self.data.contact[ci].geom1), int(self.data.contact[ci].geom2)
            if (g1 in self.arm_geom_ids and g2 == self.divider_geom_id) or (g2 in self.arm_geom_ids and g1 == self.divider_geom_id):
                arm_hit = True
            if (g1 in self.pitcher_geom_ids and g2 == self.divider_geom_id) or (g2 in self.pitcher_geom_ids and g1 == self.divider_geom_id):
                pitcher_hit = True
        return {"arm_hit_divider": arm_hit, "pitcher_hit_divider": pitcher_hit}

    def capture_rgbd(
        self,
        camera_name: str = "overhead_cam",
        width: int = 240,
        height: int = 180,
        u_crop: tuple[float, float] = (0.0, 1.0),
        v_crop: tuple[float, float] = (0.0, 1.0),
    ) -> RGBDFrameV2:
        """Render exact calibrated RGB-D + metric world XYZ from ``overhead_cam`` or ``wrist_cam``."""
        mujoco.mj_forward(self.model, self.data)
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        cam_pos = self.data.cam_xpos[cam_id].copy()
        cam_mat = self.data.cam_xmat[cam_id].reshape(3, 3).copy()
        fovy_deg = float(self.model.cam_fovy[cam_id])

        half_h_tan = math.tan(math.radians(fovy_deg) / 2.0)
        full_aspect = float(width) / float(height)
        half_w_tan = half_h_tan * full_aspect

        u_norm = np.linspace(u_crop[0], u_crop[1], width, dtype=np.float64)
        v_norm = np.linspace(v_crop[0], v_crop[1], height, dtype=np.float64)
        u_cam = (u_norm - 0.5) * 2.0 * half_w_tan
        v_cam = -(v_norm - 0.5) * 2.0 * half_h_tan
        uu, vv = np.meshgrid(u_cam, v_cam)
        dirs_cam = np.stack([uu, vv, -np.ones_like(uu)], axis=-1).reshape(-1, 3)
        dirs_cam /= np.linalg.norm(dirs_cam, axis=-1, keepdims=True)
        dirs_world = (dirs_cam @ cam_mat.T).astype(np.float64)

        n_rays = width * height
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
        shade = 0.58 + 0.42 * np.clip(np.sum(normals * light_dir[None, None, :], axis=-1), 0.0, 1.0)
        shade = np.clip(shade + 0.08 * np.clip(pts_img[:, :, 2] / 0.15, 0.0, 1.0), 0.45, 1.05)
        rgb_u8 = np.clip(
            np.round(np.where(valid_img[:, :, None], rgb_float * shade[:, :, None], 0.12) * 255.0),
            0,
            255,
        ).astype(np.uint8)
        return RGBDFrameV2(rgb_u8, depth_img, pts_img, valid_img, gid_img, cam_pos, cam_mat, fovy_deg, camera_name)
