"""Programmatic MuJoCo MjSpec Object Zoo & Sim-to-Real Workcell (Zero Extra XML Files).

Every stress-test object is constructed strictly via Python ``mujoco.MjSpec`` primitives
so no standalone XML asset files are needed under ``assets/``:
  1. ``tall_glass``          — 3 mm thin-wall hollow tumbler, low friction (mu=0.25), translucent glass
  2. ``mug_with_handle``     — hollow ceramic cup + open 3-segment protruding C-handle loop
  3. ``stackable_bowls``     — nested pair of composite hollow bowls (1.5 cm gap) testing mask split
  4. ``heavy_vs_hollow_box`` — visually identical 8x8x12 cm box at 0.15 kg or 1.80 kg
  5. ``blocked_drawer``      — high-damping articulated drawer with internal stop block at 40% travel
  6. ``soft_cloth``          — articulated deformable 3x4 compliant cloth/pouch sheet (CPU raycast safe)

Crucially, ``Sim2RealWorkcellEnv`` maintains BOTH:
  - an UNPERTURBED ``nominal_model`` / ``nominal_data`` matching the nominal Franka Panda URDF
    for ``RealRobotSensorBoundary.compute_nominal_arm_dynamics`` (zero physics cheating!), and
  - a live plant ``model`` / ``data`` where dynamics mismatches, latency, and disturbances act.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any, Callable, Sequence

import mujoco
import numpy as np

from sim2real.disturbances import DisturbanceManager
from sim2real.physics_mismatch import ActuatorDelayBuffer, PhysicsMismatchConfig, PhysicsMismatchReport, apply_physics_mismatch
from sim2real.sensor_noise import SensorNoiseConfig, apply_extrinsic_drift, apply_rgbd_sensor_noise
from vmfl_v2.kitchen_env import (
    _MJ_FULLM_TAKES_DATA,
    _MJ_MULTIRAY_HAS_NORMAL,
    RGBDFrameV2,
    SE3KitchenConfig,
    SE3KitchenEnv,
    build_se3_kitchen_xml,
)

OBJECT_CATEGORIES: tuple[str, ...] = (
    "tall_glass",
    "mug_with_handle",
    "stackable_bowls",
    "heavy_vs_hollow_box",
    "blocked_drawer",
    "soft_cloth",
)

_SOLREF = [0.005, 1.0]
_SOLIMP = [0.95, 0.99, 0.001, 0.5, 2.0]


@dataclass(frozen=True)
class ZooPlacement:
    """Placement and per-instance parameters for one programmatic zoo object."""

    category: str
    prefix: str
    pos: tuple[float, float, float]
    yaw_deg: float = 0.0
    params: dict[str, Any] = field(default_factory=dict)


def _add_hollow_stave_ring(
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
    """Add watertight hollow cylindrical/conical wall staves with explicit condim=4 friction."""
    chord_half = radius_mid * math.tan(math.pi / n_staves) * 1.12
    hz = 0.5 * wall_height
    cz = z_base + hz
    for i in range(n_staves):
        theta = 2.0 * math.pi * i / n_staves
        px = radius_mid * math.cos(theta)
        py = radius_mid * math.sin(theta)
        # Rotate z=theta, then tilt outward around local Y by flare_rad if conical
        c_t, s_t = math.cos(0.5 * theta), math.sin(0.5 * theta)
        c_f, s_f = math.cos(0.5 * flare_rad), math.sin(0.5 * flare_rad)
        qw = c_t * c_f
        qx = -s_t * s_f
        qy = c_t * s_f
        qz = s_t * c_f
        body.add_geom(
            name=f"{name_prefix}_w{i}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[px, py, cz],
            quat=[qw, qx, qy, qz],
            size=[wall_half_thick, chord_half, hz],
            mass=0.0,
            friction=list(friction),
            condim=4,
            rgba=list(rgba),
            contype=1,
            conaffinity=1,
            solref=_SOLREF,
            solimp=_SOLIMP,
            group=1,
        )


def build_base_panda_spec(*, timestep: float = 0.001, joint_armature: float = 0.02) -> mujoco.MjSpec:
    """Build clean Franka Panda + Table + Dual-Camera ``MjSpec`` reusing existing meshes."""
    xml = build_se3_kitchen_xml(
        SE3KitchenConfig(n_liquid_beads=0, timestep=timestep, joint_armature=joint_armature)
    )
    spec = mujoco.MjSpec.from_string(xml)
    kitchen_bodies = {
        "blue_pitcher",
        "target_bowl",
        "drawer_cabinet",
        "green_gem",
        "red_cube",
        "purple_can",
        "glass_divider_body",
    }
    for body in list(spec.bodies):
        if body.name in kitchen_bodies:
            spec.delete(body)
    for geom in list(spec.geoms):
        if geom.name == "dark_coaster_geom":
            spec.delete(geom)
    for excl in list(spec.excludes):
        if excl.bodyname1 == "drawer_cabinet" or excl.bodyname2 == "drawer_cabinet":
            spec.delete(excl)
    return spec


def build_tall_glass_spec(
    *,
    radius_mid: float = 0.030,
    wall_thick_m: float = 0.003,
    height_m: float = 0.135,
    mass_kg: float = 0.26,
    sliding_mu: float = 0.25,
) -> mujoco.MjSpec:
    """Programmatic thin-wall translucent tumbler (low sliding friction mu=0.25)."""
    spec = mujoco.MjSpec()
    spec.modelname = "tall_glass"
    body = spec.worldbody.add_body(name="glass")
    body.add_freejoint(name="free")
    body.mass = float(mass_kg)
    body.ipos = [0.0, 0.0, 0.42 * height_m]
    body.inertia = [3.6e-4, 3.6e-4, 1.4e-4]

    rgba = [0.36, 0.86, 0.96, 0.52]
    friction = [float(sliding_mu), 0.015, 0.005]
    body.add_geom(
        name="base",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 0.0035],
        size=[radius_mid + 0.5 * wall_thick_m, 0.0035, 0.0],
        mass=0.0,
        friction=friction,
        condim=4,
        rgba=rgba,
        contype=1,
        conaffinity=1,
        solref=_SOLREF,
        solimp=_SOLIMP,
        group=1,
    )
    _add_hollow_stave_ring(
        body,
        name_prefix="glass",
        radius_mid=radius_mid,
        wall_half_thick=0.5 * wall_thick_m,
        wall_height=height_m - 0.007,
        z_base=0.007,
        n_staves=14,
        rgba=rgba,
        friction=friction,
    )
    return spec


def build_mug_with_handle_spec(
    *,
    radius_mid: float = 0.034,
    height_m: float = 0.095,
    mass_kg: float = 0.32,
) -> mujoco.MjSpec:
    """Hollow ceramic mug + protruding 3-capsule open C-handle loop on +X."""
    spec = mujoco.MjSpec()
    spec.modelname = "mug_with_handle"
    body = spec.worldbody.add_body(name="mug")
    body.add_freejoint(name="free")
    body.mass = float(mass_kg)
    body.ipos = [0.004, 0.0, 0.042]
    body.inertia = [3.1e-4, 3.3e-4, 2.1e-4]

    rgba = [0.85, 0.36, 0.20, 1.0]
    friction = [0.54, 0.04, 0.01]
    body.add_geom(
        name="base",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, 0.004],
        size=[radius_mid + 0.003, 0.004, 0.0],
        mass=0.0,
        friction=friction,
        condim=4,
        rgba=rgba,
        contype=1,
        conaffinity=1,
        solref=_SOLREF,
        solimp=_SOLIMP,
        group=1,
    )
    _add_hollow_stave_ring(
        body,
        name_prefix="cup",
        radius_mid=radius_mid,
        wall_half_thick=0.0032,
        wall_height=height_m - 0.008,
        z_base=0.008,
        n_staves=12,
        rgba=rgba,
        friction=friction,
    )
    # Open C-shaped protruding handle loop along +X
    c_rgba = [0.88, 0.42, 0.24, 1.0]
    for hname, fromto in (
        ("handle_top", [radius_mid + 0.002, 0.0, height_m * 0.76, radius_mid + 0.032, 0.0, height_m * 0.72]),
        ("handle_grip", [radius_mid + 0.032, 0.0, height_m * 0.72, radius_mid + 0.032, 0.0, height_m * 0.26]),
        ("handle_bot", [radius_mid + 0.032, 0.0, height_m * 0.26, radius_mid + 0.002, 0.0, height_m * 0.22]),
    ):
        body.add_geom(
            name=hname,
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=fromto,
            size=[0.0065, 0.0, 0.0],
            mass=0.0,
            friction=[0.65, 0.05, 0.01],
            condim=4,
            rgba=c_rgba,
            contype=1,
            conaffinity=1,
            solref=_SOLREF,
            solimp=_SOLIMP,
            group=1,
        )
    return spec


def build_stackable_bowls_spec(
    *,
    gap_m: float = 0.015,
    primary_mass_kg: float = 0.28,
    secondary_mass_kg: float = 0.22,
) -> mujoco.MjSpec:
    """Two closely nested/adjacent hollow composite bowls separated by ``gap_m`` (1.5 cm)."""
    spec = mujoco.MjSpec()
    spec.modelname = "stackable_bowls"
    configs = (
        ("primary", 0.0, 0.0, 0.048, 0.052, primary_mass_kg, [0.92, 0.78, 0.22, 1.0]),
        ("secondary", 0.048 + 0.040 + gap_m + 0.006, 0.008, 0.040, 0.044, secondary_mass_kg, [0.22, 0.56, 0.86, 1.0]),
    )
    friction = [0.50, 0.03, 0.01]
    for bname, ox, oy, r_mid, h_m, m_kg, rgba in configs:
        b = spec.worldbody.add_body(name=bname, pos=[ox, oy, 0.0])
        b.add_freejoint(name=f"{bname}_free")
        b.mass = float(m_kg)
        b.ipos = [0.0, 0.0, 0.36 * h_m]
        b.inertia = [2.6e-4, 2.6e-4, 3.2e-4]
        b.add_geom(
            name=f"{bname}_base",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, 0.003],
            size=[r_mid * 0.82, 0.003, 0.0],
            mass=0.0,
            friction=friction,
            condim=4,
            rgba=rgba,
            contype=1,
            conaffinity=1,
            solref=_SOLREF,
            solimp=_SOLIMP,
            group=1,
        )
        _add_hollow_stave_ring(
            b,
            name_prefix=bname,
            radius_mid=r_mid,
            wall_half_thick=0.0030,
            wall_height=h_m - 0.006,
            z_base=0.006,
            n_staves=12,
            rgba=rgba,
            friction=friction,
            flare_rad=0.16,
        )
    return spec


def build_box_spec(
    *,
    mass_kg: float = 0.15,
    half_extents: tuple[float, float, float] = (0.033, 0.033, 0.060),
    rgba: tuple[float, float, float, float] = (0.76, 0.55, 0.34, 1.0),
) -> mujoco.MjSpec:
    """Identical visual 6.6x6.6x12 cm box for hidden heavy (1.80 kg) vs hollow (0.15 kg) trials."""
    hx, hy, hz = [float(v) for v in half_extents]
    spec = mujoco.MjSpec()
    spec.modelname = "cargo_box"
    body = spec.worldbody.add_body(name="box")
    body.add_freejoint(name="free")
    body.mass = float(mass_kg)
    body.ipos = [0.0, 0.0, hz]
    ixx = (mass_kg / 3.0) * (hy * hy + hz * hz)
    iyy = (mass_kg / 3.0) * (hx * hx + hz * hz)
    izz = (mass_kg / 3.0) * (hx * hx + hy * hy)
    body.inertia = [max(ixx, 1e-5), max(iyy, 1e-5), max(izz, 1e-5)]
    body.add_geom(
        name="body",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, hz],
        size=[hx, hy, hz],
        mass=0.0,
        friction=[0.68, 0.06, 0.015],
        condim=4,
        rgba=list(rgba),
        contype=1,
        conaffinity=1,
        solref=_SOLREF,
        solimp=_SOLIMP,
        group=1,
    )
    return spec


def build_blocked_drawer_spec(
    *,
    max_slide_m: float = 0.16,
    blocked_fraction: float = 0.40,
    rail_damping: float = 7.0,
    rail_frictionloss: float = 3.2,
    enable_stop_block: bool = True,
) -> mujoco.MjSpec:
    """Articulated sliding drawer with high damping and hidden physical jam block at 40% travel."""
    spec = mujoco.MjSpec()
    spec.modelname = "blocked_drawer"
    cab = spec.worldbody.add_body(name="cabinet")
    cab_rgba = [0.50, 0.35, 0.22, 1.0]
    for gname, pos, size in (
        ("cab_back", [0.0, 0.072, 0.048], [0.080, 0.006, 0.048]),
        ("cab_left", [-0.076, 0.006, 0.048], [0.006, 0.066, 0.048]),
        ("cab_right", [0.076, 0.006, 0.048], [0.006, 0.066, 0.048]),
        ("cab_top", [0.0, 0.011, 0.094], [0.082, 0.065, 0.005]),
    ):
        cab.add_geom(
            name=gname,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=pos,
            size=size,
            rgba=cab_rgba,
            contype=1,
            conaffinity=1,
            group=1,
        )

    tray = cab.add_body(name="drawer_box", pos=[0.0, 0.0, 0.0])
    tray.add_joint(
        name="slide",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[0.0, -1.0, 0.0],
        range=[0.0, float(max_slide_m)],
        damping=float(rail_damping),
        frictionloss=float(rail_frictionloss),
        armature=0.02,
    )
    tray.mass = 0.55
    tray.ipos = [0.0, -0.01, 0.032]
    tray.inertia = [0.0014, 0.0014, 0.0020]
    wood_rgba = [0.72, 0.56, 0.38, 1.0]
    for gname, pos, size in (
        ("bottom", [0.0, 0.002, 0.006], [0.064, 0.058, 0.004]),
        ("front", [0.0, -0.058, 0.044], [0.068, 0.005, 0.042]),
        ("back", [0.0, 0.058, 0.030], [0.064, 0.004, 0.026]),
        ("w_left", [-0.063, 0.0, 0.030], [0.004, 0.058, 0.026]),
        ("w_right", [0.063, 0.0, 0.030], [0.004, 0.058, 0.026]),
        ("back_lug", [0.0, 0.058, 0.072], [0.014, 0.004, 0.012]),
    ):
        tray.add_geom(
            name=gname,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=pos,
            size=size,
            friction=[0.5, 0.02, 0.01],
            contype=1,
            conaffinity=1,
            rgba=wood_rgba,
            group=1,
        )
    # Bright orange graspable handle bar matching VLM drawer expectations
    tray.add_geom(
        name="post_l",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-0.022, -0.076, 0.056],
        size=[0.004, 0.016, 0.005],
        rgba=[0.96, 0.48, 0.08, 1.0],
        contype=1,
        conaffinity=1,
        group=1,
    )
    tray.add_geom(
        name="post_r",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.022, -0.076, 0.056],
        size=[0.004, 0.016, 0.005],
        rgba=[0.96, 0.48, 0.08, 1.0],
        contype=1,
        conaffinity=1,
        group=1,
    )
    tray.add_geom(
        name="handle",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, -0.094, 0.056],
        size=[0.028, 0.009, 0.010],
        friction=[2.6, 0.08, 0.01],
        condim=4,
        rgba=[0.98, 0.46, 0.06, 1.0],
        contype=1,
        conaffinity=1,
        solref=_SOLREF,
        solimp=_SOLIMP,
        group=1,
    )
    tray.add_site(name="handle_site", pos=[0.0, -0.094, 0.056], size=[0.005, 0.005, 0.005])
    tray.add_site(name="interior_site", pos=[0.0, 0.0, 0.012], size=[0.005, 0.005, 0.005])
    spec.add_exclude(bodyname1="cabinet", bodyname2="drawer_box")

    # Separate stop body (NOT excluded from drawer_box) physically blocks back_lug at 40% travel
    if enable_stop_block:
        stop_travel = float(np.clip(blocked_fraction, 0.15, 0.90)) * float(max_slide_m)
        stop_y = (0.054 - stop_travel) - 0.005
        stop_body = cab.add_body(name="stop_block", pos=[0.0, stop_y, 0.072])
        stop_body.add_geom(
            name="pin",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, 0.0],
            size=[0.018, 0.005, 0.012],
            rgba=[0.85, 0.18, 0.14, 1.0],
            contype=1,
            conaffinity=1,
            group=1,
        )
    return spec


def build_soft_cloth_spec(
    *,
    n_x: int = 4,
    n_y: int = 3,
    patch_step_x: float = 0.036,
    patch_step_y: float = 0.014,
    total_mass_kg: float = 0.12,
    bend_stiffness: float = 0.012,
    bend_damping: float = 0.025,
    bend_frictionloss: float = 0.0,
    thickness_z: float = 0.0105,
    body_rgba: Sequence[float] = (0.78, 0.24, 0.74, 1.0),
    wing_rgba: Sequence[float] | None = None,
    hem_rgba: Sequence[float] | None = None,
) -> mujoco.MjSpec:
    """Compliant articulated cloth/towel sheet built cleanly with hinges + soft contact.

    Uses multi-link compliant fabric ribs along both axes so MuJoCo's CPU ``mj_multiRay``
    observes real shifting RGB-D geometry (unlike ``<flexcomp>``, which returns ``geom=-1``
    on ``mj_multiRay``), while curling, draping, and folding smoothly under gravity and pinch pulls.
    """
    spec = mujoco.MjSpec()
    spec.modelname = "soft_cloth"
    rgba_main = [float(v) for v in body_rgba]
    rgba_wing = [float(v) for v in wing_rgba] if wing_rgba is not None else [
        max(0.0, rgba_main[0] - 0.08),
        max(0.0, rgba_main[1] - 0.04),
        max(0.0, rgba_main[2] - 0.08),
        rgba_main[3],
    ]
    rgba_hem = [float(v) for v in hem_rgba] if hem_rgba is not None else rgba_main
    friction = [0.95, 0.06, 0.015]
    cloth_solref = [0.008, 1.2]
    node_mass = float(total_mass_kg) / float(max(1, n_x * n_y))
    hz_spine = float(thickness_z)
    hz_wing = max(0.0055, 0.85 * hz_spine)

    # Central spine along X + flexible side wings along +-Y on every spine segment
    center_j = n_y // 2
    prev_body = None
    prev_wings: dict[tuple[str, int], Any] = {}
    for ix in range(n_x):
        is_hem = (ix == 0) or (ix == n_x - 1)
        if ix == 0:
            b = spec.worldbody.add_body(
                name=f"spine_{ix}",
                pos=[-0.5 * (n_x - 1) * patch_step_x, 0.0, hz_spine + 0.0005],
            )
            b.add_freejoint(name="free")
        else:
            b = prev_body.add_body(name=f"spine_{ix}", pos=[patch_step_x, 0.0, 0.0])
            j_sp = b.add_joint(
                name=f"flex_x_{ix}",
                type=mujoco.mjtJoint.mjJNT_BALL,
                stiffness=float(bend_stiffness),
                damping=float(bend_damping),
                armature=0.001,
            )
            if bend_frictionloss > 0.0:
                j_sp.frictionloss = float(bend_frictionloss)
            spec.add_exclude(bodyname1=prev_body.name, bodyname2=b.name)
        b.mass = node_mass
        b.ipos = [0.0, 0.0, 0.0]
        b.inertia = [1.8e-6, 1.8e-6, 2.4e-6]
        b.add_geom(
            name=f"c_{ix}_{center_j}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, 0.0],
            size=[0.46 * patch_step_x, 0.46 * patch_step_y, hz_spine],
            mass=0.0,
            friction=friction,
            condim=4,
            solref=cloth_solref,
            solimp=_SOLIMP,
            rgba=rgba_hem if is_hem else rgba_main,
            contype=1,
            conaffinity=1,
            group=1,
        )
        # Side drape flaps (+Y and -Y hinged ribbons off each spine segment)
        cur_wings: dict[tuple[str, int], Any] = {}
        for sign, side_tag in ((1.0, "pos"), (-1.0, "neg")):
            parent_wing = b
            steps_out = (n_y - 1 - center_j) if sign > 0 else center_j
            for k in range(1, steps_out + 1):
                wb = parent_wing.add_body(name=f"wing_{ix}_{side_tag}_{k}", pos=[0.0, sign * patch_step_y, 0.0])
                j_w = wb.add_joint(
                    name=f"flex_y_{ix}_{side_tag}_{k}",
                    type=mujoco.mjtJoint.mjJNT_HINGE,
                    axis=[1.0, 0.0, 0.0],
                    range=[-2.8, 2.8],
                    stiffness=float(bend_stiffness),
                    damping=float(bend_damping),
                    armature=0.0008,
                )
                if bend_frictionloss > 0.0:
                    j_w.frictionloss = float(bend_frictionloss)
                spec.add_exclude(bodyname1=parent_wing.name, bodyname2=wb.name)
                if (side_tag, k) in prev_wings:
                    spec.add_exclude(bodyname1=prev_wings[(side_tag, k)].name, bodyname2=wb.name)
                wb.mass = node_mass
                wb.ipos = [0.0, 0.0, 0.0]
                wb.inertia = [1.5e-6, 1.5e-6, 2.0e-6]
                wb.add_geom(
                    name=f"w_{ix}_{side_tag}_{k}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[0.0, 0.0, 0.0],
                    size=[0.44 * patch_step_x, 0.46 * patch_step_y, hz_wing],
                    mass=0.0,
                    friction=friction,
                    condim=4,
                    solref=cloth_solref,
                    solimp=_SOLIMP,
                    rgba=rgba_hem if is_hem else rgba_wing,
                    contype=1,
                    conaffinity=1,
                    group=1,
                )
                cur_wings[(side_tag, k)] = wb
                parent_wing = wb
        prev_wings = cur_wings
        prev_body = b
    return spec


def _build_category_subspec(category: str, params: dict[str, Any]) -> mujoco.MjSpec:
    cat = category.strip().lower()
    if cat == "tall_glass":
        return build_tall_glass_spec(**params)
    if cat == "mug_with_handle":
        return build_mug_with_handle_spec(**params)
    if cat == "stackable_bowls":
        return build_stackable_bowls_spec(**params)
    if cat == "heavy_vs_hollow_box":
        return build_box_spec(**params)
    if cat == "blocked_drawer":
        return build_blocked_drawer_spec(**params)
    if cat == "soft_cloth":
        return build_soft_cloth_spec(**params)
    raise ValueError(f"Unknown zoo category {category!r}. Expected one of {OBJECT_CATEGORIES}.")


def build_scenario_spec(
    placements: Sequence[ZooPlacement],
    *,
    timestep: float = 0.001,
    joint_armature: float = 0.02,
    include_target_bowl: bool = False,
    target_bowl_pos: tuple[float, float] = (0.34, -0.22),
) -> mujoco.MjSpec:
    """Attach modular ``ZooPlacement`` MjSpecs onto a clean Franka Panda workcell."""
    spec = build_base_panda_spec(timestep=timestep, joint_armature=joint_armature)
    for pl in placements:
        child = _build_category_subspec(pl.category, dict(pl.params))
        rad = math.radians(float(pl.yaw_deg))
        frame = spec.worldbody.add_frame(
            pos=[float(pl.pos[0]), float(pl.pos[1]), float(pl.pos[2])],
            quat=[math.cos(0.5 * rad), 0.0, 0.0, math.sin(0.5 * rad)],
        )
        prefix = pl.prefix if pl.prefix.endswith("_") else f"{pl.prefix}_"
        spec.attach(child, prefix=prefix, frame=frame)

    if include_target_bowl:
        bowl_spec = mujoco.MjSpec()
        bowl_spec.modelname = "target_bowl"
        b = bowl_spec.worldbody.add_body(name="target_bowl", mocap=True)
        b.add_geom(
            name="base",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, 0.003],
            size=[0.068, 0.003, 0.0],
            friction=[0.45, 0.03, 0.01],
            condim=4,
            rgba=[0.94, 0.80, 0.16, 1.0],
            contype=1,
            conaffinity=1,
            solref=_SOLREF,
            solimp=_SOLIMP,
            group=1,
        )
        _add_hollow_stave_ring(
            b,
            name_prefix="rim",
            radius_mid=0.066,
            wall_half_thick=0.003,
            wall_height=0.044,
            z_base=0.006,
            n_staves=12,
            rgba=[0.94, 0.80, 0.16, 1.0],
            friction=[0.45, 0.03, 0.01],
        )
        fr_b = spec.worldbody.add_frame(pos=[float(target_bowl_pos[0]), float(target_bowl_pos[1]), 0.0])
        spec.attach(bowl_spec, prefix="catch_", frame=fr_b)
    return spec


class Sim2RealWorkcellEnv:
    """Headless Sim-to-Real MuJoCo Workcell compatible with ``RealRobotSensorBoundary`` & ``DualViewMP4Recorder``.

    Keeps an unperturbed nominal Panda ``nominal_model`` separate from the live perturbed
    plant ``model`` so the controller never receives leaked real-world mass/friction/latency.
    """

    HOME_Q = SE3KitchenEnv.HOME_Q.copy()

    def __init__(
        self,
        placements: Sequence[ZooPlacement],
        *,
        sensor_noise: SensorNoiseConfig | None = None,
        physics_mismatch: PhysicsMismatchConfig | None = None,
        disturbances: DisturbanceManager | None = None,
        include_target_bowl: bool = False,
        target_bowl_pos: tuple[float, float] = (0.34, -0.22),
        seed: int = 42,
        timestep: float = 0.001,
    ) -> None:
        self.placements = list(placements)
        self.sensor_noise = sensor_noise or SensorNoiseConfig()
        self.physics_mismatch = physics_mismatch or PhysicsMismatchConfig()
        self.disturbances = disturbances or DisturbanceManager()
        self.rng = np.random.default_rng(int(seed))

        spec = build_scenario_spec(
            self.placements,
            timestep=timestep,
            include_target_bowl=include_target_bowl,
            target_bowl_pos=target_bowl_pos,
        )
        # Nominal unperturbed URDF model (controller dynamics ONLY) + perturbed live plant model
        self.nominal_model = spec.compile()
        self.nominal_data = mujoco.MjData(self.nominal_model)

        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.dyn_data = mujoco.MjData(self.nominal_model)

        self.mismatch_report: PhysicsMismatchReport = apply_physics_mismatch(
            self.model,
            self.physics_mismatch,
            rng=self.rng,
        )
        self.delay_buffer = ActuatorDelayBuffer(
            delay_ms=self.physics_mismatch.actuator_delay_ms,
            dt_s=float(self.model.opt.timestep),
        )

        # Record nominal camera transforms (for uncalibrated extrinsic drift stress-testing)
        self._nominal_cam_pose: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        mujoco.mj_forward(self.nominal_model, self.nominal_data)
        for cam_name in ("overhead_cam", "front_cam", "wrist_cam"):
            cid = mujoco.mj_name2id(self.nominal_model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
            if cid >= 0:
                self._nominal_cam_pose[cam_name] = (
                    self.nominal_data.cam_xpos[cid].copy(),
                    self.nominal_data.cam_xmat[cid].reshape(3, 3).copy(),
                )
        apply_extrinsic_drift(self.model, self.sensor_noise)

        self.arm_joint_ids = np.array(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}") for i in range(1, 8)],
            dtype=int,
        )
        self.arm_qpos_adr = np.array([self.model.jnt_qposadr[j] for j in self.arm_joint_ids], dtype=int)
        self.arm_dof_adr = np.array([self.model.jnt_dofadr[j] for j in self.arm_joint_ids], dtype=int)
        finger_jids = (
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint1"),
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint2"),
        )
        self.finger_qpos_adr = np.array([self.model.jnt_qposadr[j] for j in finger_jids], dtype=int)
        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_tip")
        self.q_min = self.nominal_model.jnt_range[self.arm_joint_ids, 0].copy()
        self.q_max = self.nominal_model.jnt_range[self.arm_joint_ids, 1].copy()
        self.torque_limit = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0], dtype=np.float64)
        self.dt = float(self.model.opt.timestep)
        self.arm_geom_ids = self._collect_arm_geom_ids()

        # Identify translucent/specular glass geoms strictly inside camera noise injector
        self._specular_geom_ids: set[int] = set()
        for gid in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if "glass" in gname:
                self._specular_geom_ids.add(gid)

        self._arm_ix = np.ix_(self.arm_dof_adr, self.arm_dof_adr)
        self._m_full_buf = np.zeros((self.nominal_model.nv, self.nominal_model.nv), dtype=np.float64)
        self._jacp_buf = np.zeros((3, self.nominal_model.nv), dtype=np.float64)
        self._jacr_buf = np.zeros((3, self.nominal_model.nv), dtype=np.float64)
        self._rne_buf = np.zeros(self.nominal_model.nv, dtype=np.float64)
        self.step_count = 0
        self.reset()

    def _collect_arm_geom_ids(self) -> set[int]:
        arm_bodies = {"link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand", "left_finger", "right_finger"}
        ids: set[int] = set()
        for gid in range(self.model.ngeom):
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[gid])
            if bname in arm_bodies and self.model.geom_contype[gid] > 0:
                ids.add(gid)
        return ids

    def reset(self, q_init: np.ndarray | None = None, settle_steps: int = 80) -> None:
        mujoco.mj_resetData(self.model, self.data)
        q0 = self.HOME_Q if q_init is None else np.asarray(q_init, dtype=np.float64)
        self.data.qpos[self.arm_qpos_adr] = q0
        self.data.qpos[self.finger_qpos_adr] = 0.04
        self.data.qvel[:] = 0.0
        self.data.xfrc_applied[:] = 0.0
        self.data.ctrl[:7] = 0.0
        self.data.ctrl[7] = 0.04
        self.delay_buffer.reset()
        self.disturbances.reset()
        self.step_count = 0
        mujoco.mj_forward(self.model, self.data)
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

    def body_pos(self, name: str) -> np.ndarray:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        return self.data.xpos[bid].copy()

    def joint_qpos(self, name: str) -> float:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        return float(self.data.qpos[int(self.model.jnt_qposadr[jid])])

    def compute_arm_dynamics(self, q: np.ndarray, qdot: np.ndarray):
        """Compute purely nominal URDF kinematics/dynamics (zero perturbed-plant cheating!)."""
        self.dyn_data.qpos[self.arm_qpos_adr] = q
        self.dyn_data.qpos[self.finger_qpos_adr] = self.data.qpos[self.finger_qpos_adr]
        self.dyn_data.qvel[self.arm_dof_adr] = qdot
        mujoco.mj_kinematics(self.nominal_model, self.dyn_data)
        mujoco.mj_comPos(self.nominal_model, self.dyn_data)
        mujoco.mj_comVel(self.nominal_model, self.dyn_data)
        mujoco.mj_crb(self.nominal_model, self.dyn_data)
        if _MJ_FULLM_TAKES_DATA:
            mujoco.mj_fullM(self.nominal_model, self.dyn_data, self._m_full_buf)
        else:
            mujoco.mj_fullM(self.nominal_model, self._m_full_buf, self.dyn_data.qM)
        mujoco.mj_rne(self.nominal_model, self.dyn_data, 0, self._rne_buf)
        mujoco.mj_jacSite(self.nominal_model, self.dyn_data, self._jacp_buf, self._jacr_buf, self.ee_site_id)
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
        """Step perturbed MuJoCo physics through latency buffer and active disturbances."""
        tau_cmd = np.clip(np.asarray(tau_arm, dtype=np.float64), -self.torque_limit, self.torque_limit)
        g_cmd = float(np.clip(gripper_half_target, 0.0, 0.04))
        tau_delayed, g_delayed = self.delay_buffer.push_and_pop(tau_cmd, g_cmd)
        self.data.ctrl[:7] = tau_delayed
        self.data.ctrl[7] = g_delayed

        self.disturbances.apply_step(self.model, self.data, self.step_count)
        mujoco.mj_step(self.model, self.data)
        self.step_count += 1
        return {"disturbance_active": bool(self.disturbances.active_count > 0)}

    def capture_rgbd(
        self,
        camera_name: str = "overhead_cam",
        width: int = 240,
        height: int = 180,
        u_crop: tuple[float, float] = (0.0, 1.0),
        v_crop: tuple[float, float] = (0.0, 1.0),
    ) -> RGBDFrameV2:
        """Render calibrated RGB-D on the perturbed world + apply realistic RealSense sensor noise."""
        mujoco.mj_forward(self.model, self.data)
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        true_cam_pos = self.data.cam_xpos[cam_id].copy()
        true_cam_mat = self.data.cam_xmat[cam_id].reshape(3, 3).copy()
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
        dirs_world = (dirs_cam @ true_cam_mat.T).astype(np.float64)

        n_rays = width * height
        geomid = np.full(n_rays, -1, dtype=np.int32)
        dist = np.full(n_rays, -1.0, dtype=np.float64)
        geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
        if _MJ_MULTIRAY_HAS_NORMAL:
            mujoco.mj_multiRay(
                self.model, self.data, true_cam_pos, dirs_world.ravel(), geomgroup, 1, -1, geomid, dist, None, n_rays, 4.0
            )
        else:
            mujoco.mj_multiRay(
                self.model, self.data, true_cam_pos, dirs_world.ravel(), geomgroup, 1, -1, geomid, dist, n_rays, 4.0
            )

        hit_mask = (geomid >= 0) & (dist > 0.02)
        pts_world_true = true_cam_pos[None, :] + np.maximum(dist, 0.0)[:, None] * dirs_world
        pts_world_true[~hit_mask] = 0.0

        # Shade RGB identically to SE3KitchenEnv using hit geom diffuse albedo & simple Lambert shading
        rgb_flat = np.full((n_rays, 3), 185, dtype=np.uint8)
        hit_idx = np.where(hit_mask)[0]
        if hit_idx.size > 0:
            gids_hit = geomid[hit_idx]
            geom_rgba = self.model.geom_rgba[gids_hit, :3]
            mat_ids = self.model.geom_matid[gids_hit]
            use_mat = mat_ids >= 0
            base_col = geom_rgba.copy()
            if np.any(use_mat):
                base_col[use_mat] = self.model.mat_rgba[mat_ids[use_mat], :3]
            heights = np.clip(pts_world_true[hit_idx, 2], 0.0, 0.55)
            shade = np.clip(0.84 + 0.34 * heights, 0.80, 1.08)[:, None]
            rgb_flat[hit_idx] = np.clip(base_col * 255.0 * shade, 0.0, 255.0).astype(np.uint8)

        # If extrinsic calibration is stale (-15 deg mount knock), controller back-projects using nominal cam_pose!
        if self.sensor_noise.stale_calibration and camera_name in self._nominal_cam_pose:
            rep_cam_pos, rep_cam_mat = self._nominal_cam_pose[camera_name]
        else:
            rep_cam_pos, rep_cam_mat = true_cam_pos, true_cam_mat

        pts_cam = dirs_cam * np.maximum(dist, 0.0)[:, None]
        pts_reported = rep_cam_pos[None, :] + pts_cam @ rep_cam_mat.T
        pts_reported[~hit_mask] = 0.0

        raw = RGBDFrameV2(
            rgb=rgb_flat.reshape(height, width, 3),
            depth=np.where(hit_mask, dist, 0.0).reshape(height, width),
            points_world=pts_reported.reshape(height, width, 3),
            valid_mask=hit_mask.reshape(height, width),
            geom_ids=geomid.reshape(height, width),
            cam_pos=rep_cam_pos.copy(),
            cam_mat=rep_cam_mat.copy(),
            fovy_deg=fovy_deg,
            camera_name=camera_name,
        )
        return apply_rgbd_sensor_noise(
            raw,
            self.sensor_noise,
            rng=self.rng,
            specular_geom_ids=self._specular_geom_ids,
        )
