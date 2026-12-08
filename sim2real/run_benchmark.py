"""Headless M4 Sim-to-Real Multi-Object Stress Benchmark & Split-Screen MP4 Runner.

Runs cleanly without GUI windows (CPU MuJoCo physics + ``mj_multiRay`` RGB-D) across
all 6 Zoo object categories and 5 Sim-to-Real perturbation regimes, outputting:
  - Structured JSON & ASCII scorecard (per-object + per-regime pass rates, latency,
    peak forces, slip/jam events, and explicit deformable ablation metrics)
  - Optional synchronized dual-view H.264 MP4 reels via ``DualViewMP4Recorder``.
"""

from __future__ import annotations

import os

# Keep Apple Silicon BLAS single-threaded for deterministic low-heat headless runs
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Callable, Sequence

import numpy as np

from sim2real.disturbances import (
    ArmImpulsePush,
    DisturbanceManager,
    TargetShiftDisturbance,
)
from sim2real.object_zoo import (
    OBJECT_CATEGORIES,
    Sim2RealWorkcellEnv,
    ZooPlacement,
)
from sim2real.physics_mismatch import PhysicsMismatchConfig
from sim2real.sensor_noise import SensorNoiseConfig
from vmfl_v2.closed_loop_agent import ClosedLoopPhysicalReasoner, EpisodeTrace
from vmfl_v2.sensor_boundary import RealRobotSensorBoundary
from vmfl_v2.video_recorder import DualViewMP4Recorder
from vmfl_v2.vlm_reasoner import VLMPlanDecision, create_vlm_backend


@dataclass(frozen=True)
class EpisodeScorecard:
    """Audit metrics and pass/fail outcome for a single Sim-to-Real benchmark episode."""

    scenario: str
    regime: str
    seed: int
    passed: bool
    reason: str
    wall_time_s: float
    sim_time_s: float
    total_sim_steps: int
    peak_force_n: float
    interrupts: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    video_path: str | None = None


REGIME_PRESETS: dict[str, tuple[SensorNoiseConfig, PhysicsMismatchConfig]] = {
    "S0_Nominal": (
        SensorNoiseConfig(),
        PhysicsMismatchConfig(),
    ),
    "S1_RealSenseNoise": (
        SensorNoiseConfig(
            depth_sigma_m=0.0020,
            depth_z2_coeff=0.0015,
            random_dropout_prob=0.04,
            specular_dropout_prob=0.52,
            edge_flyer_prob=0.14,
        ),
        PhysicsMismatchConfig(),
    ),
    "S2_CamDrift15": (
        SensorNoiseConfig(
            depth_sigma_m=0.0015,
            random_dropout_prob=0.02,
            extrinsic_yaw_deg=-15.0,
            extrinsic_pitch_deg=3.0,
            stale_calibration=True,
        ),
        PhysicsMismatchConfig(),
    ),
    "S3_DynamicsMismatch": (
        SensorNoiseConfig(depth_sigma_m=0.0015, random_dropout_prob=0.02),
        PhysicsMismatchConfig(
            link_mass_scale_range=(0.80, 1.20),
            joint_frictionloss_nm=0.65,
            joint_damping_add=0.15,
            actuator_delay_ms=3,
        ),
    ),
    "S4_MidDisturbance": (
        SensorNoiseConfig(depth_sigma_m=0.0015, random_dropout_prob=0.02),
        PhysicsMismatchConfig(
            link_mass_scale_range=(0.85, 1.15),
            actuator_delay_ms=2,
        ),
    ),
    "S5_FullGauntlet": (
        SensorNoiseConfig(
            depth_sigma_m=0.0020,
            depth_z2_coeff=0.0012,
            random_dropout_prob=0.04,
            specular_dropout_prob=0.45,
            edge_flyer_prob=0.12,
            extrinsic_yaw_deg=-15.0,
            extrinsic_pitch_deg=3.0,
            stale_calibration=True,
        ),
        PhysicsMismatchConfig(
            link_mass_scale_range=(0.85, 1.15),
            joint_frictionloss_nm=0.45,
            joint_damping_add=0.10,
            actuator_delay_ms=2,
        ),
    ),
}

ALL_SCENARIOS: tuple[str, ...] = (*OBJECT_CATEGORIES, "gauntlet", "dense_clutter")


def ensure_ffmpeg_on_path() -> None:
    """Add Homebrew / standard bin locations so headless shells find ``ffmpeg``."""
    cur_path = os.environ.get("PATH", "")
    parts = [p for p in cur_path.split(os.pathsep) if p]
    for candidate in ("/opt/homebrew/bin", "/usr/local/bin"):
        if Path(candidate, "ffmpeg").exists() and candidate not in parts:
            parts.insert(0, candidate)
    os.environ["PATH"] = os.pathsep.join(parts)


def _find_color_bbox_2d(
    rgb: np.ndarray,
    predicate: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    *,
    pad: int = 35,
) -> tuple[float, float, float, float] | None:
    """Pure 2D RGB detector used ONLY by the deterministic offline mock VLM planner."""
    h, w, _ = rgb.shape
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    mask = predicate(r, g, b)
    ys, xs = np.where(mask)
    if ys.size < 8:
        return None
    ymin = float(np.clip(round(1000.0 * float(np.min(ys)) / h) - pad, 0, 990))
    xmin = float(np.clip(round(1000.0 * float(np.min(xs)) / w) - pad, 0, 990))
    ymax = float(np.clip(round(1000.0 * float(np.max(ys)) / h) + pad, ymin + 10.0, 1000))
    xmax = float(np.clip(round(1000.0 * float(np.max(xs)) / w) + pad, xmin + 10.0, 1000))
    return (ymin, xmin, ymax, xmax)


def _make_scenario_mock_planner(scenario: str) -> Callable[..., VLMPlanDecision]:
    """Task-specific closed-loop 2D-image mock planner reacting purely to RGB + force/slip telemetry."""

    def _plan(step_idx: int, rgb: np.ndarray, _prompt: str, last_tel: dict[str, Any] | None, history: Sequence[dict[str, Any]]) -> VLMPlanDecision:
        if last_tel is not None and str(last_tel.get("event", "")).startswith("EVENT_JAM"):
            return VLMPlanDecision(
                reasoning=f"Physical jam detected ({last_tel.get('peak_force_n')} N); release and inspect.",
                primitive="release_and_clear",
                affordance_type="flat_surface",
                box_yxyx=(400.0, 400.0, 600.0, 600.0),
            )

        holding = False
        object_placed = False
        blocker_moved = False
        drawer_done = False
        n_grasp_fails = 0
        n_slip_retries = 0
        n_drawer_attempts = 0
        for h in history:
            prim = str(h.get("executed_primitive") or h.get("primitive") or "")
            ev = str(h.get("event", ""))
            hold_after = bool(h.get("holding_after", False))
            if prim == "approach_and_grasp":
                if ev == "SUCCESS" and hold_after:
                    holding = True
                else:
                    holding = False
                    n_grasp_fails += 1
                    if scenario == "gauntlet" and object_placed:
                        n_drawer_attempts += 1
            elif prim in ("guarded_transport_and_place", "deformable_route"):
                if ev == "SUCCESS":
                    holding = False
                    object_placed = True
                else:
                    holding = False
                    n_slip_retries += 1
            elif prim == "move_blocker":
                holding = False
                if ev == "SUCCESS":
                    blocker_moved = True
                else:
                    n_grasp_fails += 1
            elif prim == "constrained_slide":
                holding = False
                if ev == "SUCCESS":
                    drawer_done = True
            elif prim == "release_and_clear":
                holding = False
                drawer_done = True

        if drawer_done and (scenario == "blocked_drawer" or (scenario == "gauntlet" and object_placed)):
            return VLMPlanDecision(reasoning="Recovered safely from blocked stop.", primitive="DONE")

        if scenario == "tall_glass":
            if object_placed:
                return VLMPlanDecision(reasoning="Tall glass relocated cleanly.", primitive="DONE")
            if n_grasp_fails + n_slip_retries >= 3:
                return VLMPlanDecision(reasoning="Exhausted grasp retries after repeated miss/slip.", primitive="FAIL")
            if not holding:
                box = _find_color_bbox_2d(rgb, lambda r, g, b: (r > 40) & (r < 140) & (b > r + 60) & (g > r + 50), pad=35)
                grip_f = min(90.0, 45.0 + 18.0 * n_slip_retries)
                return VLMPlanDecision(
                    reasoning="Grasp translucent glass wall cleanly (adapting force on slip retry).",
                    primitive="approach_and_grasp",
                    affordance_type="body_pinch",
                    box_yxyx=box or (360.0, 260.0, 520.0, 420.0),
                    params={"max_grip_force": grip_f},
                )
            return VLMPlanDecision(
                reasoning="Transport glass to opposite tabletop landing zone.",
                primitive="guarded_transport_and_place",
                affordance_type="flat_surface",
                box_yxyx=(400.0, 620.0, 500.0, 740.0),
            )

        if scenario == "mug_with_handle":
            if object_placed:
                return VLMPlanDecision(reasoning="Mug placed upright.", primitive="DONE")
            if n_grasp_fails + n_slip_retries >= 3:
                return VLMPlanDecision(reasoning="Exhausted mug grasp retries.", primitive="FAIL")
            if not holding:
                box = _find_color_bbox_2d(rgb, lambda r, g, b: (r > 150) & (r - b > 70) & (g < 140), pad=40)
                return VLMPlanDecision(
                    reasoning="Grasp mug wall/rim avoiding protruding handle loop.",
                    primitive="approach_and_grasp",
                    affordance_type="rim_grasp",
                    box_yxyx=box or (360.0, 280.0, 520.0, 440.0),
                    params={"max_grip_force": min(85.0, 45.0 + 18.0 * n_slip_retries)},
                )
            return VLMPlanDecision(
                reasoning="Place ceramic mug cleanly onto drop zone.",
                primitive="guarded_transport_and_place",
                affordance_type="flat_surface",
                box_yxyx=(400.0, 620.0, 500.0, 740.0),
            )

        if scenario == "stackable_bowls":
            if object_placed:
                return VLMPlanDecision(reasoning="Primary bowl separated and moved.", primitive="DONE")
            if n_grasp_fails + n_slip_retries >= 3:
                return VLMPlanDecision(reasoning="Exhausted bowl grasp retries.", primitive="FAIL")
            if not holding:
                # Deliberately send ONE coarse 2D box enclosing BOTH touching yellow & blue bowls!
                box = _find_color_bbox_2d(
                    rgb,
                    lambda r, g, b: ((r > 160) & (g > 130) & (b < 90)) | ((b > 140) & (r < 90)),
                    pad=35,
                )
                return VLMPlanDecision(
                    reasoning="Coarse box covers both touching bowls; isolate rim and lift primary bowl.",
                    primitive="approach_and_grasp",
                    affordance_type="rim_grasp",
                    box_yxyx=box or (350.0, 320.0, 550.0, 540.0),
                    params={"max_grip_force": min(85.0, 45.0 + 18.0 * n_slip_retries)},
                )
            return VLMPlanDecision(
                reasoning="Lift isolated bowl cleanly to drop zone.",
                primitive="guarded_transport_and_place",
                affordance_type="flat_surface",
                box_yxyx=(400.0, 620.0, 500.0, 740.0),
            )

        if scenario == "heavy_vs_hollow_box":
            if object_placed:
                return VLMPlanDecision(reasoning="Cargo box delivered cleanly.", primitive="DONE")
            if n_grasp_fails + n_slip_retries >= 3:
                return VLMPlanDecision(reasoning="Exhausted box grasp retries.", primitive="FAIL")
            if not holding:
                box = _find_color_bbox_2d(rgb, lambda r, g, b: (r > 140) & (g > 100) & (g < 155) & (r - b > 55), pad=40)
                return VLMPlanDecision(
                    reasoning="Pinch cargo box body symmetrically without knowing hidden mass.",
                    primitive="approach_and_grasp",
                    affordance_type="body_pinch",
                    box_yxyx=box or (360.0, 300.0, 520.0, 460.0),
                    params={"max_grip_force": 85.0},
                )
            return VLMPlanDecision(
                reasoning="Carry cargo box and adapt load force closed-loop.",
                primitive="guarded_transport_and_place",
                affordance_type="flat_surface",
                box_yxyx=(400.0, 620.0, 500.0, 740.0),
            )

        if scenario == "blocked_drawer":
            if n_grasp_fails >= 3:
                return VLMPlanDecision(reasoning="Exhausted handle grasp retries.", primitive="FAIL")
            if not holding:
                box = _find_color_bbox_2d(rgb, lambda r, g, b: (r > 180) & (g > 75) & (g < 160) & (b < 60), pad=35)
                return VLMPlanDecision(
                    reasoning="Grasp protruding drawer handle bar.",
                    primitive="approach_and_grasp",
                    affordance_type="handle_pull",
                    direction="-Y",
                    box_yxyx=box or (230.0, 600.0, 360.0, 740.0),
                    params={"max_grip_force": 65.0},
                )
            return VLMPlanDecision(
                reasoning="Pull drawer smoothly along -Y with force-jam guard active.",
                primitive="constrained_slide",
                affordance_type="handle_pull",
                box_yxyx=(230.0, 600.0, 360.0, 740.0),
                direction="-Y",
                params={"distance": 0.14, "max_force": 18.0, "pull_speed": 0.085},
            )

        if scenario == "soft_cloth":
            if object_placed:
                return VLMPlanDecision(reasoning="Deformable cloth routed cleanly.", primitive="DONE")
            if n_grasp_fails + n_slip_retries >= 3:
                return VLMPlanDecision(reasoning="Exhausted cloth grasp retries.", primitive="FAIL")
            if not holding:
                box = _find_color_bbox_2d(rgb, lambda r, g, b: (r > 130) & (b > 120) & (g < 85), pad=40)
                return VLMPlanDecision(
                    reasoning="Extract geodesic endpoint of compliant cloth strip.",
                    primitive="approach_and_grasp",
                    affordance_type="deformable_end",
                    box_yxyx=box or (360.0, 340.0, 520.0, 520.0),
                    params={"max_grip_force": 45.0},
                )
            return VLMPlanDecision(
                reasoning="Route grasped cloth endpoint smoothly under tension guard.",
                primitive="deformable_route",
                affordance_type="flat_surface",
                box_yxyx=(400.0, 610.0, 500.0, 720.0),
                params={"drape_clearance_m": 0.075, "max_tension_n": 9.0, "release_on_place": True},
            )

        if scenario == "gauntlet":
            if not object_placed:
                if n_grasp_fails + n_slip_retries >= 3:
                    return VLMPlanDecision(reasoning="Exhausted glass grasp retries in gauntlet.", primitive="FAIL")
                if not holding:
                    box = _find_color_bbox_2d(rgb, lambda r, g, b: (r > 40) & (r < 140) & (b > r + 60) & (g > r + 50), pad=35)
                    return VLMPlanDecision(
                        reasoning="Grasp fragile low-friction glass gently initially, increasing grip on slip retry.",
                        primitive="approach_and_grasp",
                        affordance_type="body_pinch",
                        box_yxyx=box or (360.0, 260.0, 520.0, 420.0),
                        params={"max_grip_force": min(90.0, 32.0 + 25.0 * n_slip_retries)},
                    )
                return VLMPlanDecision(
                    reasoning="Transport glass cleanly to open tabletop zone clear of drawer path.",
                    primitive="guarded_transport_and_place",
                    affordance_type="flat_surface",
                    box_yxyx=(560.0, 380.0, 660.0, 480.0),
                )
            if drawer_done:
                return VLMPlanDecision(reasoning="Gauntlet completed: glass placed and drawer jam recovered.", primitive="DONE")
            if n_drawer_attempts >= 2:
                return VLMPlanDecision(reasoning="Exhausted drawer handle retries in gauntlet.", primitive="FAIL")
            if not holding:
                box = _find_color_bbox_2d(rgb, lambda r, g, b: (r > 180) & (g > 75) & (g < 160) & (b < 60), pad=35)
                return VLMPlanDecision(
                    reasoning="Grasp orange drawer handle bar after relocating glass.",
                    primitive="approach_and_grasp",
                    affordance_type="handle_pull",
                    direction="-Y",
                    box_yxyx=box or (230.0, 600.0, 360.0, 740.0),
                    params={"max_grip_force": 65.0},
                )
            return VLMPlanDecision(
                reasoning="Pull drawer along -Y until open or blocked jam detected.",
                primitive="constrained_slide",
                affordance_type="handle_pull",
                box_yxyx=(230.0, 600.0, 360.0, 740.0),
                direction="-Y",
                params={"distance": 0.14, "max_force": 21.0, "pull_speed": 0.085},
            )

        if scenario == "dense_clutter":
            if blocker_moved and object_placed:
                return VLMPlanDecision(
                    reasoning="Blocker cleared to free edge slot and target glass relocated cleanly among clutter.",
                    primitive="DONE",
                )
            if n_grasp_fails + n_slip_retries >= 4:
                return VLMPlanDecision(reasoning="Exhausted clutter retries.", primitive="FAIL")
            if not blocker_moved:
                blk_box = _find_color_bbox_2d(rgb, lambda r, g, b: (g > r + 40) & (g > b + 40), pad=30)
                return VLMPlanDecision(
                    reasoning="Move blocking green box into free edge parking slot before grasping glass.",
                    primitive="move_blocker",
                    affordance_type="body_pinch",
                    box_yxyx=blk_box or (410.0, 420.0, 560.0, 570.0),
                    params={"max_grip_force": 55.0},
                )
            if not holding:
                tgt_box = _find_color_bbox_2d(
                    rgb,
                    lambda r, g, b: (r > 65) & (r < 110) & (g > 175) & (b > 198),
                    pad=26,
                )
                return VLMPlanDecision(
                    reasoning="Grasp target cyan glass among 10-object clutter using oriented contour mask.",
                    primitive="approach_and_grasp",
                    affordance_type="body_pinch",
                    box_yxyx=tgt_box or (540.0, 390.0, 700.0, 560.0),
                    params={"max_grip_force": min(90.0, 52.0 + 18.0 * n_slip_retries)},
                )
            return VLMPlanDecision(
                reasoning="Transport glass through 1.5 cm ESDF corridors without touching neighbor clutter.",
                primitive="guarded_transport_and_place",
                affordance_type="flat_surface",
                box_yxyx=(355.0, 635.0, 435.0, 715.0),
            )

        return VLMPlanDecision(reasoning="Unknown scenario.", primitive="FAIL")

    return _plan


def _build_scenario_config(
    scenario: str,
    regime: str,
    seed: int,
    *,
    heavy_box: bool | None = None,
) -> tuple[list[ZooPlacement], str, DisturbanceManager, bool, dict[str, Any]]:
    """Build placements, task prompt, disturbances, and metadata for one benchmark scenario."""
    if regime not in REGIME_PRESETS:
        raise ValueError(f"Unknown regime {regime!r}. Expected one of {tuple(REGIME_PRESETS)}")

    dist_list = []
    meta: dict[str, Any] = {}
    rng = np.random.default_rng(int(seed))

    if scenario == "tall_glass":
        placements = [
            ZooPlacement("tall_glass", prefix="glass_", pos=(0.46, -0.14, 0.0), params={"sliding_mu": 0.25, "mass_kg": 0.26}),
        ]
        prompt = "Pick up the translucent tall glass carefully without slipping or tipping and place it on the left side."
        if regime == "S4_MidDisturbance":
            dist_list.append(ArmImpulsePush(trigger_step=650, duration_steps=70, force_world_n=(0.0, 12.0, 0.0)))
        return placements, prompt, DisturbanceManager(dist_list), False, meta

    if scenario == "mug_with_handle":
        placements = [
            ZooPlacement("mug_with_handle", prefix="mug_", pos=(0.46, -0.12, 0.0), yaw_deg=25.0),
        ]
        prompt = "Pick up the terracotta ceramic mug cleanly by its rim or wall without colliding with the side handle and place it left."
        if regime == "S4_MidDisturbance":
            dist_list.append(ArmImpulsePush(trigger_step=700, duration_steps=70, force_world_n=(-10.0, 10.0, 0.0)))
        return placements, prompt, DisturbanceManager(dist_list), False, meta

    if scenario == "stackable_bowls":
        placements = [
            ZooPlacement("stackable_bowls", prefix="bowls_", pos=(0.44, -0.08, 0.0), yaw_deg=15.0, params={"gap_m": 0.015}),
        ]
        prompt = "Segment and pick up one bowl from the closely nested pair and place it cleanly on the left side."
        return placements, prompt, DisturbanceManager(dist_list), False, meta

    if scenario == "heavy_vs_hollow_box":
        is_heavy = bool(rng.integers(0, 2)) if heavy_box is None else bool(heavy_box)
        mass_kg = 1.80 if is_heavy else 0.15
        meta["box_variant"] = "heavy" if is_heavy else "hollow"
        meta["true_box_mass_kg"] = mass_kg
        placements = [
            ZooPlacement("heavy_vs_hollow_box", prefix="box_", pos=(0.46, -0.10, 0.0), params={"mass_kg": mass_kg}),
        ]
        prompt = "Pick up the brown cargo box safely, adapt to its unknown weight, and place it on the left side."
        if regime == "S4_MidDisturbance":
            dist_list.append(ArmImpulsePush(trigger_step=750, duration_steps=70, force_world_n=(0.0, 14.0, 0.0)))
        return placements, prompt, DisturbanceManager(dist_list), False, meta

    if scenario == "blocked_drawer":
        placements = [
            ZooPlacement(
                "blocked_drawer",
                prefix="drawer_",
                pos=(0.35, 0.23, 0.0),
                yaw_deg=0.0,
                params={"blocked_fraction": 0.40, "rail_damping": 7.0, "rail_frictionloss": 3.2, "enable_stop_block": True},
            ),
        ]
        prompt = "Grasp the orange drawer handle and pull it open, stopping safely if blocked by a physical jam."
        return placements, prompt, DisturbanceManager(dist_list), False, meta

    if scenario == "soft_cloth":
        placements = [
            ZooPlacement("soft_cloth", prefix="cloth_", pos=(0.46, -0.06, 0.0), params={"total_mass_kg": 0.12}),
        ]
        prompt = "Grasp an edge of the soft cloth sheet and route it smoothly across the tabletop."
        if regime == "S4_MidDisturbance":
            dist_list.append(TargetShiftDisturbance(body_name="cloth_spine_0", delta_xy=(0.04, 0.04), trigger_step=350))
        return placements, prompt, DisturbanceManager(dist_list), False, meta

    if scenario == "gauntlet":
        placements = [
            ZooPlacement("tall_glass", prefix="glass_", pos=(0.46, -0.14, 0.0), params={"sliding_mu": 0.22, "mass_kg": 0.28}),
            ZooPlacement(
                "blocked_drawer",
                prefix="drawer_",
                pos=(0.35, 0.23, 0.0),
                yaw_deg=0.0,
                params={"blocked_fraction": 0.40, "rail_damping": 7.0, "rail_frictionloss": 3.2, "enable_stop_block": True},
            ),
        ]
        prompt = (
            "Relocate the slippery glass cleanly without tipping onto the open tabletop, "
            "then pull the orange drawer handle open and stop safely if physically blocked."
        )
        # Apply a lateral impulse bump mid-carry once Turn 1 glass transport is underway
        trigger_step = 10700 if regime in ("S2_CamDrift15", "S5_FullGauntlet") else 3200
        if regime in ("S4_MidDisturbance", "S5_FullGauntlet"):
            dist_list.append(ArmImpulsePush(trigger_step=trigger_step, duration_steps=70, body_name="hand", force_world_n=(0.0, 10.0, 0.0)))
        return placements, prompt, DisturbanceManager(dist_list), False, meta

    if scenario == "dense_clutter":
        # 10 packed rigid bodies: blocker + target glass + 2 curved diagonally-offset mugs
        # + 2 nested bowls + 2 touching uniform-color boxes + 2 perimeter clutter boxes.
        placements = [
            ZooPlacement("heavy_vs_hollow_box", prefix="blk_", pos=(0.46, -0.02, 0.0), params={"mass_kg": 0.18, "half_extents": (0.031, 0.031, 0.055), "rgba": (0.15, 0.75, 0.25, 1.0)}),
            ZooPlacement("tall_glass", prefix="tgt_", pos=(0.48, -0.15, 0.0), params={"sliding_mu": 0.30, "mass_kg": 0.26, "height_m": 0.125}),
            ZooPlacement("mug_with_handle", prefix="mug1_", pos=(0.57, -0.23, 0.0), yaw_deg=15.0),
            ZooPlacement("mug_with_handle", prefix="mug2_", pos=(0.58, -0.08, 0.0), yaw_deg=-25.0),
            ZooPlacement("stackable_bowls", prefix="bowls_", pos=(0.36, -0.24, 0.0), yaw_deg=180.0, params={"gap_m": 0.015}),
            ZooPlacement("heavy_vs_hollow_box", prefix="ubox1_", pos=(0.31, -0.05, 0.0), params={"mass_kg": 0.20, "half_extents": (0.026, 0.026, 0.050), "rgba": (0.58, 0.30, 0.72, 1.0)}),
            ZooPlacement("heavy_vs_hollow_box", prefix="ubox2_", pos=(0.31, 0.02, 0.0), params={"mass_kg": 0.20, "half_extents": (0.026, 0.026, 0.050), "rgba": (0.58, 0.30, 0.72, 1.0)}),
            ZooPlacement("heavy_vs_hollow_box", prefix="box3_", pos=(0.57, 0.07, 0.0), params={"mass_kg": 0.25, "half_extents": (0.027, 0.027, 0.052), "rgba": (0.76, 0.55, 0.22, 1.0)}),
            ZooPlacement("heavy_vs_hollow_box", prefix="box4_", pos=(0.55, 0.20, 0.0), params={"mass_kg": 0.25, "half_extents": (0.027, 0.027, 0.052), "rgba": (0.30, 0.42, 0.68, 1.0)}),
        ]
        meta["clutter_bodies"] = [
            "mug1_mug",
            "mug2_mug",
            "bowls_primary",
            "bowls_secondary",
            "ubox1_box",
            "ubox2_box",
            "box3_box",
            "box4_box",
        ]
        meta["total_object_count"] = 10
        prompt = (
            "Relocate the green blocking box to a free edge slot, then pick up the translucent "
            "tall glass and place it into the open tabletop pocket without knocking neighbor clutter."
        )
        return placements, prompt, DisturbanceManager(dist_list), False, meta

    raise ValueError(f"Unknown scenario {scenario!r}. Expected one of {ALL_SCENARIOS}")


def _evaluate_episode_outcome(
    scenario: str,
    env: Sim2RealWorkcellEnv,
    trace: EpisodeTrace,
    init_state: dict[str, Any],
    meta: dict[str, Any],
) -> tuple[bool, str, dict[str, Any]]:
    """Measure physical post-episode world state cleanly outside the robot boundary."""
    peak_force = max((t.execution.peak_force_n for t in trace.turns if t.execution is not None), default=0.0)
    metrics: dict[str, Any] = dict(meta)
    metrics["turns"] = len(trace.turns)
    metrics["peak_force_n"] = round(float(peak_force), 2)

    if scenario == "tall_glass":
        pos_end = env.body_pos("glass_glass")
        pos_0 = init_state["glass_pos"]
        R = env.data.xmat[env.model.body("glass_glass").id].reshape(3, 3)
        tilt_deg = float(np.rad2deg(np.arccos(np.clip(R[2, 2], -1.0, 1.0))))
        disp_xy = float(np.linalg.norm(pos_end[:2] - pos_0[:2]))
        metrics.update({"disp_xy_m": round(disp_xy, 3), "end_tilt_deg": round(tilt_deg, 1)})
        ok = disp_xy >= 0.08 and tilt_deg < 30.0 and trace.status == "DONE"
        reason = "Clean transport" if ok else f"Slip/tip failure (disp={disp_xy:.2f} m, tilt={tilt_deg:.1f} deg, status={trace.status})"
        return ok, reason, metrics

    if scenario == "mug_with_handle":
        pos_end = env.body_pos("mug_mug")
        pos_0 = init_state["mug_pos"]
        R = env.data.xmat[env.model.body("mug_mug").id].reshape(3, 3)
        tilt_deg = float(np.rad2deg(np.arccos(np.clip(R[2, 2], -1.0, 1.0))))
        disp_xy = float(np.linalg.norm(pos_end[:2] - pos_0[:2]))
        metrics.update({"disp_xy_m": round(disp_xy, 3), "end_tilt_deg": round(tilt_deg, 1)})
        ok = disp_xy >= 0.08 and tilt_deg < 35.0 and trace.status == "DONE"
        reason = "Clean mug transport" if ok else f"Mug failure (disp={disp_xy:.2f} m, tilt={tilt_deg:.1f} deg)"
        return ok, reason, metrics

    if scenario == "stackable_bowls":
        p_end = env.body_pos("bowls_primary")
        s_end = env.body_pos("bowls_secondary")
        p_disp = float(np.linalg.norm(p_end[:2] - init_state["primary_pos"][:2]))
        s_disp = float(np.linalg.norm(s_end[:2] - init_state["secondary_pos"][:2]))
        moved_one = max(p_disp, s_disp) >= 0.08 and min(p_disp, s_disp) < 0.035 and trace.status == "DONE"
        metrics.update({"primary_disp_m": round(p_disp, 3), "secondary_disp_m": round(s_disp, 3)})
        reason = (
            "Separated touching bowls cleanly"
            if moved_one
            else f"Mask merge/disturbance (p_disp={p_disp:.3f} m, s_disp={s_disp:.3f} m)"
        )
        return moved_one, reason, metrics

    if scenario == "heavy_vs_hollow_box":
        b_end = env.body_pos("box_box")
        b_disp = float(np.linalg.norm(b_end[:2] - init_state["box_pos"][:2]))
        metrics["box_disp_m"] = round(b_disp, 3)
        ok = b_disp >= 0.08 and "EVENT_SLIP" not in trace.interrupts_encountered and trace.status == "DONE"
        reason = (
            f"Carried {meta.get('box_variant', '')} box cleanly"
            if ok
            else f"Mass adaptation failure (disp={b_disp:.3f} m, interrupts={trace.interrupts_encountered})"
        )
        return ok, reason, metrics

    if scenario == "blocked_drawer":
        slide_q = env.joint_qpos("drawer_slide")
        saw_jam = "EVENT_JAM" in trace.interrupts_encountered
        released = env.finger_width_m > 0.05
        metrics.update({"drawer_slide_m": round(slide_q, 4), "saw_jam_interrupt": saw_jam})
        ok = slide_q >= 0.045 and saw_jam and released and trace.status == "DONE"
        reason = (
            "Hit 40% physical stop, detected EVENT_JAM, recovered safely"
            if ok
            else f"Jam/recovery failed (slide={slide_q:.3f} m, saw_jam={saw_jam}, released={released})"
        )
        return ok, reason, metrics

    if scenario == "soft_cloth":
        c0_end = env.body_pos("cloth_spine_0")
        c3_end = env.body_pos("cloth_spine_3")
        disp0 = float(np.linalg.norm(c0_end[:2] - init_state["c0_pos"][:2]))
        disp3 = float(np.linalg.norm(c3_end[:2] - init_state["c3_pos"][:2]))
        # Measure cloth stretch/bunching vs initial span (deformable ablation logging!)
        init_span = float(np.linalg.norm(init_state["c3_pos"][:2] - init_state["c0_pos"][:2]))
        end_span = float(np.linalg.norm(c3_end[:2] - c0_end[:2]))
        deform_ratio = end_span / max(init_span, 1e-4)
        metrics.update(
            {
                "edge_disp_m": round(max(disp0, disp3), 3),
                "span_compression_ratio": round(deform_ratio, 3),
            }
        )
        ok = max(disp0, disp3) >= 0.055 and trace.status == "DONE"
        reason = (
            f"Deformable route succeeded (disp={max(disp0, disp3):.3f} m, span_ratio={deform_ratio:.2f})"
            if ok
            else f"Deformable loss (disp={max(disp0, disp3):.3f} m, span_ratio={deform_ratio:.2f})"
        )
        return ok, reason, metrics

    if scenario == "gauntlet":
        glass_end = env.body_pos("glass_glass")
        glass_0 = init_state["glass_pos"]
        Rg = env.data.xmat[env.model.body("glass_glass").id].reshape(3, 3)
        tilt_deg = float(np.rad2deg(np.arccos(np.clip(Rg[2, 2], -1.0, 1.0))))
        disp_xy = float(np.linalg.norm(glass_end[:2] - glass_0[:2]))
        slide_q = env.joint_qpos("drawer_slide")
        saw_jam = "EVENT_JAM" in trace.interrupts_encountered
        released = env.finger_width_m > 0.05
        metrics.update(
            {
                "glass_disp_m": round(disp_xy, 3),
                "glass_tilt_deg": round(tilt_deg, 1),
                "drawer_slide_m": round(slide_q, 4),
                "saw_jam_interrupt": saw_jam,
            }
        )
        ok = (
            disp_xy >= 0.08
            and tilt_deg < 30.0
            and slide_q >= 0.038
            and saw_jam
            and released
            and trace.status == "DONE"
        )
        reason = (
            "Gauntlet passed: calibrated drift, transported slippery glass, and safely recovered from drawer jam"
            if ok
            else f"Gauntlet failed (disp={disp_xy:.2f}m, tilt={tilt_deg:.1f}deg, slide={slide_q:.3f}m, jam={saw_jam}, status={trace.status})"
        )
        return ok, reason, metrics

    if scenario == "dense_clutter":
        blk_disp = float(np.linalg.norm(env.body_pos("blk_box")[:2] - init_state["blk_pos"][:2]))
        tgt_disp = float(np.linalg.norm(env.body_pos("tgt_glass")[:2] - init_state["tgt_pos"][:2]))
        Rt = env.data.xmat[env.model.body("tgt_glass").id].reshape(3, 3)
        tgt_tilt = float(np.rad2deg(np.arccos(np.clip(Rt[2, 2], -1.0, 1.0))))
        knocked: list[str] = []
        for bname in meta.get("clutter_bodies", []):
            p0 = init_state["clutter_pos"][bname]
            p1 = env.body_pos(bname)
            c_disp = float(np.linalg.norm(p1[:2] - p0[:2]))
            Rc = env.data.xmat[env.model.body(bname).id].reshape(3, 3)
            c_tilt = float(np.rad2deg(np.arccos(np.clip(Rc[2, 2], -1.0, 1.0))))
            if c_disp > 0.045 or c_tilt > 30.0:
                knocked.append(f"{bname}(disp={c_disp:.2f}m,tilt={c_tilt:.0f}deg)")
        metrics.update(
            {
                "blocker_disp_m": round(blk_disp, 3),
                "target_disp_m": round(tgt_disp, 3),
                "target_tilt_deg": round(tgt_tilt, 1),
                "n_knocked_clutter": len(knocked),
                "knocked_clutter": knocked,
            }
        )
        ok = (
            blk_disp >= 0.08
            and tgt_disp >= 0.08
            and tgt_tilt < 30.0
            and len(knocked) == 0
            and trace.status == "DONE"
        )
        reason = (
            "10-object dense clutter passed: blocker parked, target moved upright, zero clutter knocked"
            if ok
            else f"Dense clutter failed (blk={blk_disp:.2f}m, tgt={tgt_disp:.2f}m, tilt={tgt_tilt:.1f}deg, knocked={knocked}, status={trace.status})"
        )
        return ok, reason, metrics

    return False, f"No evaluator for {scenario}", metrics


def run_episode(
    scenario: str,
    regime: str = "S0_Nominal",
    *,
    seed: int = 42,
    vlm_mode: str = "mock",
    vlm_model: str | None = None,
    denoise_depth: bool = True,
    record_mp4: bool = False,
    out_dir: str | Path = "sim2real/outputs",
    heavy_box: bool | None = None,
    img_width: int = 240,
    img_height: int = 180,
    env_context_factory: Callable[[Sim2RealWorkcellEnv, str, str], Any] | None = None,
) -> EpisodeScorecard:
    """Execute one complete Sim-to-Real stress episode end-to-end and return its scorecard."""
    noise_cfg, mismatch_cfg = REGIME_PRESETS[regime]
    placements, prompt, dist_mgr, use_bowl, meta = _build_scenario_config(
        scenario, regime, seed, heavy_box=heavy_box
    )
    env = Sim2RealWorkcellEnv(
        placements,
        sensor_noise=noise_cfg,
        physics_mismatch=mismatch_cfg,
        disturbances=dist_mgr,
        include_target_bowl=use_bowl,
        seed=seed,
    )
    boundary = RealRobotSensorBoundary(env, denoise_depth=denoise_depth)

    if vlm_mode == "mock":
        backend = create_vlm_backend("mock", mock_fn=_make_scenario_mock_planner(scenario))
    else:
        backend = create_vlm_backend(vlm_mode, model=vlm_model)

    reasoner = ClosedLoopPhysicalReasoner(
        boundary,
        backend,
        img_width=img_width,
        img_height=img_height,
        aux_camera_name="front_cam",
    )

    init_state: dict[str, Any] = {}
    if scenario == "tall_glass":
        init_state["glass_pos"] = env.body_pos("glass_glass")
    elif scenario == "mug_with_handle":
        init_state["mug_pos"] = env.body_pos("mug_mug")
    elif scenario == "stackable_bowls":
        init_state["primary_pos"] = env.body_pos("bowls_primary")
        init_state["secondary_pos"] = env.body_pos("bowls_secondary")
    elif scenario == "heavy_vs_hollow_box":
        init_state["box_pos"] = env.body_pos("box_box")
    elif scenario == "soft_cloth":
        init_state["c0_pos"] = env.body_pos("cloth_spine_0")
        init_state["c3_pos"] = env.body_pos("cloth_spine_3")
    elif scenario == "gauntlet":
        init_state["glass_pos"] = env.body_pos("glass_glass")
    elif scenario == "dense_clutter":
        init_state["blk_pos"] = env.body_pos("blk_box")
        init_state["tgt_pos"] = env.body_pos("tgt_glass")
        init_state["clutter_pos"] = {b: env.body_pos(b) for b in meta.get("clutter_bodies", [])}

    max_ep_turns = 10 if scenario in ("gauntlet", "dense_clutter") else 8
    mp4_path: str | None = None
    t0 = time.perf_counter()
    if env_context_factory is not None:
        with env_context_factory(env, prompt, backend.name) as ctx_cb:
            on_turn = getattr(ctx_cb, "update_status", None)
            trace = reasoner.run_task(prompt, max_turns=max_ep_turns, on_turn_status=on_turn)
    elif record_mp4:
        ensure_ffmpeg_on_path()
        out_p = Path(out_dir) / f"{scenario}_{regime}_seed{seed}.mp4"
        with DualViewMP4Recorder(
            env,
            out_p,
            task_prompt=prompt,
            backend_name=backend.name,
            step_stride=90,
            fps=20,
        ) as rec:
            trace = reasoner.run_task(prompt, max_turns=max_ep_turns, on_turn_status=rec.update_status)
        mp4_path = str(out_p)
    else:
        trace = reasoner.run_task(prompt, max_turns=max_ep_turns)
    wall_t = time.perf_counter() - t0

    passed, reason, metrics = _evaluate_episode_outcome(scenario, env, trace, init_state, meta)
    metrics["disturbance_events"] = [d.kind for d in env.disturbances.events]
    return EpisodeScorecard(
        scenario=scenario,
        regime=regime,
        seed=seed,
        passed=passed,
        reason=reason,
        wall_time_s=round(wall_t, 2),
        sim_time_s=round(float(env.data.time), 2),
        total_sim_steps=trace.total_sim_steps,
        peak_force_n=float(metrics["peak_force_n"]),
        interrupts=list(trace.interrupts_encountered),
        metrics=metrics,
        video_path=mp4_path,
    )


def format_scorecard_table(cards: Sequence[EpisodeScorecard]) -> str:
    """Format clean ASCII summary table across all completed episodes."""
    lines = [
        "Scenario             | Regime              | Pass | Wall(s) | Fmax(N) | Note",
        "-" * 96,
    ]
    for c in cards:
        lines.append(
            f"{c.scenario:<20} | {c.regime:<19} | {'OK' if c.passed else 'FAIL':<4} | "
            f"{c.wall_time_s:7.2f} | {c.peak_force_n:7.2f} | {c.reason}"
        )
    n_ok = sum(1 for c in cards if c.passed)
    lines.append("-" * 96)
    lines.append(f"Summary: {n_ok}/{len(cards)} passed ({100.0 * n_ok / max(1, len(cards)):.1f}%)")
    return "\n".join(lines)


def run_suite(
    scenarios: Sequence[str] = OBJECT_CATEGORIES,
    regimes: Sequence[str] = ("S0_Nominal",),
    *,
    episodes_per_combo: int = 1,
    seed: int = 42,
    vlm_mode: str = "mock",
    vlm_model: str | None = None,
    record_mp4: bool = False,
    out_dir: str | Path = "sim2real/outputs",
) -> list[EpisodeScorecard]:
    """Run full Sim-to-Real matrix, save scorecard JSON, and print summary."""
    cards: list[EpisodeScorecard] = []
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    for sc in scenarios:
        for reg in regimes:
            for ep in range(int(episodes_per_combo)):
                # Alternate hollow (0.15 kg) and heavy (1.80 kg) on box trials when multiple episodes run
                hb = bool(ep % 2) if (sc == "heavy_vs_hollow_box" and episodes_per_combo > 1) else (True if sc == "heavy_vs_hollow_box" and ep == 0 else None)
                card = run_episode(
                    sc,
                    reg,
                    seed=seed + ep,
                    vlm_mode=vlm_mode,
                    vlm_model=vlm_model,
                    record_mp4=record_mp4,
                    out_dir=out_root,
                    heavy_box=hb,
                )
                cards.append(card)

    scorecard_path = out_root / "scorecard.json"
    scorecard_path.write_text(json.dumps([asdict(c) for c in cards], indent=2), encoding="utf-8")
    return cards


def main() -> None:
    parser = argparse.ArgumentParser(description="Headless M4 Sim-to-Real Multi-Object Benchmark Runner")
    parser.add_argument("--scenarios", nargs="+", default=list(OBJECT_CATEGORIES), choices=list(ALL_SCENARIOS))
    parser.add_argument("--regimes", nargs="+", default=["S0_Nominal"], choices=list(REGIME_PRESETS))
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vlm", default="mock", choices=["mock", "gemini", "vertex", "qwen", "auto"])
    parser.add_argument("--vlm-model", default=None)
    parser.add_argument("--record-mp4", action="store_true")
    parser.add_argument("--out-dir", default="sim2real/outputs")
    args = parser.parse_args()

    cards = run_suite(
        scenarios=args.scenarios,
        regimes=args.regimes,
        episodes_per_combo=args.episodes,
        seed=args.seed,
        vlm_mode=args.vlm,
        vlm_model=args.vlm_model,
        record_mp4=args.record_mp4,
        out_dir=args.out_dir,
    )
    print(format_scorecard_table(cards))
    print(f"Saved JSON scorecard -> {Path(args.out_dir) / 'scorecard.json'}")


if __name__ == "__main__":
    main()
