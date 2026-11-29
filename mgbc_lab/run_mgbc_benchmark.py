"""Full Standalone Head-to-Head Real-Physics Benchmark for MGBC (All 3 Pillars, 7 Regimes).

Completely isolated inside ``mgbc_lab/`` (zero imports from ``vmfl_v2/`` or ``vmfl_stack/``).
Tests every Fixed MGBC claim honestly against naive baselines in real MuJoCo physics:
  - Pillar 1 (Deformable Cloth): 1A Standard Towel | 1B Unseen 1.4x Heavy Towel | 1C Snagged Tear Guard
  - Pillar 2 (Cable Topology):   2A +270 deg CCW Post Wrap | 2B -270 deg CW Post Wrap
  - Pillar 3 (Bumped Camera):    3A +28 deg Bump + Shadow | 3B Extreme +110 deg Twist + Shadow
"""

from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import mgbc_lab  # single-thread Apple Silicon BLAS before NumPy

from dataclasses import dataclass
import json

from mgbc_lab.algo1_material_gauge_cloth import ClothFoldConfig, run_cloth_fold_episode
from mgbc_lab.algo2_gauss_braid_cable import CableUntangleConfig, run_cable_untangle_episode
from mgbc_lab.algo3_broyden_wasserstein_vis import BumpedCamConfig, run_bumped_cam_servoing


@dataclass
class MGBCBenchmarkRow:
    pillar: str
    scenario: str
    baseline_passed: bool
    baseline_summary: str
    mgbc_passed: bool
    mgbc_summary: str


def run_all_mgbc_benchmarks() -> list[MGBCBenchmarkRow]:
    rows: list[MGBCBenchmarkRow] = []

    print("=" * 104)
    print("MGBC LAB — STANDALONE REAL-PHYSICS MUJOCO BENCHMARK (CLOTH + GAUSS CABLE + BUMPED-CAMERA BROYDEN)")
    print("=" * 104, flush=True)

    # --- Pillar 1: Intrinsic Material-Gauge Isometric Cloth Folding + Tension Guard ---
    for scen, cfg in [
        ("1A. Standard 20cm Towel Fold", ClothFoldConfig(cloth_size_m=0.20, node_mass=0.012)),
        ("1B. Unseen 1.4x Larger Heavy Towel", ClothFoldConfig(cloth_size_m=0.28, node_mass=0.022)),
        ("1C. Snagged Corner Tear Prevention", ClothFoldConfig(cloth_size_m=0.20, node_mass=0.012, snag_left_corner=True)),
    ]:
        rb = run_cloth_fold_episode(cfg, use_mgbc=False, scenario=scen)
        rm = run_cloth_fold_episode(cfg, use_mgbc=True, scenario=scen)
        rows.append(
            MGBCBenchmarkRow(
                "Pillar 1 (Cloth)",
                scen,
                rb.success,
                f"err={rb.fold_alignment_err_cm:.1f}cm, strain={rb.max_fabric_strain_pct:.1f}%, T={rb.peak_grip_tension_n:.1f}N, rip={rb.ripped_fabric}",
                rm.success,
                f"err={rm.fold_alignment_err_cm:.2f}cm, strain={rm.max_fabric_strain_pct:.1f}%, T={rm.peak_grip_tension_n:.1f}N, yield={rm.tension_yield_triggered}, rip={rm.ripped_fabric}",
            )
        )

    # --- Pillar 2: Open-Curve Gauss Linking Integral (Writhe) Cable Untangling ---
    for scen, cfg in [
        ("2A. +270deg CCW Wrapped Cable", CableUntangleConfig(wrap_sign=+1, goal_xy=(-0.34, 0.16))),
        ("2B. -270deg CW Wrapped Cable", CableUntangleConfig(wrap_sign=-1, goal_xy=(-0.34, -0.16))),
    ]:
        rb = run_cable_untangle_episode(cfg, use_mgbc=False, scenario=scen)
        rm = run_cable_untangle_episode(cfg, use_mgbc=True, scenario=scen)
        rows.append(
            MGBCBenchmarkRow(
                "Pillar 2 (Cable)",
                scen,
                rb.success,
                f"L:{rb.initial_linking_num:+.2f}->{rb.final_linking_num:+.2f}, err={rb.final_goal_err_cm:.1f}cm, T={rb.peak_cable_tension_n:.1f}N, snag={rb.snagged_on_post}",
                rm.success,
                f"L:{rm.initial_linking_num:+.2f}->{rm.final_linking_num:+.2f}, err={rm.final_goal_err_cm:.1f}cm, T={rm.peak_cable_tension_n:.1f}N, snag={rm.snagged_on_post}",
            )
        )

    # --- Pillar 3: Fixed Action-Light Duality (Online Broyden Pullback + Feature-Space Sinkhorn W2) ---
    for scen, yaw in [
        ("3A. Camera Bump +28deg + Shadow", 28.0),
        ("3B. Extreme Twist +110deg + Shadow", 110.0),
    ]:
        cfg = BumpedCamConfig(cam_bump_yaw_deg=yaw, cam_bump_pitch_deg=8.0, add_moving_shadow=True)
        r_naive = run_bumped_cam_servoing(cfg, method="naive_raw_intensity")
        r_stat = run_bumped_cam_servoing(cfg, method="static_calibrated")
        r_fix = run_bumped_cam_servoing(cfg, method="fixed_mgbc_broyden")
        rows.append(
            MGBCBenchmarkRow(
                "Pillar 3 (Vision)",
                scen,
                r_naive.success and r_stat.success,
                f"naive={r_naive.final_xy_err_cm:.1f}cm | static={r_stat.final_xy_err_cm:.1f}cm (jac_err={r_stat.broyden_jacobian_err_deg:.0f}deg)",
                r_fix.success,
                f"xy_err={r_fix.final_xy_err_cm:.2f}cm, W2={r_fix.final_pixel_w2_err:.1f}px, jac_err={r_fix.broyden_jacobian_err_deg:.1f}deg (0 calib!)",
            )
        )

    print(f"\n{'Scenario':<36} | {'Base':<4} | {'MGBC':<4} | Fixed MGBC Telemetry")
    print("-" * 104)
    for r in rows:
        print(
            f"{r.scenario:<36} | {'PASS' if r.baseline_passed else 'FAIL':<4} | "
            f"{'PASS' if r.mgbc_passed else 'FAIL':<4} | {r.mgbc_summary}"
        )
    print("=" * 104, flush=True)

    out_file = Path(__file__).resolve().parent / "mgbc_benchmark_results.json"
    out_file.write_text(json.dumps([r.__dict__ for r in rows], indent=2), encoding="utf-8")
    return rows


if __name__ == "__main__":
    res = run_all_mgbc_benchmarks()
    assert all(r.mgbc_passed for r in res), "One or more MGBC benchmark regimes failed!"
    print("\nALL 7/7 MGBC REAL-PHYSICS BENCHMARK REGIMES PASSED!", flush=True)
