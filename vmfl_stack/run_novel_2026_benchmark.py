"""Run the Novel 2026 Closed-Loop Reflex Stress Benchmark on 7-DoF Franka Panda MuJoCo.

Tests 3 capabilities that existing single-shot/kinematic VLAs & rigid controllers fail:
  A. Pop-Up / Moving Fragile Glass Barrier -> Online Warm-Started 3D Harmonic Field Re-Morphing
  B. Mid-Push External Lateral Kick -> Sensorless 7-DoF MIHC Slip Detection + Autonomous SO(3) Recovery
  C. Unseen +2.8 cm Fragile Wall Offset -> Anisotropic 3x3 SPD K(x) + Sensorless MIHC Force Admittance
"""

from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from vmfl_stack.closed_loop_reflex_agent import run_novel_2026_stress_benchmark


def main() -> None:
    weights_npz = Path(__file__).resolve().parent / "kaggle_outputs" / "vmfl_3d_voxel_weights.npz"
    use_weights = weights_npz if weights_npz.is_file() else None

    print("=" * 94)
    print("NOVEL 2026 CLOSED-LOOP REFLEX BENCHMARK (7-DoF FRANKA PANDA | ZERO F/T SENSOR | ZERO IK)")
    print(f"Field Backbone: {use_weights.name if use_weights else 'NeuralFieldPredictor3D'}")
    print("=" * 94)

    results = run_novel_2026_stress_benchmark(weights_npz=use_weights, seed=42)

    for sc_key, (base, reflex) in results.items():
        print(f"\n[{sc_key}]")
        for r in (base, reflex):
            extra = ""
            if r.field_remorph_count > 0:
                extra += f" | remorphs={r.field_remorph_count} ({r.mean_remorph_ms:.1f}ms)"
            if r.slip_recovery_triggered:
                extra += f" | slip_reflex={r.slip_detection_source}"
            if sc_key == "C_fragile_wall_offset":
                extra += f" | peak_F={r.peak_obstacle_force_n:.1f}N | impulse={r.wall_contact_impulse_ns:.2f}N*s"
            print(
                f"  {r.policy_name:44s} | ok={str(r.reached_goal):5s} err={r.final_block_goal_dist_m*100:5.1f}cm "
                f"| hit={str(r.collided_with_obstacle):5s} | impacts={r.mihc_impact_count}{extra}"
            )

    base_a, ref_a = results["A_moving_fragile_barrier"]
    base_b, ref_b = results["B_mid_push_lateral_kick"]
    base_c, ref_c = results["C_fragile_wall_offset"]

    print("\n" + "=" * 94)
    print("SUMMARY VERDICT:")
    print(f"  A (Moving Fragile Barrier):  Static hit={base_a.collided_with_obstacle}  -> Reflex hit={ref_a.collided_with_obstacle}, ok={ref_a.reached_goal} ({ref_a.field_remorph_count} live 3D PDE remorphs @ {ref_a.mean_remorph_ms:.1f}ms)")
    print(f"  B (Mid-Push Lateral Kick):   Static ok={base_b.reached_goal} ({base_b.final_block_goal_dist_m*100:.1f}cm) -> Reflex ok={ref_b.reached_goal} ({ref_b.final_block_goal_dist_m*100:.1f}cm, trigger={ref_b.slip_detection_source})")
    print(f"  C (Fragile Wall Offset):     Rigid peakF={base_c.peak_obstacle_force_n:.1f}N ({base_c.wall_contact_impulse_ns:.2f}N*s) -> Aniso+MIHC peakF={ref_c.peak_obstacle_force_n:.1f}N ({ref_c.wall_contact_impulse_ns:.2f}N*s), ok={ref_c.reached_goal}")
    print("=" * 94)


if __name__ == "__main__":
    main()
