"""Run the 5-Step Long-Horizon Actuated Gripper + Upright Cup Benchmark (7-DoF Franka Panda).

Tests 3 full 5-step long-horizon compositional manipulation episodes in real
7-DoF MuJoCo physics (actuated 2-finger friction grasp, ZERO fake welds,
ZERO F/T sensor, ZERO IK):
  1. LH1_heavy_filled_cup_5step:
       Clear red blocker off green coaster -> navigate over fragile glass divider ->
       grasp unknown heavy filled cup (0.52 kg / 5.1 N) -> carry upright (< 5 deg tilt)
       over glass divider -> sensorless MIHC soft touch-down onto coaster -> retract Home.
  2. LH2_empty_cup_zero_retrain:
       Unseen 3.5x lighter empty cup (0.15 kg / 1.5 N) — zero retraining! Sensorless
       MIHC auto-adapts payload gravity compensation & gentle touch-down threshold.
  3. LH3_adversarial_grasp_miss_recovery:
       Forced grasp miss on Attempt 1 -> sensorless MIHC + jaw check detects empty grasp ->
       live RGB-D re-grounds cup -> autonomously retries grasp -> finishes all 5 steps!
"""

from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from vmfl_stack.gripper_cup_env import CupSpec, CupWorkcellConfig
from vmfl_stack.long_horizon_cup_agent import LongHorizonCupAgent


def main() -> None:
    agent = LongHorizonCupAgent(seed=42)
    scenarios = [
        ("LH1_heavy_filled_cup_5step", CupWorkcellConfig(cup=CupSpec(mass=0.52)), False),
        ("LH2_empty_cup_zero_retrain", CupWorkcellConfig(cup=CupSpec(mass=0.15)), False),
        ("LH3_adversarial_grasp_miss", CupWorkcellConfig(cup=CupSpec(mass=0.52)), True),
    ]

    print("=" * 100)
    print("REAL 7-DoF FRANKA PANDA 2-FINGER GRIPPER: 5-STEP LONG-HORIZON UPRIGHT CUP BENCHMARK")
    print("(Real MuJoCo friction grasp | ZERO fake welds | ZERO F/T sensor | ZERO IK)")
    print("=" * 100)

    all_ok = True
    for name, cfg, adv_miss in scenarios:
        res = agent.run_episode(config=cfg, scenario_name=name, adversarial_first_grasp_miss=adv_miss, seed=42)
        all_ok = all_ok and res.success
        print(
            f"\n[{res.scenario_name}]  SUCCESS={res.success}  ({len(res.steps_completed)}/5 steps in {res.total_sim_s:.2f}s sim / {res.wall_time_s:.1f}s wall)"
        )
        print(f"  Steps:          {' -> '.join(res.steps_completed)}")
        print(
            f"  Cup Placement:  coaster_err={res.final_cup_coaster_dist_m*100:.1f}cm | "
            f"max_tilt={res.max_cup_tilt_deg:.2f} deg | final_tilt={res.final_cup_tilt_deg:.2f} deg | "
            f"perc_err={res.perception_cup_err_mm:.1f}mm"
        )
        print(
            f"  Safety & MIHC:  arm_hit={res.arm_hit_divider} | cup_hit={res.cup_hit_divider} | "
            f"weight_est={res.mihc_estimated_cup_weight_n:.2f}N (true={res.true_cup_weight_n:.2f}N) | "
            f"touchdown={res.mihc_touchdown_triggered} (peak_F={res.peak_cup_place_force_n:.1f}N) | "
            f"retries={res.grasp_retry_count} | retracted={res.retracted_home}"
        )

    assert all_ok, "One or more 5-step long-horizon cup scenarios failed!"
    print("\nALL 3 REAL 5-STEP LONG-HORIZON GRIPPER + UPRIGHT CUP SCENARIOS PASSED!")


if __name__ == "__main__":
    main()
