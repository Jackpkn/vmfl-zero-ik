"""Live Gemini 4 Vision + 3D VMFL + 7-DoF MIHC + Zero-IK RPFC End-to-End Runner.

Uses ``strict_live=True`` so Layer 1 MUST ground the real MuJoCo rendered RGB-D
camera images via live Gemini 4 on Vertex AI (or ``GEMINI_API_KEY`` via Interactions
API) — ZERO offline fallback, ZERO simulator ground-truth pose cheating!

Executes the two hardest end-to-end 7-DoF Franka Panda tasks:
  A. Unseen Fragile Glass Barrier + Heavy Sticky Block + 3-Stage Contact-Triggered Retract
  B. Zero-Retraining Language Switch ("Push the blue block to the yellow zone")
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

from vmfl_stack.unified_agent import UnifiedVMFLAgent, collect_7dof_noisy_demos
from vmfl_stack.vlm_semantic_planner import GeminiVLMPlanner, VertexGeminiVLMPlanner
from vmfl_stack.vmfl_3d_field_net import DifferentiableHarmonicPDE3D, train_3d_field_predictor
from vmfl_stack.workcell_env import BlockSpec, ObstacleSpec3D, WorkcellConfig


def main() -> None:
    print("=" * 80)
    print("LIVE GEMINI 4 VISION + 3D VMFL + 7-DoF MIHC + ZERO-IK 7-DoF RPFC")
    print("=" * 80)

    # Prefer direct GEMINI_API_KEY if set in workspace .env; else Vertex AI ADC (gemini-4-argon)
    g_direct = GeminiVLMPlanner(strict_live=True)
    if g_direct.api_key:
        planner = g_direct
        print("[Layer 1] Using direct Gemini Interactions API (strict_live=True)")
    else:
        planner = VertexGeminiVLMPlanner(strict_live=True)
        print(f"[Layer 1] Using live Vertex AI Gemini 4 ({planner.model_name}, strict_live=True)")

    # Train Layer 2 (3D VMFL) on 4 noisy nominal open-table demos (NO glass barrier, NO blue push!)
    print("\n[Layer 2] Collecting 4 noisy open-table demos & training 3D VMFL FieldNet...")
    t0 = time.perf_counter()
    demos = collect_7dof_noisy_demos(num_demos=4, duration=2.4, seed=42)
    pde = DifferentiableHarmonicPDE3D()
    demo_goals = [d.goal_pos for d in demos[:2]] + [d.contact_ee_pos for d in demos[:1]]
    field_net, losses = train_3d_field_predictor(pde=pde, demo_goals=demo_goals, epochs=40, seed=42)
    print(
        f"  Trained {field_net.num_parameters:,} params ({field_net.memory_bytes_f32/1024:.2f} KB f32) "
        f"in {time.perf_counter()-t0:.1f}s | Adjoint Loss: {losses[0]:.4f} -> {losses[-1]:.4f}"
    )

    agent = UnifiedVMFLAgent(planner=planner, field_net=field_net)

    # --- Live Scenario A: Unseen Fragile Glass Barrier + Heavy Block + 3-Stage Retract ---
    barrier_cfg = WorkcellConfig(
        blocks=(
            BlockSpec(
                name="red_block",
                color_name="red",
                pos=(0.48, 0.00, 0.035),
                mass=1.65,
                friction=0.35,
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
        ),
        obstacles=(
            ObstacleSpec3D(
                name="glass_barrier",
                center=(0.48, -0.175, 0.055),
                half_extents=(0.058, 0.013, 0.055),
                rgba=(0.08, 0.82, 0.88, 1.0),
                material_tag="fragile",
            ),
        ),
    )
    instr_a = "Push the heavy red block to the green zone while avoiding the fragile glass barrier"
    print(f'\n[Live Scenario A] "{instr_a}"')
    res_a = agent.run_episode(
        config=barrier_cfg,
        scenario_name="Live A: Fragile Barrier + 3-Stage Retract",
        instruction=instr_a,
        target_block_name="red_block",
        goal_zone_xy=(0.48, 0.22),
        retract_to_home=True,
        duration=5.8,
        seed=42,
    )
    plan_a = res_a.plan
    print(f"  Live VLM Backend   | {plan_a.backend_name}")
    print(f"  Live VLM Raw JSON  | {planner.last_raw_json}")
    print(
        f"  3D Grounding       | target={np.round(plan_a.target_center, 4)} (err={res_a.perception_error_mm:.1f} mm) | "
        f"goal={np.round(plan_a.goal_center[:2], 4)} | material={plan_a.target_material}"
    )
    print(
        f"  Grounded Obstacles | {[(o.name, np.round(o.center, 4).tolist(), np.round(o.half_extents, 4).tolist(), o.material_tag) for o in plan_a.obstacles]}"
    )
    print(
        f"  7-DoF Execution    | reached_goal={res_a.reached_goal} (err={res_a.final_block_goal_dist_m*100:.1f} cm) | "
        f"hit_barrier={res_a.collided_with_obstacle} | impact={res_a.impact_triggered} ({res_a.impact_latency_ms:.1f} ms)"
    )
    print(
        f"  3-Stage & Stiff    | retracted_home={res_a.retracted_home} ({res_a.retract_dist_m*1000:.1f} mm) | "
        f"K_frag={res_a.mean_k_near_fragile:.1f} < K_open={res_a.mean_k_open:.1f} | 3D PDE={res_a.pde_solve_ms:.1f} ms"
    )

    # Brief pause between live Vertex calls to respect burst QPM cleanly
    time.sleep(3.0)

    # --- Live Scenario B: Zero-Retraining Language Switch (Blue Block -> Yellow Zone) ---
    nom_cfg = WorkcellConfig()
    instr_b = "Push the blue block to the yellow zone"
    print(f'\n[Live Scenario B] "{instr_b}"')
    res_b = agent.run_episode(
        config=nom_cfg,
        scenario_name="Live B: Language Switch (Blue->Yellow)",
        instruction=instr_b,
        target_block_name="blue_block",
        goal_zone_xy=(0.61, 0.22),
        duration=3.2,
        seed=42,
    )
    plan_b = res_b.plan
    print(f"  Live VLM Backend   | {plan_b.backend_name}")
    print(f"  Live VLM Raw JSON  | {planner.last_raw_json}")
    print(
        f"  3D Grounding       | target={np.round(plan_b.target_center, 4)} (err={res_b.perception_error_mm:.1f} mm) | "
        f"goal={np.round(plan_b.goal_center[:2], 4)}"
    )
    print(
        f"  7-DoF Execution    | reached_goal={res_b.reached_goal} (err={res_b.final_block_goal_dist_m*100:.1f} cm) | "
        f"hit_barrier={res_b.collided_with_obstacle}"
    )

    assert (
        res_a.reached_goal
        and (not res_a.collided_with_obstacle)
        and res_a.retracted_home
        and res_a.impact_triggered
        and 0.0 <= res_a.impact_latency_ms <= 12.0
    ), f"Live Scenario A failed! lat={res_a.impact_latency_ms:.1f}ms"
    assert res_b.reached_goal, "Live Scenario B failed!"
    print("\nALL LIVE GEMINI 4 + 3D VMFL + 7-DoF MIHC + ZERO-IK RPFC SCENARIOS PASSED!")


if __name__ == "__main__":
    main()
