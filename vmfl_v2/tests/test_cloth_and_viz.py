"""Real-MuJoCo tests for live 3D motion-planning visualization and cloth folding."""

from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import vmfl_v2  # noqa: F401
import mujoco
import numpy as np

from vmfl_v2.closed_loop_agent import ClosedLoopPhysicalReasoner
from vmfl_v2.esdf_grid import ObstacleOBB3D
from vmfl_v2.interactive_session import (
    AVAILABLE_SCENES,
    InteractiveRobotSession,
    SceneSpecOptions,
    build_interactive_env,
)
from vmfl_v2.motion_viz import MotionVizState, render_motion_viz_into_scene, trace_harmonic_streamline
from vmfl_v2.placement_safety import project_world_disk_to_box_yxyx
from vmfl_v2.se3_field_net import SE3HarmonicPDE3D
from vmfl_v2.sensor_boundary import RealRobotSensorBoundary
from vmfl_v2.vlm_reasoner import MockVLMBackend, VLMPlanDecision


def test_motion_viz_renders_pde_rrt_obb_triad_ring_and_force_geoms() -> None:
    """MotionVizState renders streamlines, RRT paths, OBBs, pose triad, safety rings, and MIHC force."""
    m = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body pos="0 0 0"><geom type="box" size="0.1 0.1 0.1"/></body></worldbody></mujoco>'
    )
    scn = mujoco.MjvScene(m, maxgeom=200)
    viz = MotionVizState(enabled=True)

    pde = SE3HarmonicPDE3D()
    u_grid, _ = pde.solve(np.zeros((pde.nx, pde.ny, pde.nz)), np.array([0.55, 0.12, 0.18]))
    pts = trace_harmonic_streamline(pde, u_grid, np.array([0.36, -0.14, 0.22]), np.array([0.55, 0.12, 0.18]))
    assert pts.shape[0] >= 4

    viz.set_planned_path(pts, planner_kind="harmonic_pde", goal_xyz=np.array([0.55, 0.12, 0.18]))
    viz.set_obstacles(
        [
            ObstacleOBB3D(
                center=np.array([0.46, 0.0, 0.06]),
                half_extents=np.array([0.04, 0.04, 0.06]),
                yaw_rad=0.4,
                is_fragile=False,
            )
        ]
    )
    viz.set_target_pose(np.array([0.55, 0.12, 0.10]), np.eye(3))
    viz.set_placement_footprint(np.array([0.55, 0.12, 0.0]), radius_m=0.04, is_safe=False)
    viz.set_free_slot(np.array([0.34, -0.22, 0.0]), radius_m=0.04)
    viz.update_live_state(np.array([0.40, -0.10, 0.20]), np.array([0.0, 0.0, 5.5]))
    viz.update_live_state(np.array([0.44, -0.05, 0.20]), np.array([0.0, 0.0, 6.0]))

    # Default clean trajectory-only mode renders planned path + goal + trail (zero red obstacle boxes!)
    n_clean = render_motion_viz_into_scene(scn, viz)
    assert n_clean >= 4 and scn.ngeom == n_clean
    assert all(int(scn.geoms[i].type) != int(mujoco.mjtGeom.mjGEOM_BOX) for i in range(n_clean))

    # Optional full debug mode enables OBBs, pose triad, safety rings, and MIHC force arrow
    viz.show_obstacles = True
    viz.show_debug_extras = True
    n = render_motion_viz_into_scene(scn, viz)
    assert n >= 30 and scn.ngeom == n and n <= scn.maxgeom

    # RRT-Connect path mode renders gold waypoints cleanly
    viz.set_planned_path(
        np.array([[0.35, -0.15, 0.20], [0.45, -0.05, 0.28], [0.55, 0.10, 0.18]]),
        planner_kind="rrt_connect",
    )
    n_rrt = render_motion_viz_into_scene(scn, viz)
    assert n_rrt >= 20

    # Small maxgeom cap must never overflow
    tiny_scn = mujoco.MjvScene(m, maxgeom=10)
    n_tiny = render_motion_viz_into_scene(tiny_scn, viz)
    assert n_tiny <= 10 and tiny_scn.ngeom == n_tiny

    # Disabling viz clears scene immediately
    viz.enabled = False
    assert render_motion_viz_into_scene(scn, viz) == 0
    assert scn.ngeom == 0


def test_cloth_scene_closed_loop_fold_in_half_stays_folded() -> None:
    """Closed-loop VLM agent folds the soft towel in half on --scene cloth and it stays folded under gravity."""
    assert "cloth" in AVAILABLE_SCENES
    env = build_interactive_env(SceneSpecOptions(scene="cloth", seed=42, timestep=0.002))
    boundary = RealRobotSensorBoundary(env)
    viz = MotionVizState(enabled=True)

    p0_init = env.body_pos("towel_spine_0").copy()
    p5_init = env.body_pos("towel_spine_5").copy()
    dist_init = float(np.linalg.norm(p5_init[:2] - p0_init[:2]))
    assert dist_init >= 0.15

    def _planner(step: int, rgb: np.ndarray, prompt: str, tel, hist) -> VLMPlanDecision:
        cur_rgbd = boundary.capture_rgbd("overhead_cam", 240, 180)
        if step == 0:
            b_left = project_world_disk_to_box_yxyx(cur_rgbd, p0_init + np.array([0.0, 0.03, 0.0]), radius_m=0.036)
            return VLMPlanDecision(
                reasoning="Grasp the left corner of the unfolded towel.",
                primitive="approach_and_grasp",
                box_yxyx=b_left,
                affordance_type="deformable_end",
            )
        if step == 1:
            b_right = project_world_disk_to_box_yxyx(cur_rgbd, p5_init + np.array([0.0, 0.03, 0.0]), radius_m=0.036)
            return VLMPlanDecision(
                reasoning="Fold the left end smoothly over onto the right end.",
                primitive="deformable_route",
                box_yxyx=b_right,
                affordance_type="flat_surface",
            )
        return VLMPlanDecision(reasoning="Towel is neatly folded in half.", primitive="DONE")

    agent = ClosedLoopPhysicalReasoner(
        boundary,
        MockVLMBackend(planner_fn=_planner),
        img_width=240,
        img_height=180,
        enable_auto_extrinsic_cal=False,
        viz=viz,
    )
    trace = agent.run_task("Fold the cloth in half.", max_turns=4)
    assert trace.status == "DONE"
    assert trace.turns[0].execution is not None and trace.turns[0].execution.success
    assert trace.turns[1].execution is not None and trace.turns[1].execution.success

    # Settle under gravity to confirm cloth stays folded (does not spring open!)
    for _ in range(120):
        mujoco.mj_step(env.model, env.data)
    p0_end = env.body_pos("towel_spine_0")
    p5_end = env.body_pos("towel_spine_5")
    dist_end = float(np.linalg.norm(p5_end[:2] - p0_end[:2]))
    assert dist_end < 0.095, f"Cloth did not stay folded in half: dist_end={dist_end*100:.1f} cm (started {dist_init*100:.1f} cm)"

    # Verify live 3D overlay scene renders cleanly with active geoms from the fold episode
    scn = mujoco.MjvScene(env.model, maxgeom=400)
    assert render_motion_viz_into_scene(scn, viz) >= 15


def test_interactive_session_supports_cloth_scene_and_viz_toggle() -> None:
    """InteractiveRobotSession supports /scene cloth and live /viz toggling cleanly."""
    backend = MockVLMBackend(
        planner_fn=lambda step, rgb, prompt, tel, hist: VLMPlanDecision(reasoning="Done", primitive="DONE")
    )
    sess = InteractiveRobotSession(
        backend,
        SceneSpecOptions(scene="cloth", seed=42),
        headless=True,
        img_width=120,
        img_height=90,
        enable_viz=True,
    )
    try:
        assert sess.scene_opts.scene == "cloth"
        assert sess.viz.enabled is False  # disabled automatically in headless mode
        assert sess._handle_command("/viz") is True
        assert sess.viz.enabled is True
        assert sess._handle_command("/viz") is True
        assert sess.viz.enabled is False
        assert sess._handle_command("/scene kitchen") is True
        assert sess._handle_command("/scene cloth") is True
        assert sess.scene_opts.scene == "cloth"
    finally:
        sess.close()
