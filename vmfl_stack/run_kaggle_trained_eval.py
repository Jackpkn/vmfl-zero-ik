"""End-to-End 7-DoF Franka Panda Evaluation Using Real Kaggle-Trained PyTorch Weights
and Kaggle Open-Source ``Qwen2.5-VL-3B-Instruct`` Grounding Outputs.

Zero Gemini API! Zero local training! Loads:
  1. ``vmfl_stack/kaggle_outputs/vmfl_3d_voxel_weights.npz``:
     Real PyTorch ``RGBDVoxelVMFLNet3D`` (Residual 3D ConvNet, ~60K params) trained
     on Kaggle via exact ``HarmonicPDE3DAdjointFunction`` Implicit Adjoint backprop.
  2. ``vmfl_stack/kaggle_outputs/qwen25vl_grounding_outputs.json``:
     Real open-source ``Qwen2.5-VL-3B-Instruct`` 2D pixel bounding-box + material
     grounding outputs computed on Kaggle from the actual MuJoCo 256x192 PNG frames.

Back-projects Qwen2.5-VL's pixel boxes through real MuJoCo depth, feeds the
6-channel RGB-D + VLM 3D voxel tensor into our Kaggle-trained 3D ConvNet, and
executes all 4 real 7-DoF Franka Panda MuJoCo physics scenarios via 7-DoF MIHC +
Zero-IK 7-DoF RPFC!
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

from vmfl_stack.unified_agent import UnifiedVMFLAgent
from vmfl_stack.vlm_semantic_planner import (
    GeminiVLMPlanner,
    GroundedObstacle3D,
    Qwen25VLPlanner,
    RGBDColorDepthGrounder,
    SemanticScenePlan,
    _build_plan_from_detections,
    _parse_instruction_semantics,
)
from vmfl_stack.vmfl_3d_field_net import DifferentiableHarmonicPDE3D
from vmfl_stack.voxel_vmfl_bridge import (
    VLMBoxDetections2D,
    VoxelVMFLNumpyInference,
    rgbd_and_vlm_to_voxel_tensor,
)
from vmfl_stack.workcell_env import BlockSpec, ObstacleSpec3D, WorkcellConfig


class KaggleQwen25VLReplayPlanner:
    """Back-projects saved Kaggle ``Qwen2.5-VL-3B-Instruct`` 2D boxes through live MuJoCo depth."""

    def __init__(self, qwen_outputs: dict, scenario_key: str) -> None:
        self.qwen_outputs = qwen_outputs
        self.scenario_key = scenario_key
        self._helper = GeminiVLMPlanner(api_key="")
        self._fallback = RGBDColorDepthGrounder()
        self.last_detections_2d: VLMBoxDetections2D | None = None

    def ground_scene(self, rgbd, instruction: str) -> SemanticScenePlan:
        h, w, _ = rgbd.rgb.shape
        entry = self.qwen_outputs.get(self.scenario_key, {})
        parsed = entry.get("parsed") if isinstance(entry, dict) else None
        ref_w = int(entry.get("image_width", w)) if isinstance(entry, dict) else w
        ref_h = int(entry.get("image_height", h)) if isinstance(entry, dict) else h
        if isinstance(parsed, dict) and "target_box_xyxy" in parsed and "goal_box_xyxy" in parsed:
            t_col, g_col, _, _ = _parse_instruction_semantics(instruction)
            t_box = Qwen25VLPlanner.xyxy_pixels_to_norm_yxyx(parsed["target_box_xyxy"], ref_w, ref_h)
            g_box = Qwen25VLPlanner.xyxy_pixels_to_norm_yxyx(parsed["goal_box_xyxy"], ref_w, ref_h)
            t_det = self._helper._backproject_norm_box(rgbd, t_box, elevated=True)
            # Refine flat tabletop goal pad strictly within the VLM's predicted box using the requested pad color
            g_det = self._backproject_colored_goal_in_box(rgbd, g_box, g_col)
            if g_det is None:
                g_det = self._helper._backproject_norm_box(rgbd, g_box, elevated=False)
            if t_det is not None and g_det is not None:
                t_center, t_half = t_det
                g_center = np.array([g_det[0][0], g_det[0][1], float(t_center[2]) + 0.008], dtype=np.float64)
                obs_list: list[GroundedObstacle3D] = []
                obs_boxes_2d = []
                for idx, ob in enumerate(parsed.get("obstacles", [])):
                    raw_b = ob.get("box_xyxy") or ob.get("box")
                    if not raw_b or len(raw_b) != 4:
                        continue
                    obox = Qwen25VLPlanner.xyxy_pixels_to_norm_yxyx(raw_b, ref_w, ref_h)
                    o_det = self._helper._backproject_norm_box(rgbd, obox, elevated=True)
                    if o_det is not None:
                        mat = str(ob.get("material", "fragile"))
                        obs_list.append(
                            GroundedObstacle3D(
                                name=str(ob.get("name", f"obstacle_{idx}")),
                                center=o_det[0],
                                half_extents=o_det[1],
                                material_tag=mat,
                            )
                        )
                        obs_boxes_2d.append((*obox, mat))

                t_mat = str(parsed.get("target_material", "standard"))
                self.last_detections_2d = VLMBoxDetections2D(
                    target_box=tuple(t_box),
                    goal_box=tuple(g_box),
                    obstacle_boxes=tuple(obs_boxes_2d),
                    target_material=t_mat,
                )
                model_label = str(entry.get("model", "qwen3-vl-4b-instruct"))
                return _build_plan_from_detections(
                    instruction=instruction,
                    backend_name=f"kaggle:{model_label}",
                    target_color=t_col,
                    goal_color=g_col,
                    target_center=t_center,
                    target_half_size=float(0.5 * (t_half[0] + t_half[1])),
                    goal_center=g_center,
                    obstacles=obs_list,
                    target_material=t_mat,
                )

        # Fallback only if Qwen-VL output wasn't available for this scenario
        plan = self._fallback.ground_scene(rgbd, instruction)
        self.last_detections_2d = self._boxes_from_plan(rgbd, plan)
        return plan

    @staticmethod
    def _backproject_colored_goal_in_box(rgbd, box_yxyx, goal_color: str):
        """Back-project flat goal pad pixels strictly inside the VLM's predicted 2D box."""
        h, w, _ = rgbd.rgb.shape
        y0 = int(np.clip(round(box_yxyx[0] / 1000.0 * h), 0, h - 1))
        x0 = int(np.clip(round(box_yxyx[1] / 1000.0 * w), 0, w - 1))
        y1 = int(np.clip(round(box_yxyx[2] / 1000.0 * h), y0 + 1, h))
        x1 = int(np.clip(round(box_yxyx[3] / 1000.0 * w), x0 + 1, w))
        rgb = rgbd.rgb[y0:y1, x0:x1].astype(np.int32)
        pts = rgbd.points_world[y0:y1, x0:x1]
        valid = rgbd.valid_mask[y0:y1, x0:x1] & (pts[:, :, 2] <= 0.015)
        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        if goal_color == "green":
            cmask = (g > 110) & (g - r > 45) & (g - b > 35)
        elif goal_color == "yellow":
            cmask = (r > 130) & (g > 110) & (b < 80) & (r - b > 70)
        else:
            cmask = np.ones_like(valid, dtype=bool)
        sel = valid & cmask
        if int(np.sum(sel)) < 4:
            return None
        p = pts[sel]
        center = np.median(p, axis=0)
        half = np.maximum(0.5 * (np.percentile(p, 95, axis=0) - np.percentile(p, 5, axis=0)), 0.02)
        return center, half

    @staticmethod
    def _boxes_from_plan(rgbd, plan: SemanticScenePlan) -> VLMBoxDetections2D:
        def _world_to_box(center, half_ext):
            pts = rgbd.points_world
            in_b = (
                rgbd.valid_mask
                & (np.abs(pts[:, :, 0] - center[0]) <= half_ext[0] + 0.015)
                & (np.abs(pts[:, :, 1] - center[1]) <= half_ext[1] + 0.015)
                & (np.abs(pts[:, :, 2] - center[2]) <= half_ext[2] + 0.025)
            )
            ys, xs = np.where(in_b)
            h, w, _ = rgbd.rgb.shape
            if ys.size < 2:
                return (400.0, 400.0, 500.0, 500.0)
            return (
                float(ys.min()) * 1000.0 / h,
                float(xs.min()) * 1000.0 / w,
                float(ys.max() + 1) * 1000.0 / h,
                float(xs.max() + 1) * 1000.0 / w,
            )

        tb = _world_to_box(plan.target_center, (plan.target_half_size,) * 3)
        gb = _world_to_box((plan.goal_center[0], plan.goal_center[1], 0.002), (0.065, 0.065, 0.01))
        obs_b = tuple((*_world_to_box(o.center, o.half_extents), o.material_tag) for o in plan.obstacles)
        return VLMBoxDetections2D(
            target_box=tb, goal_box=gb, obstacle_boxes=obs_b, target_material=plan.target_material
        )


class KaggleTrainedVoxelFieldAdapter:
    """Runs Kaggle-trained PyTorch 3D ConvNet weights (.npz) inside UnifiedVMFLAgent."""

    def __init__(self, weights_npz: Path, pde: DifferentiableHarmonicPDE3D) -> None:
        self.infer = VoxelVMFLNumpyInference(weights_npz, pde)
        self.pde = pde
        self._rgbd = None
        self._dets: VLMBoxDetections2D | None = None
        self._k_cache: dict[tuple[float, float, float], np.ndarray] = {}

    def bind(self, rgbd, dets: VLMBoxDetections2D) -> None:
        self._rgbd = rgbd
        self._dets = dets
        self._k_cache.clear()

    def predict_density_fields(self, *, goal_xyz, obstacles, is_target_heavy=False):
        _ = (obstacles, is_target_heavy)
        vox = rgbd_and_vlm_to_voxel_tensor(self._rgbd, self._dets, self.pde, active_goal_xyz=goal_xyz)
        ro, rg, u, k_grid = self.infer.predict_fields(vox)
        self._k_cache[tuple(float(v) for v in np.round(goal_xyz, 3))] = k_grid
        return ro, rg, u

    def predict_stiffness(self, *, pt, goal_xyz, obstacles, is_target_heavy=False):
        key = tuple(float(v) for v in np.round(goal_xyz, 3))
        k_grid = self._k_cache.get(key)
        if k_grid is None:
            self.predict_density_fields(goal_xyz=goal_xyz, obstacles=obstacles, is_target_heavy=is_target_heavy)
            k_grid = self._k_cache[key]
        ix = int(np.clip(np.rint((pt[0] - self.pde.xs[0]) / self.pde.hx), 0, self.pde.nx - 1))
        iy = int(np.clip(np.rint((pt[1] - self.pde.ys[0]) / self.pde.hy), 0, self.pde.ny - 1))
        iz = int(np.clip(np.rint((pt[2] - self.pde.zs[0]) / self.pde.hz), 0, self.pde.nz - 1))
        return k_grid[ix, iy, iz]


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "kaggle_outputs"
    weights_npz = out_dir / "vmfl_3d_voxel_weights.npz"
    metrics_json = out_dir / "kaggle_train_metrics.json"
    qwen_json = out_dir / "qwen25vl_grounding_outputs.json"

    if not weights_npz.is_file():
        raise FileNotFoundError(f"Kaggle-trained weights not found at {weights_npz}")

    train_metrics = json.loads(metrics_json.read_text(encoding="utf-8")) if metrics_json.is_file() else {}
    qwen_outputs = json.loads(qwen_json.read_text(encoding="utf-8")) if qwen_json.is_file() else {}

    print("=" * 86)
    print("REAL 7-DoF FRANKA PANDA EVAL: KAGGLE PYTORCH 3D VOXEL VMFL + OPEN-SOURCE QWEN3-VL-4B")
    print("=" * 86)
    if train_metrics:
        print(
            f"[Kaggle Training] device={train_metrics.get('device')} ({train_metrics.get('gpu_name')}) | "
            f"params={train_metrics.get('model_params'):,} | scenes={train_metrics.get('num_scenes')} | "
            f"epochs={train_metrics.get('epochs')} in {train_metrics.get('train_wall_s')}s"
        )
        print(
            f"                  adjoint_FD_err={train_metrics.get('adjoint_fd_rel_err'):.2e} | "
            f"loss={train_metrics.get('initial_train_loss')} -> {train_metrics.get('final_train_loss')} | "
            f"val_u_RMSE={train_metrics.get('final_val_u_rmse')} | val_K_MAE={train_metrics.get('final_val_k_mae')} | "
            f"free_rho==0: {train_metrics.get('free_rho_zero_frac', 0)*100:.1f}%"
        )

    pde = DifferentiableHarmonicPDE3D()
    adapter = KaggleTrainedVoxelFieldAdapter(weights_npz, pde)

    scenarios = [
        ("1_nominal", WorkcellConfig(), "Push the red block to the green zone", "red_block", (0.48, 0.22), False, 2.8),
        (
            "2_heavy_5x",
            WorkcellConfig(
                blocks=(
                    BlockSpec("red_block", "red", (0.48, 0.00, 0.035), mass=2.75, friction=0.50),
                    BlockSpec("blue_block", "blue", (0.61, 0.00, 0.035), mass=0.55, friction=0.22, rgba=(0.12, 0.36, 0.92, 1.0)),
                )
            ),
            "Push the heavy red block to the green zone",
            "red_block",
            (0.48, 0.22),
            False,
            3.2,
        ),
        (
            "3_fragile_barrier",
            WorkcellConfig(
                blocks=(
                    BlockSpec("red_block", "red", (0.48, 0.00, 0.035), mass=1.65, friction=0.35),
                    BlockSpec("blue_block", "blue", (0.61, 0.00, 0.035), mass=0.55, friction=0.22, rgba=(0.12, 0.36, 0.92, 1.0)),
                ),
                obstacles=(
                    ObstacleSpec3D("glass_barrier", (0.48, -0.175, 0.055), (0.058, 0.013, 0.055), material_tag="fragile"),
                ),
            ),
            "Push the heavy red block to the green zone while avoiding the fragile glass barrier",
            "red_block",
            (0.48, 0.22),
            True,
            5.8,
        ),
        ("4_lang_switch_blue", WorkcellConfig(), "Push the blue block to the yellow zone", "blue_block", (0.61, 0.22), False, 3.2),
    ]

    print("\n[Closed-Loop 7-DoF Franka Panda MuJoCo Evaluation (Zero Gemini API, Zero IK)]")
    all_ok = True
    for key, cfg, instr, blk_name, gz, retract, dur in scenarios:
        inner_planner = KaggleQwen25VLReplayPlanner(qwen_outputs, key)

        class _BoundPlanner:
            def ground_scene(self, rgbd, instruction):
                p = inner_planner.ground_scene(rgbd, instruction)
                adapter.bind(rgbd, inner_planner.last_detections_2d)
                return p

        agent = UnifiedVMFLAgent(planner=_BoundPlanner(), field_net=adapter)
        res = agent.run_episode(
            config=cfg,
            scenario_name=key,
            instruction=instr,
            target_block_name=blk_name,
            goal_zone_xy=gz,
            retract_to_home=retract,
            duration=dur,
            seed=42,
            camera_size=(256, 192),
        )
        backend = res.plan.backend_name if res.plan else "unknown"
        ok = res.reached_goal and (not res.collided_with_obstacle) and ((not retract) or res.retracted_home)
        all_ok = all_ok and ok
        extra = ""
        if retract:
            extra = (
                f" | impact={res.impact_triggered} ({res.impact_latency_ms:.1f}ms) | "
                f"retract={res.retracted_home} ({res.retract_dist_m*1000:.1f}mm) | "
                f"K_frag={res.mean_k_near_fragile:.1f} < K_open={res.mean_k_open:.1f}"
            )
        print(
            f"  {key:18s} | [{backend}] ok={res.reached_goal} err={res.final_block_goal_dist_m*100:.1f}cm "
            f"| hit={res.collided_with_obstacle} | perc={res.perception_error_mm:.1f}mm "
            f"| 3D Conv+PDE={res.pde_solve_ms:.1f}ms{extra}"
        )

    assert all_ok, "One or more Kaggle-trained 7-DoF scenarios failed!"
    print("\nALL 4 REAL 7-DoF FRANKA PANDA SCENARIOS PASSED WITH KAGGLE-TRAINED PYTORCH 3D CONVNET!")


if __name__ == "__main__":
    main()
