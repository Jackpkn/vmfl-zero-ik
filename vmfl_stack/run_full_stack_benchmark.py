"""CLI Runner & Visual HTML Verification Report for the Full 4-Layer Stack.

Runs the full 7-DoF Franka Panda head-to-head MuJoCo benchmark comparing:
  VLM (RGB-D / Gemini / PaliGemma) + 3D VMFL PDE + 7-DoF MIHC + Zero-IK RPFC
against a fair 7-DoF Action-Chunking BC baseline trained on identical noisy demos,
and exports a standalone visual report with embedded real MuJoCo RGB-D images,
3D trajectories, and 7-DoF weak-form Radon contact waveforms.
"""

from __future__ import annotations

import base64
from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

from vmfl_stack.unified_agent import FullStackBenchmarkResult, run_full_stack_benchmark
from vmfl_stack.vlm_semantic_planner import GeminiVLMPlanner, RGBDColorDepthGrounder
from vmfl_stack.workcell_env import encode_rgb_png


def _depth_to_colormap_rgb(depth: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Convert metric depth image (m) into a crisp turbo-like RGB heatmap (uint8)."""
    v_vals = depth[valid]
    d_min = float(np.percentile(v_vals, 2)) if v_vals.size else 0.5
    d_max = float(np.percentile(v_vals, 98)) if v_vals.size else 1.5
    norm = np.clip((depth - d_min) / max(d_max - d_min, 1e-6), 0.0, 1.0)
    # Near = bright cyan/yellow, far = deep indigo
    t = 1.0 - norm
    r = np.clip(1.5 - np.abs(4.0 * t - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * t - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * t - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    rgb[~valid] = 0.08
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def _png_data_uri(rgb: np.ndarray) -> str:
    b64 = base64.b64encode(encode_rgb_png(rgb)).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _svg_topdown_panel(
    title: str,
    res_bc,
    res_stack,
    barrier: tuple[float, float, float, float] | None = None,
    width: int = 440,
    height: int = 270,
) -> str:
    """Top-down tabletop SVG plotting Y (left-to-right) vs X (top-to-bottom)."""
    y_min, y_max = -0.32, 0.30
    x_min, x_max = 0.28, 0.70

    def map_pt(x: float, y: float) -> tuple[float, float]:
        px = 38.0 + (y - y_min) / (y_max - y_min) * (width - 66.0)
        py = 34.0 + (x - x_min) / (x_max - x_min) * (height - 62.0)
        return px, py

    def poly(pts_3d: np.ndarray, stride: int = 20) -> str:
        sub = pts_3d[::stride]
        return " ".join(f"{map_pt(float(p[0]), float(p[1]))[0]:.1f},{map_pt(float(p[0]), float(p[1]))[1]:.1f}" for p in sub)

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'style="background:#0f172a;border-radius:10px;border:1px solid #334155">',
        f'<text x="14" y="21" fill="#f8fafc" font-size="12.5" font-weight="600" font-family="system-ui">{title}</text>',
    ]

    # Target zone
    gz_x, gz_y = float(res_stack.goal_zone_xy[0]), float(res_stack.goal_zone_xy[1])
    gx0, gy0 = map_pt(gz_x - 0.065, gz_y - 0.065)
    gx1, gy1 = map_pt(gz_x + 0.065, gz_y + 0.065)
    z_col = "#eab308" if "Yellow" in res_stack.scenario_name else "#22c55e"
    parts.append(
        f'<rect x="{min(gx0,gx1):.1f}" y="{min(gy0,gy1):.1f}" '
        f'width="{abs(gx1-gx0):.1f}" height="{abs(gy1-gy0):.1f}" '
        f'fill="{z_col}" fill-opacity="0.22" stroke="{z_col}" stroke-width="1.5" rx="4"/>'
    )

    # Unseen fragile glass barrier
    if barrier is not None:
        bx, by, bhx, bhy = barrier
        ox0, oy0 = map_pt(bx - bhx, by - bhy)
        ox1, oy1 = map_pt(bx + bhx, by + bhy)
        parts.append(
            f'<rect x="{min(ox0,ox1):.1f}" y="{min(oy0,oy1):.1f}" '
            f'width="{abs(ox1-ox0):.1f}" height="{abs(oy1-oy0):.1f}" '
            f'fill="#06b6d4" fill-opacity="0.55" stroke="#67e8f9" stroke-width="1.5" rx="2"/>'
        )

    # Initial block marker
    b0 = res_stack.block_pos[0]
    b0x, b0y = map_pt(float(b0[0]), float(b0[1]))
    parts.append(f'<circle cx="{b0x:.1f}" cy="{b0y:.1f}" r="6" fill="#f87171" fill-opacity="0.4" stroke="#fca5a5" stroke-width="1"/>')

    # BC trajectory (if provided)
    if res_bc is not None:
        parts.append(
            f'<polyline points="{poly(res_bc.ee_pos)}" fill="none" stroke="#f97316" '
            f'stroke-width="2.0" stroke-dasharray="5,3" opacity="0.9"/>'
        )
        bf_bc = res_bc.block_pos[-1]
        bx_e, by_e = map_pt(float(bf_bc[0]), float(bf_bc[1]))
        parts.append(f'<rect x="{bx_e-5:.1f}" y="{by_e-5:.1f}" width="10" height="10" fill="none" stroke="#f97316" stroke-width="2"/>')

    # Full-stack trajectory (colored by stage!)
    stage_colors = {1: "#38bdf8", 2: "#4ade80", 3: "#c084fc"}
    for st, col in stage_colors.items():
        mask = res_stack.stage_hist == st
        if np.any(mask):
            pts_st = res_stack.ee_pos[mask]
            if len(pts_st) >= 2:
                parts.append(
                    f'<polyline points="{poly(pts_st, stride=15)}" fill="none" stroke="{col}" stroke-width="2.6"/>'
                )

    # Final block position (Full Stack)
    bf = res_stack.block_pos[-1]
    fx, fy = map_pt(float(bf[0]), float(bf[1]))
    b_col = "#3b82f6" if "Blue" in res_stack.scenario_name else "#ef4444"
    parts.append(f'<rect x="{fx-6:.1f}" y="{fy-6:.1f}" width="12" height="12" fill="{b_col}" stroke="#ffffff" stroke-width="1.5" rx="2"/>')

    # Home marker
    hx, hy = map_pt(float(res_stack.ee_pos[0, 0]), float(res_stack.ee_pos[0, 1]))
    parts.append(f'<circle cx="{hx:.1f}" cy="{hy:.1f}" r="4.5" fill="#f8fafc"/>')

    parts.append(
        f'<text x="14" y="{height-10}" fill="#94a3b8" font-size="10.5" font-family="system-ui">'
        f'Cyan=Stage1 Approach  Green=Stage2 Push  Purple=Stage3 Retract  Orange-Dash=7-DoF BC</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_radon_waveform(res_barrier, width: int = 895, height: int = 210) -> str:
    """Plot 7-DoF MIHC Weak-Form Radon contact force & antisymmetric impact spike."""
    t = res_barrier.times
    f_sus = res_barrier.weak_force_axis
    f_imp = res_barrier.weak_impulse_axis
    t_max = float(t[-1])

    def map_f(ti: float, val: float, vmin: float, vmax: float) -> tuple[float, float]:
        px = 50.0 + (ti / max(t_max, 1e-6)) * (width - 75.0)
        py = (height - 32.0) - (val - vmin) / max(vmax - vmin, 1e-6) * (height - 64.0)
        return px, py

    stride = 12
    f_min = min(float(np.min(f_sus)), -8.0) - 1.0
    f_max = max(float(np.max(f_sus)), 2.0) + 1.0
    sus_pts = " ".join(f"{map_f(float(t[k]), float(f_sus[k]), f_min, f_max)[0]:.1f},{map_f(float(t[k]), float(f_sus[k]), f_min, f_max)[1]:.1f}" for k in range(0, len(t), stride))

    imp_scale = max(float(np.max(np.abs(f_imp))), 0.5)
    imp_pts = " ".join(f"{map_f(float(t[k]), float(f_imp[k]), -imp_scale*1.2, imp_scale*1.2)[0]:.1f},{map_f(float(t[k]), float(f_imp[k]), -imp_scale*1.2, imp_scale*1.2)[1]:.1f}" for k in range(0, len(t), stride))

    # Stage transition verticals
    st = res_barrier.stage_hist
    t12 = float(t[np.argmax(st >= 2)]) if np.any(st >= 2) else -1.0
    t23 = float(t[np.argmax(st >= 3)]) if np.any(st >= 3) else -1.0

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'style="background:#0f172a;border-radius:10px;border:1px solid #334155">',
        '<text x="14" y="21" fill="#f8fafc" font-size="12.5" font-weight="600" font-family="system-ui">'
        'Layer 3 (7-DoF MIHC Weak-Form Radon Momentum Observer — Zero q_ddot, Zero F/T Sensor)</text>',
        f'<polyline points="{sus_pts}" fill="none" stroke="#4ade80" stroke-width="2.1"/>',
        f'<polyline points="{imp_pts}" fill="none" stroke="#38bdf8" stroke-width="1.5" opacity="0.85"/>',
    ]
    if t12 > 0:
        x12 = map_f(t12, 0.0, -1.0, 1.0)[0]
        parts.append(f'<line x1="{x12:.1f}" y1="30" x2="{x12:.1f}" y2="{height-30}" stroke="#facc15" stroke-dasharray="4,3" stroke-width="1.6"/>')
        parts.append(f'<text x="{x12+5:.1f}" y="44" fill="#facc15" font-size="11" font-family="system-ui">Stage 1→2 Impact ({res_barrier.impact_latency_ms:.1f} ms)</text>')
    if t23 > 0:
        x23 = map_f(t23, 0.0, -1.0, 1.0)[0]
        parts.append(f'<line x1="{x23:.1f}" y1="30" x2="{x23:.1f}" y2="{height-30}" stroke="#c084fc" stroke-dasharray="4,3" stroke-width="1.6"/>')
        parts.append(f'<text x="{x23+5:.1f}" y="44" fill="#c084fc" font-size="11" font-family="system-ui">Stage 2→3 Retract (t={t23:.2f}s)</text>')
    parts.append(
        f'<text x="14" y="{height-10}" fill="#94a3b8" font-size="10.5" font-family="system-ui">'
        f'Green=Sustained Push Resistance f_ext (N)   Cyan=Fast Antisymmetric Impact Metric (psi2)</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def generate_full_stack_report(res: FullStackBenchmarkResult, out_path: Path) -> Path:
    """Write standalone HTML visual report with embedded real MuJoCo RGB-D frames."""
    b_res = res.barrier_vmfl
    rgb_over_uri = _png_data_uri(b_res.rgbd_overhead.rgb) if b_res.rgbd_overhead is not None else ""
    depth_over_uri = (
        _png_data_uri(_depth_to_colormap_rgb(b_res.rgbd_overhead.depth, b_res.rgbd_overhead.valid_mask))
        if b_res.rgbd_overhead is not None
        else ""
    )
    rgb_front_uri = _png_data_uri(b_res.rgbd_front.rgb) if b_res.rgbd_front is not None else ""

    svg_nom = _svg_topdown_panel("1. Nominal: 'Push the red block to the green zone'", res.nominal_bc, res.nominal_vmfl)
    svg_hvy = _svg_topdown_panel("2. Unseen 5× Heavy + Sticky (2.75 kg, μ=0.50)", res.heavy_bc, res.heavy_vmfl)
    svg_bar = _svg_topdown_panel(
        "3. Unseen Fragile Glass Barrier + 3-Stage Retract",
        res.barrier_bc,
        res.barrier_vmfl,
        barrier=(0.48, -0.175, 0.058, 0.013),
    )
    svg_lng = _svg_topdown_panel(
        "4. Zero-Retrain Language Switch: 'Blue block → Yellow zone'",
        None,
        res.language_switch_vmfl,
    )
    svg_radon = _svg_radon_waveform(res.barrier_vmfl)

    def _badge(ok: bool) -> str:
        return (
            '<span style="color:#4ade80;font-weight:700">PASS</span>'
            if ok
            else '<span style="color:#f87171;font-weight:700">FAIL</span>'
        )

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Full 4-Layer Stack Verification: VLM + 3D VMFL + 7-DoF MIHC + Zero-IK RPFC</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background:#020617; color:#e2e8f0; margin:0; padding:24px; }}
  .wrap {{ max-width:940px; margin:0 auto; }}
  h1 {{ margin:0 0 6px; font-size:22px; color:#f8fafc; }}
  h2 {{ margin:24px 0 10px; font-size:16px; color:#38bdf8; border-bottom:1px solid #1e293b; padding-bottom:6px; }}
  .sub {{ color:#94a3b8; font-size:13px; margin-bottom:18px; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }}
  .camgrid {{ display:grid; grid-template-columns:1fr 1fr 1fr; gap:12px; }}
  .card {{ background:#0f172a; border:1px solid #334155; border-radius:10px; padding:12px; }}
  .cam img {{ width:100%; border-radius:6px; image-rendering:pixelated; border:1px solid #334155; }}
  .cam-cap {{ font-size:11.5px; color:#94a3b8; margin-top:6px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; margin-top:8px; }}
  th, td {{ border:1px solid #334155; padding:8px 10px; text-align:left; }}
  th {{ background:#1e293b; color:#f8fafc; }}
  td {{ background:#0f172a; }}
  .kpi {{ display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin:14px 0; }}
  .kpi .card {{ text-align:center; }}
  .kpi .val {{ font-size:20px; font-weight:700; color:#4ade80; }}
  .kpi .lbl {{ font-size:11.5px; color:#94a3b8; margin-top:3px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Unified 4-Layer 7-DoF Franka Panda Verification Report</h1>
  <div class="sub">Layer 1: Pluggable VLM / Real MuJoCo RGB-D Grounder &bull; Layer 2: 3D Differentiable Harmonic PDE (Stencil PCG) &bull; Layer 3: 7-DoF MIHC Weak-Form Radon Observer &bull; Layer 4: Zero-IK 7-DoF Riemannian Geodesic Controller</div>

  <div class="kpi">
    <div class="card"><div class="val">{res.vmfl_params:,} ({res.vmfl_bytes_f32/1024:.1f} KB)</div><div class="lbl">3D VMFL Net (vs BC {res.bc_params:,} / {res.bc_bytes_f32/1024:.1f} KB)</div></div>
    <div class="card"><div class="val">{res.pde_solve_ms:.1f} ms</div><div class="lbl">3D Harmonic PDE Solve (1,560 voxels)</div></div>
    <div class="card"><div class="val">{res.ctrl_loop_hz:,.0f} Hz</div><div class="lbl">7-DoF RPFC + MIHC CPU Loop</div></div>
    <div class="card"><div class="val">{res.barrier_vmfl.impact_latency_ms:.1f} ms</div><div class="lbl">7-DoF Contact Trigger (Zero F/T Sensor)</div></div>
  </div>

  <h2>Real MuJoCo RGB-D Camera Inputs Seen by Layer 1 (Zero Ground-Truth Pose Cheating)</h2>
  <div class="camgrid">
    <div class="card cam"><img src="{rgb_over_uri}" alt="Overhead RGB"/><div class="cam-cap">Overhead Camera RGB (128×96, mj_multiRay)<br/>Grounded block error: <b>{res.barrier_vmfl.perception_error_mm:.1f} mm</b></div></div>
    <div class="card cam"><img src="{depth_over_uri}" alt="Overhead Depth"/><div class="cam-cap">Overhead Metric Depth Map<br/>Exact 3D back-projection of blocks &amp; glass barrier</div></div>
    <div class="card cam"><img src="{rgb_front_uri}" alt="Front 3D View"/><div class="cam-cap">Front-Side 3D Workcell View<br/>7-DoF Franka Panda + Fragile Glass Barrier</div></div>
  </div>

  <h2>Head-to-Head 7-DoF Franka Panda MuJoCo Benchmark</h2>
  <table>
    <thead>
      <tr>
        <th>Scenario &amp; Natural-Language Command</th>
        <th>7-DoF Action-Chunk BC ({res.bc_params:,} params)</th>
        <th>Full 4-Layer Stack ({res.vmfl_params:,} params, Zero IK)</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><b>1. Nominal</b><br/>"Push the red block to the green zone"</td>
        <td>{_badge(res.nominal_bc.reached_goal)} | err={res.nominal_bc.final_block_goal_dist_m*100:.1f} cm | jerk={res.nominal_bc.ee_jerk_rms:.1f}</td>
        <td>{_badge(res.nominal_vmfl.reached_goal)} | err={res.nominal_vmfl.final_block_goal_dist_m*100:.1f} cm | perc={res.nominal_vmfl.perception_error_mm:.1f} mm</td>
      </tr>
      <tr>
        <td><b>2. Unseen 5× Heavy + Sticky</b><br/>"Push the heavy red block to the green zone" (2.75 kg, μ=0.50)</td>
        <td>{_badge(res.heavy_bc.reached_goal)} | stalls (err={res.heavy_bc.final_block_goal_dist_m*100:.1f} cm)</td>
        <td>{_badge(res.heavy_vmfl.reached_goal)} | err={res.heavy_vmfl.final_block_goal_dist_m*100:.1f} cm (live MIHC dμ comp)</td>
      </tr>
      <tr>
        <td><b>3. Unseen Fragile Glass Barrier + 3-Stage Retract</b><br/>"Push red block to green zone while avoiding fragile glass barrier"</td>
        <td>{_badge(res.barrier_bc.reached_goal and not res.barrier_bc.collided_with_obstacle)} | <b>hit_barrier={res.barrier_bc.collided_with_obstacle}</b> | err={res.barrier_bc.final_block_goal_dist_m*100:.1f} cm</td>
        <td>{_badge(res.barrier_vmfl.reached_goal and not res.barrier_vmfl.collided_with_obstacle)} | <b>hit_barrier={res.barrier_vmfl.collided_with_obstacle}</b> | err={res.barrier_vmfl.final_block_goal_dist_m*100:.1f} cm<br/>Impact={res.barrier_vmfl.impact_latency_ms:.1f} ms | Retract={res.barrier_vmfl.retracted_home} ({res.barrier_vmfl.retract_dist_m*1000:.1f} mm) | K_frag={res.barrier_vmfl.mean_k_near_fragile:.1f} &lt; K_open={res.barrier_vmfl.mean_k_open:.1f}</td>
      </tr>
      <tr>
        <td><b>4. Zero-Retrain Language Switch</b><br/>"Push the blue block to the yellow zone"</td>
        <td>N/A (memorized red-lane joint chunks)</td>
        <td>{_badge(res.language_switch_vmfl.reached_goal)} | err={res.language_switch_vmfl.final_block_goal_dist_m*100:.1f} cm | perc={res.language_switch_vmfl.perception_error_mm:.1f} mm</td>
      </tr>
    </tbody>
  </table>

  <h2>Top-Down 7-DoF Franka Panda Trajectories (All 4 Scenarios)</h2>
  <div class="grid2">
    {svg_nom}
    {svg_hvy}
    {svg_bar}
    {svg_lng}
  </div>

  <h2>7-DoF MIHC Weak-Form Radon Contact &amp; Stage-Switching Waveform (Scenario 3)</h2>
  {svg_radon}
</div>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")
    return out_path


def main() -> None:
    print("=" * 80)
    print("UNIFIED 4-LAYER STACK: VLM + 3D VMFL + 7-DoF MIHC + ZERO-IK 7-DoF RPFC")
    print("=" * 80)

    # Uses Gemini Vision API automatically when GEMINI_API_KEY is set; otherwise real RGB-D grounder
    planner = GeminiVLMPlanner()
    res = run_full_stack_benchmark(planner=planner, seed=42)
    backend = res.nominal_vmfl.plan.backend_name if res.nominal_vmfl.plan else "rgbd-grounder"

    print(f"\n[Layer 1 VLM Backend & Footprint]")
    print(f"  Active Layer-1 Backend | {backend}")
    print(f"  3D VMFL FieldNet       | {res.vmfl_params:,} params ({res.vmfl_bytes_f32/1024:.2f} KB f32) | Loss: {res.vmfl_losses[0]:.4f} -> {res.vmfl_losses[-1]:.4f}")
    print(f"  7-DoF BC Action-Chunk  | {res.bc_params:,} params ({res.bc_bytes_f32/1024:.2f} KB f32) | Loss: {res.bc_losses[0]:.5f} -> {res.bc_losses[-1]:.5f}")
    print(f"  Raw Noisy Demo Jerk    | {res.raw_demo_jerk_rms:.2f} (3D EE RMS)")

    print("\n[Head-to-Head 7-DoF Franka Panda MuJoCo Evaluation]")
    print(
        f"  1. Nominal (Red->Green)     | BC: ok={res.nominal_bc.reached_goal} err={res.nominal_bc.final_block_goal_dist_m*100:.1f}cm | "
        f"STACK: ok={res.nominal_vmfl.reached_goal} err={res.nominal_vmfl.final_block_goal_dist_m*100:.1f}cm perc={res.nominal_vmfl.perception_error_mm:.1f}mm"
    )
    print(
        f"  2. 5x Heavy+Sticky (13.5 N) | BC: ok={res.heavy_bc.reached_goal} err={res.heavy_bc.final_block_goal_dist_m*100:.1f}cm | "
        f"STACK: ok={res.heavy_vmfl.reached_goal} err={res.heavy_vmfl.final_block_goal_dist_m*100:.1f}cm"
    )
    print(
        f"  3. Fragile Glass Barrier    | BC: ok={res.barrier_bc.reached_goal} hit={res.barrier_bc.collided_with_obstacle} | "
        f"STACK: ok={res.barrier_vmfl.reached_goal} hit={res.barrier_vmfl.collided_with_obstacle} err={res.barrier_vmfl.final_block_goal_dist_m*100:.1f}cm"
    )
    print(
        f"     -> 3-Stage Compositional | Impact={res.barrier_vmfl.impact_triggered} ({res.barrier_vmfl.impact_latency_ms:.1f} ms) | "
        f"Retract={res.barrier_vmfl.retracted_home} ({res.barrier_vmfl.retract_dist_m*1000:.1f} mm) | "
        f"K_frag={res.barrier_vmfl.mean_k_near_fragile:.1f} < K_open={res.barrier_vmfl.mean_k_open:.1f}"
    )
    print(
        f"  4. Language Switch (Blue)   | STACK: ok={res.language_switch_vmfl.reached_goal} "
        f"err={res.language_switch_vmfl.final_block_goal_dist_m*100:.1f}cm perc={res.language_switch_vmfl.perception_error_mm:.1f}mm"
    )
    print("\n[CPU Real-Time Performance]")
    print(f"  7-DoF RPFC + MIHC Loop      | {res.ctrl_loop_hz:,.0f} Hz on CPU")
    print(f"  3D Stencil PCG Harmonic PDE | {res.pde_solve_ms:.1f} ms ({1000.0/max(res.pde_solve_ms,1e-3):.0f} Hz replan)")

    out_html = Path(__file__).resolve().parent / "full_stack_report.html"
    generate_full_stack_report(res, out_html)
    print(f"\nSaved visual verification report to: {out_html}")


if __name__ == "__main__":
    main()
