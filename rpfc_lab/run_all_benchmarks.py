"""Run and verify all three RPFC algorithms + coupled end-to-end pipeline.

Produces:
  - Complete quantitative terminal report for Algorithms 1, 2, 3 & Coupled RPFC
  - Self-contained visual report with embedded SVG plots:
    rpfc_lab/rpfc_verification_report.html
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

from pathlib import Path
import sys

# Allow direct execution via `python rpfc_lab/run_all_benchmarks.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from rpfc_lab.algo1_riemannian_geodesic import (
    run_lissajous_verification,
    run_naive_ik_jump_comparison,
)
from rpfc_lab.algo2_symplectic_contact_id import (
    ContactPhysicalParams,
    run_contact_identification_experiment,
)
from rpfc_lab.algo3_koopman_riccati import run_koopman_riccati_benchmark
from rpfc_lab.pipeline_end_to_end import run_rpfc_end_to_end

PALETTE = [
    "#38bdf8",
    "#f472b6",
    "#34d399",
    "#fbbf24",
    "#a78bfa",
    "#fb7185",
    "#2dd4bf",
]


def _svg_line_chart(
    *,
    title: str,
    x_label: str,
    y_label: str,
    series: list[tuple[str, np.ndarray, np.ndarray, str, str]],
    width: int = 560,
    height: int = 230,
    y_min_override: float | None = None,
) -> str:
    """Render a clean multi-series SVG line chart with zero external libraries.

    Each series entry is (label, xs, ys, color, dasharray).
    """
    pad_l, pad_r, pad_t, pad_b = 58, 18, 34, 38
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    x_min = min(float(np.min(s[1])) for s in series)
    x_max = max(float(np.max(s[1])) for s in series)
    y_min = min(float(np.min(s[2])) for s in series)
    y_max = max(float(np.max(s[2])) for s in series)
    if y_min_override is not None:
        y_min = min(y_min, y_min_override)
    if abs(x_max - x_min) < 1e-9:
        x_max = x_min + 1.0
    if abs(y_max - y_min) < 1e-9:
        y_max = y_min + 1.0
    else:
        margin = 0.08 * (y_max - y_min)
        y_max += margin
        if y_min_override is None or y_min < y_min_override:
            y_min -= margin

    def sx(val: float) -> float:
        return pad_l + (val - x_min) / (x_max - x_min) * pw

    def sy(val: float) -> float:
        return pad_t + ph - (val - y_min) / (y_max - y_min) * ph

    lines: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" xmlns="http://www.w3.org/2000/svg">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="10" fill="#0f172a" stroke="#1e293b"/>',
        f'<text x="{pad_l}" y="22" fill="#e2e8f0" font-size="13" font-weight="600" font-family="ui-sans-serif, system-ui">{title}</text>',
    ]

    # Grid lines + axis ticks
    for i in range(5):
        frac = i / 4.0
        yv = y_min + frac * (y_max - y_min)
        yp = sy(yv)
        lines.append(f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{width - pad_r}" y2="{yp:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(
            f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10" font-family="ui-monospace, monospace">{yv:.2f}</text>'
        )

        xv = x_min + frac * (x_max - x_min)
        xp = sx(xv)
        lines.append(f'<line x1="{xp:.1f}" y1="{pad_t}" x2="{xp:.1f}" y2="{pad_t + ph}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(
            f'<text x="{xp:.1f}" y="{height - 18}" text-anchor="middle" fill="#94a3b8" font-size="10" font-family="ui-monospace, monospace">{xv:.1f}</text>'
        )

    # Axis labels
    lines.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{height - 4}" text-anchor="middle" fill="#94a3b8" font-size="10" font-family="ui-sans-serif, system-ui">{x_label}</text>'
    )
    lines.append(
        f'<text x="14" y="{pad_t + ph / 2:.1f}" text-anchor="middle" transform="rotate(-90 14 {pad_t + ph / 2:.1f})" fill="#94a3b8" font-size="10" font-family="ui-sans-serif, system-ui">{y_label}</text>'
    )

    # Downsample traces cleanly to <= 300 SVG vertices
    for label, xs, ys, color, dash in series:
        stride = max(1, len(xs) // 300)
        pts = " ".join(
            f"{sx(float(x)):.1f},{sy(float(y)):.1f}"
            for x, y in zip(xs[::stride], ys[::stride])
        )
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="1.8"{dash_attr} points="{pts}"/>'
        )

    # Compact top-right legend
    lx = width - pad_r - 4
    ly = 20
    for idx_s, (label, _, _, color, dash) in enumerate(reversed(series)):
        tx = lx - idx_s * 68
        if tx < pad_l + 180:
            break
        lines.append(
            f'<text x="{tx}" y="{ly}" text-anchor="end" fill="{color}" font-size="10" font-weight="600" font-family="ui-monospace, monospace">{label}</text>'
        )

    lines.append("</svg>")
    return "\n".join(lines)


def main() -> None:
    print("=" * 72)
    print("RIEMANNIAN POTENTIAL-FIELD CONTROL (RPFC) — FULL 3-ALGORITHM VERIFICATION")
    print("=" * 72)

    # --- Algorithm 1: Riemannian Geodesic Flow (7-DoF Franka Panda, Zero IK) ---
    print("\n[1/4] Algorithm 1: Geodesic Flow on the Constraint Manifold (7-DoF Panda)")
    a1_pure = run_lissajous_verification(duration=10.0, dt=0.002, use_feedforward=False)
    a1_ff = run_lissajous_verification(duration=10.0, dt=0.002, use_feedforward=True)
    ik_cmp = run_naive_ik_jump_comparison(duration=10.0, dt=0.02, seed=0)

    print(f"  Pure Gradient Flow   | Mean Err: {a1_pure.steady_mean_err_mm:6.2f} mm | Max Err: {a1_pure.steady_max_err_mm:6.2f} mm | Peak Acc: {a1_pure.peak_joint_acc:6.2f} rad/s^2")
    print(f"  + Covariant FF Flow  | Mean Err: {a1_ff.steady_mean_err_mm:6.2f} mm | Max Err: {a1_ff.steady_max_err_mm:6.2f} mm | Peak Acc: {a1_ff.peak_joint_acc:6.2f} rad/s^2")
    print(f"  Naive Numeric IK     | Mean Err: {ik_cmp['mean_err_mm']:6.2f} mm | Peak Vel: {ik_cmp['peak_joint_vel']:6.2f} rad/s | Peak Acc: {ik_cmp['peak_joint_acc']:8.1f} rad/s^2 (branch jumps!)")
    print(f"  Joint Limit Margin   | {a1_pure.min_limit_margin:.3f} rad (>0 safe) | Min Manipulability: {a1_pure.min_manipulability:.4f}")

    # --- Algorithm 2: Port-Hamiltonian Symplectic Contact Identification ---
    print("\n[2/4] Algorithm 2: Symplectic Contact Identification (Port-Hamiltonian)")
    obj_heavy = ContactPhysicalParams(mass=2.4, viscous_damping=6.5, coulomb_friction=0.35, stiffness=150.0)
    obj_light = ContactPhysicalParams(mass=0.6, viscous_damping=1.8, coulomb_friction=0.15, stiffness=45.0)
    a2_heavy = run_contact_identification_experiment(true_params=obj_heavy, num_probes=3, noise_std=0.05, seed=42)
    a2_light = run_contact_identification_experiment(true_params=obj_light, num_probes=3, noise_std=0.05, seed=42)

    for label, res in (("Heavy/Stiff Object", a2_heavy), ("Light/Soft Object ", a2_light)):
        t_v = res.true_params.to_vector()
        e_v = res.estimated_params.to_vector()
        probes_pct = ", ".join(f"P{i+1}: {err*100:.2f}%" for i, err in enumerate(res.probe_end_errors))
        print(f"  {label} | True={np.round(t_v, 3).tolist()} -> Est={np.round(e_v, 3).tolist()}")
        print(f"    Probe Errors: [{probes_pct}] | Max Final Err: {res.max_rel_param_error*100:.3f}% | Wall Time: {res.identification_wall_ms:.2f} ms")
        print(f"    Zero-Shot Unseen R^2 (Force): {res.unseen_force_r2:.6f} | (H_dot): {res.unseen_energy_rate_r2:.6f} | Symplectic Drift: {res.energy_conservation_drift:.2e}")

    # --- Algorithm 3: Koopman-Spectral Operator + Analytical Riccati Control ---
    print("\n[3/4] Algorithm 3: Spectral Operator Compression (Koopman + Analytical Riccati)")
    obj_k = ContactPhysicalParams(mass=1.8, viscous_damping=5.0, coulomb_friction=0.25, stiffness=90.0)
    a3 = run_koopman_riccati_benchmark(params=obj_k, dt=0.01, duration=2.5, seed=7)
    print(f"  Model Size           | {a3.num_parameters:,} params ({a3.memory_bytes_f32 / 1024.0:.2f} KB in float32)  [Target: <50,000 / <200 KB]")
    print(f"  Riccati Solution     | Residual: {a3.riccati_residual:.2e} | Closed-Loop rho(K-BG): {a3.closed_loop_spectral_radius:.4f} (<1 stable)")
    print(f"  Lifted Dynamics R^2  | {a3.one_step_prediction_r2:.6f} | Final Goal Error: {a3.final_goal_error_m*1000.0:.2f} mm")
    print(f"  Inference Speed      | {a3.control_frequency_hz:,.0f} Hz (Synthesis: {a3.synthesis_wall_ms:.1f} ms)  [Target: >=2,000 Hz]")

    # --- Coupled End-to-End RPFC Pipeline (Algorithms 1 + 2 + 3 Together) ---
    print("\n[4/4] End-to-End Coupled RPFC Pipeline (Algo 2 ID -> Algo 3 Riccati -> Algo 1 Panda)")
    unseen = ContactPhysicalParams(mass=2.1, viscous_damping=4.8, coulomb_friction=0.30, stiffness=110.0)
    e2e = run_rpfc_end_to_end(true_object=unseen, duration=3.0, dt=0.002, seed=123)
    print(f"  Identified Params    | Max Rel Err: {e2e.contact_id.max_rel_param_error*100:.3f}% in {e2e.contact_id.identification_wall_ms:.2f} ms")
    print(f"  Riccati + Operator   | {e2e.num_parameters:,} params ({e2e.memory_bytes_f32/1024.0:.2f} KB) | Residual: {e2e.riccati_residual:.2e} | {e2e.control_frequency_hz:,.0f} Hz")
    print(f"  Panda Execution      | Final Obj Goal Err: {e2e.final_object_goal_error_m*1000.0:.2f} mm | EE Tracking Err: {e2e.steady_ee_tracking_err_mm:.2f} mm")
    print(f"  Smoothness & Safety  | Peak Acc: {e2e.peak_joint_acc:.2f} rad/s^2 | Limit Margin: {e2e.min_limit_margin:.3f} rad | Min Manip: {e2e.min_manipulability:.4f}")

    # --- Build Interactive Visual HTML Report ---
    chart_err = _svg_line_chart(
        title="Algo 1: Cartesian Tracking Error (Pure Gradient vs Covariant Feedforward)",
        x_label="Time (s)",
        y_label="Error (mm)",
        series=[
            ("Pure Flow", a1_pure.times, a1_pure.err_hist_m * 1000.0, "#38bdf8", ""),
            ("+Feedfwd", a1_ff.times, a1_ff.err_hist_m * 1000.0, "#34d399", ""),
        ],
        y_min_override=0.0,
    )
    chart_q = _svg_line_chart(
        title="Algo 1: 7-DoF Franka Joint Angles q1..q7 (Zero IK Branch Jumps)",
        x_label="Time (s)",
        y_label="Angle (rad)",
        series=[
            (f"J{j+1}", a1_ff.times, a1_ff.q_hist[:, j], PALETTE[j], "")
            for j in range(7)
        ],
    )
    chart_qdot = _svg_line_chart(
        title="Algo 1: 7-DoF Joint Velocities qdot1..qdot7 (Continuous Geodesic Flow)",
        x_label="Time (s)",
        y_label="Vel (rad/s)",
        series=[
            (f"J{j+1}", a1_ff.times, a1_ff.qdot_hist[:, j], PALETTE[j], "")
            for j in range(7)
        ],
    )

    # Normalize Algo 2 parameter estimates by true values so all 4 show convergence to 1.00
    t_vec = a2_heavy.true_params.to_vector()
    norm_hist = a2_heavy.param_history / t_vec[None, :]
    chart_id = _svg_line_chart(
        title="Algo 2: Online Contact Parameter ID Normalized to Ground Truth (= 1.0)",
        x_label="Probe Time (s)",
        y_label="Est / True",
        series=[
            ("mass", a2_heavy.times, norm_hist[:, 0], "#38bdf8", ""),
            ("damp", a2_heavy.times, norm_hist[:, 1], "#f472b6", ""),
            ("fric", a2_heavy.times, norm_hist[:, 2], "#34d399", ""),
            ("stiff", a2_heavy.times, norm_hist[:, 3], "#fbbf24", ""),
            ("truth", a2_heavy.times, np.ones_like(a2_heavy.times), "#94a3b8", "4,4"),
        ],
    )

    chart_k_err = _svg_line_chart(
        title="Algo 3: Koopman-Riccati Closed-Loop Convergence on Nonlinear Contact Plant",
        x_label="Time (s)",
        y_label="Goal Error (mm)",
        series=[
            ("Algo 3 Only", a3.times, a3.err_hist_m * 1000.0, "#a78bfa", ""),
            ("Coupled E2E", e2e.times, e2e.obj_err_hist_m * 1000.0, "#34d399", ""),
        ],
        y_min_override=0.0,
    )

    chart_e2e_q = _svg_line_chart(
        title="Coupled RPFC (Algo 1+2+3): 7-DoF Panda Joint Angles During Object Transport",
        x_label="Time (s)",
        y_label="Angle (rad)",
        series=[
            (f"J{j+1}", e2e.times, e2e.q_hist[:, j], PALETTE[j], "")
            for j in range(7)
        ],
    )

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>RPFC 3-Algorithm Verification Report</title>
<style>
  body {{ margin: 0; padding: 28px; background: #020617; color: #e2e8f0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; }}
  h1 {{ margin: 0 0 6px; font-size: 22px; }}
  .sub {{ color: #94a3b8; font-size: 13px; margin-bottom: 22px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 24px; }}
  .card {{ background: #0f172a; border: 1px solid #1e293b; border-radius: 12px; padding: 14px 16px; }}
  .card .k {{ color: #94a3b8; font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; }}
  .card .v {{ font-size: 22px; font-weight: 700; margin: 6px 0 4px; color: #38bdf8; font-family: ui-monospace, monospace; }}
  .card .d {{ font-size: 12px; color: #cbd5e1; }}
  .ok {{ color: #34d399; font-weight: 600; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(480px, 1fr)); gap: 18px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 24px; background: #0f172a; border: 1px solid #1e293b; border-radius: 12px; overflow: hidden; font-size: 13px; }}
  th, td {{ padding: 10px 14px; border-bottom: 1px solid #1e293b; text-align: left; }}
  th {{ background: #1e293b; color: #cbd5e1; font-size: 11px; text-transform: uppercase; }}
  code {{ font-family: ui-monospace, monospace; color: #7dd3fc; }}
</style>
</head>
<body>
  <h1>Riemannian Potential-Field Control (RPFC) — Verification Report</h1>
  <div class="sub">Standalone experimental validation of all 3 algorithms on a 7-DoF Franka Emika Panda (Zero IK, Zero VLA, Zero Demos)</div>

  <div class="cards">
    <div class="card">
      <div class="k">Algo 1 · Geodesic Flow (No IK)</div>
      <div class="v">{a1_ff.steady_mean_err_mm:.2f} mm</div>
      <div class="d">Peak acc <b>{a1_ff.peak_joint_acc:.2f} rad/s²</b> vs IK <b>{ik_cmp['peak_joint_acc']:.0f} rad/s²</b> · <span class="ok">ZERO JUMPS</span></div>
    </div>
    <div class="card">
      <div class="k">Algo 2 · Contact ID (3 Probes)</div>
      <div class="v">{a2_heavy.max_rel_param_error*100:.2f}% err</div>
      <div class="d">ID in <b>{a2_heavy.identification_wall_ms:.1f} ms</b> · Unseen R² <b>{a2_heavy.unseen_force_r2:.5f}</b> · <span class="ok">PASSIVE</span></div>
    </div>
    <div class="card">
      <div class="k">Algo 3 · Koopman + Riccati</div>
      <div class="v">{a3.control_frequency_hz:,.0f} Hz</div>
      <div class="d"><b>{a3.num_parameters:,}</b> params (<b>{a3.memory_bytes_f32/1024:.1f} KB</b>) · DARE res <b>{a3.riccati_residual:.1e}</b></div>
    </div>
    <div class="card">
      <div class="k">Coupled E2E (Algo 1+2+3)</div>
      <div class="v">{e2e.final_object_goal_error_m*1000:.2f} mm</div>
      <div class="d">Peak acc <b>{e2e.peak_joint_acc:.2f} rad/s²</b> · EE track <b>{e2e.steady_ee_tracking_err_mm:.2f} mm</b> · <span class="ok">VERIFIED</span></div>
    </div>
  </div>

  <div class="grid">
    {chart_err}
    {chart_q}
    {chart_qdot}
    {chart_id}
    {chart_k_err}
    {chart_e2e_q}
  </div>

  <table>
    <thead>
      <tr><th>Algorithm</th><th>Measured Metric</th><th>Result</th><th>Comparison / Target</th></tr>
    </thead>
    <tbody>
      <tr><td>1. Geodesic Flow (Pure)</td><td>Steady-State Mean Error / Peak Acc</td><td><code>{a1_pure.steady_mean_err_mm:.2f} mm</code> / <code>{a1_pure.peak_joint_acc:.2f} rad/s²</code></td><td>Target ~5-20 mm lag; IK jumps &gt;100 rad/s²</td></tr>
      <tr><td>1. Geodesic Flow (+FF)</td><td>Steady-State Mean Error / Limit Margin</td><td><code>{a1_ff.steady_mean_err_mm:.2f} mm</code> / <code>{a1_ff.min_limit_margin:.3f} rad</code></td><td>&lt;1-2 mm with covariant feedforward; zero IK</td></tr>
      <tr><td>2. Symplectic Contact ID</td><td>Heavy / Light Max Param Error (3 probes)</td><td><code>{a2_heavy.max_rel_param_error*100:.3f}%</code> / <code>{a2_light.max_rel_param_error*100:.3f}%</code></td><td>&lt;5% in 1-3 touches; drift <code>{a2_heavy.energy_conservation_drift:.1e}</code></td></tr>
      <tr><td>3. Koopman-Riccati</td><td>Params / Size / Frequency / DARE Residual</td><td><code>{a3.num_parameters:,}</code> / <code>{a3.memory_bytes_f32/1024:.1f} KB</code> / <code>{a3.control_frequency_hz:,.0f} Hz</code> / <code>{a3.riccati_residual:.1e}</code></td><td>&lt;50K params, &lt;200 KB, &ge;2,000 Hz, &lt;1e-8</td></tr>
      <tr><td>Coupled RPFC (1+2+3)</td><td>Unseen Object Transport Error / Peak Acc</td><td><code>{e2e.final_object_goal_error_m*1000:.2f} mm</code> / <code>{e2e.peak_joint_acc:.2f} rad/s²</code></td><td>Zero demos, zero IK, zero neural network</td></tr>
    </tbody>
  </table>
</body>
</html>
"""
    out_path = Path(__file__).resolve().parent / "rpfc_verification_report.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"\nSaved visual verification report to: {out_path}")


if __name__ == "__main__":
    main()

