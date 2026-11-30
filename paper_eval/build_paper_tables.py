"""Merge Official LIBERO-PhysOOD + Sim2Real Gauntlet JSONs into publication tables."""

from __future__ import annotations

import json
from pathlib import Path

_OUT_DIR = Path(__file__).resolve().parent / "libero_outputs"


def build_summary() -> dict:
    xvla_path = _OUT_DIR / "xvla_physood.json"
    xvla_r1_path = _OUT_DIR / "xvla_r1_fair.json"
    xvla_r4_path = _OUT_DIR / "xvla_r4_fair.json"
    ours_path = _OUT_DIR / "ours_physood.json"

    xvla_data = json.loads(xvla_path.read_text(encoding="utf-8"))
    if xvla_r1_path.is_file():
        r1_data = json.loads(xvla_r1_path.read_text(encoding="utf-8"))
        r1_reg = r1_data["models"][0]["regimes"].get("R1_CamBump")
        if r1_reg is not None:
            xvla_data["models"][0]["regimes"]["R1_CamBump_original_20deg_oob"] = xvla_data["models"][0]["regimes"]["R1_CamBump"]
            xvla_data["models"][0]["regimes"]["R1_CamBump"] = r1_reg
            xvla_data["r1_camera_bump_spec"] = "-15 deg yaw, +5 deg pitch, +7.1 cm (100% objects in-frame)"
    if xvla_r4_path.is_file():
        r4_data = json.loads(xvla_r4_path.read_text(encoding="utf-8"))
        r4_reg = r4_data["models"][0]["regimes"].get("R4_MidShift")
        if r4_reg is not None:
            xvla_data["models"][0]["regimes"]["R4_MidShift"] = r4_reg
            xvla_data["r4_mid_shift_spec"] = "+8.9 cm (+8 cm X, -4 cm Y) collision-free plate slide"

    models = [xvla_data["models"][0]]
    if ours_path.is_file():
        ours_data = json.loads(ours_path.read_text(encoding="utf-8"))
        models.append(ours_data["models"][0])

    regimes = ["R0_Nominal", "R1_CamBump", "R2_MassStiction", "R3_LatencyCAD", "R4_MidShift"]
    summary = {
        "suite": "libero_spatial",
        "task_ids": [0, 1, 2],
        "episodes_per_task": 2,
        "episodes_per_regime": 6,
        "total_episodes_per_model": 30,
        "regimes": regimes,
        "models": [],
    }
    for m in models:
        regs = m.get("regimes", {})
        row = {"model_id": m["model_id"], "control_mode": m.get("control_mode", ""), "rates": {}}
        vals = []
        ood_vals = []
        for r in regimes:
            if r in regs:
                pct = float(regs[r]["success_rate_pct"])
                row["rates"][r] = {
                    "success_count": int(regs[r]["success_count"]),
                    "total_episodes": int(regs[r]["total_episodes"]),
                    "success_rate_pct": pct,
                }
                vals.append(pct)
                if r != "R0_Nominal":
                    ood_vals.append(pct)
        row["mean_all_pct"] = round(sum(vals) / max(len(vals), 1), 1)
        row["mean_ood_pct"] = round(sum(ood_vals) / max(len(ood_vals), 1), 1)
        summary["models"].append(row)

    out_path = _OUT_DIR / "head_to_head_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== OFFICIAL LIBERO vs LIBERO-PhysOOD HEAD-TO-HEAD SUMMARY ===")
    hdr = f"{'Model':<32} | {'R0_Nom':>8} | {'R1_Cam':>8} | {'R2_Mass':>8} | {'R3_Lat':>8} | {'R4_Shift':>8} | {'OOD Avg':>8}"
    print(hdr)
    print("-" * len(hdr))
    for row in summary["models"]:
        cs = [
            f"{row['rates'][r]['success_rate_pct']:5.1f}%" if r in row["rates"] else "  N/A "
            for r in regimes
        ]
        print(f"{row['model_id']:<32} | {cs[0]:>8} | {cs[1]:>8} | {cs[2]:>8} | {cs[3]:>8} | {cs[4]:>8} | {row['mean_ood_pct']:6.1f}%")
    return summary


if __name__ == "__main__":
    build_summary()
