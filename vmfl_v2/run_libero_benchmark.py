"""Batch Official LIBERO Zero-Shot & LIBERO-PhysOOD Head-to-Head Benchmark Runner.

Evaluates ``vmfl_v2`` (zero LIBERO demos, zero training, zero ground-truth access via
``LiberoSensorBoundary``) on:
  1. ``--mode physood``: Exact apples-to-apples LIBERO-PhysOOD head-to-head against
     ``lerobot/xvla-libero`` (``libero_spatial``, tasks ``[0, 1, 2]``, 2 episodes/task =
     6 episodes/regime across ``R0_Nominal``, ``R1_CamBump``, ``R2_MassStiction``, ``R4_MidShift``).
  2. ``--mode suite10``: Official 10-task ``libero_spatial`` zero-shot Pass@1 sweep (tasks ``0..9``).

Saves incremental JSON after every episode (crash/quota resilient via ``--resume``) and
optionally records showcase MP4s for selected perturbation episodes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import vmfl_v2  # noqa: F401

from vmfl_v2.run_libero_reasoner import run_single_libero_episode


def _episode_key(suite: str, task_id: int, ep: int, regime: str) -> str:
    return f"{suite}|t{int(task_id)}|e{int(ep)}|{regime}"


def _summarize(episodes: list[dict[str, Any]], baseline_path: Path | None) -> dict[str, Any]:
    by_regime: dict[str, list[dict[str, Any]]] = {}
    for row in episodes:
        by_regime.setdefault(str(row["regime"]), []).append(row)

    rates: dict[str, Any] = {}
    for reg, rows in by_regime.items():
        n_ok = sum(1 for r in rows if bool(r.get("official_libero_success")))
        n_tot = len(rows)
        rates[reg] = {
            "success_count": n_ok,
            "total_episodes": n_tot,
            "success_rate_pct": round(100.0 * n_ok / max(n_tot, 1), 1),
        }

    all_ok = sum(1 for r in episodes if bool(r.get("official_libero_success")))
    ood_rows = [r for r in episodes if r.get("regime") != "R0_Nominal"]
    ood_ok = sum(1 for r in ood_rows if bool(r.get("official_libero_success")))

    summary: dict[str, Any] = {
        "model": "vmfl_v2 (Zero-Shot VLM + RGB-D PCA + 3D Harmonic PDE + 500Hz MIHC)",
        "total_episodes": len(episodes),
        "total_success": all_ok,
        "mean_all_pct": round(100.0 * all_ok / max(len(episodes), 1), 1),
        "mean_ood_pct": round(100.0 * ood_ok / max(len(ood_rows), 1), 1) if ood_rows else None,
        "rates": rates,
    }

    if baseline_path and baseline_path.is_file():
        try:
            base = json.loads(baseline_path.read_text(encoding="utf-8"))
            summary["baseline_head_to_head"] = base
        except (OSError, json.JSONDecodeError):
            pass
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Official LIBERO zero-shot batch benchmark for vmfl_v2.")
    parser.add_argument("--mode", choices=("physood", "suite10"), required=True)
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--backend", default="vertex", choices=("auto", "vertex", "gemini", "qwen"))
    parser.add_argument("--model", default=None)
    parser.add_argument("--thinking-level", default="MEDIUM", choices=("LOW", "MEDIUM", "HIGH"))
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON path (defaults into paper_eval/libero_outputs/).",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from existing output JSON.")
    parser.add_argument(
        "--record-dir",
        default=None,
        help="Optional directory to save showcase MP4s for key episodes (task 0 ep 0 per regime).",
    )
    parser.add_argument("--regimes", nargs="*", default=None, help="Override regimes for physood mode.")
    parser.add_argument("--task-ids", nargs="*", type=int, default=None, help="Override task IDs.")
    parser.add_argument("--episodes", nargs="*", type=int, default=None, help="Override episode indices.")
    args = parser.parse_args(argv)

    if args.mode == "physood":
        suite = args.suite
        task_ids = args.task_ids if args.task_ids is not None else [0, 1, 2]
        ep_ids = args.episodes if args.episodes is not None else [0, 1]
        regimes = (
            args.regimes
            if args.regimes is not None
            else ["R0_Nominal", "R1_CamBump", "R2_MassStiction", "R4_MidShift"]
        )
        default_out = Path(_REPO_ROOT) / "paper_eval" / "libero_outputs" / "vmfl_v2_zeroshot_physood.json"
    else:
        suite = args.suite
        task_ids = args.task_ids if args.task_ids is not None else list(range(10))
        ep_ids = args.episodes if args.episodes is not None else [0]
        regimes = args.regimes if args.regimes is not None else ["R0_Nominal"]
        default_out = Path(_REPO_ROOT) / "paper_eval" / "libero_outputs" / f"vmfl_v2_zeroshot_{suite}_10task.json"

    out_path = Path(args.output) if args.output else default_out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    baseline_path = Path(_REPO_ROOT) / "paper_eval" / "libero_outputs" / "head_to_head_summary.json"
    rec_dir = Path(args.record_dir) if args.record_dir else None
    if rec_dir is not None:
        rec_dir.mkdir(parents=True, exist_ok=True)

    episodes: list[dict[str, Any]] = []
    done_keys: set[str] = set()
    if args.resume and out_path.is_file():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        episodes = list(prev.get("episodes", []))
        for row in episodes:
            done_keys.add(_episode_key(row["suite"], row["task_id"], row["episode"], row["regime"]))
        print(f"[BENCH] Resuming from {out_path} with {len(done_keys)} completed episodes.", flush=True)

    schedule: list[tuple[str, int, int, str]] = []
    for reg in regimes:
        for tid in task_ids:
            for ep in ep_ids:
                schedule.append((suite, tid, ep, reg))

    t_start = time.perf_counter()
    for idx, (s_name, tid, ep, reg) in enumerate(schedule, start=1):
        key = _episode_key(s_name, tid, ep, reg)
        if key in done_keys:
            print(f"[BENCH] ({idx}/{len(schedule)}) SKIP already done: {key}", flush=True)
            continue

        rec_path: str | None = None
        if rec_dir is not None and tid == task_ids[0] and ep == ep_ids[0]:
            rec_path = str(rec_dir / f"libero_{s_name}_t{tid}_e{ep}_{reg}.mp4")

        print(f"\n[BENCH] ({idx}/{len(schedule)}) Running {key}...", flush=True)
        t0 = time.perf_counter()
        try:
            res = run_single_libero_episode(
                suite_name=s_name,
                task_id=tid,
                episode_idx=ep,
                regime=reg,
                backend_name=args.backend,
                model=args.model,
                thinking_level=args.thinking_level,
                max_turns=args.max_turns,
                record_path=rec_path,
                video_stride=40,
            )
            res["wall_time_s"] = round(time.perf_counter() - t0, 1)
            res["error"] = None
        except Exception as exc:  # noqa: BLE001
            res = {
                "suite": s_name,
                "task_id": int(tid),
                "episode": int(ep),
                "regime": reg,
                "official_libero_success": False,
                "agent_status": "ERROR",
                "error": f"{type(exc).__name__}: {exc}",
                "wall_time_s": round(time.perf_counter() - t0, 1),
            }
            print(f"[BENCH]   ERROR on {key}: {res['error']}", flush=True)

        episodes.append(res)
        done_keys.add(key)
        payload = {
            "mode": args.mode,
            "suite": suite,
            "updated_at_epoch": time.time(),
            "elapsed_s": round(time.perf_counter() - t_start, 1),
            "summary": _summarize(episodes, baseline_path if args.mode == "physood" else None),
            "episodes": episodes,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(
            f"[BENCH]   -> official_libero_success={res['official_libero_success']} "
            f"| status={res.get('agent_status')} | wall={res['wall_time_s']}s "
            f"| running_total={payload['summary']['total_success']}/{payload['summary']['total_episodes']} "
            f"({payload['summary']['mean_all_pct']}%)",
            flush=True,
        )

    final_summary = _summarize(episodes, baseline_path if args.mode == "physood" else None)
    print("\n================ FINAL BENCHMARK SUMMARY ================", flush=True)
    print(json.dumps(final_summary["rates"], indent=2), flush=True)
    print(
        f"Mean All: {final_summary['mean_all_pct']}% ({final_summary['total_success']}/{final_summary['total_episodes']}) | "
        f"Mean OOD: {final_summary['mean_ood_pct']}%",
        flush=True,
    )
    print(f"Saved: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
