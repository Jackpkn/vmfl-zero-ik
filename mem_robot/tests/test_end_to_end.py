from __future__ import annotations

import json
from pathlib import Path

import pytest

from mem_robot.benchmarks.shell_game import ShellGameBenchmark
from mem_robot.devices.base import DeviceObservation
from mem_robot.devices.mujoco_device import MuJoCoWorkspaceDevice, _shrink_container_box
from mem_robot.eval.report import EpisodeOutcome, render_markdown_summary
from mem_robot.eval.runner import (
    ALL_TASKS,
    _export_replay_mp4,
    main as runner_main,
    run_ablation_suite,
    run_episode,
)
from mem_robot.reasoner.prompts import ReasoningMode
from mem_robot.reasoner.vlm_client import MockMultiImageClient


def test_offline_ablation_suite_resume_and_summary_report(tmp_path: Path):
    # Deterministic mock simulates realistic ablation behavior:
    # - memory_reason_then_act uses temporal reasoning + passes all 5 tasks
    # - no_memory guesses / fails on pure memory-dependent tasks
    outcomes = run_ablation_suite(
        tasks=ALL_TASKS,
        modes=(
            ReasoningMode.NO_MEMORY,
            ReasoningMode.MEMORY_SUBTASK_ONLY,
            ReasoningMode.MEMORY_REASON_THEN_ACT,
        ),
        seeds=(1,),
        backend="mock",
        model=None,
        out_dir=tmp_path,
        resume=True,
        save_video=True,
    )
    assert len(outcomes) == len(ALL_TASKS) * 3
    assert (tmp_path / "results.jsonl").is_file()
    assert (tmp_path / "results.json").is_file()
    assert (tmp_path / "summary.md").is_file()

    # Verify realistic ablation behavior across all 5 tasks & 3 modes
    by_mode: dict[str, list[EpisodeOutcome]] = {}
    for outcome in outcomes:
        by_mode.setdefault(outcome.mode, []).append(outcome)
        assert outcome.raw_frames > 0
        assert outcome.turns >= 1
        assert len(outcome.trace) == outcome.turns
        assert len(outcome.filmstrip_paths) >= 1
        assert all(Path(p).is_file() for p in outcome.filmstrip_paths)
        assert outcome.video_path is not None and Path(outcome.video_path).is_file()
        assert Path(outcome.video_path).stat().st_size > 1000

    reason_outcomes = by_mode[ReasoningMode.MEMORY_REASON_THEN_ACT.value]
    assert len(reason_outcomes) == len(ALL_TASKS)
    assert all(o.passed for o in reason_outcomes), [
        (o.task, o.reason) for o in reason_outcomes if not o.passed
    ]
    assert all(o.zoom_calls >= 1 for o in reason_outcomes)
    assert all(o.keyframes_used > 0 for o in reason_outcomes)

    no_mem_outcomes = by_mode[ReasoningMode.NO_MEMORY.value]
    assert len(no_mem_outcomes) == len(ALL_TASKS)
    assert not any(o.passed for o in no_mem_outcomes)
    assert all(o.keyframes_used == 0 and o.zoom_calls == 0 for o in no_mem_outcomes)

    subtask_outcomes = by_mode[ReasoningMode.MEMORY_SUBTASK_ONLY.value]
    assert len(subtask_outcomes) == len(ALL_TASKS)
    assert all(o.zoom_calls == 0 and o.keyframes_used > 0 for o in subtask_outcomes)

    # Verify resumability skips already-completed runs cleanly and keeps prior video paths
    jsonl_lines_before = (tmp_path / "results.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(jsonl_lines_before) == len(outcomes)
    outcomes_resumed = run_ablation_suite(
        tasks=ALL_TASKS,
        modes=(
            ReasoningMode.NO_MEMORY,
            ReasoningMode.MEMORY_SUBTASK_ONLY,
            ReasoningMode.MEMORY_REASON_THEN_ACT,
        ),
        seeds=(1,),
        backend="mock",
        model=None,
        out_dir=tmp_path,
        resume=True,
        save_video=False,
    )
    assert len(outcomes_resumed) == len(outcomes)
    assert (tmp_path / "results.jsonl").read_text(encoding="utf-8").splitlines() == jsonl_lines_before
    assert [o.video_path for o in outcomes_resumed] == [o.video_path for o in outcomes]

    md = render_markdown_summary(outcomes)
    assert "shell_game" in md and "mobile_zones" in md and "memory_reason_then_act" in md
    for col in ("Task", "no_memory", "memory_subtask_only", "memory_reason_then_act", "Avg Turns", "Avg Latency", "Keyframes"):
        assert col in md


def test_runner_zero_cheat_never_calls_oracle_for_non_mock_backend(tmp_path: Path, monkeypatch):
    def _make_non_oracle_task(task_name: str):
        assert task_name == "shell_game"
        bench = ShellGameBenchmark(n_swaps=2)
        orig_setup = bench.setup_episode

        def _wrapped_setup(seed: int, *, video_prompt_path: Path | None = None):
            ep = orig_setup(seed, video_prompt_path=video_prompt_path)

            def _forbidden_oracle():
                raise AssertionError("oracle_hint_fn MUST NOT be called when backend != 'mock'")

            return type(ep)(
                task_name=ep.task_name,
                seed=ep.seed,
                task_prompt=ep.task_prompt,
                device=ep.device,
                memory_buffer=ep.memory_buffer,
                demo_frames=ep.demo_frames,
                grade_fn=ep.grade_fn,
                render_frame_fn=ep.render_frame_fn,
                oracle_hint_fn=_forbidden_oracle,
            )

        bench.setup_episode = _wrapped_setup  # type: ignore[method-assign]
        return bench

    seen_calls: list[list[tuple[str, bytes | None]]] = []

    def _fake_vlm(_sys_prompt: str, blocks):
        seen_calls.append(list(blocks))
        if len(seen_calls) == 1:
            return {
                "temporal_trace": ["t=0.5s: checking reveal"],
                "memory_updates": {"events": [{"t_start_s": 0.5, "t_end_s": 1.5, "zone_id": "table", "summary": "cup lifted"}]},
                "action": "inspect_memory_window",
                "params": {"t_start_s": 0.5, "t_end_s": 2.0},
            }
        if len(seen_calls) == 2:
            assert any("ZOOM FILMSTRIP" in txt and img is not None for txt, img in blocks)
            return {
                "temporal_trace": ["t=1.0s: cyan block under cup"],
                "action": "lift_cover",
                "target_id": 1,
            }
        return {"action": "DONE"}

    monkeypatch.setattr("mem_robot.eval.runner._make_benchmark", _make_non_oracle_task)
    monkeypatch.setattr(
        "mem_robot.eval.runner.create_vlm_client",
        lambda backend, model=None, mock_fn=None: MockMultiImageClient(_fake_vlm),
    )

    outcome = run_episode(
        "shell_game",
        mode=ReasoningMode.MEMORY_REASON_THEN_ACT,
        seed=1,
        backend="vertex",
        model="gemini-3-flash-preview",
        out_dir=tmp_path,
        save_video=True,
    )
    assert outcome.turns == 3
    assert outcome.zoom_calls == 1
    assert outcome.keyframes_used > 0
    assert len(outcome.filmstrip_paths) >= 1
    assert outcome.video_path is not None and Path(outcome.video_path).is_file()


def test_runner_cli_and_resume_corrupt_tail_tolerance(tmp_path: Path):
    rc1 = runner_main(
        [
            "--task",
            "shell_game",
            "--modes",
            "no_memory",
            "--backend",
            "mock",
            "--seeds",
            "1",
            "--out-dir",
            str(tmp_path),
            "--no-video",
        ]
    )
    assert rc1 == 0
    jsonl_path = tmp_path / "results.jsonl"
    assert jsonl_path.is_file()

    # Append blank line + truncated JSON line simulating interrupted write, then resume with second mode
    with jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write("\n{\"task\": \"shell_game\", \"truncated\":\n")

    rc2 = runner_main(
        [
            "--task",
            "shell_game",
            "--modes",
            "no_memory,memory_reason_then_act",
            "--backend",
            "mock",
            "--seeds",
            "1",
            "--out-dir",
            str(tmp_path),
            "--resume",
            "--no-video",
        ]
    )
    assert rc2 == 0
    merged = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert len(merged) == 2
    by_mode = {row["mode"]: row for row in merged}
    assert by_mode["no_memory"]["passed"] is False
    assert by_mode["memory_reason_then_act"]["passed"] is True
    assert by_mode["memory_reason_then_act"]["video_path"] is None


def test_report_markdown_formatting_and_empty_input():
    empty_md = render_markdown_summary([])
    assert "No episodes recorded" in empty_md

    sample = [
        EpisodeOutcome(
            task="shell_game",
            mode="no_memory",
            seed=1,
            passed=False,
            score=0.0,
            reason="wrong cup",
            turns=2,
            wall_s=1.5,
            mean_vlm_ms=10.0,
            raw_frames=19,
            keyframes_used=0,
            zoom_calls=0,
            metrics={},
            trace=[],
            filmstrip_paths=[],
            video_path=None,
        ),
        EpisodeOutcome(
            task="shell_game",
            mode="memory_reason_then_act",
            seed=1,
            passed=True,
            score=1.0,
            reason="ok",
            turns=3,
            wall_s=2.0,
            mean_vlm_ms=20.0,
            raw_frames=19,
            keyframes_used=12,
            zoom_calls=1,
            metrics={},
            trace=[],
            filmstrip_paths=[],
            video_path=None,
        ),
    ]
    md = render_markdown_summary(sample)
    assert "| Task | no_memory | memory_subtask_only | memory_reason_then_act | Avg Turns | Avg Latency | Keyframes |" in md
    assert "| shell_game | 0/1 (0%) | — | 1/1 (100%) | 2.5 | 15.0 ms | 6.0 |" in md
    assert "| Overall | 0/1 (0%) | — | 1/1 (100%) | 2.5 | 15.0 ms | 6.0 |" in md


def test_mujoco_device_container_place_trims_outer_som_padding(monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from vmfl_v2.kitchen_env import SE3KitchenConfig, SE3KitchenEnv
    from vmfl_v2.sensor_boundary import RealRobotSensorBoundary
    from vmfl_v2.som_overlay import SoMDetection
    from vmfl_v2.universal_primitives import PhysicalEvent, PhysicalExecutionResult

    assert _shrink_container_box((400.0, 500.0, 800.0, 900.0)) == [460.0, 560.0, 740.0, 840.0]
    assert _shrink_container_box((100.0, 100.0, 120.0, 120.0)) == [100.0, 100.0, 120.0, 120.0]

    env = SE3KitchenEnv(SE3KitchenConfig(n_liquid_beads=0))
    boundary = RealRobotSensorBoundary(env)
    dev = MuJoCoWorkspaceDevice(boundary, img_width=160, img_height=120)
    obs_real = dev.observe()

    som_obj = SoMDetection(
        mark_id=1,
        box_yxyx=(400.0, 500.0, 800.0, 900.0),
        center_xyz=np.array([0.58, 0.18, 0.02], dtype=np.float64),
        extent_xyz=np.array([0.22, 0.20, 0.04], dtype=np.float64),
        top_z_m=0.04,
        mean_rgb=(40, 120, 60),
        n_points=100,
    )
    seen_boxes: list[list[float]] = []

    monkeypatch.setattr(dev.primitives, "is_holding_object", lambda _w: True)
    monkeypatch.setattr(
        dev.synthesizer,
        "synthesize_pose_from_2d_box",
        lambda _rgbd, box, **_kw: seen_boxes.append(list(box))
        or SimpleNamespace(
            position=np.array([0.58, 0.18, 0.005]),
            rotation=np.eye(3),
            object_points_world=None,
        ),
    )
    monkeypatch.setattr(dev.synthesizer, "extract_scene_obbs_and_esdf", lambda *_a, **_kw: ([], None))
    monkeypatch.setattr(
        dev.primitives,
        "guarded_transport_and_place",
        lambda *_a, **_kw: PhysicalExecutionResult(
            primitive="guarded_transport_and_place",
            event=PhysicalEvent.SUCCESS,
            success=True,
            message="ok",
            start_pos=np.zeros(3),
            end_pos=np.zeros(3),
            distance_moved_m=0.1,
            target_distance_m=0.1,
            peak_force_n=1.0,
            final_force_vec=np.zeros(3),
            estimated_payload_n=0.5,
            refined_axis=None,
            jaw_width_m=0.04,
            steps_taken=1,
        ),
    )

    obs_container = DeviceObservation(
        zone_id=obs_real.zone_id,
        rgbd=obs_real.rgbd,
        aux_rgb=None,
        annotated_rgb=obs_real.annotated_rgb,
        som_detections=[{"id": 1, "kind": "container"}],
        som_objects=[som_obj],
        proprio_summary=obs_real.proprio_summary,
        available_zones=obs_real.available_zones,
    )
    assert dev.place(target_id=1, obs=obs_container).success
    assert seen_boxes[-1] == [460.0, 560.0, 740.0, 840.0]

    obs_object = DeviceObservation(
        zone_id=obs_real.zone_id,
        rgbd=obs_real.rgbd,
        aux_rgb=None,
        annotated_rgb=obs_real.annotated_rgb,
        som_detections=[{"id": 1, "kind": "object"}],
        som_objects=[som_obj],
        proprio_summary=obs_real.proprio_summary,
        available_zones=obs_real.available_zones,
    )
    assert dev.place(target_id=1, obs=obs_object).success
    assert seen_boxes[-1] == [400.0, 500.0, 800.0, 900.0]


def test_export_replay_mp4_handles_mixed_resolutions_and_channels(tmp_path: Path):
    import numpy as np
    from mem_robot.memory.frame_buffer import KeyframeBuffer
    from mem_robot.memory.video_prompt import load_video_prompt_into_buffer

    frames = [
        ("OBSERVE #1 | video_prompt (640x360)", np.full((360, 640, 3), (40, 120, 200), dtype=np.uint8)),
        ("OBSERVE #2 | odd RGBA (199x251x4)", np.full((199, 251, 4), (200, 90, 40, 255), dtype=np.uint8)),
        ("OBSERVE #3 | grayscale (120x160)", np.full((120, 160), 180, dtype=np.uint8)),
        ("TEST | mujoco_frame (320x240)", np.full((240, 320, 3), (30, 180, 90), dtype=np.uint8)),
    ]
    out_mp4 = tmp_path / "mixed_replay.mp4"
    res_path = _export_replay_mp4(frames, out_mp4, fps=2)
    assert res_path == str(out_mp4)
    assert out_mp4.is_file()
    assert out_mp4.stat().st_size > 1000

    # Confirm the exported MP4 decodes cleanly end-to-end with uniform frame shapes
    buf = KeyframeBuffer(change_threshold=0.0)
    decoded = load_video_prompt_into_buffer(out_mp4, buf, fps=2.0, max_frames=16)
    assert len(decoded) >= 4
    shapes = {f.rgb.shape for f in decoded}
    assert len(shapes) == 1
    h_out, w_out, c_out = next(iter(shapes))
    assert (w_out, h_out, c_out) == (320, 264, 3)  # 320x240 + 24px top caption banner

    # Odd target dimensions (321x241) must also round cleanly to even (322x266) for libx264/yuv420p
    odd_mp4 = tmp_path / "odd_target_replay.mp4"
    _export_replay_mp4(
        [
            ("wide", np.full((360, 640, 3), 50, dtype=np.uint8)),
            ("odd", np.full((241, 321, 3), 200, dtype=np.uint8)),
        ],
        odd_mp4,
        fps=2,
    )
    buf_odd = KeyframeBuffer(change_threshold=0.0)
    decoded_odd = load_video_prompt_into_buffer(odd_mp4, buf_odd, fps=2.0, max_frames=8)
    assert len(decoded_odd) >= 2
    assert {f.rgb.shape for f in decoded_odd} == {(266, 322, 3)}
