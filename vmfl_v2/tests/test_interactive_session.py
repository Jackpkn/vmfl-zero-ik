"""Tests for interactive multi-turn session, scene builders, and VLM self-healing recovery."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import vmfl_v2  # noqa: F401
import numpy as np

from vmfl_v2.closed_loop_agent import ClosedLoopPhysicalReasoner
from vmfl_v2.interactive_session import (
    AVAILABLE_SCENES,
    InteractiveRobotSession,
    SceneSpecOptions,
    build_interactive_env,
)
from vmfl_v2.sensor_boundary import RealRobotSensorBoundary
from vmfl_v2.universal_primitives import PhysicalEvent
from vmfl_v2.vlm_reasoner import (
    MockVLMBackend,
    VLMPlanDecision,
    VLMReasonerBackend,
    build_turn_user_prompt,
)


class _FaultyThenValidBackend(VLMReasonerBackend):
    """Emits malformed JSON, missing-box, and unknown primitive before self-correcting."""

    def __init__(self) -> None:
        self.seen_telemetries: list[dict[str, Any] | None] = []
        self._call = 0

    @property
    def name(self) -> str:
        return "faulty_then_valid_test"

    def decide_next_action(
        self,
        *,
        rgb: np.ndarray,
        task_prompt: str,
        image_axes: dict[str, str],
        proprio_summary: dict[str, Any],
        last_telemetry: dict[str, Any] | None = None,
        history: Sequence[dict[str, Any]] = (),
        step_index: int = 0,
        aux_rgb: np.ndarray | None = None,
        prior_tasks: Sequence[dict[str, Any]] = (),
    ) -> VLMPlanDecision:
        self.seen_telemetries.append(dict(last_telemetry) if last_telemetry is not None else None)
        idx = self._call
        self._call += 1
        if idx == 0:
            raise ValueError("Simulated malformed JSON from VLM")
        if idx == 1:
            return VLMPlanDecision(reasoning="Forgot box", primitive="approach_and_grasp", box_yxyx=None)
        if idx == 2:
            return VLMPlanDecision(reasoning="Wrong primitive name", primitive="pick_up_object")
        return VLMPlanDecision(reasoning="Self-corrected cleanly after telemetry feedback.", primitive="DONE")


def test_build_all_interactive_scenes_with_dual_view_boundary() -> None:
    """All 3 interactive scenes compile, reset cleanly, and expose sanitized dual-view RGB-D."""
    for sc in AVAILABLE_SCENES:
        env = build_interactive_env(SceneSpecOptions(scene=sc, seed=42))
        boundary = RealRobotSensorBoundary(env)
        ov = boundary.capture_rgbd("overhead_cam", width=120, height=90)
        aux = boundary.capture_rgbd("front_cam", width=120, height=90)
        assert ov.rgb.shape == (90, 120, 3) and aux.rgb.shape == (90, 120, 3)
        assert not hasattr(ov, "geom_ids") and not hasattr(aux, "geom_ids")


def test_agent_self_heals_on_invalid_vlm_actions_without_crashing() -> None:
    """Malformed JSON, missing args, and unknown primitives return EVENT_INVALID_ACTION feedback."""
    env = build_interactive_env(SceneSpecOptions(scene="kitchen", seed=42))
    boundary = RealRobotSensorBoundary(env)
    backend = _FaultyThenValidBackend()
    agent = ClosedLoopPhysicalReasoner(boundary, backend, img_width=120, img_height=90, enable_auto_extrinsic_cal=False)

    seen_decisions: list[tuple[int, str]] = []
    trace = agent.run_task(
        "Test invalid action self-healing.",
        max_turns=8,
        on_decision=lambda t, d: seen_decisions.append((t, d.primitive)),
    )

    assert trace.status == "DONE"
    assert trace.interrupts_encountered == [
        PhysicalEvent.EVENT_INVALID_ACTION.value,
        PhysicalEvent.EVENT_INVALID_ACTION.value,
        PhysicalEvent.EVENT_INVALID_ACTION.value,
    ]
    assert len(backend.seen_telemetries) == 4
    assert backend.seen_telemetries[1] is not None
    assert backend.seen_telemetries[1]["event"] == "EVENT_INVALID_ACTION"
    assert backend.seen_telemetries[2] is not None
    assert "box_yxyx" in backend.seen_telemetries[2]["message"]
    assert backend.seen_telemetries[3] is not None
    assert "Unsupported primitive" in backend.seen_telemetries[3]["message"]
    assert seen_decisions[-1][1] == "DONE"


def test_interactive_session_multiturn_memory_and_commands() -> None:
    """Consecutive tasks retain session history and prompt builder carries up to 24 turns + prior tasks."""
    backend = MockVLMBackend(
        planner_fn=lambda step, rgb, prompt, tel, hist: VLMPlanDecision(
            reasoning=f"Completed: {prompt}",
            primitive="DONE",
        )
    )
    session = InteractiveRobotSession(
        backend,
        SceneSpecOptions(scene="kitchen", seed=42),
        headless=True,
        img_width=120,
        img_height=90,
    )
    try:
        t1 = session.execute_user_task("Open the drawer and inspect inside.")
        assert t1.status == "DONE"
        assert len(session.session_tasks) == 1

        t2 = session.execute_user_task("Now pour the pitcher into the bowl and close the drawer.")
        assert t2.status == "DONE"
        assert len(session.session_tasks) == 2
        assert len(backend.calls[-1]["prior_tasks"]) == 1
        assert backend.calls[-1]["prior_tasks"][0]["task"] == "Open the drawer and inspect inside."

        # Verify slash commands cleanly manage scenes/settings
        assert session._handle_command("/max-turns 30") is True
        assert session.max_turns == 30
        assert session._handle_command("/jam") is True
        assert session.scene_opts.jammed_drawer is True
        assert session.session_tasks == []
        assert session._handle_command("/scene zoo") is True
        assert session.scene_opts.scene == "zoo"
        assert session._handle_command("/quit") is False
    finally:
        session.close()

    # Prompt builder preserves 24 turns of history + prior completed tasks
    long_history = [{"turn": i, "executed_primitive": "approach_and_grasp"} for i in range(25)]
    prompt_text = build_turn_user_prompt(
        "Finish multi-step workflow.",
        {"+X": "DOWN", "-X": "UP", "+Y": "RIGHT", "-Y": "LEFT"},
        {"ee_pos_m": [0.4, 0.0, 0.25], "jaw_width_mm": 80.0, "holding_object_likely": False},
        {"event": "EVENT_INVALID_ACTION", "message": "Missing direction"},
        long_history,
        prior_tasks=[{"task": "Prior step 1", "status": "DONE"}],
    )
    assert "PRIOR COMPLETED USER REQUESTS" in prompt_text
    assert '"turn": 1' in prompt_text and '"turn": 24' in prompt_text
    assert '"turn": 0' not in prompt_text
    assert "INVALID ACTION FEEDBACK" in prompt_text
