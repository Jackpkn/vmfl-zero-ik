import numpy as np
import pytest

from mem_robot.memory.episodic_store import EpisodicStore
from mem_robot.memory.frame_buffer import KeyframeBuffer
from mem_robot.reasoner.memory_reasoner import ActionDecision, MemoryReasoner
from mem_robot.reasoner.prompts import ALLOWED_ACTIONS, ReasoningMode
from mem_robot.reasoner.vlm_client import (
    AnthropicMultiImageClient,
    GeminiStudioMultiImageClient,
    MockMultiImageClient,
    OpenAICompatMultiImageClient,
    VertexMultiImageClient,
    create_vlm_client,
    parse_streaming_json,
)


def test_parse_streaming_json_handles_fences_prose_and_trailing_text():
    raw = 'Here is my analysis:\n```json\n{"action": "lift_cover", "target_id": 2}\n```\nExtra trailing note.'
    parsed = parse_streaming_json(raw)
    assert parsed["action"] == "lift_cover"
    assert parsed["target_id"] == 2


def test_ablation_isolation_blocks_leakage_across_three_modes():
    buf = KeyframeBuffer(change_threshold=0.01)
    for i in range(6):
        buf.ingest(timestamp_s=float(i), rgb=np.full((64, 80, 3), i * 35, dtype=np.uint8), source="live")
    buf.ingest(timestamp_s=0.0, rgb=np.full((64, 80, 3), 120, dtype=np.uint8), source="video_prompt")

    store = EpisodicStore()
    store.apply_updates({"entities": [{"label": "secret_cube", "origin_container": "left_drawer"}]}, current_t_s=5.0)

    seen_calls = []

    def spy_mock(system_prompt, blocks):
        seen_calls.append((system_prompt, blocks))
        return {
            "temporal_trace": ["t=1.0s: swapped"],
            "memory_updates": {"entities": [{"label": "new_note", "origin_container": "center_drawer"}]},
            "action": "inspect_memory_window" if len(seen_calls) == 2 else "lift_cover",
            "target_id": 1,
            "params": {"t_start_s": 1.0, "t_end_s": 3.0},
        }

    # Mode 1: no_memory -> ONLY current + aux images, ZERO filmstrip, ZERO EpisodicStore text
    r1 = MemoryReasoner(MockMultiImageClient(spy_mock), ReasoningMode.NO_MEMORY)
    d1 = r1.decide_next_action(
        task_prompt="Lift the cup.",
        current_rgb_png=b"PNG_CUR",
        aux_rgb_png=b"PNG_AUX",
        som_detections=[{"id": 1}],
        proprio_summary={"zone_id": "table"},
        execution_log=[{"turn": 0, "action": "observe", "ok": True}],
        memory_buffer=buf,
        episodic_store=store,
    )
    img_blocks_1 = [b for b in seen_calls[-1][1] if b[1] is not None]
    all_text_1 = " ".join(b[0] for b in seen_calls[-1][1])
    assert len(img_blocks_1) == 2
    assert "secret_cube" not in all_text_1
    assert "observe" in all_text_1  # current-episode execution log IS preserved
    assert d1.temporal_trace == []

    # Mode 2: memory_subtask_only -> gets filmstrips, NO EpisodicStore, blocks inspect_memory_window & memory_updates
    r2 = MemoryReasoner(MockMultiImageClient(spy_mock), ReasoningMode.MEMORY_SUBTASK_ONLY)
    d2 = r2.decide_next_action(
        task_prompt="Lift the cup.",
        current_rgb_png=b"PNG_CUR",
        aux_rgb_png=None,
        som_detections=[{"id": 1}],
        proprio_summary={"zone_id": "table"},
        execution_log=[],
        memory_buffer=buf,
        episodic_store=store,
    )
    img_blocks_2 = [b for b in seen_calls[-1][1] if b[1] is not None]
    all_text_2 = " ".join(b[0] for b in seen_calls[-1][1])
    assert len(img_blocks_2) >= 3  # live filmstrip + demo filmstrip + current view
    assert "secret_cube" not in all_text_2
    assert d2.action != "inspect_memory_window"  # stripped in subtask-only mode
    assert len(store.to_prompt_dict()["entities"]) == 1  # store NOT mutated by subtask-only mode

    # Mode 3: memory_reason_then_act -> full filmstrip + EpisodicStore + temporal_trace + updates applied
    r3 = MemoryReasoner(MockMultiImageClient(spy_mock), ReasoningMode.MEMORY_REASON_THEN_ACT)
    d3 = r3.decide_next_action(
        task_prompt="Lift the cup.",
        current_rgb_png=b"PNG_CUR",
        aux_rgb_png=None,
        som_detections=[{"id": 1}],
        proprio_summary={"zone_id": "table"},
        execution_log=[],
        memory_buffer=buf,
        episodic_store=store,
    )
    all_text_3 = " ".join(b[0] for b in seen_calls[-1][1])
    assert "secret_cube" in all_text_3
    assert d3.temporal_trace == ["t=1.0s: swapped"]
    assert len(store.to_prompt_dict()["entities"]) == 2


def test_vertex_client_retries_429_and_honors_env_model(monkeypatch):
    monkeypatch.setenv("VERTEX_MODEL", "gemini-3-flash-preview")
    client = VertexMultiImageClient()
    assert client.model == "gemini-3-flash-preview"

    attempts = {"n": 0}

    class FakeResp:
        def __init__(self, code, payload):
            self.status_code = code
            self._payload = payload
            self.text = str(payload)

        def json(self):
            return self._payload

    def fake_post(*args, **kwargs):
        attempts["n"] += 1
        if attempts["n"] == 1:
            return FakeResp(429, {"error": "quota"})
        return FakeResp(
            200,
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"thought": True, "text": "thinking..."},
                                {"text": '{"action": "DONE"}'},
                            ]
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(client, "_get_token_and_project", lambda: ("tok", "proj"))
    monkeypatch.setattr("mem_robot.reasoner.vlm_client.requests.post", fake_post)
    monkeypatch.setattr("mem_robot.reasoner.vlm_client.time.sleep", lambda _: None)
    out = client.complete_json("sys", [("prompt", None)])
    assert attempts["n"] == 2
    assert out["action"] == "DONE"


def test_parse_streaming_json_edge_cases_and_errors():
    # Skips stray braces in leading thinking text and repairs trailing commas
    raw = 'Thoughts {internal note}\n{"action": "pick", "target_id": 3, "params": {"grip": 10,},}'
    parsed = parse_streaming_json(raw)
    assert parsed["action"] == "pick"
    assert parsed["target_id"] == 3
    assert parsed["params"] == {"grip": 10}

    # Nested braces + extra JSON object after first valid object -> parses first one
    raw_multi = 'Result: {"action": "place", "params": {"a": {"b": 1}}} and later {"action": "FAIL"}'
    parsed_multi = parse_streaming_json(raw_multi)
    assert parsed_multi["action"] == "place"
    assert parsed_multi["params"]["a"]["b"] == 1

    # Unparseable / empty / non-dict JSON raises ValueError cleanly
    for bad in ("", "   ", "plain text with no json", "[1, 2, 3]", '{"action": '):
        with pytest.raises(ValueError):
            parse_streaming_json(bad)


def test_memory_reasoner_malformed_unknown_actions_and_max_zoom_cap():
    buf = KeyframeBuffer(change_threshold=0.01)
    for i in range(6):
        buf.ingest(timestamp_s=float(i), rgb=np.full((48, 64, 3), i * 40, dtype=np.uint8), source="live")
    store = EpisodicStore()

    # 1. Malformed VLM string output must never crash decide_next_action
    bad_client = MockMultiImageClient(lambda _sys, _blk: "Not JSON at all!")
    reasoner_bad = MemoryReasoner(bad_client, ReasoningMode.MEMORY_REASON_THEN_ACT)
    decision_bad = reasoner_bad.decide_next_action(
        task_prompt="Find the block.",
        current_rgb_png=b"PNG_CUR",
        aux_rgb_png=None,
        som_detections=[],
        proprio_summary={},
        execution_log=[],
        memory_buffer=buf,
        episodic_store=store,
    )
    assert isinstance(decision_bad, ActionDecision)
    assert decision_bad.action == "FAIL"
    assert decision_bad.image_count >= 1

    # 2. Unknown action names remap safely to FAIL; valid case variations normalize cleanly
    seq_responses = iter(
        [
            {"action": "teleport_arm", "target_id": "bad_int", "box_yxyx": [1, 2]},
            {"action": "Done", "temporal_trace": "t=0.0s: complete", "box_yxyx": [10, 20, 30, 40]},
        ]
    )
    reasoner_norm = MemoryReasoner(
        MockMultiImageClient(lambda _s, _b: next(seq_responses)),
        ReasoningMode.MEMORY_REASON_THEN_ACT,
    )
    d_unknown = reasoner_norm.decide_next_action(
        task_prompt="Test",
        current_rgb_png=b"PNG",
        aux_rgb_png=None,
        som_detections=[],
        proprio_summary={},
        execution_log=[],
        memory_buffer=buf,
        episodic_store=store,
    )
    assert d_unknown.action == "FAIL"
    assert d_unknown.target_id is None
    assert d_unknown.box_yxyx is None

    d_done = reasoner_norm.decide_next_action(
        task_prompt="Test",
        current_rgb_png=b"PNG",
        aux_rgb_png=None,
        som_detections=[],
        proprio_summary={},
        execution_log=[],
        memory_buffer=buf,
        episodic_store=store,
    )
    assert d_done.action == "DONE"
    assert d_done.temporal_trace == ["t=0.0s: complete"]
    assert d_done.box_yxyx == [10.0, 20.0, 30.0, 40.0]

    # 3. max_zooms=1 enforces cap and attaches zoom filmstrip on zoom_window in REASON_THEN_ACT only
    captured_zoom_blocks = []

    def zoom_mock(_sys, blocks):
        captured_zoom_blocks.append(blocks)
        return {
            "temporal_trace": ["t=1.0s: checking"],
            "action": "inspect_memory_window",
            "params": {"t_start_s": 4.0, "t_end_s": 1.0},  # intentionally inverted
        }

    reasoner_zoom = MemoryReasoner(MockMultiImageClient(zoom_mock), ReasoningMode.MEMORY_REASON_THEN_ACT, max_zooms=1)
    z1 = reasoner_zoom.decide_next_action(
        task_prompt="Watch swaps",
        current_rgb_png=b"PNG_CUR",
        aux_rgb_png=None,
        som_detections=[],
        proprio_summary={},
        execution_log=[],
        memory_buffer=buf,
        episodic_store=store,
    )
    assert z1.action == "inspect_memory_window"
    assert z1.params["t_start_s"] == 1.0
    assert z1.params["t_end_s"] == 4.0

    # Turn 2 passes zoom_window=(1.0, 4.0); zoom filmstrip must be included, and 2nd zoom request must be blocked
    z2 = reasoner_zoom.decide_next_action(
        task_prompt="Watch swaps",
        current_rgb_png=b"PNG_CUR",
        aux_rgb_png=None,
        som_detections=[],
        proprio_summary={},
        execution_log=[],
        memory_buffer=buf,
        episodic_store=store,
        zoom_window=(1.0, 4.0),
    )
    assert any("ZOOM" in txt and img is not None for txt, img in captured_zoom_blocks[-1])
    assert z2.action != "inspect_memory_window"
    assert z2.action in ALLOWED_ACTIONS

    # Passing zoom_window to NO_MEMORY or MEMORY_SUBTASK_ONLY must NOT attach zoom filmstrip
    for blocked_mode in (ReasoningMode.NO_MEMORY, ReasoningMode.MEMORY_SUBTASK_ONLY):
        seen = []
        r_blk = MemoryReasoner(
            MockMultiImageClient(lambda _s, blk: seen.append(blk) or {"action": "DONE"}),
            blocked_mode,
        )
        r_blk.decide_next_action(
            task_prompt="Watch swaps",
            current_rgb_png=b"PNG_CUR",
            aux_rgb_png=None,
            som_detections=[],
            proprio_summary={},
            execution_log=[],
            memory_buffer=buf,
            episodic_store=store,
            zoom_window=(1.0, 4.0),
        )
        assert not any("ZOOM" in txt for txt, _img in seen[-1])


def test_vlm_clients_backoff_fallback_and_factory(monkeypatch):
    # Default fallback when VERTEX_MODEL is absent MUST be gemini-3-flash-preview
    monkeypatch.delenv("VERTEX_MODEL", raising=False)
    monkeypatch.setattr("mem_robot.reasoner.vlm_client._lookup_secret", lambda _keys: None)
    default_vertex = VertexMultiImageClient()
    assert default_vertex.model == "gemini-3-flash-preview"

    # 3-attempt exponential backoff on 503 raises RuntimeError cleanly when exhausted
    sleep_delays = []

    class Resp503:
        status_code = 503
        text = "unavailable"

        def json(self):
            return {}

    monkeypatch.setattr(default_vertex, "_get_token_and_project", lambda: ("tok", "proj"))
    monkeypatch.setattr("mem_robot.reasoner.vlm_client.requests.post", lambda *a, **kw: Resp503())
    monkeypatch.setattr("mem_robot.reasoner.vlm_client.time.sleep", lambda s: sleep_delays.append(s))
    with pytest.raises(RuntimeError):
        default_vertex.complete_json("sys", [("hello", None)])
    assert len(sleep_delays) == 2
    assert sleep_delays[1] > sleep_delays[0]

    # Factory creates all backends cleanly
    assert isinstance(create_vlm_client("vertex"), VertexMultiImageClient)
    assert isinstance(create_vlm_client("gemini"), GeminiStudioMultiImageClient)
    assert isinstance(create_vlm_client("anthropic"), AnthropicMultiImageClient)
    assert isinstance(create_vlm_client("openai"), OpenAICompatMultiImageClient)
    qwen = create_vlm_client("qwen")
    assert isinstance(qwen, OpenAICompatMultiImageClient)
    assert "qwen" in qwen.model.lower()
    assert isinstance(create_vlm_client("mock"), MockMultiImageClient)
    with pytest.raises(ValueError):
        create_vlm_client("nonexistent_backend")

    # Verify local Qwen (no API key) + Anthropic multi-image payload construction
    class Fake200:
        status_code = 200
        text = "ok"

        def __init__(self, data):
            self._data = data

        def json(self):
            return self._data

    seen_posts = []

    def post_ok(url, headers=None, params=None, json=None, timeout=None):
        seen_posts.append((url, headers, json))
        if "anthropic" in url or "/messages" in url:
            return Fake200({"content": [{"type": "text", "text": '{"action": "DONE"}'}]})
        return Fake200({"choices": [{"message": {"content": '{"action": "pick", "target_id": 1}'}}]})

    monkeypatch.setattr("mem_robot.reasoner.vlm_client.requests.post", post_ok)
    qwen_out = qwen.complete_json("sys", [("frame 1", b"PNG1"), ("prompt", None)])
    assert qwen_out["action"] == "pick"
    assert "Authorization" not in (seen_posts[-1][1] or {})

    ant = AnthropicMultiImageClient(api_key="test-key", base_url="https://api.anthropic.com")
    ant_out = ant.complete_json("sys", [("frame 1", b"PNG1"), ("prompt", None)])
    assert ant_out["action"] == "DONE"
    assert seen_posts[-1][2]["messages"][0]["content"][1]["type"] == "image"

    # Verify Gemini Studio + Vertex API-key mode + Anthropic 529 retry
    studio = GeminiStudioMultiImageClient(api_key="g-key")
    gemini_posts = {"n": 0}

    def post_gemini(url, headers=None, params=None, json=None, timeout=None):
        gemini_posts["n"] += 1
        if gemini_posts["n"] == 1:
            return Resp503()
        return Fake200({"candidates": [{"content": {"parts": [{"text": '{"action": "close_drawer", "target_id": 2}'}]}}]})

    monkeypatch.setattr("mem_robot.reasoner.vlm_client.requests.post", post_gemini)
    monkeypatch.setattr("mem_robot.reasoner.vlm_client.time.sleep", lambda _s: None)
    studio_out = studio.complete_json("sys", [("cur", b"PNG_CUR")])
    assert studio_out["action"] == "close_drawer"
    assert gemini_posts["n"] == 2

    vertex_key = VertexMultiImageClient(api_key="v-key")
    monkeypatch.setattr(vertex_key, "_get_token_and_project", lambda: (None, None))
    gemini_posts["n"] = 1  # immediate 200
    v_out = vertex_key.complete_json("sys", [("cur", b"PNG_CUR")])
    assert v_out["target_id"] == 2


def test_memory_reasoner_handles_numpy_telemetry_and_mode_exports():
    buf = KeyframeBuffer(change_threshold=0.01)
    buf.ingest(timestamp_s=1.0, rgb=np.full((48, 64, 3), 100, dtype=np.uint8), source="live")
    store = EpisodicStore()
    reasoner = MemoryReasoner(MockMultiImageClient(), ReasoningMode.MEMORY_REASON_THEN_ACT)
    dec = reasoner.decide_next_action(
        task_prompt="Check numpy serialization.",
        current_rgb_png=b"PNG_CUR",
        aux_rgb_png=None,
        som_detections=[{"id": np.int64(1), "mean_rgb": np.array([10, 20, 30])}],
        proprio_summary={"holding_likely": np.bool_(False), "timestamp_s": np.float64(2.5)},
        execution_log=[{"turn": np.int64(0), "ok": True}],
        memory_buffer=buf,
        episodic_store=store,
        available_zones=("station_a", "station_b"),
    )
    assert dec.action == "DONE"
    assert dec.image_count == 2  # live filmstrip + current view


def test_gemini_thought_only_and_nontext_parts_raise_value_error_and_safe_fallback(monkeypatch):
    class Fake200:
        status_code = 200
        text = "ok"

        def __init__(self, data):
            self._data = data

        def json(self):
            return self._data

    client = VertexMultiImageClient(api_key="v-key")
    monkeypatch.setattr(client, "_get_token_and_project", lambda: (None, None))

    # Case A: thoughtSignature-only part (no 'text' field) -> ValueError, NOT KeyError
    monkeypatch.setattr(
        "mem_robot.reasoner.vlm_client.requests.post",
        lambda *a, **kw: Fake200({"candidates": [{"content": {"parts": [{"thought": True, "thoughtSignature": "sig123"}]}}]}),
    )
    with pytest.raises(ValueError, match="non-thought"):
        client.complete_json("sys", [("cur", b"PNG")])

    # Case B: thought-only part containing JSON -> MUST NOT be parsed as final action
    monkeypatch.setattr(
        "mem_robot.reasoner.vlm_client.requests.post",
        lambda *a, **kw: Fake200({"candidates": [{"content": {"parts": [{"thought": True, "text": '{"action": "DONE"}'}]}}]}),
    )
    with pytest.raises(ValueError, match="non-thought"):
        client.complete_json("sys", [("cur", b"PNG")])

    # MemoryReasoner catches the ValueError cleanly and returns safe FAIL fallback
    buf = KeyframeBuffer()
    store = EpisodicStore()
    reasoner = MemoryReasoner(client, ReasoningMode.NO_MEMORY)
    dec = reasoner.decide_next_action(
        task_prompt="Test thought-only safety",
        current_rgb_png=b"PNG_CUR",
        aux_rgb_png=None,
        som_detections=[],
        proprio_summary={},
        execution_log=[],
        memory_buffer=buf,
        episodic_store=store,
    )
    assert dec.action == "FAIL"
    assert "Malformed VLM response" in dec.raw_reasoning


def test_create_vlm_client_qwen_ignores_openai_base_url(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-openai")
    monkeypatch.delenv("QWEN_BASE_URL", raising=False)
    monkeypatch.delenv("VLLM_BASE_URL", raising=False)
    monkeypatch.delenv("QWEN_API_KEY", raising=False)

    qwen = create_vlm_client("qwen")
    assert isinstance(qwen, OpenAICompatMultiImageClient)
    assert qwen.base_url == "http://127.0.0.1:8000/v1"

    seen = []

    class Fake200:
        status_code = 200
        text = "ok"

        def json(self):
            return {"choices": [{"message": {"content": '{"action": "DONE"}'}}]}

    def fake_post(url, headers=None, params=None, json=None, timeout=None):
        seen.append((url, headers))
        return Fake200()

    monkeypatch.setattr("mem_robot.reasoner.vlm_client.requests.post", fake_post)
    out = qwen.complete_json("sys", [("prompt", None)])
    assert out["action"] == "DONE"
    assert seen[-1][0] == "http://127.0.0.1:8000/v1/chat/completions"
    assert "Authorization" not in (seen[-1][1] or {})
