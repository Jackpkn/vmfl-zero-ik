# `mem_robot` Long-Horizon Visual Memory & Video-Prompted Robot Agent — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `mem_robot/`, a focused end-to-end Python package that solves long-horizon visual memory and video-prompted robotic manipulation without teleop action-token training or an H100 GPU, verified across 5 reproducible MuJoCo benchmarks and 3 ablatable memory modes.

**Architecture:** `mem_robot/` separates into five single-responsibility modules: `memory/` (change-triggered timestamped keyframe buffer, labeled contact-sheet filmstrips, vision-only episodic ledger, `ffmpeg` video-prompt loader), `reasoner/` (multi-image VLM client + single-call ablatable temporal reasoner supporting `inspect_memory_window` zoom), `devices/` (Kinex-style typed device protocols over `vmfl_v2`'s strict `RealRobotSensorBoundary` + 1 kHz compliant torque `UniversalSE3Primitives`, plus mobile base and offline real-video inspection), `benchmarks/` (programmatic `mujoco.MjSpec` scenes with kinematic observation phases and 1 kHz torque test phases), and `eval/` (resumable ablation runner, JSON/Markdown scorecards, and MP4 replay export).

**Tech Stack:** Python `>=3.12,<3.13`, MuJoCo `>=3.2,<4.0`, NumPy, Pillow, Requests, `ffmpeg` CLI (`/opt/homebrew/bin/ffmpeg`), `pytest`, existing `vmfl_v2` 1 kHz control & VLM auth modules.

**Spec:** [docs/superpowers/specs/2026-12-09-long-horizon-memory-robot-design.md](file:///Users/pawankumar/Projects/teleop-lab/docs/superpowers/specs/2026-12-09-long-horizon-memory-robot-design.md)

## Global Constraints

- Python `>=3.12,<3.13` in existing `.venv`; no new heavy native dependencies (no OpenCV, no PyTorch required for core execution; use `mujoco`, `numpy`, `pillow`, `requests`, `pytest`, and `ffmpeg` CLI).
- Cross-platform CPU execution on macOS and Linux (no CUDA/H100 or Apple Metal dependency).
- Strict zero-cheat boundary: memory, reasoning, and device grounding must never access `body_pos`, `body_xpos`, `geom_ids`, `env`, `model`, `data`, or scripted simulator narration; ground truth is permitted only inside benchmark scripted observation drivers and post-run graders.
- General memory/reasoner interface: zero task-name branching (`if task == "shell_game":`) inside `mem_robot/memory/` or `mem_robot/reasoner/`.
- `kitchen_rs/` remains untouched and existing `vmfl_v2` / `sim2real` tests remain passing.
- Default live VLM honors `VERTEX_MODEL` from `.env` (default `gemini-3-flash-preview`); deterministic `mock` backend supports offline CI tests.

## Review Focus

1. **Corrupt, empty, or high-FPS real `.mp4` videos in `video_prompt.py`:** missing file raises `FileNotFoundError`, unreadable/0-frame videos raise `ValueError` cleanly instead of dividing by zero, and real videos downsample accurately via `ffmpeg`. *(Pinned in Task 1)*
2. **1,000+ frame memory scaling & rapid swap preservation in `frame_buffer.py`:** ingesting 1,000 frames compresses to a bounded keyframe budget in `<50 ms`, never drops a brief high-change swap peak, and `inspect_memory_window(t_start, t_end)` handles inverted or out-of-range bounds safely. *(Pinned in Task 1)*
3. **Malformed, thinking-wrapped, or rate-limited VLM responses in `vlm_client.py` and `memory_reasoner.py`:** Gemini `thought: true` parts, markdown fences, trailing prose, unknown action names, and HTTP `429`/`503` retries never crash an episode. *(Pinned in Task 2)*
4. **Strict ablation isolation & zero-cheat enforcement in `memory_reasoner.py` and `mujoco_device.py`:** `no_memory` sends zero filmstrip images and zero `EpisodicStore` entries; `memory_subtask_only` cannot access `EpisodicStore` or `inspect_memory_window`; accessing forbidden simulator attributes on devices raises `PermissionError`. *(Pinned in Tasks 2 & 3)*
5. **Adjacent 3-drawer brass handle disambiguation & mobile carry retention in `drawer_memory.py` and `mobile_zones.py`:** pure RGB-D SoM separates all 3 side-by-side drawer handles into distinct badges without merging, and driving 2.0 m between `station_b` and `station_a` retains a physically grasped object without teleportation. *(Pinned in Tasks 5 & 7)*

---

## File Map

- Create: `mem_robot/__init__.py` — top-level package exports.
- Create: `mem_robot/memory/__init__.py`, `frame_buffer.py`, `filmstrip.py`, `episodic_store.py`, `video_prompt.py` — visual-temporal keyframe compression, labeled contact sheets, vision-only episodic ledger, real `.mp4`/folder loader.
- Create: `mem_robot/reasoner/__init__.py`, `prompts.py`, `vlm_client.py`, `memory_reasoner.py` — multi-image VLM wrapper, prompt/schema builders, single-call ablatable memory reasoner.
- Create: `mem_robot/devices/__init__.py`, `base.py`, `mujoco_device.py`, `mobile_mujoco.py`, `video_replay.py` — Kinex-style typed device protocols, tabletop & mobile MuJoCo adapters over `RealRobotSensorBoundary` + `UniversalSE3Primitives`, and real-video CLI.
- Create: `mem_robot/benchmarks/__init__.py`, `base.py`, `scene_builders.py`, `shell_game.py`, `drawer_memory.py`, `video_sorting.py`, `mobile_zones.py` — shared `MjSpec` Panda/cup/drawer helpers + all 5 benchmark variants with kinematic observation phases and native physical graders.
- Create: `mem_robot/eval/__init__.py`, `runner.py`, `report.py` — resumable CLI ablation runner, JSON/JSONL checkpointing, Markdown summary tables, MP4 reel export.
- Create: `mem_robot/tests/test_memory.py`, `test_reasoner.py`, `test_devices.py`, `test_benchmarks.py`, `test_end_to_end.py` — unit, physics, zero-cheat, and deterministic offline end-to-end tests.

---

### Task 1: Episodic Visual-Temporal Memory Engine (`mem_robot/memory/`)

**Files:**
- Create: `mem_robot/__init__.py`
- Create: `mem_robot/memory/__init__.py`
- Create: `mem_robot/memory/frame_buffer.py`
- Create: `mem_robot/memory/filmstrip.py`
- Create: `mem_robot/memory/episodic_store.py`
- Create: `mem_robot/memory/video_prompt.py`
- Test: `mem_robot/tests/test_memory.py`

**Interfaces:**
- Consumes: `numpy`, `PIL.Image`, `PIL.ImageDraw`, `ffmpeg` CLI.
- Produces:
  - `MemoryFrame(frame_id: int, timestamp_s: float, camera_name: str, zone_id: str, source: Literal["live", "video_prompt"], rgb: np.ndarray, change_score: float)`
  - `KeyframeBuffer(change_threshold: float = 0.035, max_gap_s: float = 4.0, thumb_size: tuple[int, int] = (64, 48))` with methods `ingest(timestamp_s: float, rgb: np.ndarray, *, camera_name: str = "overhead_cam", zone_id: str = "table", source: str = "live") -> MemoryFrame`, `select_keyframes(*, max_frames: int = 16, source: str | None = "live", query_zones: Sequence[str] | None = None, pinned_timestamps: Sequence[float] = ()) -> list[MemoryFrame]`, `frames_in_window(t_start_s: float, t_end_s: float, *, max_frames: int = 16, source: str | None = "live") -> list[MemoryFrame]`, `clear()`, properties `raw_count`, `keyframe_count`.
  - `FilmstripBatch(images_png: list[bytes], frame_refs: list[dict[str, Any]])` and `compose_filmstrips(frames: Sequence[MemoryFrame], *, cols: int = 4, rows: int = 3, tile_size: tuple[int, int] = (256, 192), max_sheets: int = 2, tag_prefix: str = "") -> FilmstripBatch`.
  - `EpisodicEvent`, `EntityNote`, `InducedRule`, and `EpisodicStore` with `apply_updates(updates: dict[str, Any], *, current_t_s: float) -> None`, `to_prompt_dict(max_events: int = 16, max_entities: int = 12) -> dict[str, Any]`, `to_json() -> str`, `from_json(raw: str) -> EpisodicStore`.
  - `load_video_prompt_into_buffer(path: str | Path, buffer: KeyframeBuffer, *, fps: float = 1.5, max_frames: int = 48, zone_id: str = "demo") -> list[MemoryFrame]` and `load_frames_into_buffer(frames: Sequence[tuple[float, np.ndarray]], buffer: KeyframeBuffer, *, zone_id: str = "demo") -> list[MemoryFrame]`.

- [ ] **Step 1: Write failing tests in `mem_robot/tests/test_memory.py`**

```python
from pathlib import Path
import subprocess
import time
import numpy as np
from PIL import Image
import pytest

from mem_robot.memory.episodic_store import EpisodicStore
from mem_robot.memory.filmstrip import compose_filmstrips
from mem_robot.memory.frame_buffer import KeyframeBuffer
from mem_robot.memory.video_prompt import load_frames_into_buffer, load_video_prompt_into_buffer


def test_keyframe_buffer_1000_frames_compression_and_swap_peak_retention():
    buf = KeyframeBuffer(change_threshold=0.04, max_gap_s=10.0)
    base = np.full((120, 160, 3), 40, dtype=np.uint8)
    t0 = time.perf_counter()
    for i in range(1000):
        img = base.copy()
        if i in (250, 500, 750):
            img[20:100, 40:120] = [230, 60, 40]  # brief high-change swap peak
        buf.ingest(timestamp_s=i * 0.5, rgb=img, zone_id="table", source="live")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert buf.raw_count == 1000
    assert buf.keyframe_count < 120
    selected = buf.select_keyframes(max_frames=16, source="live")
    assert len(selected) <= 16
    selected_ts = {round(f.timestamp_s, 1) for f in selected}
    assert {125.0, 250.0, 375.0}.issubset(selected_ts)
    assert elapsed_ms < 500.0  # well within laptop CPU budget


def test_frames_in_window_handles_inverted_and_out_of_range_bounds():
    buf = KeyframeBuffer()
    for i in range(10):
        img = np.full((60, 80, 3), i * 20, dtype=np.uint8)
        buf.ingest(timestamp_s=float(i), rgb=img)
    assert len(buf.frames_in_window(7.0, 3.0)) == 5  # auto-swaps inverted bounds
    assert buf.frames_in_window(50.0, 60.0) == []


def test_filmstrip_composition_labels_and_sheet_budget():
    buf = KeyframeBuffer(change_threshold=0.01)
    for i in range(20):
        img = np.full((96, 128, 3), (i * 12) % 255, dtype=np.uint8)
        buf.ingest(timestamp_s=i * 0.5, rgb=img, zone_id="station_a", source="live")
    batch = compose_filmstrips(buf.select_keyframes(max_frames=20), cols=4, rows=3, max_sheets=2)
    assert len(batch.images_png) == 2
    assert len(batch.frame_refs) == 20
    assert batch.frame_refs[0]["timestamp_s"] == 0.0
    assert batch.frame_refs[0]["zone_id"] == "station_a"


def test_episodic_store_updates_and_roundtrip_json():
    store = EpisodicStore()
    store.apply_updates(
        {
            "events": [{"t_start_s": 2.0, "t_end_s": 4.0, "zone_id": "table", "summary": "red cube taken from left drawer"}],
            "entities": [{"label": "red_cube", "origin_zone": "table", "origin_container": "left_drawer", "observation_count": 3}],
            "rules": [{"rule_text": "warm colors -> left bin", "source_demo_id": "demo_0", "confidence": 0.95}],
        },
        current_t_s=12.0,
    )
    restored = EpisodicStore.from_json(store.to_json())
    prompt_dict = restored.to_prompt_dict()
    assert prompt_dict["entities"][0]["observation_count"] == 3
    assert prompt_dict["rules"][0]["rule_text"] == "warm colors -> left bin"


def test_video_prompt_loader_real_mp4_and_error_handling(tmp_path: Path):
    # Create a real 2-second synthetic MP4 using ffmpeg
    frames_dir = tmp_path / "src_frames"
    frames_dir.mkdir()
    for i in range(6):
        arr = np.full((96, 128, 3), (i * 40, 80, 200 - i * 25), dtype=np.uint8)
        Image.fromarray(arr).save(frames_dir / f"f_{i:03d}.png")
    mp4_path = tmp_path / "demo.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", "3", "-i", str(frames_dir / "f_%03d.png"), "-pix_fmt", "yuv420p", str(mp4_path)],
        check=True,
        capture_output=True,
    )
    buf = KeyframeBuffer(change_threshold=0.01)
    loaded = load_video_prompt_into_buffer(mp4_path, buf, fps=2.0, max_frames=16)
    assert 2 <= len(loaded) <= 16
    assert all(f.source == "video_prompt" for f in loaded)

    with pytest.raises(FileNotFoundError):
        load_video_prompt_into_buffer(tmp_path / "missing.mp4", buf)

    bad_mp4 = tmp_path / "corrupt.mp4"
    bad_mp4.write_bytes(b"not a real video")
    with pytest.raises(ValueError):
        load_video_prompt_into_buffer(bad_mp4, buf)

    # Frame folder & in-memory sequence loader
    buf2 = KeyframeBuffer(change_threshold=0.01)
    mem_loaded = load_frames_into_buffer([(0.0, np.zeros((48, 64, 3), dtype=np.uint8))], buf2)
    assert len(mem_loaded) == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest mem_robot/tests/test_memory.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'mem_robot'`.

- [ ] **Step 3: Implement `mem_robot/memory/` (`frame_buffer.py`, `filmstrip.py`, `episodic_store.py`, `video_prompt.py`, `__init__.py`) and `mem_robot/__init__.py`**

- `frame_buffer.py`: `KeyframeBuffer` stores raw `(frame_id, timestamp_s, camera_name, zone_id, source, rgb, change_score)` entries and maintains a keyframe index list. Change score uses `64×48` mean L1 diff in `[0, 1]` against the last kept keyframe of the same `(source, zone_id)`. Always retains the first frame per `(source, zone_id)`, any frame with `change_score >= change_threshold`, or any frame after `max_gap_s`. `select_keyframes()` guarantees anchors (first + last frame), pinned timestamps, top change-score peaks, and uniform timeline fill up to `max_frames`, returned sorted chronologically. `frames_in_window()` sorts `(min(t_start_s, t_end_s), max(t_start_s, t_end_s))` and uniformly subsamples raw frames inside the window if count exceeds `max_frames`.
- `filmstrip.py`: `compose_filmstrips()` packs tiles into `cols × rows` sheets (`max_sheets` cap), drawing an opaque dark top banner on each tile with crisp white label (`[#03 t=04.5s | station_a]` or `[DEMO #03 t=04.0s]`) using `PIL.ImageDraw`, returning PNG bytes + `frame_refs` metadata.
- `episodic_store.py`: Dataclasses `EpisodicEvent`, `EntityNote`, `InducedRule` and `EpisodicStore` with deduplicating upsert by entity `label` / rule text, JSON roundtrip, and compact `to_prompt_dict()`.
- `video_prompt.py`: Supports `.mp4`/`.mov`/`.webm` via `ffmpeg -i <path> -vf fps=<fps> <tmp>/frame_%05d.png` (validates file existence, checks return code and frame count > 0, raises `ValueError` on corrupt/empty video) AND image directories (`.png`/`.jpg` sorted alphabetically) AND `load_frames_into_buffer()`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest mem_robot/tests/test_memory.py -v`
Expected: 5 passed in `<3s`.

- [ ] **Step 5: Commit**

```bash
git add docs/ROADMAP.md docs/superpowers/specs/2026-12-09-long-horizon-memory-robot-design.md docs/superpowers/plans/2026-12-09-long-horizon-memory-robot.md mem_robot/__init__.py mem_robot/memory/ mem_robot/tests/test_memory.py
git commit -m "feat(mem_robot): add episodic visual-temporal memory engine and video prompt loader"
```

---

### Task 2: Multi-Image VLM Client & Ablatable Memory Reasoner (`mem_robot/reasoner/`)

**Files:**
- Create: `mem_robot/reasoner/__init__.py`
- Create: `mem_robot/reasoner/prompts.py`
- Create: `mem_robot/reasoner/vlm_client.py`
- Create: `mem_robot/reasoner/memory_reasoner.py`
- Test: `mem_robot/tests/test_reasoner.py`

**Interfaces:**
- Consumes: `KeyframeBuffer`, `compose_filmstrips`, `EpisodicStore` (Task 1); credential lookup helpers `_lookup_secret`, `_get_gcloud_adc_token`, `_extract_non_thought_text` from `vmfl_v2/vlm/google.py` and `vmfl_v2/vlm/base.py`.
- Produces:
  - `ReasoningMode(StrEnum)`: `NO_MEMORY = "no_memory"`, `MEMORY_SUBTASK_ONLY = "memory_subtask_only"`, `MEMORY_REASON_THEN_ACT = "memory_reason_then_act"`.
  - `ActionDecision(action: str, target_id: int | None, box_yxyx: list[float] | None, affordance: str | None, direction: str | None, zone_id: str | None, params: dict[str, Any], temporal_trace: list[str], memory_updates: dict[str, Any], raw_reasoning: str, latency_ms: float, image_count: int)`.
  - `MultiImageVLMClient(ABC)` with `complete_json(system_prompt: str, blocks: Sequence[tuple[str, bytes | None]]) -> dict[str, Any]`, plus concrete implementations `VertexMultiImageClient` (defaults to `VERTEX_MODEL` env or `"gemini-3-flash-preview"`, 429/503 exponential backoff), `GeminiStudioMultiImageClient`, `AnthropicMultiImageClient`, `OpenAICompatMultiImageClient` (covers local Qwen3.5-VL), `MockMultiImageClient`, and factory `create_vlm_client(backend: str, *, model: str | None = None, mock_fn: Callable | None = None) -> MultiImageVLMClient`.
  - `parse_streaming_json(raw_text: str) -> dict[str, Any]` (strips markdown fences, skips leading prose/thinking, parses first valid JSON object via `json.JSONDecoder().raw_decode`).
  - `MemoryReasoner(client: MultiImageVLMClient, mode: ReasoningMode, *, max_history_frames: int = 24, max_demo_frames: int = 12, max_zooms: int = 2)` with `decide_next_action(*, task_prompt: str, current_rgb_png: bytes, aux_rgb_png: bytes | None, som_detections: Sequence[dict[str, Any]], proprio_summary: dict[str, Any], execution_log: Sequence[dict[str, Any]], memory_buffer: KeyframeBuffer, episodic_store: EpisodicStore, zoom_window: tuple[float, float] | None = None, available_zones: Sequence[str] = ()) -> ActionDecision`.

- [ ] **Step 1: Write failing tests in `mem_robot/tests/test_reasoner.py`**

```python
import numpy as np
import pytest

from mem_robot.memory.episodic_store import EpisodicStore
from mem_robot.memory.frame_buffer import KeyframeBuffer
from mem_robot.reasoner.memory_reasoner import MemoryReasoner
from mem_robot.reasoner.prompts import ReasoningMode
from mem_robot.reasoner.vlm_client import MockMultiImageClient, VertexMultiImageClient, parse_streaming_json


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
        return FakeResp(200, {
            "candidates": [{"content": {"parts": [
                {"thought": True, "text": "thinking..."},
                {"text": '{"action": "DONE"}'},
            ]}}]
        })

    monkeypatch.setattr(client, "_get_token_and_project", lambda: ("tok", "proj"))
    monkeypatch.setattr("mem_robot.reasoner.vlm_client.requests.post", fake_post)
    monkeypatch.setattr("mem_robot.reasoner.vlm_client.time.sleep", lambda _: None)
    out = client.complete_json("sys", [("prompt", None)])
    assert attempts["n"] == 2
    assert out["action"] == "DONE"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest mem_robot/tests/test_reasoner.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `mem_robot/reasoner/` (`prompts.py`, `vlm_client.py`, `memory_reasoner.py`, `__init__.py`)**

- `prompts.py`: Defines `ReasoningMode`, `ALLOWED_ACTIONS = frozenset({"pick", "place", "lift_cover", "open_drawer", "close_drawer", "navigate_zone", "inspect_memory_window", "DONE", "FAIL"})`, and shared prompt builders parameterized by `mode` (single general prompt across all tasks — zero task-specific branching).
- `vlm_client.py`: Implements `parse_streaming_json()` using `json.JSONDecoder().raw_decode` scanning for the first `{` after stripping code fences; implements `VertexMultiImageClient` (defaults to `_lookup_secret(("VERTEX_MODEL",)) or "gemini-3-flash-preview"`, 3-attempt exponential backoff on 429/500/503, skips `thought: true` parts), `GeminiStudioMultiImageClient`, `AnthropicMultiImageClient`, `OpenAICompatMultiImageClient`, `MockMultiImageClient`, and `create_vlm_client()`.
- `memory_reasoner.py`: Strictly enforces the 3 ablation modes: `NO_MEMORY` omits all filmstrips/store/zoom and blanks `temporal_trace`; `MEMORY_SUBTASK_ONLY` includes static overview filmstrip(s) only, omits `EpisodicStore`, ignores `memory_updates`, and rejects `inspect_memory_window` (remapping to `"FAIL"` or fallback action if emitted); `MEMORY_REASON_THEN_ACT` includes filmstrips, optional zoom filmstrip, `EpisodicStore`, parses `temporal_trace`, applies `memory_updates`, and enforces `max_zooms`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest mem_robot/tests/test_reasoner.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add mem_robot/reasoner/ mem_robot/tests/test_reasoner.py
git commit -m "feat(mem_robot): add multi-image VLM client and ablatable memory reasoner"
```

---

### Task 3: Kinex-Style Typed Device Layer & Real-Video CLI (`mem_robot/devices/`)

**Files:**
- Create: `mem_robot/devices/__init__.py`
- Create: `mem_robot/devices/base.py`
- Create: `mem_robot/devices/mujoco_device.py`
- Create: `mem_robot/devices/video_replay.py`
- Test: `mem_robot/tests/test_devices.py`

**Interfaces:**
- Consumes: `RealRobotSensorBoundary`, `SanitizedRGBDFrame`, `project_world_points_to_image` (`vmfl_v2/sensor_boundary.py`); `RGBDAffordanceSynthesizer`, `GraspPose6D` (`vmfl_v2/rgbd_affordance.py`); `UniversalSE3Primitives`, `PhysicalExecutionResult` (`vmfl_v2/universal_primitives.py`); `build_som_detections`, `draw_som_overlay`, `SoMDetection` (`vmfl_v2/som_overlay.py`); `KeyframeBuffer`, `EpisodicStore`, `load_video_prompt_into_buffer` (Task 1); `MemoryReasoner`, `create_vlm_client` (Task 2).
- Produces:
  - `DeviceObservation(zone_id: str, rgbd: SanitizedRGBDFrame, aux_rgb: np.ndarray | None, annotated_rgb: np.ndarray, som_detections: list[dict[str, Any]], som_objects: list[SoMDetection], proprio_summary: dict[str, Any], available_zones: tuple[str, ...])`
  - `ActionResult(action: str, success: bool, event: str, message: str, peak_force_n: float = 0.0, steps_taken: int = 0, telemetry: dict[str, Any] = field(default_factory=dict))`
  - `RobotWorkspaceDevice(ABC)` with `observe(camera: str = "overhead_cam", include_aux: bool = True) -> DeviceObservation`, `execute(decision: ActionDecision, obs: DeviceObservation) -> ActionResult`, `pick(*, target_id: int | None = None, box_yxyx: Sequence[float] | None = None, affordance: str = "top_grasp", obs: DeviceObservation) -> ActionResult`, `place(*, target_id: int | None = None, box_yxyx: Sequence[float] | None = None, upright_lock: bool = True, obs: DeviceObservation) -> ActionResult`, `lift_cover(*, target_id: int | None = None, box_yxyx: Sequence[float] | None = None, lift_height_m: float = 0.14, obs: DeviceObservation) -> ActionResult`, `open_drawer(*, target_id: int | None = None, box_yxyx: Sequence[float] | None = None, pull_distance_m: float = 0.14, obs: DeviceObservation) -> ActionResult`, `close_drawer(*, target_id: int | None = None, box_yxyx: Sequence[float] | None = None, push_distance_m: float = 0.14, obs: DeviceObservation) -> ActionResult`, `navigate_zone(zone_id: str) -> ActionResult`.
  - `MuJoCoWorkspaceDevice(boundary: RobotSensorBoundary, *, synthesizer: RGBDAffordanceSynthesizer | None = None, primitives: UniversalSE3Primitives | None = None, img_width: int = 320, img_height: int = 240, zone_id: str = "table")` with dedicated pure-RGB-D brass-handle SoM detector (`extract_handle_som_detections(rgbd, proprio, table_plane)`) merged cleanly into SoM list with `"kind": "handle"` vs `"kind": "object"` / `"container"`.
  - `run_video_replay(video_path: str | Path, query: str, *, backend: str = "vertex", model: str | None = None, fps: float = 1.5, mock_fn: Callable | None = None) -> dict[str, Any]` and CLI `python -m mem_robot.devices.video_replay`.

- [ ] **Step 1: Write failing tests in `mem_robot/tests/test_devices.py`**

```python
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image
import pytest

from vmfl_v2.kitchen_env import SE3KitchenConfig, SE3KitchenEnv
from vmfl_v2.sensor_boundary import RealRobotSensorBoundary
from mem_robot.devices.mujoco_device import MuJoCoWorkspaceDevice
from mem_robot.devices.video_replay import run_video_replay


def test_mujoco_device_enforces_zero_cheat_boundary_and_observes_som():
    env = SE3KitchenEnv(SE3KitchenConfig())
    boundary = RealRobotSensorBoundary(env)
    dev = MuJoCoWorkspaceDevice(boundary, img_width=240, img_height=180)
    obs = dev.observe()
    assert obs.zone_id == "table"
    assert obs.annotated_rgb.shape == (180, 240, 3)
    assert len(obs.som_detections) >= 1
    assert all("id" in d and "mean_rgb" in d and "size_cm" in d for d in obs.som_detections)
    for forbidden in ("env", "model", "data", "body_pos", "geom_ids"):
        with pytest.raises(PermissionError):
            getattr(dev, forbidden)


def test_video_replay_real_mp4_offline_with_mock(tmp_path: Path):
    frames_dir = tmp_path / "f"
    frames_dir.mkdir()
    for i in range(6):
        arr = np.full((96, 128, 3), (220 if i < 3 else 40, 80, 40 if i < 3 else 220), dtype=np.uint8)
        Image.fromarray(arr).save(frames_dir / f"f_{i:03d}.png")
    mp4 = tmp_path / "human_sort.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", "2", "-i", str(frames_dir / "f_%03d.png"), "-pix_fmt", "yuv420p", str(mp4)],
        check=True,
        capture_output=True,
    )
    out = run_video_replay(
        mp4,
        "What sorting rule is shown?",
        backend="mock",
        mock_fn=lambda _sys, _blk: {
            "temporal_trace": ["t=0.0s: red item -> left bin", "t=1.5s: blue item -> right bin"],
            "memory_updates": {"rules": [{"rule_text": "warm -> left, cool -> right", "source_demo_id": "human_sort"}]},
            "action": "DONE",
        },
    )
    assert out["frames_loaded"] >= 2
    assert "warm -> left" in out["episodic_memory"]["rules"][0]["rule_text"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest mem_robot/tests/test_devices.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `mem_robot/devices/` (`base.py`, `mujoco_device.py`, `video_replay.py`, `__init__.py`)**

- `base.py`: `DeviceObservation`, `ActionResult`, and `RobotWorkspaceDevice(ABC)` with `__getattr__` raising `PermissionError` for `_FORBIDDEN_SIM_ATTRS`.
- `mujoco_device.py`: Wraps `RealRobotSensorBoundary`, `RGBDAffordanceSynthesizer`, and `UniversalSE3Primitives`. Implements:
  - `observe()`: captures overhead + optional aux RGB-D, computes RANSAC table plane + foreground OBBs + `build_som_detections()`, plus pure RGB-D brass-handle detection (high-saturation warm metallic yellow/gold pixels `R > 165, G > 125, B < 105` above table plane with compact extent `<= 9 cm` clustered cleanly into handle SoM badges with `kind="handle"`), overlays badges via `draw_som_overlay()`, and returns `DeviceObservation`.
  - `pick()`: resolves target `box_yxyx` from `target_id`, synthesizes 6-DoF grasp pose via `RGBDAffordanceSynthesizer.synthesize_pose_from_2d_box`, runs `primitives.approach_and_grasp()`.
  - `place()`: synthesizes flat-surface placement pose (or open-drawer interior / bin center from target box), runs `primitives.guarded_transport_and_place()`.
  - `lift_cover()`: grasps cup top (`top_grasp`), lifts straight up by `lift_height_m` (0.14 m), and moves clear aside (`+0.12 m` along free lateral axis) before releasing cleanly so the block beneath is fully exposed without bumping neighbors.
  - `open_drawer()` / `close_drawer()`: grasps drawer handle (`handle_pull`, direction `"-y"`), then executes `primitives.constrained_slide(axis_vec, distance, release_at_end=True)` with MIHC jam compliance (`-y` for open, `+y` for close).
- `video_replay.py`: Loads real `.mp4` via `load_video_prompt_into_buffer()`, queries `MemoryReasoner(MEMORY_REASON_THEN_ACT)`, returns structured JSON result, and provides `if __name__ == "__main__"` CLI.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest mem_robot/tests/test_devices.py -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add mem_robot/devices/ mem_robot/tests/test_devices.py
git commit -m "feat(mem_robot): add Kinex-style typed MuJoCo device layer and real-video CLI"
```

---

### Task 4: Shared `MjSpec` Benchmark Base & Task 1 (`shell_game.py`)

**Files:**
- Create: `mem_robot/benchmarks/__init__.py`
- Create: `mem_robot/benchmarks/base.py`
- Create: `mem_robot/benchmarks/scene_builders.py`
- Create: `mem_robot/benchmarks/shell_game.py`
- Test: `mem_robot/tests/test_benchmarks.py`

**Interfaces:**
- Consumes: `SE3KitchenEnv` dynamics/camera helpers (`vmfl_v2/kitchen_env.py`), `_add_hollow_stave_ring` pattern (`sim2real/object_zoo.py`), `RealRobotSensorBoundary`, `MuJoCoWorkspaceDevice` (Task 3), `KeyframeBuffer` (Task 1).
- Produces:
  - `NativeGraderResult(passed: bool, score: float, reason: str, metrics: dict[str, Any])`
  - `BenchmarkEpisode(task_name: str, seed: int, task_prompt: str, device: RobotWorkspaceDevice, memory_buffer: KeyframeBuffer, demo_frames: list[np.ndarray], grade_fn: Callable[[], NativeGraderResult], render_frame_fn: Callable[[], np.ndarray], oracle_hint_fn: Callable[[], dict[str, Any]])` *(note: `oracle_hint_fn` is ONLY for offline `mock` CI tests, never passed to any live VLM or memory module)*.
  - `BenchmarkTask(ABC)` with `name: str` and `setup_episode(seed: int, *, video_prompt_path: Path | None = None) -> BenchmarkEpisode`.
  - `PandaTabletopEnvBase`: clean programmatic `mujoco.MjSpec` base environment exposing the exact duck-typed contract expected by `RealRobotSensorBoundary` (`q`, `qdot`, `finger_width_m`, `compute_arm_dynamics`, `capture_rgbd`, `step`, `reset`, `arm_qpos_adr`, `arm_dof_adr`, `ee_site_id`, `HOME_Q`, `q_min`, `q_max`, `torque_limit`, `dt`).
  - `ShellGameBenchmark(BenchmarkTask)` (`name = "shell_game"`): 3 matte-terracotta inverted hollow cups (`cup_0`, `cup_1`, `cup_2`, each with a top grasp knob for reliable top pinch) + 1 bright cyan target block (`target_block`), seed-randomized starting cup and `3–6` smooth arc swaps recorded at 2 Hz into `KeyframeBuffer`.

- [ ] **Step 1: Write failing tests in `mem_robot/tests/test_benchmarks.py`**

```python
import numpy as np
from mem_robot.benchmarks.shell_game import ShellGameBenchmark


def test_shell_game_observation_records_swaps_and_grades_physical_lift():
    bench = ShellGameBenchmark(n_swaps=4)
    ep = bench.setup_episode(seed=7)
    assert ep.memory_buffer.raw_count >= 14
    assert ep.memory_buffer.keyframe_count >= 5

    # Before lifting any cup, grader must fail
    pre = ep.grade_fn()
    assert not pre.passed

    # Device sees 3 distinct cups via pure RGB-D SoM (zero cheating)
    obs = ep.device.observe()
    assert len(obs.som_detections) >= 3

    # Lifting the true cup (using oracle_hint strictly inside this test) passes native physical grader
    hint = ep.oracle_hint_fn()
    # Find SoM badge closest to hinted slot purely by visual centroid X/Y match in test harness
    target_xy = np.array(hint["target_cup_xy"])
    best_det = min(obs.som_objects, key=lambda d: float(np.linalg.norm(d.center_xyz[:2] - target_xy)))
    res = ep.device.lift_cover(target_id=best_det.mark_id, obs=obs)
    assert res.success, res.message
    post = ep.grade_fn()
    assert post.passed, post.reason
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest mem_robot/tests/test_benchmarks.py::test_shell_game_observation_records_swaps_and_grades_physical_lift -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `base.py`, `scene_builders.py`, and `shell_game.py`**

- `scene_builders.py`: Builds a clean MuJoCo `MjSpec` workspace mounting the existing Franka Panda URDF meshes from `vmfl_v2/assets/franka_emika_panda/assets`, calibrated `overhead_cam` + `front_cam` + `wrist_cam`, studio lighting, and reusable helpers:
  - `add_inverted_cup(spec, name, pos_xy, radius=0.044, height=0.075, rgba=...)` (hollow open-bottom stave cup + 2.4 cm top grasp knob so `lift_cover` grasps cleanly without crushing, and covers a `3.2 cm` block completely when lowered).
  - `add_sliding_drawer(spec, name, pos_xyz, width=0.14, depth=0.15, height=0.075, max_slide=0.14)` (cabinet enclosure + articulated slide drawer tray + high-contrast protruding brass bar handle).
  - `add_sorting_bin(spec, name, pos_xy, size_xy=(0.14, 0.14), wall_h=0.045, rgba=...)`.
  - `add_proxy_hand(spec)` (mocap sphere/ring visible during kinematic observation phases, parked out of camera view before robot test phase).
  - `PandaTabletopEnvBase`: shared physics/dynamics/camera base class compatible with `RealRobotSensorBoundary`.
- `shell_game.py`: Builds 3 inverted cups at `y = -0.18, 0.00, +0.18`, `x = 0.50`, cyan target block inside the seed-chosen cup. Observation phase: hides arm at `q_clear`, lifts starting cup `0.13 m` for 1.5 s (3 frames) to show block, lowers it, then executes `n_swaps` smooth sinusoidal arc swaps (one cup moves forward `+x`, partner moves `-x`, block rides beneath its covering cup) capturing 2 Hz frames. Then hides proxy hand, settles 40 physics steps, and returns `BenchmarkEpisode`. Grader checks `block_exposed` (horizontal distance from all cups > `0.065 m` OR covering cup lifted `z >= 0.08 m`) AND the other two cups stayed upright (`tilt < 25 deg`, displacement `< 0.06 m`).

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest mem_robot/tests/test_benchmarks.py::test_shell_game_observation_records_swaps_and_grades_physical_lift -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add mem_robot/benchmarks/__init__.py mem_robot/benchmarks/base.py mem_robot/benchmarks/scene_builders.py mem_robot/benchmarks/shell_game.py mem_robot/tests/test_benchmarks.py
git commit -m "feat(mem_robot): add shared MjSpec benchmark base and shell_game benchmark"
```

---

### Task 5: Tasks 2 & 3 — Multi-Drawer Origin & Multi-Hop Counting (`drawer_memory.py`)

**Files:**
- Create: `mem_robot/benchmarks/drawer_memory.py`
- Modify: `mem_robot/tests/test_benchmarks.py`

**Interfaces:**
- Consumes: `PandaTabletopEnvBase`, `add_sliding_drawer`, `add_proxy_hand`, `BenchmarkTask`, `BenchmarkEpisode`, `NativeGraderResult` (Task 4); `MuJoCoWorkspaceDevice` (Task 3).
- Produces:
  - `DrawerMemoryBenchmark(variant: Literal["drawer_put_away", "drawer_multihop"])`:
    - 3 side-by-side articulated sliding drawers (`left` at `y=+0.19`, `center` at `y=0.0`, `right` at `y=-0.19`, mounted along `x=0.63` and opening along `-x` toward the Panda so the brass handles sit at `x=0.53` closed / `x=0.39` open, centered in the Panda's highest-manipulability zone `[0.35..0.60]` with zero cabinet interference).
    - 3 visually distinct objects (`red_cube`, `blue_cylinder`, `yellow_block`) randomly assigned 1-to-1 to drawers per seed, plus a bright circular `use_pad` at `(0.40, 0.0)`.
    - Observation phase at 2 Hz: each drawer slides open, proxy hand moves its object to a staging slot (`x=0.35, y in {+0.18, 0.0, -0.18}`), drawer closes. Then each object is lifted `>= 0.10 m` onto the central `use_pad`, held `1.0 s` (2 frames), and returned to its staging slot (`1.0 s`), with randomized distinct counts `{1, 2, 3}` across the 3 objects.
    - Test start: all 3 drawers closed (`slide_qpos = 0.0`), all 3 objects resting on staging slots.
    - Grader checks: required object(s) physically inside target drawer interior bounding box AND target drawer(s) closed (`slide_qpos <= 0.03 m`), zero wrong-drawer placements.

- [ ] **Step 1: Add failing tests to `mem_robot/tests/test_benchmarks.py`**

```python
from mem_robot.benchmarks.drawer_memory import DrawerMemoryBenchmark


def test_drawer_memory_separates_three_brass_handles_and_grades_multihop():
    bench = DrawerMemoryBenchmark(variant="drawer_multihop")
    ep = bench.setup_episode(seed=3)
    assert ep.memory_buffer.raw_count >= 24
    obs = ep.device.observe()
    handle_dets = [d for d in obs.som_detections if d.get("kind") == "handle"]
    obj_dets = [d for d in obs.som_detections if d.get("kind") != "handle"]
    assert len(handle_dets) == 3, f"Expected 3 distinct drawer handles, got {handle_dets}"
    assert len(obj_dets) >= 3

    # Execute open -> pick -> place -> close using oracle coordinates strictly in test harness
    hint = ep.oracle_hint_fn()
    target_obj_xy = np.array(hint["target_obj_xy"])
    target_handle_xy = np.array(hint["target_handle_xy"])
    h_det = min([o for o, d in zip(obs.som_objects, obs.som_detections) if d.get("kind") == "handle"],
                key=lambda o: float(np.linalg.norm(o.center_xyz[:2] - target_handle_xy)))
    assert ep.device.open_drawer(target_id=h_det.mark_id, obs=obs).success

    obs2 = ep.device.observe()
    o_det = min([o for o, d in zip(obs2.som_objects, obs2.som_detections) if d.get("kind") != "handle"],
                key=lambda o: float(np.linalg.norm(o.center_xyz[:2] - target_obj_xy)))
    assert ep.device.pick(target_id=o_det.mark_id, obs=obs2).success

    obs3 = ep.device.observe()
    tray_xy = np.array(hint["target_open_tray_xy"])
    # Place inside open drawer via normalized box around open tray
    place_res = ep.device.place(box_yxyx=hint["target_open_tray_box_yxyx"], obs=obs3)
    assert place_res.success

    obs4 = ep.device.observe()
    h_det_open = min([o for o, d in zip(obs4.som_objects, obs4.som_detections) if d.get("kind") == "handle"],
                     key=lambda o: abs(o.center_xyz[1] - target_handle_xy[1]))
    assert ep.device.close_drawer(target_id=h_det_open.mark_id, obs=obs4).success

    post = ep.grade_fn()
    assert post.passed, post.reason
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest mem_robot/tests/test_benchmarks.py::test_drawer_memory_separates_three_brass_handles_and_grades_multihop -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `mem_robot/benchmarks/drawer_memory.py`**

- Mount 3 sliding drawers along `x = 0.63` (`y = +0.19, 0.0, -0.19`) opening along `-x` (`0.14 m` stroke) so brass handles sit clearly visible at `x ≈ 0.53` (closed) and `x ≈ 0.39` (open) with zero arm/cabinet collisions.
- Implement both `drawer_put_away` and `drawer_multihop` variants with seed-randomized drawer-to-object mapping and distinct `{1, 2, 3}` usage counts animated onto the central `use_pad`.
- Ensure `open_drawer` / `close_drawer` pull/push cleanly along `-x` / `+x` (pass slide direction clearly from `mujoco_device.py` or default drawer slide axis detection from handle orientation).

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest mem_robot/tests/test_benchmarks.py::test_drawer_memory_separates_three_brass_handles_and_grades_multihop -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add mem_robot/benchmarks/drawer_memory.py mem_robot/devices/mujoco_device.py mem_robot/tests/test_benchmarks.py
git commit -m "feat(mem_robot): add drawer_put_away and drawer_multihop benchmarks with handle SoM"
```

---

### Task 6: Task 4 — Human Video-Prompted Sorting (`video_sorting.py`)

**Files:**
- Create: `mem_robot/benchmarks/video_sorting.py`
- Modify: `mem_robot/tests/test_benchmarks.py`

**Interfaces:**
- Consumes: `PandaTabletopEnvBase`, `add_sorting_bin`, `add_proxy_hand`, `BenchmarkTask`, `BenchmarkEpisode`, `NativeGraderResult` (Task 4); `load_video_prompt_into_buffer`, `load_frames_into_buffer` (Task 1); `MuJoCoWorkspaceDevice` (Task 3).
- Produces:
  - `VideoSortingBenchmark(BenchmarkTask)` (`name = "video_sorting"`):
    - 2 colored sorting bins (`left_bin` at `(0.58, +0.18)`, `right_bin` at `(0.58, -0.18)`).
    - Seed-selected hidden sorting rule from 2 clean visual rules:
      1. `color_family`: warm objects (red/orange/yellow) → bin A, cool objects (blue/teal/purple) → bin B.
      2. `shape_tall_vs_flat`: tall cylinders → bin A, low wide blocks → bin B.
    - Video prompt phase: if `video_prompt_path` is passed, loads that real `.mp4` via `load_video_prompt_into_buffer()`; otherwise renders a clean 16–20 frame demo video of **3 seen objects** being sorted into the bins by the proxy hand and injects those frames as `source="video_prompt"` into `KeyframeBuffer`.
    - Test phase: resets scene and spawns **5 objects** (3 seen + **2 completely unseen OOD objects** following the same rule), zero text hints about the rule in the prompt.
    - Physical grader: computes `total_correct / 5`, `ood_correct / 2`, passes when `total_correct >= 4` and `ood_correct == 2` (exact counts recorded in `metrics`).

- [ ] **Step 1: Add failing test to `mem_robot/tests/test_benchmarks.py`**

```python
from mem_robot.benchmarks.video_sorting import VideoSortingBenchmark


def test_video_sorting_loads_demo_prompt_and_grades_seen_plus_ood_items():
    bench = VideoSortingBenchmark()
    ep = bench.setup_episode(seed=5)
    demo_kfs = ep.memory_buffer.select_keyframes(max_frames=20, source="video_prompt")
    assert len(demo_kfs) >= 6
    obs = ep.device.observe()
    # 5 tabletop objects + 2 bins visible
    assert len(obs.som_detections) >= 5

    # Physically place all 5 objects into their ground-truth target bins strictly inside this test
    hint = ep.oracle_hint_fn()
    for item in hint["items"]:
        obs_cur = ep.device.observe()
        obj_xy = np.array(item["xy"])
        o_det = min(obs_cur.som_objects, key=lambda o: float(np.linalg.norm(o.center_xyz[:2] - obj_xy)))
        assert ep.device.pick(target_id=o_det.mark_id, obs=obs_cur).success
        obs_after = ep.device.observe()
        assert ep.device.place(box_yxyx=item["target_bin_box_yxyx"], obs=obs_after).success

    post = ep.grade_fn()
    assert post.passed, post.reason
    assert post.metrics["total_correct"] == 5
    assert post.metrics["ood_correct"] == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest mem_robot/tests/test_benchmarks.py::test_video_sorting_loads_demo_prompt_and_grades_seen_plus_ood_items -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `mem_robot/benchmarks/video_sorting.py`**

- Build clean tabletop scene with 2 low-walled bins and 5 non-overlapping spawn slots (`x in [0.34, 0.44]`, `y in [-0.24..+0.24]`) so Panda reaches every object and bin smoothly without knocking neighbors.
- Support optional `video_prompt_path` to ingest any real `.mp4` video directly into `KeyframeBuffer(source="video_prompt")`.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest mem_robot/tests/test_benchmarks.py::test_video_sorting_loads_demo_prompt_and_grades_seen_plus_ood_items -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add mem_robot/benchmarks/video_sorting.py mem_robot/tests/test_benchmarks.py
git commit -m "feat(mem_robot): add video_sorting benchmark with OOD generalization grading"
```

---

### Task 7: Task 5 — Mobile Partial-Observability Cross-Zone Memory (`mobile_mujoco.py` + `mobile_zones.py`)

**Files:**
- Create: `mem_robot/devices/mobile_mujoco.py`
- Create: `mem_robot/benchmarks/mobile_zones.py`
- Modify: `mem_robot/tests/test_benchmarks.py`

**Interfaces:**
- Consumes: `PandaTabletopEnvBase`, `add_sliding_drawer`, `add_proxy_hand`, `BenchmarkTask`, `BenchmarkEpisode`, `NativeGraderResult` (Task 4); `MuJoCoWorkspaceDevice` (Task 3); `RealRobotSensorBoundary`, `UniversalSE3Primitives`.
- Produces:
  - `MobilePandaZonesEnv`: MuJoCo `MjSpec` environment with a mobile base body (`base_slide_y` joint spanning `y = 0.0` (`station_a`) to `y = 2.0` (`station_b`)) carrying the 7-DoF Franka Panda AND its onboard `overhead_cam` + `front_cam` (mounted to the mobile base frame so **only** the docked station is ever visible!).
  - `MobileMuJoCoDevice(MuJoCoWorkspaceDevice)`: extends `MuJoCoWorkspaceDevice` with `navigate_zone(zone_id: Literal["station_a", "station_b"]) -> ActionResult` that locks the arm in a safe carry posture (`q_carry`) with active gripper hold force while smoothly driving the mobile base at `0.5 m/s` via 1 kHz physics stepping, updates `workspace_bounds` to the active station's frame, and reports `zone_id` in `DeviceObservation`.
  - `MobileZonesBenchmark(BenchmarkTask)` (`name = "mobile_zones"`):
    - `station_a` (`y = 0.0`): 2 side-by-side sliding drawers (`left`, `right`).
    - `station_b` (`y = 2.0`): work desk holding the object taken from `station_a` + 2 distractor objects.
    - Observation patrol phase: docked at `station_a`, records target object removed from seed-chosen drawer (`left` or `right`) and drawer closing; drives to `station_b` and records the desk with the 3 objects (`source="live"`, tagged `zone_id="station_a"` vs `zone_id="station_b"`).
    - Test phase starts at `station_b` (completely blind to `station_a`).
    - Grader verifies target object physically inside exact origin drawer at `station_a` AND drawer closed (`slide_qpos <= 0.03 m`).

- [ ] **Step 1: Add failing test to `mem_robot/tests/test_benchmarks.py`**

```python
from mem_robot.benchmarks.mobile_zones import MobileZonesBenchmark


def test_mobile_zones_enforces_partial_observability_and_retains_object_during_drive():
    bench = MobileZonesBenchmark()
    ep = bench.setup_episode(seed=11)
    zones_seen = {f.zone_id for f in ep.memory_buffer.select_keyframes(max_frames=32, source="live")}
    assert zones_seen == {"station_a", "station_b"}

    # Test starts at station_b; camera MUST only see station_b (no drawer handles visible!)
    obs_b = ep.device.observe()
    assert obs_b.zone_id == "station_b"
    assert len([d for d in obs_b.som_detections if d.get("kind") == "handle"]) == 0

    hint = ep.oracle_hint_fn()
    target_xy = np.array(hint["station_b_obj_xy"])
    o_det = min(obs_b.som_objects, key=lambda o: float(np.linalg.norm(o.center_xyz[:2] - target_xy)))
    assert ep.device.pick(target_id=o_det.mark_id, obs=obs_b).success

    # Drive 2.0 m to station_a while physically holding the object in the gripper
    nav_res = ep.device.navigate_zone("station_a")
    assert nav_res.success, nav_res.message
    obs_a = ep.device.observe()
    assert obs_a.zone_id == "station_a"
    assert obs_a.proprio_summary["holding_likely"] is True

    # Stage held item on station_a staging pad, open origin drawer, place inside, and close drawer
    assert ep.device.place(box_yxyx=hint["station_a_staging_box_yxyx"], obs=obs_a).success
    obs_a2 = ep.device.observe()
    h_xy = np.array(hint["station_a_handle_xy"])
    h_det = min([o for o, d in zip(obs_a2.som_objects, obs_a2.som_detections) if d.get("kind") == "handle"],
                key=lambda o: float(np.linalg.norm(o.center_xyz[:2] - h_xy)))
    assert ep.device.open_drawer(target_id=h_det.mark_id, obs=obs_a2).success

    obs_a3 = ep.device.observe()
    staged_xy = np.array(hint["station_a_staging_xy"])
    o_det2 = min([o for o, d in zip(obs_a3.som_objects, obs_a3.som_detections) if d.get("kind") != "handle"],
                 key=lambda o: float(np.linalg.norm(o.center_xyz[:2] - staged_xy)))
    assert ep.device.pick(target_id=o_det2.mark_id, obs=obs_a3).success

    obs_a4 = ep.device.observe()
    assert ep.device.place(box_yxyx=hint["station_a_open_tray_box_yxyx"], obs=obs_a4).success

    obs_a5 = ep.device.observe()
    h_det_open = min([o for o, d in zip(obs_a5.som_objects, obs_a5.som_detections) if d.get("kind") == "handle"],
                     key=lambda o: abs(o.center_xyz[1] - h_xy[1]))
    assert ep.device.close_drawer(target_id=h_det_open.mark_id, obs=obs_a5).success

    post = ep.grade_fn()
    assert post.passed, post.reason
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest mem_robot/tests/test_benchmarks.py::test_mobile_zones_enforces_partial_observability_and_retains_object_during_drive -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `mem_robot/devices/mobile_mujoco.py` and `mem_robot/benchmarks/mobile_zones.py`**

- Mount Panda + `overhead_cam` + `front_cam` inside `mobile_base` body with a damped `slide` joint along `+y` (`range="0.0 2.0"`). During arm manipulation, a stiff position actuator holds `base_y` rigidly at `0.0` (`station_a`) or `2.0` (`station_b`). During `navigate_zone()`, step 1 kHz physics holding `q_carry` (and maintaining closing jaw force if holding) while ramping `base_y` smoothly at `0.5 m/s` so held objects ride physically inside the fingers with zero slip.
- Dynamically shift `boundary.workspace_bounds` and `synthesizer.workspace_xy_bounds` in Y by `base_y` after each `navigate_zone()` call so RGB-D affordance extraction works identically at both stations!

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest mem_robot/tests/test_benchmarks.py::test_mobile_zones_enforces_partial_observability_and_retains_object_during_drive -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add mem_robot/devices/mobile_mujoco.py mem_robot/benchmarks/mobile_zones.py mem_robot/tests/test_benchmarks.py
git commit -m "feat(mem_robot): add 2-station mobile partial-observability device and benchmark"
```

---

### Task 8: Resumable Evaluation Harness, Deterministic E2E Suite, Live Vertex AI Sweep & Docs

**Files:**
- Create: `mem_robot/eval/__init__.py`
- Create: `mem_robot/eval/runner.py`
- Create: `mem_robot/eval/report.py`
- Create: `mem_robot/tests/test_end_to_end.py`
- Modify: `README.md` (add concise `mem_robot` quickstart section in plain English)
- Modify: `.gitignore` (ignore `runs/` evaluation output directories)

**Interfaces:**
- Consumes: all 5 benchmarks (`shell_game`, `drawer_put_away`, `drawer_multihop`, `video_sorting`, `mobile_zones`), `MemoryReasoner`, `ReasoningMode`, `create_vlm_client`, `EpisodicStore`, `compose_filmstrips`.
- Produces:
  - `EpisodeOutcome(task: str, mode: str, seed: int, passed: bool, score: float, reason: str, turns: int, wall_s: float, mean_vlm_ms: float, raw_frames: int, keyframes_used: int, zoom_calls: int, metrics: dict[str, Any], trace: list[dict[str, Any]], filmstrip_paths: list[str], video_path: str | None)`
  - `run_episode(task_name: str, *, mode: ReasoningMode, seed: int, backend: str = "vertex", model: str | None = None, out_dir: Path | None = None, max_turns: int = 18, save_video: bool = True, video_prompt_path: Path | None = None, mock_fn: Callable | None = None) -> EpisodeOutcome`
  - `run_ablation_suite(tasks: Sequence[str], modes: Sequence[ReasoningMode], seeds: Sequence[int], *, backend: str, model: str | None, out_dir: Path, resume: bool = True, save_video: bool = True) -> list[EpisodeOutcome]` (appends each finished episode to `results.jsonl`, skips completed `(task, mode, seed)` when `--resume` is set, writes `results.json` and `summary.md`).
  - `render_markdown_summary(outcomes: Sequence[EpisodeOutcome]) -> str` in `report.py`.
  - CLI: `.venv/bin/python -m mem_robot.eval.runner --task all --modes no_memory,memory_subtask_only,memory_reason_then_act --backend vertex --seeds 2 --out-dir runs/mem_eval_01 --resume`.

- [ ] **Step 1: Write failing offline end-to-end tests in `mem_robot/tests/test_end_to_end.py`**

```python
from pathlib import Path
from mem_robot.eval.report import render_markdown_summary
from mem_robot.eval.runner import ALL_TASKS, run_ablation_suite
from mem_robot.reasoner.prompts import ReasoningMode


def test_offline_ablation_suite_resume_and_summary_report(tmp_path: Path):
    # Deterministic mock simulates realistic ablation behavior:
    # - memory_reason_then_act uses temporal reasoning + passes all 5 tasks
    # - no_memory guesses / fails on pure memory-dependent tasks
    outcomes = run_ablation_suite(
        tasks=ALL_TASKS,
        modes=(ReasoningMode.NO_MEMORY, ReasoningMode.MEMORY_SUBTASK_ONLY, ReasoningMode.MEMORY_REASON_THEN_ACT),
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
    # Verify resumability skips already-completed runs cleanly
    outcomes_resumed = run_ablation_suite(
        tasks=ALL_TASKS,
        modes=(ReasoningMode.NO_MEMORY, ReasoningMode.MEMORY_SUBTASK_ONLY, ReasoningMode.MEMORY_REASON_THEN_ACT),
        seeds=(1,),
        backend="mock",
        model=None,
        out_dir=tmp_path,
        resume=True,
        save_video=False,
    )
    assert len(outcomes_resumed) == len(outcomes)
    md = render_markdown_summary(outcomes)
    assert "shell_game" in md and "mobile_zones" in md and "memory_reason_then_act" in md
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest mem_robot/tests/test_end_to_end.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `mem_robot/eval/runner.py`, `mem_robot/eval/report.py`, and update `README.md`**

- `runner.py`: Runs the closed-loop `observe -> decide_next_action -> (inspect_memory_window OR device.execute)` loop, captures replay frames into MP4 via `ffmpeg`, saves per-episode filmstrips, writes atomic `results.jsonl` checkpoints for `--resume`, and supports a clean built-in `--backend mock` deterministic test policy ONLY when `backend == "mock"`.
- `report.py`: Formats a crisp Markdown table (`Task | no_memory | memory_subtask_only | memory_reason_then_act | Avg Turns | Avg Latency | Keyframes`).
- Update `README.md` with a concise, plain-English `mem_robot` section linking to `docs/ROADMAP.md` and showing the exact benchmark & real-video commands.

- [ ] **Step 4: Run full offline `pytest` verification (new suite + existing regression check)**

Run:
```bash
.venv/bin/pytest mem_robot/tests/ -v
.venv/bin/pytest vmfl_v2/tests/ -q
```
Expected: All `mem_robot/tests/` pass AND existing `vmfl_v2/tests/` remain 100% green.

- [ ] **Step 5: Run Live Vertex AI Verification Gate (2-seed × 5-task × 3-mode sweep + real `.mp4` `video_replay`)**

Run (outside sandbox for live Vertex AI network):
```bash
.venv/bin/python -m mem_robot.eval.runner \
  --task all \
  --modes no_memory,memory_subtask_only,memory_reason_then_act \
  --backend vertex \
  --seeds 2 \
  --out-dir runs/mem_eval_live \
  --resume
```
And verify `video_replay` on a real `.mp4` clip. Inspect `runs/mem_eval_live/summary.md` and sample filmstrips/MP4s, fixing any visual/prompt/control issues surfaced by real live runs until the live pipeline runs cleanly end-to-end.

- [ ] **Step 6: Final Commit**

```bash
git add mem_robot/eval/ mem_robot/tests/test_end_to_end.py README.md
git commit -m "feat(mem_robot): add resumable ablation runner, markdown reports, and E2E tests"
```
