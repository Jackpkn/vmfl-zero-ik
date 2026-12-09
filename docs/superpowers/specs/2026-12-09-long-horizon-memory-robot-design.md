# Design: `mem_robot` — Long-Horizon Visual Memory & Video-Prompted Robot Agent

**Date:** 2026-12-09  
**Status:** Approved  
**Scope:** End-to-end single-problem system & benchmark suite (`mem_robot/` package)

---

## 1. Intent and Why

Our studio apartment simulator (`kitchen_rs`) proved fast Metal rendering, multi-camera RGB-D perception, and deformable physics, but adding more rooms and household chores spreads effort thin without solving one clear real-world problem.

We are pausing feature expansion on the kitchen sandbox to solve **one focused problem end-to-end**:

> **Can a robot with zero action-token training and no H100 GPU maintain long-horizon visual memory across hundreds of frames and multiple viewpoints, learn new organizing rules from a short human demonstration video, and execute physical tasks reliably using pure RGB-D vision and 1 kHz force-safe control?**

This directly bridges the gap between two current paradigms:
- **LongContextVLA (Stanford / Chelsea Finn):** Proved that dense timestamped visual history + test-time reasoning over history unlocks long-horizon memory (`74.4%` vs `44.4%` baseline, `+23.3 pts` from test-time reasoning alone) and video-prompted sorting of unseen objects — **but** requires embodiment-locked teleop action training, an H100 GPU for raw KV-cached frames, and is limited to a stationary fixed tabletop camera (explicitly leaving **mobile manipulation with partial observability** as unsolved future work).
- **Kinex (STACX Lab):** Proved that typed `Device` abstractions and modular skills let foundation models drive robots zero-shot across embodiments — **but** suffers from context rot over long horizons and relies on slow, stiff position/IK control with no real-time force reflexes.

`mem_robot` combines **compressed timestamped visual-episodic memory + test-time temporal reasoning + video prompting** with a **Kinex-style typed Device interface** backed by our existing **1 kHz compliant torque + sensorless MIHC force-guard stack** in `vmfl_v2/`.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **End-to-End Zero-Cheat Memory Loop:** Observe raw timestamped RGB frames (from live cameras or `.mp4` videos), build a bounded visual-episodic memory, explicitly reason over past events at test time, and physically execute the resulting actions through `RealRobotSensorBoundary` + `UniversalSE3Primitives`.
2. **Reproduce LongContextVLA's Core Tasks + Its Open Mobile Extension:** Build 4 deterministic, seed-randomized MuJoCo benchmarks with native physical success graders:
   - `shell_game` (track a hidden block through 3–6 unseen cup swaps)
   - `drawer_memory` (remember drawer origins + multi-hop pickup-count queries like *"return the item used exactly 3 times"*)
   - `video_sorting` (infer sorting rules from a 12–20 frame video of 3 objects and generalize to 5 objects including 2 unseen OOD objects)
   - `mobile_zones` (mobile base navigating 3 separated stations with partial observability — no single camera sees the whole workspace)
3. **Measurable Ablation Proof:** Run the exact same benchmarks across 3 modes (`no_memory`, `memory_subtask_only`, `memory_reason_then_act`) and emit structured JSON scorecards, latency/token stats, visual filmstrips, and MP4 replay videos.
4. **Real Human Video Prompting:** Accept any real `.mp4`/`.mov` video (or frame folder) via `ffmpeg`, not only synthetic simulation clips, and support an offline video-inspection mode for real-world testing without a simulator.
5. **Cross-Platform & Hardware-Ready:** Run cleanly on macOS and Linux using Python 3.12 + MuJoCo + existing `vmfl_v2` VLM providers (Vertex AI Gemini, Google AI Studio, Anthropic, OpenAI-compatible, local Qwen-VL, and deterministic Mock for CI).

### Non-Goals
- No new features, furniture, or chores inside `kitchen_rs/` (frozen as-is for now).
- No neural VLA fine-tuning, RL training, or teleoperation data collection.
- No IPC/HTTP bridge to `kitchen_rs/` in v1 (tracked separately in `docs/ROADMAP.md` as Parked Option 2).
- No heavy new native dependencies (no OpenCV, no PyTorch requirement for core execution; use `mujoco`, `numpy`, `PIL`, `requests`, and `ffmpeg` CLI).

### Anti-Goals (Failure Conditions Even If Benchmarks "Pass")
- **Zero Simulator Cheating:** Memory, reasoning, and grounding must **never** read `body_pos`, `body_xpos`, `geom_ids`, cup-swap logs, drawer-origin ground truth, or object names from MuJoCo. Simulator ground truth is allowed **only** inside the benchmark's scripted environment driver (e.g. shuffling cups) and post-run grader.
- **No Scripted Event Narration Injection:** During observation phases, the memory system receives **only** timestamped RGB frames (and robot own proprioception/zone ID when moving) — never text descriptions generated from simulator state.
- **No Hardcoded Task Overfitting:** The memory and reasoning code must share one general interface across all 4 benchmarks (no `if task == "shell_game":` hacks inside `mem_robot/memory/` or `mem_robot/reasoner/`).
- **No Regression in Existing Suites:** Existing `vmfl_v2` and `sim2real` unit tests must remain untouched and passing.

---

## 3. Constraints

- **Runtime:** Python `>=3.12,<3.13` inside existing `.venv` (`pyproject.toml` dependencies: `mujoco`, `numpy`, `pillow`, `requests`, `pytest`; `ffmpeg` already installed at `/opt/homebrew/bin/ffmpeg`).
- **Compute Budget:** Must run smoothly on a MacBook CPU (no CUDA/H100 required). Visual memory compression must keep per-turn VLM image payloads compact (e.g. 1–3 contact-sheet filmstrips + current annotated view) so Gemini/Claude/local Qwen-VL respond in seconds.
- **Sensor Boundary:** All simulated robot sensing and control must pass through `RealRobotSensorBoundary` (or an equivalent mobile wrapper enforcing the same `_FORBIDDEN_SIM_ATTRS` guard).
- **Default VLM Provider:** Reuses existing `.env` Vertex AI / Gemini ADC setup (`vmfl_v2/vlm/google.py`), while supporting Anthropic, OpenAI-compatible / local Qwen3.5-VL endpoints, and a deterministic `mock` backend for fast offline `pytest` verification.

---

## 4. Approaches Considered

| Approach | Summary | Tradeoffs | Decision |
|---|---|---|---|
| **1. Clean Standalone Python Package (`mem_robot/`) on `vmfl_v2` + MuJoCo** | Build modular `memory/`, `reasoner/`, `devices/`, `benchmarks/`, `eval/` in Python reusing `vmfl_v2`'s 1 kHz compliant torque + MIHC + RGB-D affordance stack and VLM auth. | Runs on macOS + Linux; decodes real `.mp4` videos cleanly; plugs into Gemini/Claude/Qwen/ROS 2; ships fastest. MuJoCo renders at 30–60 FPS (plenty for VLM-paced memory tasks). | **Selected** |
| **2. Pure Rust Inside `kitchen_rs` (Apple Metal)** | Add benchmarks and memory directly in `kitchen_rs/src/`. | 140 FPS Metal + existing `Valet`, but locked to macOS/Apple Silicon and awkward for real `.mp4` video ingestion, local Python VLMs, and ROS 2. | Rejected |
| **3. Python Memory Agent Driving `kitchen_rs` Over Local IPC/HTTP** | Split memory/benchmarks in Python and physics in Rust over JSON-RPC. | Combines both ecosystems and aligns with Parked Option 2, but adds cross-language IPC complexity before proving the core memory method works. | Deferred |

---

## 5. System Architecture

All new code lives in a dedicated, single-responsibility top-level package `mem_robot/`:

```text
mem_robot/
  __init__.py
  memory/
    frame_buffer.py      # Timestamped visual history + change-triggered keyframe selection
    filmstrip.py         # Contact-sheet compositor with crisp [t=12.5s] / [zone] headers
    episodic_store.py    # Vision-only episodic event/entity/rule ledger + retrieval
    video_prompt.py      # Real .mp4/.mov/folder ingestion via ffmpeg + PIL
  reasoner/
    prompts.py           # Shared prompt templates & strict JSON schemas for 3 ablation modes
    vlm_client.py        # Multi-image VLM wrapper over vmfl_v2/vlm providers + streaming JSON
    memory_reasoner.py   # Single-call structured temporal reasoning -> device action controller + ablations
  devices/
    base.py              # Kinex-style typed RobotWorkspaceDevice protocols & action types
    mujoco_device.py     # Adapter over RealRobotSensorBoundary + RGBDAffordance + UniversalSE3Primitives
    mobile_mujoco.py     # Mobile base (x, y, yaw) + Panda boundary enforcing partial observability
    video_replay.py      # Real-video / webcam offline inspection & rule-extraction device
  benchmarks/
    base.py              # Common BenchmarkTask protocol, EpisodeConfig, NativeGraderResult
    shell_game.py        # Task 1: 3 opaque cups + hidden block + randomized 3-6 swaps
    drawer_memory.py     # Task 2 & 3: 3 sliding drawers + origin put-away & multi-hop usage counts
    video_sorting.py     # Task 4: Demo video (3 objects) -> generalize to 5 objects (2 unseen)
    mobile_zones.py      # Task 5: 2-station mobile partial-observability cross-zone return task
  eval/
    runner.py            # CLI resumable benchmark + ablation runner (with 429 backoff), JSON/MD scorecards, MP4 reels
    report.py            # Comparison tables & failure diagnostics
  tests/
    test_memory.py       # Unit tests: keyframe compression, filmstrips, episodic store, video loader
    test_benchmarks.py   # Physics & zero-cheat tests for all 4 MuJoCo environments
    test_end_to_end.py   # Deterministic offline end-to-end runs across all 3 ablation modes
```

---

### 5.1 Episodic Visual-Temporal Memory (`mem_robot/memory/`)

1. **`MemoryFrame` & `KeyframeBuffer` (`frame_buffer.py`):**
   - Stores incoming observations with `(frame_id, timestamp_s, camera_name, zone_id, source, rgb, change_score)` where `source` is `"live"` or `"video_prompt"`.
   - **Adaptive Change-Triggered Compression (Replaces H100 Raw KV Cache):**
     - Computes fast downsampled RGB patch delta (`64×48` L1 diff) against the last kept keyframe.
     - Always keeps frames where motion/change exceeds `change_threshold` (captures every cup swap, drawer pull, object pick/place, and zone transition) plus a low-rate heartbeat (`max_gap_s`) during static stretches.
     - Supports an explicit **budgeted retrieval** (`select_keyframes(max_frames=16, query_zones=..., pinned_timestamps=...)`) that preserves high-change event peaks, start/end anchors, and uniform timeline coverage across long episodes (hundreds to thousands of raw frames → compact 12–24 keyframes per filmstrip).
   - **Scale validation:** Unit-tested with 1,000+ ingested frames to guarantee sub-millisecond selection and bounded prompt size.

2. **Timestamped Visual Filmstrip Compositor (`filmstrip.py`):**
   - Renders selected keyframes into clean numbered grid contact sheets (e.g., `4×3` = 12 frames per `1024×768` PNG, or `4×4` = 16 frames), stamping a high-contrast header bar onto every tile:
     - Live history tile: `[#04 t=06.5s | zone=table]`
     - Video prompt tile: `[DEMO #03 t=04.0s]`
   - Why this works without fine-tuning: Frontier VLMs (Gemini, Claude, Qwen3.5-VL) read crisp visual timestamps natively and can track cup swaps, object counts, and demo rules directly from a 12–16 frame visual timeline in **1–2 images** instead of 200 separate image payloads.
   - Supports **temporal zoom-in**: if the reasoner requests a closer look at a time window (`inspect_memory_window(t_start, t_end)`), the buffer builds a higher-resolution filmstrip of ONLY `[t_start, t_end]` (every raw frame in that window!). This lets a 2-step lookup inspect 1,000+ frames with zero H100 memory cost.

3. **Vision-Only Episodic Ledger (`episodic_store.py`):**
   - Holds structured memory entries written **solely** by the VLM reasoner (or a video-prompt summarization pass) — never from MuJoCo ground truth:
     - `EpisodicEvent(t_start_s, t_end_s, zone_id, summary, frame_ids)`
     - `EntityNote(label, origin_zone, origin_container, observation_count, last_seen_t_s, notes)`
     - `InducedRule(rule_text, source_demo_id, confidence)`
   - Persists cleanly to JSON so multi-turn sessions and benchmarks can inspect exact memory state and debug failures.

4. **Real Video Prompt Ingestion (`video_prompt.py`):**
   - Accepts either a real `.mp4`/`.mov`/`.webm` path (decoded via `ffmpeg` subprocess at target `fps`, e.g. 1–2 Hz) OR an in-memory sequence of `(timestamp_s, rgb)` frames (from our simulator's demo generator).
   - Injects extracted keyframes into `KeyframeBuffer` tagged `source="video_prompt"`, so simulated demos and real phone/webcam videos flow through the **exact same** memory and reasoning pipeline.

---

### 5.2 Memory-First Reasoner & Strict Ablation Boundaries (`mem_robot/reasoner/`)

Directly mirrors LongContextVLA's scientific design while requiring **zero training**:

1. **Single-Call Structured Execution (Builder Call — Low Latency & Query-Conditioned):**
   - Each turn uses **one** structured VLM JSON call (not 2 chained calls) so latency stays 1× and memory interpretation is always conditioned on the user's exact task query (critical for multi-hop queries like *"used exactly 3 times"*).
   - No separate pre-task summarization pass is run; `EpisodicStore` is updated incrementally from the model's `memory_updates` field on each turn (including Turn 0, when it first sees the observation/video filmstrip alongside the task prompt).
   - If a fast swap or long sequence needs frame-by-frame inspection, the model may invoke the virtual tool `inspect_memory_window(t_start_s, t_end_s)` (consumes a memory-inspection step, capped at 2 zooms per episode, without moving hardware) and immediately receives a high-resolution filmstrip of every raw frame in `[t_start_s, t_end_s]` on the next turn.

2. **Three Strictly Isolated Ablation Modes (`ReasoningMode`):**
   Every mode receives the **same** current calibrated SoM view, auxiliary view, robot proprioception, and **current-episode execution log** (the actions already executed by the robot since Turn 0 + their success/interrupt telemetry), so multi-step pick-and-place mechanics are never artificially crippled. Only **pre-task visual memory and temporal reasoning** vary across modes:
   - **`no_memory` (Stateless Visual Baseline):** Current view + current-episode execution log ONLY. Strips pre-task observation filmstrips, video prompt filmstrips, `EpisodicStore`, `temporal_trace`, and `inspect_memory_window`.
   - **`memory_subtask_only` (Passive Visual Context Baseline):** Adds static overview filmstrip(s) (+ video prompt filmstrip if present). Output schema allows ONLY the next device action (`{action, target_id, ...}`) — NO `temporal_trace`, NO `EpisodicStore` ledger, and NO `inspect_memory_window` zoom.
   - **`memory_reason_then_act` (Full Method):** Receives overview filmstrip(s) (+ video prompt filmstrip) + `EpisodicStore` ledger + current view. Output schema requires explicit `temporal_trace` referencing exact frame timestamps (`["t=2.0s: ...", "t=5.0s: ..."]`) and optional `memory_updates` **before** emitting the grounded device action (or `inspect_memory_window`).

3. **Multi-Image VLM Client (`vlm_client.py`):**
   - Reuses existing credential plumbing from `vmfl_v2/vlm/` (Vertex AI ADC, Google AI Studio, Anthropic, OpenAI-compat, local Qwen-VL, Mock), explicitly honoring `VERTEX_MODEL` from `.env` (default `gemini-3-flash-preview`, overriding the older default string in `vmfl_v2/vlm/google.py`).
   - Sends ordered `(caption, png_bytes)` content blocks, parses JSON with streaming decoder fallback (resilient to Gemini thinking parts or trailing text), and implements exponential backoff on HTTP `429`/`503`.

---

### 5.3 Kinex-Style Typed Device Layer (`mem_robot/devices/`)

All physical execution sits behind one clean typed protocol (`RobotWorkspaceDevice`):

- `observe(camera="overhead", include_aux=True) -> DeviceObservation` (returns `SanitizedRGBDFrame` + SoM detections + robot proprioception + current `zone_id` — zero sim metadata).
- `pick(target_id | box_yxyx, affordance="top_grasp"|"body_pinch") -> ActionResult`
- `place(target_id | box_yxyx | free_slot, upright_lock=True) -> ActionResult`
- `lift_cover(target_id | box_yxyx, lift_height_m=0.14) -> ActionResult` (grasp & lift an opaque cup straight up without disturbing neighbors, built on `UniversalSE3Primitives`).
- `open_drawer(target_id | box_yxyx, pull_distance_m=0.14) -> ActionResult` (uses `constrained_slide` with MIHC jam/force compliance).
- `close_drawer(target_id | box_yxyx, push_distance_m=0.14) -> ActionResult`
- `navigate_zone(zone_id) -> ActionResult` (for mobile tasks: moves mobile base smoothly between non-overlapping stations and updates active zone camera view).
- `inspect_memory_window(t_start_s, t_end_s) -> ActionResult` (virtual memory tool: zooms filmstrip into `[t_start_s, t_end_s]` without moving hardware).

**Zero-Cheat Enforcement & Handle Grounding:**
- `mujoco_device.py` wraps `vmfl_v2.sensor_boundary.RealRobotSensorBoundary`, `RGBDAffordanceSynthesizer`, and `UniversalSE3Primitives` (500–1000 Hz zero-IK RPFC + MIHC sensorless force observer + 3D Harmonic PDE collision avoidance).
- Because `vmfl_v2` rejects whole-cabinet bounding boxes for `handle_pull`, `mujoco_device.py` adds pure RGB-D brass-handle detection into SoM (emitting distinct numbered badges specifically on protruding drawer handles in addition to tabletop objects) so `open_drawer(target_id)` and `close_drawer(target_id)` ground cleanly across 3 side-by-side drawers with zero hardcoding.
- `mobile_mujoco.py` enforces **strict partial observability**: `observe()` can ONLY render the camera mounted to the mobile robot's current station/base — never a global god-view camera showing multiple stations at once.

---

### 5.4 The 4 Reproducible Benchmarks (`mem_robot/benchmarks/`)

Every scene is built programmatically with `mujoco.MjSpec` (reusing hollow vessel & sliding drawer helpers from `sim2real/object_zoo.py` and `vmfl_v2/kitchen_env.py`, zero fragile external XMLs), randomized by integer `seed`, and graded strictly by post-run physical state.

**Observation-Phase Simulation Contract (Builder Call):**
Just as a human performs cup shuffles, drawer usage, and demo sorting in LongContextVLA, every benchmark's **observation phase** is driven by smooth kinematic animation (`qpos` + `mj_forward` with a visible proxy mover hand/marker) while rendering real MuJoCo RGB frames at 1.5–2 Hz into `KeyframeBuffer`. This keeps observation phases fast (<1 s CPU) and 100% deterministic. Once the observation phase finishes, physics settles cleanly and the **entire robot test phase** runs in strict **1 kHz MuJoCo torque control** (`UniversalSE3Primitives` + `RealRobotSensorBoundary`).

1. **`shell_game` (LongContextVLA Task 1):**
   - **Scene:** 3 identical opaque inverted hollow cups (`cup_0`, `cup_1`, `cup_2`, matte terracotta) in a row + 1 bright cyan target block placed under a seed-chosen starting cup.
   - **Observation Phase (Pure Pixels into Memory):** Starting cup lifts briefly (`t=0–2s`) to show the block, lowers (`t=3s`), then performs `N ∈ [3, 6]` smooth collision-free arc swaps between random pairs of cups while `overhead_cam` captures frames at 2 Hz into `KeyframeBuffer`.
   - **Task Prompt:** *"Lift the cup that hides the cyan block."*
   - **Physical Grader:** Target block is uncovered AND the cup originally covering it is lifted `>= 0.08 m` while the other two cups remain upright within `0.05 m` of their positions.

2. **`drawer_memory` (LongContextVLA Tasks 2 & 3 — Put-Away + Multi-Hop Counting):**
   - **Scene:** 3 side-by-side articulated sliding drawers (`left`, `center`, `right`, each with distinct protruding brass handle) + 3 visually distinct graspable objects (red cube, blue cylinder, yellow block) randomly assigned to drawers per seed + a highlighted circular **workmat use-pad** in front of the drawers.
   - **Observation Phase (Pure Pixels into Memory):** All 3 drawers start closed. One by one, each drawer opens, its object is moved to a staging slot on the workmat, and the drawer closes. Next, for discrete usage events (`1×`, `2×`, `3×` distinct counts across the 3 objects), the proxy hand lifts an object `>= 10 cm` onto the central **use-pad**, holds for `1.0 s` (2 frames at 2 Hz) so each use is visually unmistakable, and returns it to its staging slot (`1.0 s` pause). All frames are recorded at 2 Hz. At test start, all 3 drawers are **closed** and all 3 objects rest on the staging slots.
   - **Sub-variants (2 tasks in runner matrix):**
     - `drawer_put_away`: *"Put every object back inside the exact drawer it originally came from, and close each drawer."*
     - `drawer_multihop`: *"Put ONLY the object that was used on the center pad exactly {k} times back into its original drawer, and close that drawer."*
   - **Physical Grader:** Required object(s) physically settled inside the correct drawer interior bounding volume AND required drawer(s) closed (`slide_qpos <= 0.03 m`), with zero wrong-drawer placements.

3. **`video_sorting` (LongContextVLA Task 4 — Human Video-Prompted Generalization):**
   - **Scene:** 2 distinct colored sorting bins (`left`, `right`) + tabletop items.
   - **Video Prompt Phase:** Either loads a **user-supplied `.mp4` video** OR generates a clean 16–20 frame demo video showing 3 training objects placed into bins according to a seed-selected hidden rule (e.g., **warm vs. cool colors** or **tall cylindrical vs. low boxy**).
   - **Test Phase:** Spawns **5 objects** — 3 matching the seen categories and **2 completely unseen objects** (novel shape/color combo matching the underlying rule) — with prompt: *"Sort all objects into the bins following the exact rule shown in the demonstration video."*
   - **Physical Grader:** Overall sort accuracy across all 5 objects AND separate OOD accuracy on the 2 unseen objects (episode passes when `>= 4/5` total and `2/2` OOD or exact `5/5` reported explicitly alongside continuous accuracy).

4. **`mobile_zones` (LongContextVLA's Open Future Work — Mobile Partial Observability):**
   - **Scene (Focused 2-Station Layout — Builder Call):** 2 physically separated tabletop stations (`station_a`: 2 side-by-side sliding drawers `left`/`right`; `station_b`: work desk holding 3 objects) placed 2.0 m apart along a floor rail. The robot is a holonomic mobile-base 7-DoF Panda whose onboard station camera ONLY sees the station it is currently docked at (`±0.6 m` view — zero global god-view camera).
   - **Observation Phase (Patrol):** Robot starts docked at `station_a`, watches one seed-chosen object get taken out of either the `left` or `right` drawer (drawer closes afterward), then drives to `station_b` where that object plus 2 distractor objects sit on the work desk. Timestamped frames tagged only with `(t_s, zone_id)` enter `KeyframeBuffer`.
   - **Test Phase:** Starting at `station_b` (unable to see `station_a`), robot receives: *"Take the object on this desk that originally came from a drawer at Station A, bring it back to Station A, place it inside that exact drawer, and close the drawer."*
   - **Physical Grader:** Robot picks the right object at `station_b`, navigates to `station_a` without dropping it, opens the exact origin drawer, places the object physically inside its interior, and closes the drawer (`<= 0.03 m`).

---

### 5.5 Evaluation, Resumability & Definition of Done (`mem_robot/eval/`)

Single CLI entry point (covering the 5 benchmark variants: `shell_game`, `drawer_put_away`, `drawer_multihop`, `video_sorting`, `mobile_zones`):
```bash
.venv/bin/python -m mem_robot.eval.runner \
  --task all \
  --modes no_memory,memory_subtask_only,memory_reason_then_act \
  --backend vertex \
  --seeds 2 \
  --out-dir runs/mem_eval_01
```
Features:
- **Resumable checkpointing (`--resume`):** Writes each completed `(task, mode, seed)` record atomically to `results.jsonl` so interrupted live runs never repeat paid API calls.
- **Outputs:** `summary.md` (clean comparison table across all 3 modes), `results.json` (full audit trace: keyframe timestamps, temporal reasoning trace, episodic memory state, SoM detections, MIHC force interrupts, grader metrics), per-episode filmstrip PNGs, and MP4 replay videos (`ffmpeg`).

**Definition of Done (Proposed Verification Gate):**
1. **Offline CI Gate (`pytest`):** All unit, physics, zero-cheat, and deterministic `mock` end-to-end tests pass across all 5 benchmark variants and all 3 ablation modes (`0` warnings/failures, existing `vmfl_v2` & `sim2real` tests unaffected).
2. **Live Vertex AI Verification Gate:** Run a live **2-seed × 5-task × 3-mode** ablation sweep (`30` live episodes using `.env`'s `gemini-3-flash-preview`) + 1 real `.mp4` `video_replay` test, verify real end-to-end execution + MP4 replays, and publish the honest `summary.md` comparison table (with the CLI ready to scale immediately to `--seeds 5` or `--seeds 10`).

Plus a real-video CLI entry point:
```bash
.venv/bin/python -m mem_robot.devices.video_replay \
  --video /path/to/human_demo.mp4 \
  --query "What sorting rule is demonstrated, and where should a yellow banana go?" \
  --backend vertex
```
so anyone can immediately test video-prompted memory on a real phone video.

---

## 6. Builder Calls & Decisions Left to Implementation

Decisions settled here as sensible defaults (easy to override):
- **Package Name:** `mem_robot/` at repo root (added alongside `vmfl_v2/` without altering `vmfl_v2/` public APIs).
- **Default Live VLM:** Vertex AI Gemini via existing `.env` ADC credentials (`gemini-3-flash-preview` default, `--model gemini-3.1-pro-preview` supported); local Qwen3.5-VL supported through `vmfl_v2/vlm/local_qwen.py` / OpenAI-compat URL.
- **Filmstrip Grid Layout:** Default `4×3` (12 tiles, `1024×768` PNG) per filmstrip, max 2 filmstrips (24 keyframes) + 1 temporal zoom-in strip on demand.
- **Mobile Base Kinematics in `mobile_zones`:** Smooth planar holonomic base (`x, y, yaw` pedestal joints) carrying the existing 7-DoF Franka Panda URDF so our existing `UniversalSE3Primitives` work identically at every station without rewriting the arm dynamics.

Left to the builder during implementation planning:
- Exact MuJoCo geometry dimensions, lighting, and camera frustum tuning for each of the 4 benchmark scenes so SoM detections cleanly separate every cup, drawer handle, object, and bin.
- Exact `change_threshold` default for `KeyframeBuffer` (calibrated empirically on shell-game swaps and drawer slides so zero swaps are ever dropped).
- Exact deterministic `mock` oracle planner rules used purely in offline `pytest` CI tests (strictly isolated under `tests/` / mock backend, never used in live benchmarks).
