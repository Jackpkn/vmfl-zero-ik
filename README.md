# Zero-Training Closed-Loop Manipulation (`vmfl_v2`)

**A hardware-equivalent, zero-IK, zero-demonstration robotic manipulation stack** combining a pluggable VLM semantic planner, metric RGB-D PCA 6-DoF affordance synthesis, 3D Harmonic PDE obstacle-free motion fields, and a 500–1000 Hz sensorless Generalized-Momentum Interaction Force Observer (**MIHC**).

**Zero policy training. Zero LIBERO demonstrations. Zero simulator ground-truth access.** Every run consumes strictly calibrated RGB-D pixels + robot-only joint encoders (`q`, `qdot`, jaw width) behind a strict `RobotSensorBoundary` that blocks `sim`, `data`, `body_xpos`, and `geom_ids` with `PermissionError`.

---

## 6-Proof Official MuJoCo LIBERO Showcase (`agentview + wrist`)

[![Watch 32s HD 6-Proof Official LIBERO Reel](assets/libero_6proof_preview.jpg)](https://github.com/Jackpkn/gemini_ai_robot/blob/master/assets/libero_6proof_showcase_reel.mp4)

> **▶ [Watch / Download the 32s HD 6-Proof Showcase Reel (`assets/libero_6proof_showcase_reel.mp4`, 1280×640, 4.8 MB)](assets/libero_6proof_showcase_reel.mp4)** — 6 full-resolution sequential Official LIBERO (`agentview + wrist`) chapters + 5s 3×2 summary wall at the end. Rebuild anytime with `python vmfl_v2/build_libero_reel.py`.

---

## Architecture

```mermaid
flowchart LR
    VLM["Pluggable VLM Reasoner\n(Vertex Gemini / API / Local Qwen2.5-VL)\nDual-View RGB + Telemetry -> 2D Box & Primitive"]
    RGBD["RGBDAffordanceSynthesizer\nRANSAC Table Plane + 3D PCA 6-DoF Pose\n(Rim / Handle Ridge / Thin Body / Surface)"]
    PDE["SE3HarmonicPDE3D + Zero-IK RPFC\nObstacle-Free 3D Velocity Field\n(Operational-Space Joint Torques)"]
    MIHC["1 kHz / 500 Hz Sensorless MIHC\nGeneralized-Momentum Force Observer\n(EVENT_JAM / EVENT_SLIP / Touchdown)"]
    BOUND["Strict RobotSensorBoundary\n(RealRobotSensorBoundary / LiberoSensorBoundary)\nPermissionError on body_xpos & geom_ids"]

    BOUND -- "Calibrated RGB-D + Joint Encoders (q, qdot)" --> VLM
    BOUND -- "Raw Metric Point Cloud" --> RGBD
    VLM -- "2D Box + Affordance + Direction" --> RGBD
    RGBD -- "Metric 6-DoF GraspPose6D + 3D Obstacles" --> PDE
    PDE -- "7-DoF Joint Torques + Jaw Cmd" --> BOUND
    BOUND -- "Joint State" --> MIHC
    MIHC -- "Live Wrench + Physical Interrupts" --> VLM
```

### Key Technical Components (`vmfl_v2/`)

| Module | Role |
|---|---|
| [`sensor_boundary.py`](vmfl_v2/sensor_boundary.py) | `RobotSensorBoundary` & `RealRobotSensorBoundary` — exposes only calibrated RGB-D (no `geom_ids`) and nominal URDF robot-only dynamics; blocks all scene ground truth with `PermissionError`. |
| [`libero_boundary.py`](vmfl_v2/libero_boundary.py) | `LiberoSensorBoundary` — drops the exact same zero-cheating stack onto official MuJoCo LIBERO (`OffScreenRenderEnv`, `camera_depths=True`, `JOINT_TORQUE` at 500 Hz, canonical Panda EE frame). |
| [`rgbd_affordance.py`](vmfl_v2/rgbd_affordance.py) | `RGBDAffordanceSynthesizer` — RANSAC tabletop plane recovery, geometric robot self-filtering from `q`, raw-depth obstacle extraction, and 6-DoF PCA grasp synthesis (`body_pinch`, `rim_grasp` with off-center bowl compensation, `handle_pull` with occlusion-invariant frontal ridge extraction, `top_grasp`, `flat_surface`). |
| [`universal_primitives.py`](vmfl_v2/universal_primitives.py) | `UniversalSE3Primitives` — 5 task-agnostic torque-controlled SE(3) primitives (`approach_and_grasp`, `constrained_slide` with 5 mm online manifold refinement, `guarded_transport_and_place`, `pivot_and_pour` with spout lever-arm kinematics, `release_and_clear`) guarded by real-time MIHC interrupts (`EVENT_JAM`, `EVENT_SLIP`, `EVENT_UNEXPECTED_CONTACT`, `EVENT_GRASP_MISS`). |
| [`vlm_reasoner.py`](vmfl_v2/vlm_reasoner.py) | Pluggable `VLMReasonerBackend` supporting Vertex AI Gemini, Gemini Developer API, offline local `Qwen2.5-VL-3B-Instruct` (MPS/Ollama), and deterministic `MockVLMBackend`, driven by a 100% object-agnostic `GENERIC_PHYSICAL_REASONER_PROMPT`. |
| [`closed_loop_agent.py`](vmfl_v2/closed_loop_agent.py) | `ClosedLoopPhysicalReasoner` — closed-loop visual + physical-interrupt execution engine with zero hardcoded task scripts. |

---

## Verified Results (Zero Training, Zero Ground Truth)

### 1. Official MuJoCo LIBERO Zero-Shot Proof (`LiberoSensorBoundary`, `agentview + wrist`)

Run directly on unmodified official LIBERO tasks with **0 LIBERO demonstrations** and **0 fine-tuning**, evaluated by official `env.check_success()`:

| Official LIBERO Task | Suite | Regime | Result (`check_success`) | Turns / Verified Telemetry |
|---|---|---|---|---|
| *Pick up the black bowl between the plate and the ramekin and place it on the plate* | `libero_spatial[0]` | Nominal | **PASS** | 3 turns, 0 interrupts, radial rim grasp (`19.0 mm`) + off-center bowl compensation |
| *Put the cream cheese in the bowl* | `libero_goal[6]` | Nominal | **PASS** | 3 turns, 0 interrupts, thin 19 mm object grasp (`42.1 mm` on `43 mm` box) |
| *Put the bowl on top of the cabinet* | `libero_goal[4]` | Nominal | **PASS** | 3 turns, 0 interrupts, high-elevation 3D Harmonic PDE clearance onto tall cabinet roof |
| *Put the cream cheese in the bowl* (`R1_CamBump`) | `libero_goal[6]` | **`R1_CamBump`** (`-15° yaw, +5° pitch, +7.1 cm`) | **PASS** | 3 turns, 0 interrupts, calibrated-mount camera knock (`42.1 mm`, `2.18 N` touchdown) |
| *Put the bowl on the plate* | `libero_goal[8]` | Nominal | **PASS** | 3 turns, 0 interrupts, dead-center bowl placement (`12.8 mm` rim pinch) |
| *Open the middle drawer of the cabinet* | `libero_goal[0]` | Nominal | **PASS** *(deterministic pose)* / Pull Verified | Frontal handle wrap (`22.1 mm`), silky **`14.5 / 15.0 cm` pull @ `6.1 N`** (0 interrupts; VLM boxed top drawer in closed-loop) |

> **Honest takeaway:** **5 full official `check_success = PASS` zero-shot runs** (including high-elevation cabinet-top placement and `-15° yaw` `R1_CamBump` perturbation) + a `14.5 cm @ 6.1 N` articulated cabinet drawer pull — all with **0 LIBERO demos**, **0 training**, and **0 ground-truth access**.

### 2. Unseen Kitchen & Physical Causal Recovery Suite (`SE3KitchenEnv`)

| Live Unseen Scenario | Result | Verified Physical Telemetry |
|---|---|---|
| **Unknown `+15°` Yaw Drawer + Block Placement** | **PASS** (`DONE`) | Opened unseen angled drawer `13.88 cm`, placed red block cleanly inside `[0.366, 0.130, 0.078]` |
| **Zero-Shot Bean Pouring** | **PASS** (`DONE`) | Spout lever-arm kinematics poured `8/12` beans into bowl; sensorless MIHC tracked live payload drop `4.51 N → 2.16 N` |
| **Jammed Drawer Physical Causal Recovery** | **Causal Recovery Verified** | Real `25.8 N` `EVENT_JAM` halted arm → VLM diagnosed obstruction from dual-view RGB, re-opened drawer, and extracted blocking red cube onto coaster `[0.339, -0.266, 0.024]` |
| **Randomized Unseen Layout (`seed=77`, `12.6°` yaw)** | **PASS** (`DONE`) | Upright placement of purple can onto dark coaster (`3.68 N` payload) |
| **Unseen Natural-Language Prompt (`seed=123`)** | **PASS** (`DONE`) | *"Take the green block out of the drawer and put it in the yellow bowl"* — 0 interrupts, dead-center placement |

### 3. Automated Regression Suite

- `vmfl_v2/tests/`: **8/8 passing** (sensor boundary security, RANSAC + PCA 6-DoF synthesis, angled drawer + pick/place + pour primitives, live `EVENT_JAM` causal recovery, 3D Harmonic PDE, RealSense deprojection, Online Broyden visual pullback).

---

## Demo Videos

- **Curated Repo Showcase:** [`assets/libero_6proof_showcase_reel.mp4`](assets/libero_6proof_showcase_reel.mp4) — **32s HD (`1280×640`) Official LIBERO (`agentview + wrist`) 6-Proof Highlight Reel** (6 full-res sequential chapters with titles + 5s 3×2 summary wall; rebuild anytime via [`vmfl_v2/build_libero_reel.py`](vmfl_v2/build_libero_reel.py)).
- **Local Scratch Recordings (`vmfl_v2/videos/`, gitignored):** Individual raw episode MP4s and cross-environment reels generated by `--record`.

---

## Quickstart & Reproduction

### 1. Run Unit & Physics Integration Tests (Zero API Keys Required)

```bash
.venv/bin/pytest vmfl_v2/tests/ -v
```

### 2. Run Any Natural-Language Task Zero-Shot on `SE3KitchenEnv` (with Dual-View MP4)

```bash
.venv/bin/python -m vmfl_v2.run_physical_reasoner \
  --task "Open the drawer, put the red block inside, and close it." \
  --drawer-yaw 15 \
  --backend auto \
  --record vmfl_v2/videos/demo_drawer.mp4
```

### 3. Run Any Official LIBERO Task Zero-Shot (with Dual-View MP4)

```bash
python -m vmfl_v2.run_libero_reasoner \
  --suite libero_spatial \
  --task-id 0 \
  --episode 0 \
  --regime R0_Nominal \
  --backend vertex \
  --record vmfl_v2/videos/libero_01_spatial_bowl_on_plate.mp4
```

> Supports `--backend vertex` (Vertex AI ADC / API key), `--backend gemini` (`GEMINI_API_KEY`), `--backend qwen` (offline local `Qwen2.5-VL-3B-Instruct` via MPS/Ollama), and `--backend mock` (deterministic CI).
