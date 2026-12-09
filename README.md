# teleop-lab (`vmfl-zero-ik` & `kitchen_rs`)

A local robotics simulation project for controlling multi-arm household robots using only cameras, depth, and joint angles — no task-specific training, no inverse kinematics, no wrist force sensor, and no cheating by reading hidden object coordinates from the simulator.

You can give the robots a plain-English task (like making tea, folding a shirt on the bed, kneading dough, or driving over to an object on the floor), and they figure out what to do from live camera views.

[Studio Simulator Guide (`kitchen_rs`)](kitchen_rs/README.md) · [How It Works (Plain English)](docs/HOW_IT_WORKS.md) · [Roadmap](docs/ROADMAP.md) · [Technical Report (PDF)](docs/Kumar_2026_Zero_Training_Manipulation_VMFL_v2.pdf) · [LIBERO Video Reel (MP4)](https://github.com/Jackpkn/vmfl-zero-ik/raw/master/assets/libero_6proof_showcase_reel.mp4)

![Studio apartment multi-robot simulator](assets/studio_apartment_preview.png)

## Focused Project: `mem_robot` (Long-Horizon Visual Memory & Video-Prompted Robot Agent)

`mem_robot` adds long-horizon visual memory and real-video rule learning on top of the zero-training RGB-D + 1 kHz torque stack ([Roadmap](docs/ROADMAP.md)):

- **How it works:** Instead of training a neural policy or feeding hundreds of raw images every step, `mem_robot` turns live camera streams and real demonstration videos into timestamped contact-sheet filmstrips plus a compact memory ledger (observed events, object origins/counts, and sorting rules). When a short motion or distant clip looks unclear, the agent can call `inspect_memory_window` to zoom into that exact time window before moving.
- **Five MuJoCo memory benchmarks:**
  - `shell_game`: Track a hidden cyan block across 3–6 cup swaps and lift only the matching cup.
  - `drawer_put_away`: Remember which of three closed drawers each tabletop object originally came from, put all three back, and close every drawer.
  - `drawer_multihop`: Count how many times each object is used on a central pad across interleaved frames, then return only the target object to its original drawer.
  - `video_sorting`: Watch a short demonstration clip to infer a hidden sorting rule (color family or tall-vs-flat shape) and sort 5 objects—including 2 unseen objects—into the right bins.
  - `mobile_zones`: Patrol two separate stations (`station_a` and `station_b`), remember which item came from which drawer while completely blind to the other station, carry it back on a 2 m mobile base, and close the drawer.

### Quickstart (`mem_robot`)

Run all offline tests (no API key needed):

```bash
.venv/bin/pytest mem_robot/tests/ -v
```

Run the 5-task × 3-mode ablation benchmark (`no_memory`, `memory_subtask_only`, `memory_reason_then_act`) with resumable JSONL checkpoints, filmstrips, and MP4 replays:

```bash
# Offline deterministic verification (no API key needed)
.venv/bin/python -m mem_robot.eval.runner --task all --modes no_memory,memory_subtask_only,memory_reason_then_act --backend mock --seeds 1 --out-dir runs/mem_eval_mock

# Live VLM evaluation (Vertex AI Gemini, or swap --backend gemini|anthropic|openai|qwen)
.venv/bin/python -m mem_robot.eval.runner --task all --modes no_memory,memory_subtask_only,memory_reason_then_act --backend vertex --seeds 2 --out-dir runs/mem_eval_01 --resume
```

Inspect a real video clip (`.mp4`/`.mov`/`.webm` or image folder) directly:

```bash
.venv/bin/python -m mem_robot.devices.video_replay --video path/to/demo.mp4 --query "What sorting rule was shown, and where did each object start?" --backend vertex
```

## What is inside this repo

The repo has three connected parts:

1. **`mem_robot/` (Focused Python package — visual memory & benchmarks):**
   Timestamped keyframe compression, filmstrip compositor, episodic ledger, real video prompt loader, single-call ablatable VLM reasoner, typed MuJoCo/mobile workspace devices, 5 MuJoCo memory benchmarks, and the resumable evaluation harness.
2. **`kitchen_rs/` (Main simulator — Rust + Apple Metal + MuJoCo + NeDO):**
   A fast native studio apartment simulator built for Apple Silicon. It has **two robots** working together:
   - **Chef**: two 7-DoF Franka Panda arms at a kitchen counter (stove with knobs, boiling kettle, milk carafe, mug, fridge, microwave, sliding drawer, sink, kitchen towel, pastry dough, dish sponge).
   - **Valet**: a wheeled mobile robot with a lifting torso and two 7-DoF Panda arms that drives around the apartment to fold clothes on the bed, deliver tea to the bedside nightstand, and avoid objects sitting on the floor.
3. **`vmfl_v2/` (Original Python stack + LIBERO benchmark):**
   The single-arm zero-training manipulation stack evaluated on official MuJoCo LIBERO tasks, along with the technical report and tests.

## How it works, in simple words

Most robot AI systems try to train one giant neural network on thousands of human demos. Here, the work is split into simple pieces:

- **Vision-Language Model (Gemini, Claude, or OpenAI) picks the plan:** Every turn it sees live camera images with numbered yellow boxes (`[1]`, `[2]`, ...) and picks which action to run and which box to touch. It never has to guess exact millimeter numbers.
- **Depth cameras find exact 3D points:** The camera turns pixels inside the chosen box into 3D coordinates, removes the robots' own arms using their joint angles, and works out where to pinch, pour, or place.
- **Six live cameras cover the whole apartment:**
  - Kitchen top-down + Kitchen 3/4 view (vessels, knobs, towel, dough, coasters)
  - Bedroom top-down (bed shirt, blanket, pillows, nightstand coaster, lamp)
  - Two opposite low-angle floor cameras (detect movable floor objects and feed live obstacles into Valet's path planner)
  - Full room overview + wrist close-up cameras
- **Direct torque control (no inverse kinematics):** Instead of solving joint angles up front, the arm computes smooth motor torques at 500–1000 Hz using its Jacobian. Because it moves with force rather than stiff position locks, it gives way gently on contact.
- **Contact sensing without a force sensor:** Each arm compares the motor torque it sent with how the arm actually moved to detect jams, slips, bumps, and gentle touchdowns.
- **Real cloth and soft-body physics (NeDO):** Flat towels, bed clothes, elastic sponges, and plastic pastry dough are simulated with an embedded 113K-parameter Neural Deformable Optimizer (NeDO) + penetration-free cloth contact, running natively on Apple Accelerate.

For the step-by-step walkthrough of every module, read [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

## Quickstart (`kitchen_rs` — macOS Apple Silicon)

### Requirements
- macOS on Apple Silicon (tested on M4) with Xcode Command Line Tools
- Rust toolchain (`cargo`)
- MuJoCo C library (either installed in `.venv` via `pip install mujoco`, or point `MUJOCO_DIR` to your MuJoCo folder)

### 1. Build and run offline tests (no API key needed)

```bash
DEVELOPER_DIR=/Library/Developer/CommandLineTools cargo test --release --manifest-path kitchen_rs/Cargo.toml
DEVELOPER_DIR=/Library/Developer/CommandLineTools cargo build --release --manifest-path kitchen_rs/Cargo.toml
```

### 2. Run built-in demos (no API key needed)

Open the live 3D Metal window:

```bash
# Concurrent multi-robot demo: Valet folds the bed shirt while Chef brews milk tea,
# then Chef hands the mug off and Valet delivers it to the bedside nightstand
./kitchen_rs/target/release/kitchen_rs --demo-household

# Pure-vision cloth folding + dough kneading demo
./kitchen_rs/target/release/kitchen_rs --demo-fold

# Cooperative dual-arm tea-making demo
./kitchen_rs/target/release/kitchen_rs --demo-tea
```

Add `--headless` to run any demo without opening a window, or `--randomize` to shuffle kitchen placements.

### 3. Control the robots with plain English (Gemini / Claude / OpenAI)

Copy `.env.example` to `.env` and configure one backend (Vertex AI via `gcloud`, Gemini API key, Anthropic API key / `claude` CLI, or OpenAI API key):

```bash
cp .env.example .env
./kitchen_rs/target/release/kitchen_rs --backend gemini --model gemini-3.1-pro-preview
```

Then type any instruction at `StudioRobot>`, for example:
- `Have Valet fold the blue shirt on the bed concurrently while Chef folds the green linen kitchen towel and kneads the golden pastry dough mound.`
- `Drive Valet over to the mint-teal block on the living room floor, then move over to the coral box near the bed.`
- `Make hot milk tea with sugar and serve it on the bedside nightstand.`

Inside the window: drag to orbit, right-drag to pan, scroll to zoom, press `1`–`6` to switch camera presets, `H` for household demo, `T` for tea, `F` for fold, `R` to reset.

## What has been verified

### Multi-robot studio apartment (`kitchen_rs`)
- **Tests:** 15/15 Rust release tests passing (dual-arm kinematics, inter-arm repulsion, bimanual pouring, NeDO checkpoint parity, pure RGB-D cloth corner detection, floor obstacle A* avoidance, concurrent bed folding, and kitchen-to-nightstand delivery).
- **Speed on Apple M4:** ~141 FPS live `1280x820` Metal PBR, ~212 Hz NeDO 113K deformable physics, ~1,842 Hz 4-arm MuJoCo physics.
- **Pure-vision autonomous runs (headless Metal RGB-D):**
  - `--demo-fold`: folded the linen towel by 46% (`115 mm -> 62 mm`) and flattened pastry dough by 21% (`29.6 mm -> 23.4 mm`) purely from camera detections.
  - `--demo-household`: Valet folded the bed shirt (`-33%`) concurrently while Chef brewed 100% milk tea, then both handed off and delivered the mug onto the bedside coaster within **5 mm**.
- **Live VLM runs (`gemini-3.1-pro-preview` & `gemini-3-flash-preview`, zero hardcoded coordinates):**
  - `gemini-3.1-pro-preview` completed a 3-part concurrent deformable task in 4 turns: Valet folded the bed shirt (`180 mm -> 119 mm`), Chef folded the kitchen towel (`115 mm -> 75 mm`), and Chef kneaded the pastry dough (`29.6 mm -> 23.0 mm`).
  - `gemini-3-flash-preview` navigated Valet cleanly between both floor objects detected by the opposing floor cameras in 3 turns.

### Single-arm LIBERO zero-shot benchmark (`vmfl_v2`)

![Official LIBERO zero-shot showcase](assets/libero_6proof_showcase.gif)

Evaluated directly with official `env.check_success()` through `LiberoSensorBoundary` (zero LIBERO demos, zero fine-tuning):

| Task | Result | Notes |
|---|---|---|
| `libero_spatial[0]` — pick black bowl, place on plate | PASS | 3 turns, 0 interrupts |
| `libero_goal[6]` — put cream cheese in bowl | PASS | 3 turns, 0 interrupts |
| `libero_goal[4]` — put bowl on top of cabinet | PASS | 3 turns, clears tall cabinet |
| `libero_goal[6]` (`R1_CamBump`, -15 deg calibrated bump) | PASS | 3 turns, 0 interrupts |
| `libero_goal[8]` — put bowl on plate | PASS | 3 turns, 0 interrupts |
| `libero_goal[0]` — open middle drawer | Partial | Pulled 14.5 cm at 6.1 N, VLM boxed top handle |
| `libero_object[0]` — put alphabet soup in basket | FAIL | Placed on basket rim after slip recovery |
| `libero_spatial[0]` (`R4_MidShift`, mid-carry slide) | FAIL | No continuous 30 Hz target tracking |

Run the Python test suite (offline, no API key needed):

```bash
.venv/bin/pytest vmfl_v2/tests/ -v
```

## Honest limits (what still needs work)

- **Simulation only:** nothing here has been run on physical Franka hardware yet. Real joint friction and sensor noise will make sensorless force estimation noisier than in sim.
- **Floor pickup is not wired yet:** Valet detects floor objects with the dual floor cameras, avoids them with A*, and can drive right up to them, but cannot squat down to pick items off the floor yet.
- **Dense tabletop scenes still challenge smaller VLMs:** `gemini-3-flash-preview` is fast, while `gemini-3.1-pro-preview` is noticeably more reliable at picking small nearby badges (like the pastry dough beside the stove).
- **Turn-based VLM loop:** the language model runs between actions (a few seconds per turn), so objects moved suddenly mid-carry need a follow-up turn to correct.
- **Cloth manipulation starts from flat or lightly creased garments:** heavily tangled piles of laundry are not solved yet.

## Repo layout

```text
mem_robot/                  # Long-horizon visual memory, video prompting & ablation eval
  memory/                   # Keyframe buffer, contact-sheet filmstrips, episodic store, video loader
  reasoner/                 # Multi-image VLM clients, prompts, single-call MemoryReasoner
  devices/                  # Typed zero-cheat tabletop & mobile MuJoCo devices + video_replay CLI
  benchmarks/               # shell_game, drawer_put_away, drawer_multihop, video_sorting, mobile_zones
  eval/                     # Resumable JSONL evaluation runner, MP4 replay & Markdown reporter
kitchen_rs/                 # Native Rust + Apple Metal multi-robot studio simulator
  src/scene/                # Apartment, kitchen appliances, sculpted .obj meshes, robots
  src/physics/              # C MuJoCo shim & 4-arm + mobile-base proprioception
  src/deformable/           # Embedded 113K NeDO solver (Apple Accelerate) + DAT cloth contact
  src/perception/           # Calibrated RGB-D projection, SoM, cloth & dual-floor vision
  src/control/              # 500 Hz torque control, bimanual skills, Valet A* navigation
  src/render/               # Apple Metal PBR renderer, shadows, glass, steam & overlays
  src/agent/                # VLM client (Gemini/Vertex/Claude/OpenAI), closed loop & demos
  src/dataset/              # LeRobot-compatible multi-camera episode recorder
vmfl_v2/                    # Original Python zero-IK stack & official LIBERO benchmark
docs/                       # Plain-English walkthrough & technical report (PDF + LaTeX)
assets/                     # Preview screenshots, charts & LIBERO showcase clips
```
