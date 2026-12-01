# vmfl-zero-ik

Most robot policies need thousands of demonstrations for every new task, and break as soon as a camera gets bumped or a drawer jams.

`vmfl-zero-ik` controls a 7-DoF Franka Panda arm using only camera RGB-D images and joint encoders — no task training, no inverse kinematics, no wrist force sensor, and no simulator ground-truth shortcuts.

[Technical Report (PDF)](docs/Kumar_2026_Zero_Training_Manipulation_VMFL_v2.pdf) · [HD Video Reel (MP4)](https://github.com/Jackpkn/vmfl-zero-ik/raw/master/assets/libero_6proof_showcase_reel.mp4) · [LaTeX Source](docs/technical_report.tex)

![Official LIBERO zero-shot showcase](assets/libero_6proof_showcase.gif)

## The problem this solves

In simulation, it is easy to cheat by reading exact object positions (`body_xpos`) or segmentation masks (`geom_ids`) from the physics engine. On the other hand, end-to-end policies trained purely on demonstrations struggle when the viewpoint shifts, an obstacle blocks the path, or a drawer gets stuck mid-motion.

This repo separates high-level semantics from geometry and physics, and puts a strict `RobotSensorBoundary` in front of the simulator. Any code in perception, planning, or control that tries to read ground-truth scene state raises a `PermissionError`. The stack only ever sees calibrated RGB-D frames and the arm's own joint angles.

## How it works

1. **See and decide (VLM):** A vision-language model (Vertex Gemini, Gemini API, or local Qwen2.5-VL) looks at two camera views and outputs one action at a time plus a 2D bounding box around the target object.
2. **Compute the 3D grasp (Depth geometry):** Raw depth inside that 2D box is deprojected into 3D. The arm filters out its own links using joint angles, fits the tabletop plane with RANSAC, and uses PCA to pick the finger angle and grasp point (including rim grasps for wide bowls and frontal grasps for cabinet handles).
3. **Move around obstacles (Harmonic motion field):** A 3D harmonic field routes the end-effector smoothly over dividers and cabinets without getting stuck in local minima, mapping velocities directly to 7-DoF motor torques (no IK solver).
4. **Feel jams and slips without a force sensor:** A 500–1000 Hz momentum observer estimates contact forces from joint angles and applied torques alone. If a drawer jams or an object slips, the arm stops compliantly and reports the event back to the VLM so it can diagnose and recover.

All equations, assumptions, and derivations are in the [Technical Report (PDF)](docs/Kumar_2026_Zero_Training_Manipulation_VMFL_v2.pdf).

## Results

### Official MuJoCo LIBERO (zero LIBERO demos, zero fine-tuning)

Evaluated directly with official `env.check_success()` through `LiberoSensorBoundary`:

| Task | Result | Notes |
|---|---|---|
| `libero_spatial[0]` — pick black bowl between plate & ramekin, place on plate | PASS | 3 turns, 0 interrupts |
| `libero_goal[6]` — put cream cheese in bowl | PASS | 3 turns, 0 interrupts |
| `libero_goal[4]` — put bowl on top of cabinet | PASS | 3 turns, clears tall cabinet |
| `libero_goal[6]` (`R1_CamBump`, -15 deg yaw knock, calibrated mount) | PASS | 3 turns, 0 interrupts |
| `libero_goal[8]` — put bowl on plate | PASS | 3 turns, 0 interrupts |
| `libero_goal[0]` — open middle drawer of cabinet | Partial | Pulled 14.5 cm at 6.1 N, but VLM boxed the top handle |
| `libero_object[0]` — put alphabet soup in basket | FAIL | Placed on basket rim after slip recovery |
| `libero_spatial[0]` (`R4_MidShift`, +8.9 cm mid-carry plate slide) | FAIL | Landed at pre-shift location (no continuous 30 Hz tracking) |

![Official LIBERO benchmark breakdown](assets/fig_libero_benchmark.png)

### Unseen tabletop scenarios & force-interrupt tests (`SE3KitchenEnv`)

- **Unknown +15 deg angled drawer + placement:** Opens the angled drawer 13.88 cm without knowing its angle beforehand and places the block inside.
- **Jammed drawer recovery:** Hits a hidden blocking cube at 25.8 N, halts immediately, opens the drawer, removes the blocking cube, and clears the jam.
- **Pouring:** Compensates for the spout offset during a 106 deg tilt while tracking the payload weight drop (4.51 N to 2.16 N) without a force sensor.
- **Unseen prompts & random layouts:** Tested on randomized layouts (`seed=77`, `seed=123`) and an unseen multi-step prompt (*"Take the green block out of the drawer and put it in the yellow bowl"*).
- **Automated tests:** `vmfl_v2/tests/` passes 8/8 tests.

![1 kHz sensorless force interrupt and online manifold discovery](assets/fig_physics_telemetry.png)

## What doesn't work yet

- **Uncalibrated camera knocks:** Depth deprojection assumes known camera calibration. If a camera moves without updated extrinsics, 3D points shift until continuous visual servoing is wired into transport.
- **Moving targets mid-flight:** The VLM runs between actions, not at 30 Hz during motion, so targets pushed while the arm is mid-air require a follow-up turn.
- **Visually identical objects:** On scenes with three identical stacked cabinet handles or duplicate black bowls, fast VLMs occasionally box the wrong sibling even when the physical grasp succeeds.
- **Real hardware & heavy friction:** Extreme unmodeled joint stiction inflates sensorless force residuals on thin bowl rims, and the stack has not yet been tested on a physical Franka Panda arm.

## Repository layout

```text
vmfl_v2/
  sensor_boundary.py        # Strict RobotSensorBoundary (blocks ground-truth state)
  libero_boundary.py        # Zero-cheating adapter for Official MuJoCo LIBERO
  rgbd_affordance.py        # RANSAC plane fit, obstacle clustering, 3D PCA grasps
  se3_field_net.py          # 3D harmonic PDE, zero-IK torque control, momentum observer
  universal_primitives.py   # 5 force-guarded SE(3) primitives
  vlm_reasoner.py           # Pluggable VLM backends (Vertex, Gemini API, local Qwen, mock)
  closed_loop_agent.py      # Closed-loop perception + interrupt recovery loop
  tests/                    # 8 unit and physics integration tests
docs/
  Kumar_2026_Zero_Training_Manipulation_VMFL_v2.pdf
  technical_report.tex
```

## Quickstart

Run the offline unit and physics tests (no API key needed):

```bash
.venv/bin/pytest vmfl_v2/tests/ -v
```

Run an unseen tabletop task with dual-view MP4 recording:

```bash
.venv/bin/python -m vmfl_v2.run_live_reasoner \
  --task "Open the drawer, put the red block inside, and close it." \
  --drawer-yaw 15 \
  --backend auto \
  --record vmfl_v2/videos/demo_drawer.mp4
```

Run an Official LIBERO task zero-shot:

```bash
python -m vmfl_v2.run_libero_reasoner \
  --suite libero_spatial \
  --task-id 0 \
  --episode 0 \
  --backend vertex \
  --record vmfl_v2/videos/libero_spatial_0.mp4
```

Backends: `--backend vertex`, `--backend gemini`, `--backend qwen` (local Qwen2.5-VL-3B), or `--backend mock`.
