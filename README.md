# vmfl-zero-ik

Most robot policies need thousands of demonstrations for every new task, and break as soon as a camera gets bumped or a drawer jams.

`vmfl-zero-ik` controls a 7-DoF Franka Panda arm using only camera RGB-D images and joint encoders — no task training, no inverse kinematics, no wrist force sensor, and no simulator ground-truth shortcuts.

[Technical Report (PDF)](docs/Kumar_2026_Zero_Training_Manipulation_VMFL_v2.pdf) · [How it works (detailed)](docs/HOW_IT_WORKS.md) · [HD Video Reel (MP4)](https://github.com/Jackpkn/vmfl-zero-ik/raw/master/assets/libero_6proof_showcase_reel.mp4) · [LaTeX Source](docs/technical_report.tex)

![Official LIBERO zero-shot showcase](assets/libero_6proof_showcase.gif)

## At a glance

- **No inverse kinematics:** the desired hand motion is turned into 7 joint torques every millisecond using the arm's Jacobian, guided by a 3D harmonic field that steers around obstacles seen in the depth image.
- **No force sensor:** contact force is estimated at 500–1000 Hz by comparing the torques sent to the motors with how the arm actually moves, so the arm stops on jams and slips.
- **Small VLM interface:** the vision-language model only picks the next action and draws a 2D box; depth geometry computes the exact 3D grasp.
- **Result:** 4 distinct official LIBERO tasks passed (5 passing runs, one with the camera bumped) with zero LIBERO demonstrations. Rigid objects only for now; soft objects are the main open problem (see below).

For a step-by-step explanation of every part, why it was built that way, and how well it is verified, read [How it works (detailed)](docs/HOW_IT_WORKS.md).

## The problem this solves

In simulation, it is easy to cheat by reading exact object positions (`body_xpos`) or segmentation masks (`geom_ids`) from the physics engine. On the other hand, end-to-end policies trained purely on demonstrations struggle when the viewpoint shifts, an obstacle blocks the path, or a drawer gets stuck mid-motion.

This repo separates high-level semantics from geometry and physics, and puts a strict `RobotSensorBoundary` in front of the simulator. Any code in perception, planning, or control that tries to read ground-truth scene state raises a `PermissionError`. The stack only ever sees calibrated RGB-D frames and the arm's own joint angles.

## How it works, in plain words

The system splits the job into four parts. The language model decides *what* to do; plain geometry and physics decide *how* to move.

### 1. What the vision-language model sees and says

This uses a general vision-language model (Gemini on Vertex AI, the Gemini API, or a local Qwen2.5-VL), not a robot-trained VLA. It never outputs joint angles or 3D coordinates, because these models are bad at precise numbers.

Each turn it receives:
- two camera images (an overview and a second angle), with a light coordinate grid drawn on them so it can point accurately
- the task in plain English
- which image direction corresponds to which world direction (for example, "world +Y is image-left")
- the gripper position, how wide the fingers are open, and whether it is probably holding something
- a factual history of what already happened, and what the last action reported (for example, "drawer jammed at 25.8 N after 3 cm")

It answers with one small JSON decision: which of five actions to run (grasp, slide, carry-and-place, pour, release), a 2D box around the target in the image, the grasp type (rim, handle, body, top, flat surface), and an optional rough direction like "pull along +Y".

### 2. Turning a 2D box into an exact 3D grasp

The depth camera gives a distance for every pixel, so the pixels inside the box become a cloud of 3D points. Then:
- points that belong to the robot's own arm are removed, using the joint angles to know where the arm is
- the flat table is found by repeatedly fitting a plane to random points and keeping the one most points agree with, so object heights are measured from the table wherever it is
- the object's points are separated from the table and neighbours, and the system finds the object's long and short directions; the fingers close across the short side
- special cases: a bowl wider than the gripper is pinched at its rim, and a cabinet handle is gripped from the front when a drawer above it blocks a top-down approach

### 3. Moving around obstacles without a path planner

Obstacles are taken straight from the depth image as boxes. Imagine the goal as a hot spot and every obstacle as ice-cold, and let heat spread through the free space until it settles. Walking toward "warmer" always leads to the goal and never into a dead end behind an obstacle, which is the classic failure of simple attract-and-repel methods. The hand follows that direction smoothly, so there is no separate path to compute and smooth.

### 4. Removing inverse kinematics

The usual approach is to ask "which seven joint angles put the hand at this point?" (inverse kinematics), then drive the joints there. That can fail near joint limits or awkward poses, and a stiff position controller pushes hard if something is in the way.

This stack never asks that question. Every millisecond it asks: "which way should the hand move right now, and how should it turn?" The arm's Jacobian, a table describing how a small turn of each joint moves the hand, converts that desired push into seven motor torques. Gravity is compensated, and the arm's spare seventh joint is used to keep the elbow in a comfortable pose and away from its limits. Because the arm is commanded in force rather than locked positions, it gives way gently when it touches something.

### 5. Feeling force without a force sensor

The robot knows how much torque it sends to each motor, and from its own model (link masses and lengths) how the arm should move under that torque. If the arm moves less than expected, something external is pushing back. The size of that mismatch is the contact force.

The obvious way to measure this needs joint acceleration, which means differentiating noisy encoder readings twice. Instead, the observer averages the arm's momentum over a short sliding window (about 36 ms), which gives the same answer without amplifying the noise. The joint-level result is then converted into a force at the hand.

That single force signal triggers four safety events:
- **jam:** pushing force stays above a limit (22 N by default) or the arm stalls short of its target
- **slip:** the fingers suddenly close on nothing, or the carried weight drops below 30% of what it was
- **unexpected contact:** a hard bump while moving through free space
- **touchdown:** about 2 N of upward force while lowering an object, so it is set down gently

On any event the arm holds still compliantly and reports what happened to the language model, which looks at the cameras again and decides how to recover, for example opening a drawer to remove the object that jammed it.

Full equations and derivations are in the [Technical Report (PDF)](docs/Kumar_2026_Zero_Training_Manipulation_VMFL_v2.pdf).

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

### Soft and deformable objects (cloth, bags, cables)

The whole pipeline assumes objects keep their shape:
- **The grasp is planned from one depth snapshot.** A cloth or bag changes shape the moment it is touched, so the shape the grasp was planned for no longer exists.
- **"Long side, short side" means nothing for a crumpled cloth.** There is no stable short axis to close the fingers across, and no clear rim or handle.
- **Placement assumes the object is rigidly attached to the gripper.** When a bowl is grasped by its rim, the system records where the bowl's centre is relative to the fingers and assumes that offset never changes, so it can place the centre exactly on the target. A bag or towel sags and swings, so that offset keeps changing.
- **Force events are tuned for rigid contact.** A jam on a rigid drawer looks like a sharp rise in force. Pulling on cloth just stretches it, so force rises slowly with no clean jam or slip signature.
- **The five actions are rigid-body actions.** There is no fold, fling, or pinch-and-drag.

I am currently exploring how to handle these: re-observing the object's shape continuously instead of once, tracking points on the material instead of a single rigid pose, and trying learned policies on cloth and soft bodies in simulation (for example MuJoCo's deformable support).

### Other limits

- **Uncalibrated camera bumps:** 3D positions depend on knowing exactly where the camera is. If it moves without that being updated, grasps shift.
- **Targets that move mid-air:** the language model runs between actions, not continuously, so if the target is pushed while the arm is carrying something, it takes a follow-up turn to correct.
- **Identical-looking objects:** with three identical cabinet handles or two identical bowls, the model sometimes boxes the wrong one even when the physical grasp works.
- **Speed:** each turn waits 1 to 4 seconds for the language model, so a task takes 1.5 to 4 minutes.
- **Simulation only:** strong unmodelled joint friction makes the force estimate noisy, and nothing has been tested on a physical arm yet.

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
