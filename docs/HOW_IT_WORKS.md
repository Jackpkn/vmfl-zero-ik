# How vmfl-zero-ik works

This document explains every part of the system in plain language: what problem each part solves, why it was built this way, what it actually computes step by step, and how sure we are that it works. Equations are in the [technical report](Kumar_2026_Zero_Training_Manipulation_VMFL_v2.pdf); this file avoids them.

All numbers below come from the code in `vmfl_v2/` or from recorded runs.

## The big picture

A robot arm has to answer four questions over and over:

1. **What should I do next?** (open the drawer, pick up the bowl, ...)
2. **Exactly where, in 3D, should my fingers go?**
3. **How do I get there without hitting anything?**
4. **Is something pushing back, stuck, or slipping?**

Robot-trained AI models (VLAs) answer all four with one neural network learned from thousands of demonstrations. This project splits them up:

| Question | Who answers it | Why |
|---|---|---|
| What next? | A general vision-language model (Gemini or Qwen) | It understands scenes and language without robot training |
| Where exactly? | Depth-camera geometry | Language models are bad at precise 3D numbers; geometry is exact |
| How to get there? | A smooth motion field + direct torque control | Fast, no inverse kinematics, gives way gently on contact |
| Is something wrong? | A force estimate from the motors themselves | No force sensor needed, reacts in milliseconds |

### One real example, turn by turn

Task: *"put the cream cheese in the bowl"* (Official LIBERO, `libero_goal[6]`).

- **Turn 0.** The language model looks at both camera images and replies: action `approach_and_grasp`, box around the cream cheese at image position `[600, 600, 680, 660]` (on a 0–1000 scale), grasp type `top_grasp`. Depth geometry turns that box into a 3D grasp point `(-0.026, 0.142, 0.912)` m and decides the fingers should close across the box's short side. The arm moves there and closes; the fingers stop at 42.1 mm on a 43 mm wide box, so the grasp is confirmed.
- **Turn 1.** The model sees the cream cheese held and replies: action `guarded_transport_and_place`, box around the bowl. Geometry finds the bowl's inside surface at `(-0.121, -0.002, 0.927)` m. The arm carries the box over, lowers it, feels 2.04 N of contact, and lets go.
- **Turn 2.** The model sees the cream cheese in the bowl and replies `DONE`. LIBERO's own checker confirms success.

The rest of this document explains each step in that loop.

---

## 1. The sensor boundary: making cheating impossible

**Problem.** In a simulator, code can read the exact position of every object. A controller that does this looks great in simulation and fails on a real robot, where nobody hands you object positions.

**What it does.** Every part of the system talks to the robot only through one object, `RobotSensorBoundary`. It hands out two things:
- camera images and depth (with the simulator's object labels removed)
- the robot's own joint angles, joint speeds, finger width, and its own body model

If any code asks for an object position, the simulator object, or the success checker, it gets a `PermissionError` and crashes.

**How sure are we.** This is enforced in code and covered by a test (`test_sensor_boundary_blocks_ground_truth_and_prompt_is_generic`). The LIBERO success checker is only called by the evaluation script after the episode ends, never by the controller.

---

## 2. The language model: deciding what to do next

**Why a general vision-language model and not a VLA.** A VLA outputs motor commands directly, but only after training on robot demonstrations for the target robot and tasks. A general vision-language model already understands "the bowl between the plate and the ramekin" or "the middle drawer", but it is unreliable at precise numbers. So it is only asked for decisions and rough pointing, never for coordinates or joint angles.

**What it receives each turn:**
- Two camera images: an overview and a second angle (in LIBERO, the main camera and the wrist camera). A light coordinate grid is drawn on the images so it can point accurately.
- The task in plain English.
- A direction guide, for example "world +Y moves image-left", so that when it says "pull along +Y" it means a real direction.
- The gripper position, how wide the fingers are open, and whether it is probably holding something (fingers between 4 mm and 72 mm apart).
- A factual history of what already happened, and the result of the last action, for example `EVENT_JAM, peak force 25.8 N, moved 3 cm of 15 cm`.

**What it returns:** one small JSON object with
- one of five actions: grasp, slide (for drawers), carry-and-place, pour, release
- a 2D box around the target in the image
- the grasp type: body, top, rim, handle, or flat surface (for placing)
- optionally a rough direction like `+y`, and limits like maximum force

The prompt never names specific objects or colours, so the same prompt works for any scene.

**How sure are we.** It works well for distinct objects. It fails when objects look identical: with three identical cabinet handles it sometimes boxes the top one instead of the middle one, and with two identical bowls it sometimes picks the wrong one. Each turn also costs 1 to 4 seconds of waiting for the model.

---

## 3. From a 2D box to an exact 3D grasp

**Problem.** The box says *which* pixels are the object. The arm needs a 3D point, a finger direction, and an opening width.

**Step by step:**

1. **Pixels to 3D points.** The depth camera gives a distance for every pixel. With the camera's known position and lens, each pixel inside the box becomes a 3D point in the robot's coordinates.
2. **Remove the robot's own arm.** The robot knows its joint angles, so it knows where each link is. Any point inside a sphere around a link (4 to 11 cm radius) is thrown away, so the arm is never mistaken for an object.
3. **Find the table.** Take up to 1,800 points from the image. 120 times, pick 3 random points, fit a plane through them, and count how many points lie within 8 mm of it. Only nearly flat planes are allowed. Keep the plane with the most support, then refit it using all its supporting points. Every height is now measured from this table, wherever it is. (The kitchen table is at 0 m; LIBERO's is at 0.90 m. Same code.)
4. **Separate the object.** Keep points more than 8 mm above the table. Start from the middle half of the box, which is most likely the object, and grow outward only through points that are close together (gaps under 3.2 cm, up to 14.5 cm from the start). This stops at the edge of the object and ignores neighbours that crept into the box.
5. **Find the object's shape.** Look at the object from above and find its longest and shortest directions. If one side is noticeably longer (at least 8%), the fingers close across the short side. The fingers open to the object's width plus 2.8 cm (between 4.2 and 8 cm).
6. **Choose the height.** For objects 44 mm or taller, grip 23 mm below the top. For thin objects, grip at half their height (at least 9 mm up), so the finger pads catch the sides instead of skimming the top.

**Special cases, still pure geometry:**

- **Wide bowls (rim grasp).** If the bowl is under 6.8 cm across, grip it whole. If it is wider than the gripper can open, grip the rim instead: pick the side of the rim facing the robot, take the median of the highest 12% of rim points (so one noisy pixel cannot move the grasp), step 5 mm inward onto the solid wall, and point the fingers outward from the centre. The system also records where the bowl's centre is relative to the fingers. When placing, it uses that offset so the bowl's centre, not the rim, lands on the target.
- **Cabinet handles.** Work out which way the handle sticks out by comparing it with the cabinet body around it (within 18 cm), then keep only the outermost 1.8 cm ridge, which is the bar itself. If there is solid material more than 3 cm above the handle (another drawer), switch from a top-down approach to an angled frontal one.

**Moving to the grasp.** The arm goes to a point 11 cm back from the grasp along the approach direction (and at least 12 cm above the table for top-down grasps), then moves in slowly. If it feels about 4.5 N of contact within 1.4 cm of the target, it stops there. It closes the fingers gradually. If the fingers close to under 2.8 mm, there was nothing between them: `EVENT_GRASP_MISS`.

**How sure are we.**
- In LIBERO, depth points were checked against the simulator's own ray casting: they agree to within 1 to 4 mm.
- The table fit found LIBERO's table at 0.902 m (true value 0.900 m).
- A test tilts the whole point cloud by 6° and lifts it 7 cm; the table fit still recovers the tilted table and its height to within 4 mm.
- Tests check that a cube grasp lands within 12 mm of the cube and an angled handle grasp within 15 mm of the handle.
- In LIBERO, the fingers closed to 42.1 mm on the 43 mm cream cheese box, and a rim grasp placed the bowl centred on the plate.

**Where it breaks.** It needs at least part of the object and table to be visible in depth. Shiny or transparent surfaces give bad depth. All of it assumes the object keeps its shape (see section 9).

---

## 4. Seeing obstacles

**What it does.** Points above the table are dropped into 2.2 cm columns on a grid seen from above. Neighbouring filled columns are grouped into one obstacle, and each group becomes a box, padded by 1.4 cm on the sides and 1.2 cm on top and extended down to the table so the arm cannot try to pass underneath. Boxes within 4.5 cm of the grasp target or the gripper are skipped, so the thing being grasped is not treated as something to avoid. Tall, thin boxes (like a glass divider) are tagged fragile and approached more softly.

**Where it breaks.** Boxes are a rough shape. A bowl becomes a box; an overhanging shelf becomes a solid block down to the table.

---

## 5. Moving around obstacles: the harmonic field

**Problem.** The arm needs a direction to move in at every moment that leads to the goal and never into an obstacle. The simple method, attract toward the goal and repel from obstacles, has a well-known flaw: behind a wall, attraction and repulsion can cancel out and the arm gets stuck. Path planners like RRT avoid that but produce jagged paths that need smoothing, plus inverse kinematics afterwards.

**The idea.** Imagine the goal as a heater and every obstacle as a block of ice, and let heat spread through the room until it settles. Walking toward "warmer" always leads to the heater and never traps you behind a block of ice, because a settled heat field cannot have a warm spot anywhere except at the heat source. That property is what "harmonic" means here.

**Step by step:**
1. The workspace is divided into a 12 × 14 × 9 grid, about 4 to 5 cm per cell (1,512 cells).
2. The goal cell is fixed at value 1. Obstacles and the workspace walls drain value away strongly, so values near them are close to 0.
3. One system of 1,512 linear equations is solved once at the start of each move.
4. Every control step, the arm looks up which direction the value increases fastest at its current position and moves that way, at up to 22 to 24 cm/s.
5. Within about 10 cm of the goal it blends into a straight line, and in the last 7.5 cm it adds a position correction so it actually arrives instead of hovering.

**Disclosure: a small learned part.** How strongly each obstacle drains value is computed by a tiny 3D neural network (21,435 parameters) trained for 22 epochs on 96 synthetic obstacle scenes to reproduce the hand-designed formula. It uses no robot demonstrations. If the weights file is missing, the code falls back to the formula itself. So "zero training" in this project means no task demonstrations and no LIBERO training, not "no learning anywhere".

**How sure are we.** The "no traps" property is a mathematical fact for the smooth version of this equation. The implementation is a coarse grid with soft obstacles, and I have not proven the property holds exactly there. In practice the arm routes over a tabletop divider and up onto a tall cabinet in the tests and in LIBERO. The final straight-line segment does not check obstacles, so collisions there are caught by the force guard instead (section 7).

---

## 6. Removing inverse kinematics: torque control

**Problem.** The usual pipeline asks "which seven joint angles put the hand exactly here?" (inverse kinematics) and then drives the joints there stiffly. That can fail near joint limits and awkward poses, has many or no answers for a 7-joint arm, and a stiff position controller pushes very hard if something is in the way.

**The idea.** Never ask that question. Every millisecond ask a smaller one: "which way should the hand move right now, and how should it turn?" Then turn that wish directly into motor torques.

**Step by step, every control step (1,000 times per second in the kitchen scene, 500 in LIBERO):**
1. Take the desired hand velocity from the motion field, and compare it with how fast the hand is actually moving.
2. Take the rotation still needed to reach the target orientation, limited to a smooth 1.8 rad/s.
3. Turn both into a "push" on the hand: a force for position and a twist for orientation. Near obstacles the push is softer in the direction toward the obstacle.
4. Convert that push into seven joint torques using the Jacobian, a table that says how much a small turn of each joint moves and turns the hand. This is a single matrix multiplication; nothing is solved iteratively.
5. Add the torque needed to hold the arm up against gravity, from the robot's own model.
6. The arm has seven joints but the hand only needs six numbers (position and orientation), so one direction of motion is spare. Use it to pull the elbow gently toward a comfortable pose and push joints away when they get within 0.22 rad (about 13°) of their limits, without affecting the hand.

**Why it helps.** There is nothing to fail to solve, joint limits are handled continuously, and because the arm is commanded in force rather than locked to positions, it gives way when it touches something instead of crushing it.

**How sure are we.** In LIBERO the arm held position with 0.0 mm drift at 500 Hz, and it performed all the grasps, carries, and drawer pulls above. This is standard operational-space control, which is well established in robotics. The catch is that it depends on an accurate robot model; on a real arm, model errors make tracking less precise.

---

## 7. Feeling force without a force sensor

**Problem.** To notice a jammed drawer, a dropped object, or touching the table, robots usually need a wrist force-torque sensor, which is expensive and fragile.

**The idea.** The robot knows how much torque it sends to each motor, and its model says how the arm should move under that torque. If the arm moves less than expected, something outside is pushing back. The size of that mismatch is the contact force.

**Step by step:**
1. Estimate joint speeds from the encoders and smooth them lightly.
2. Compute the arm's momentum (how much "motion" it carries) from its own model.
3. The textbook way next needs joint acceleration, which means differentiating noisy encoder readings twice and amplifying the noise enormously. Instead, look at the last 36 control steps through a smooth bell-shaped window. A standard trick (integration by parts) gives the external torque from momentum and applied torque alone, with no acceleration needed.
4. Convert the seven joint torques into one force at the hand, again using the Jacobian.
5. A second, shorter 12-step window catches sudden spikes.

**The four events it triggers:**

| Event | Triggered when |
|---|---|
| Jam | the force opposing the motion stays above the limit (22 N by default) for 22 steps in a row, or the arm makes almost no progress (under 3.5 mm per 200 steps) while pushing hard |
| Slip | the fingers suddenly close to under 2.8 mm, or the carried weight drops below 30% of what it was |
| Unexpected contact | a strong force opposing the motion while moving through free space, more than 3 cm from the goal |
| Touchdown | about 2 N of upward force while lowering an object (4.5 N while approaching a grasp), so things are set down gently |

On any event the arm holds still, softly, and reports exactly what happened to the language model.

**How sure are we.**
- On a deliberately blocked drawer, the force rose past the 22 N limit and the arm stopped, with a peak of 26.4 N (figure in the README). In a separate run it stopped at 25.8 N, the language model saw the blocking cube in the camera, opened the drawer, and removed it.
- While pouring, the estimated carried weight fell from 4.51 N to 2.16 N as the beans left.
- Honest caveat: in simulation the robot model matches the simulated robot exactly and there is no sensor noise, so the estimate is almost perfect at rest. On a real arm, friction and model errors add several newtons of error. A test with heavy added joint friction already showed false slip alarms on thin bowl rims.

---

## 8. Drawers at unknown angles

**Problem.** The language model only says a rough direction like "pull along +Y". If the drawer is actually rotated 15°, pulling straight along +Y fights the rails and can wedge the drawer or tear the handle out of the gripper.

**What it does.** While pulling, it compares where the hand actually went with where it was told to go. After 5 mm of movement, it gently rotates its pulling direction toward the direction the hand is actually sliding (the path of least resistance), and it yields sideways to any sideways force from the rails. It stays stiff along the pulling direction and soft sideways.

**How sure are we.** On a drawer rotated by an unknown 15°, the pulling direction converged from 15° off to 0.09° off within 2 cm, with sideways force staying under 0.7 N (figure in the README), and the drawer opened 13.88 cm.

---

## 9. What this system cannot do: soft objects

Every step above assumes objects keep their shape:

- **The grasp is planned from one depth snapshot.** A cloth or plastic bag changes shape the moment it is touched, so the shape the grasp was planned for no longer exists.
- **"Long side, short side" means nothing for a crumpled cloth.** There is no stable short side for the fingers, and no rim or handle.
- **Placement assumes the object is rigidly attached to the gripper.** The bowl's centre offset from section 3 is assumed never to change. A bag or towel sags and swings, so that offset keeps changing and placements land in the wrong place.
- **Force events assume rigid contact.** A jammed drawer gives a sharp rise in force. Pulling on cloth just stretches it, so force rises slowly with no clean jam or slip signature.
- **The five actions are rigid-body actions.** There is no fold, fling, or pinch-and-drag.

Directions I am exploring: re-observing the object's shape continuously instead of once, tracking many points on the material instead of a single rigid pose, and trying learned policies on cloth and soft bodies in simulation (for example MuJoCo's deformable support).

---

## 10. Honest scorecard

**Verified:**
- 5 passing runs on 4 distinct official LIBERO tasks (one task passed both normally and with the camera bumped), judged by LIBERO's own success checker, with no LIBERO demonstrations or fine-tuning.
- Unseen kitchen scenes: a drawer at an unknown angle, pouring, recovery from a real jam, random layouts, and an unseen multi-step instruction.
- 8 automated tests in `vmfl_v2/tests/`.

**Not proven:**
- Each LIBERO task was run once, so these are demonstrations, not success rates. Trained models report around 99% over many episodes on standard LIBERO.
- The camera-bump pass used updated camera calibration. A trained model that sees only raw pixels faced a harder version of that test, so the two are not directly comparable.
- Simulation only. Nothing has been tested on a physical robot.
- Only the Franka Panda arm.
- Targets that move mid-air are not handled: the language model runs between actions, not continuously.

**Claims to avoid:** "beats state-of-the-art", "works on any robot", "no learning at all" (see the disclosure in section 5), or "estimates full contact wrench" (it estimates force, not torque, at the hand).
