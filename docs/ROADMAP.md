# Future Directions & Parked Ideas

We are currently focusing end-to-end on **one core problem**: **Long-Horizon Visual Memory & Video-Prompted Robot Manipulation** (zero action-token training, no H100 required).

The two ideas below are intentionally parked for later so we don't split focus. Both build directly on the engine and benchmarks already in this repo.

---

## Parked Option 2: Safe 1 kHz Physics & Force Kernel for Coding Agents

**The problem:** Coding agents (like Kinex, Claude Code, or Codex) can write Python control scripts on the fly, but raw Python loops run slowly (10–30 Hz) and send stiff position/IK targets. One bad coordinate or unexpected snag damages hardware or stalls the task.

**What to build later:**
- Expose our Rust/Python 500–1000 Hz zero-IK compliant torque controller, sensorless momentum-observer force/jam/slip guards, and 3D collision avoidance as a clean, typed **Device / MCP / Python runtime** (`arm`, `gripper`, `mobile_base`, `rgbd_cam`, `force_guard`).
- Keep the exact same device interface for both fast local simulation and real hardware (ROS 2 / SO-101 / LeRobot / Franka).
- Let any coding agent write high-level Python/code in user space while the 1 kHz kernel underneath enforces compliance, collision clearance, and contact stops.

**Why it is useful:** Infrastructure layer for builders and robotics teams running coding agents on physical arms without writing low-level torque control from scratch.

---

## Parked Option 3: Local Sim-to-Real Verification Harness ("Playwright for Robot Policies")

**The problem:** Teams testing VLAs or agent harnesses spend hours fighting heavy GPU simulators and still miss real-world failure modes (camera drift, mass/friction mismatch, occluded clutter, contact jams) until hardware breaks.

**What to build later:**
- Package the fast native Metal + NeDO simulator and our `sim2real/` stress-test framework into a standalone CLI and Python test runner.
- Let any user plug in their own policy, VLA, or coding agent and run randomized stress suites (camera shift, unknown object masses, slippery surfaces, unexpected jams, deformable cloth) locally on a laptop in minutes.
- Output an automated pass/fail scorecard, force/contact metrics, and replay videos suitable for CI.

**Why it is useful:** Fast, reproducible local regression testing before deploying policies to physical robots.
