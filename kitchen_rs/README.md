# `kitchen_rs` — Studio Apartment Multi-Robot Simulator

A standalone native Rust + Apple Metal simulator where two bimanual robots share a studio apartment and see everything through live RGB-D cameras.

## Who is in the apartment

- **Chef (Kitchen Counter):** Two fixed 7-DoF Franka Panda arms (`left_` and `right_`) working together at a 1.48 m kitchen counter with an induction stove, rotating knobs, sculpted gooseneck kettle, milk carafe, porcelain mug, fridge, microwave, sliding tea drawer, sink, linen kitchen towel, golden pastry dough, and dish sponge.
- **Valet (Mobile Assistant):** A 4-DoF omni-wheel base (`x`, `y`, `yaw`, telescoping `lift`) carrying two mobile 7-DoF Panda arms (`mob_left_` and `mob_right_`). It navigates the hardwood studio floor using 2D A*, folds clothes on the bed concurrently while Chef cooks, carries hot tea across the apartment to the bedside nightstand, and routes around objects on the floor.

## How vision works (no simulator cheating)

Every perception turn captures **6 calibrated Metal RGB-D cameras**:

1. `overhead_cam` (`camera: "kitchen"`) — top-down kitchen view with numbered `[id]` boxes, 3D sizes, and raw pixel `mean_rgb`.
2. `front_cam` — 3/4 kitchen close-up showing heights, burner glow, steam, and the dough mound.
3. `bedroom_overhead_cam` (`camera: "bedroom"`) — straight top-down view of the bed, clothes, nightstand coaster, and lamp.
4. `floor_cam_corridor` + `floor_cam_kitchen` (`camera: "floor"`) — two opposite low-angle floor cameras fused together to spot movable objects on the floor and feed live obstacle circles into Valet's A* path planner.
5. `room_cam` (plus active wrist cameras when holding an item) — wide apartment overview.

Thin flat items like cloths (`kitchen_towel`, `bed_shirt`, `bed_blanket`) and coasters (`kitchen_serve_coaster`, `nightstand_coaster`) are segmented using shadow-invariant color contrast against the supporting surface, and cloth pinching binds purely by physical fingertip proximity (`prefer_body: None`).

## Build & test

```bash
# Run all 15 Rust unit and physics tests (offline, no API key needed)
DEVELOPER_DIR=/Library/Developer/CommandLineTools cargo test --release --manifest-path kitchen_rs/Cargo.toml

# Build optimized release binary
DEVELOPER_DIR=/Library/Developer/CommandLineTools cargo build --release --manifest-path kitchen_rs/Cargo.toml
```

If MuJoCo is not inside `.venv/lib/python3.12/site-packages/mujoco`, set `MUJOCO_DIR=/path/to/mujoco` before building.

## Common commands

```bash
# 1. Interactive 3D Metal window + live Gemini 3.1 Pro control
./kitchen_rs/target/release/kitchen_rs --backend gemini --model gemini-3.1-pro-preview

# 2. Faster Gemini 3 Flash default
./kitchen_rs/target/release/kitchen_rs --backend gemini

# 3. Built-in autonomous demos (no API key needed; add --headless to run without GUI)
./kitchen_rs/target/release/kitchen_rs --demo-household
./kitchen_rs/target/release/kitchen_rs --demo-fold
./kitchen_rs/target/release/kitchen_rs --demo-tea

# 4. Run a single natural-language task headless
./kitchen_rs/target/release/kitchen_rs --backend gemini --model gemini-3.1-pro-preview --headless \
  --task "Have Valet fold the blue shirt on the bed concurrently while Chef folds the green kitchen towel."

# 5. Dump all 5 annotated live RGB-D camera views to inspect Set-of-Mark boxes
./kitchen_rs/target/release/kitchen_rs --render-cameras /tmp/studio_cams

# 6. Record LeRobot-format multi-camera episodes on randomized layouts
./kitchen_rs/target/release/kitchen_rs --demo-fold --headless --randomize --seed 42 --record-dir ./episodes

# 7. Run local M4 speed benchmark (MuJoCo Hz, NeDO 113K Hz, RGB-D FPS, Metal PBR FPS)
./kitchen_rs/target/release/kitchen_rs --benchmark
```

Supported VLM backends (`--backend`): `auto`, `gemini`, `vertex`, `anthropic`, `claude-cli`, `openai`.

## Window controls & console shortcuts

- **Mouse:** Left-drag = orbit, Right-drag = pan, Scroll = zoom
- **Keys:** `1`–`6` = camera presets, `H` = household demo, `T` = tea demo, `F` = cloth fold & dough demo, `R` = reset
- **Console (`StudioRobot>`):** `/household`, `/tea`, `/fold`, `/reset`, `/randomize`, `/quit`, or type any plain-English room instruction.

## Source layout

```text
kitchen_rs/
  assets/nedo_2026_12_05.bin   # Embedded pretrained 113K NeDO neural optimizer weights
  csrc/mujoco_shim.c           # Thin C wrapper around MuJoCo for 4 arms + mobile base
  src/
    scene/                     # MJCF builders, apartment layout, procedural .obj meshes, thermodynamics
    physics/                   # Rust FFI to MuJoCo + robot-only proprioception types
    deformable/                # NeDO 113K forward pass (Apple Accelerate), cloth/tet energies, DAT contact
    perception/                # Pinhole unprojection, 3D/flat SoM, cloth vision, dual floor-camera vision
    control/                   # 500 Hz OSC torque control, force observer, bimanual skills, Valet & A*
    render/                    # wgpu/Metal PBR pipelines, shadow maps, procedural textures, orbit camera
    agent/                     # Multi-provider VLM client, closed-loop execution, autonomous demos
    dataset/                   # LeRobot episode recorder
    app.rs / main.rs           # Live Metal window loop, CLI flags, benchmark & 15 tests
```
