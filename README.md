# Zero-Training Closed-Loop Manipulation (`vmfl_v2`)

**📄 [Read the Full Technical Report (PDF)](docs/Kumar_2026_Zero_Training_Manipulation_VMFL_v2.pdf)** &nbsp;|&nbsp; **📝 [LaTeX Source](docs/technical_report.tex)** &nbsp;|&nbsp; **▶ [32s HD 6-Proof Video (MP4)](https://github.com/Jackpkn/vmfl-zero-ik/raw/master/assets/libero_6proof_showcase_reel.mp4)**

**A hardware-equivalent, zero-IK, zero-demonstration robotic manipulation stack** combining a pluggable VLM semantic planner, metric RGB-D PCA 6-DoF affordance synthesis, 3D Harmonic PDE obstacle-free motion fields, and a 500–1000 Hz sensorless Generalized-Momentum Interaction Force Observer (**MIHC**).

**Zero policy training. Zero LIBERO demonstrations. Zero simulator ground-truth access.** Every run consumes strictly calibrated RGB-D pixels + robot-only joint encoders (`q`, `qdot`, jaw width) behind a strict `RobotSensorBoundary` that blocks `sim`, `data`, `body_xpos`, and `geom_ids` with `PermissionError`.

---

## 6-Proof Official MuJoCo LIBERO Showcase (`agentview + wrist`)

![6-Proof Official LIBERO Zero-Shot Showcase](assets/libero_6proof_showcase.gif)

> **▶ [Download Full 1280×640 HD MP4 (`assets/libero_6proof_showcase_reel.mp4`, 32s, 4.8 MB)](https://github.com/Jackpkn/vmfl-zero-ik/raw/master/assets/libero_6proof_showcase_reel.mp4)** — 6 full-resolution sequential Official LIBERO (`agentview + wrist`) chapters + 5s 3×2 summary wall at the end. Rebuild anytime with `python vmfl_v2/build_libero_reel.py`.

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

## Mathematical Formulation

> **Full Technical Report:** [**`Kumar_2026_Zero_Training_Manipulation_VMFL_v2.pdf`**](docs/Kumar_2026_Zero_Training_Manipulation_VMFL_v2.pdf) ([LaTeX source](docs/technical_report.tex)) — covers full derivations, explicit modeling assumptions, Algorithm 1, five real geometric failure modes diagnosed & solved, 300 DPI benchmark & 1 kHz MIHC telemetry figures, and honest limitations.

All equations below correspond directly to the live implementation in [`vmfl_v2/se3_field_net.py`](vmfl_v2/se3_field_net.py), [`vmfl_v2/rgbd_affordance.py`](vmfl_v2/rgbd_affordance.py), and [`vmfl_v2/universal_primitives.py`](vmfl_v2/universal_primitives.py).

### 1. Screened-Poisson 3D Harmonic Motion Field (`SE3HarmonicPDE3D`)

Given raw-depth obstacle boundaries and a target pose $\mathbf{x}_g$, we solve the 3D elliptic screened-Poisson PDE over the free workspace $\Omega \subset \mathbb{R}^3$:

$$
\rho(\mathbf{x})\,u(\mathbf{x}) - \nabla \cdot \bigl(\Sigma(\mathbf{x})\,\nabla u(\mathbf{x})\bigr) = 0, \qquad \mathbf{x} \in \Omega \setminus \partial\Omega_{\mathrm{obs}}
$$

with Dirichlet boundary conditions $u(\mathbf{x}_g) = 1$ at the goal and $u(\mathbf{x}) = 0$ on obstacles. By the strong maximum principle, $u$ has no spurious interior local minima, yielding a smooth obstacle-free reference velocity field:

$$
\mathbf{v}_{\mathrm{des}}(\mathbf{x}) = -v_{\max}\,\frac{\nabla \log u(\mathbf{x})}{\lVert \nabla \log u(\mathbf{x}) \rVert_2 + \varepsilon}
$$

### 2. Zero-IK Operational-Space $\mathrm{SE}(3)$ Torque Control (`SE3RiemannianController`)

Orientation tracking uses the exact world-frame logarithmic error on $\mathrm{SO}(3)$ between desired and current end-effector rotations:

$$
R_{\mathrm{err}} = R_{\mathrm{des}} R^{\top}, \qquad \theta = \arccos\!\left(\frac{\mathrm{tr}(R_{\mathrm{err}}) - 1}{2}\right), \qquad \mathbf{e}_R = \frac{\theta}{2\sin\theta}\bigl(R_{\mathrm{err}} - R_{\mathrm{err}}^{\top}\bigr)^{\vee}
$$

Commanded 7-DoF joint torques are mapped directly from task space without inverse kinematics, using dynamically consistent nullspace projection $\mathbf{N}(\mathbf{q})$:

$$
\boldsymbol{\tau} = \mathbf{h}(\mathbf{q}, \dot{\mathbf{q}}) + J_p^{\top}\!\Bigl(K_{\mathrm{spd}}(\mathbf{v}_{\mathrm{des}} - J_p\dot{\mathbf{q}}) + \mathbf{f}_{\mathrm{corr}} + \mathbf{f}_{\mathrm{comp}}\Bigr) + J_r^{\top}\!\Bigl(k_R \mathbf{e}_R + k_d(\boldsymbol{\omega}_{\mathrm{ff}} - J_r\dot{\mathbf{q}})\Bigr) + \mathbf{N}(\mathbf{q})\,\boldsymbol{\tau}_{\mathrm{null}}
$$

$$
\mathbf{N}(\mathbf{q}) = I_7 - J^{\top}\bar{J}^{\top}, \qquad \bar{J} = M^{-1}J^{\top}\bigl(J M^{-1} J^{\top} + \lambda I_6\bigr)^{-1}, \qquad J = \bigl[J_p^{\top},\, J_r^{\top}\bigr]^{\top}
$$

### 3. Sensorless Weak-Form Generalized-Momentum Force Observer (`SE3WeakFormObserver` / MIHC)

Starting from rigid-body momentum $\mathbf{p} = M(\mathbf{q})\dot{\mathbf{q}}$ and dynamics $\dot{\mathbf{p}} = \boldsymbol{\tau} - \mathbf{h}(\mathbf{q}, \dot{\mathbf{q}}) + \boldsymbol{\tau}_{\mathrm{ext}}$, multiplying by a compactly supported Hann test function $\phi(t) = \sin^2(\pi t / T)$ with $\phi(0) = \phi(T) = 0$ and integrating by parts **completely eliminates noisy numerical acceleration $\ddot{\mathbf{q}}$**:

$$
\hat{\boldsymbol{\tau}}_{\mathrm{ext}} = -\frac{1}{\int_0^T \phi(t)\,dt}\left[\int_0^T \dot{\phi}(t)\,\mathbf{p}(t)\,dt + \int_0^T \phi(t)\,\bigl(\boldsymbol{\tau}(t) - \mathbf{h}(\mathbf{q}(t), \dot{\mathbf{q}}(t))\bigr)\,dt\right]
$$

$$
\hat{\mathbf{f}}_{\mathrm{ext}} = \bigl(J_p J_p^{\top} + \epsilon I_3\bigr)^{-1} J_p\,\hat{\boldsymbol{\tau}}_{\mathrm{ext}}
$$

Dual windows (sustained vs. fast impact window) separate steady payload / jam forces (`EVENT_JAM`, touchdown) from sharp transient drops (`EVENT_SLIP`) without a wrist F/T sensor.

### 4. Online Articulated Constraint-Manifold Axis Discovery (`OnlineConstraintManifoldEstimator`)

When pulling an articulated drawer or door along an unknown rail direction $\hat{\mathbf{d}} \in S^1$, the observer decomposes external force into axial and lateral components, yielding compliantly while updating $\hat{\mathbf{d}}$ online from the motion chord and lateral constraint force:

$$
\mathbf{f}_{\parallel} = (\hat{\mathbf{f}}_{\mathrm{ext}} \cdot \hat{\mathbf{d}})\,\hat{\mathbf{d}}, \qquad \mathbf{f}_{\perp} = \hat{\mathbf{f}}_{\mathrm{ext}} - \mathbf{f}_{\parallel}, \qquad \mathbf{v}_{\mathrm{des}} = v_{\mathrm{pull}}\,\hat{\mathbf{d}} + \alpha_{\mathrm{lat}}\,\mathbf{f}_{\perp}
$$

$$
\hat{\mathbf{d}} \leftarrow \frac{\hat{\mathbf{d}} + \eta_{\mathrm{chord}}\,\frac{\Delta\mathbf{x}_{xy}}{\lVert \Delta\mathbf{x}_{xy} \rVert_2} + \eta_f\,\Delta t\,\mathbf{f}_{\perp}}{\left\lVert \hat{\mathbf{d}} + \eta_{\mathrm{chord}}\,\frac{\Delta\mathbf{x}_{xy}}{\lVert \Delta\mathbf{x}_{xy} \rVert_2} + \eta_f\,\Delta t\,\mathbf{f}_{\perp} \right\rVert_2}
$$

### 5. Off-Center Rim Compensation & Spout Lever-Arm Kinematics

For radial wide-vessel rim grasps and pitcher pouring at tilt $\theta(t)$, rigid-body lever-arm offsets keep the object center or spout tip locked over the target throughout rotation:

$$
\mathbf{p}_{\mathrm{ee,place}} = \mathbf{p}_{\mathrm{target}} - R_{\mathrm{carry}}\,\mathbf{r}_{\mathrm{center}}^{\mathrm{local}}, \qquad \mathbf{p}_{\mathrm{wrist}}(t) = \mathbf{p}_{\mathrm{pour}} - R(\theta(t))\,\mathbf{r}_{\mathrm{spout}}^{\mathrm{local}}
$$

---

## Verified Results (Zero Training, Zero Ground Truth)

### Benchmark & Live 1 kHz Physics Telemetry Figures

![Official LIBERO Benchmark Breakdown](assets/fig_libero_benchmark.png)

![Live 1 kHz MIHC Force Interrupt and Online Manifold Convergence](assets/fig_physics_telemetry.png)

> Regenerate both `300 DPI` figures directly from live 1 kHz MuJoCo physics & saved LIBERO logs via `python vmfl_v2/generate_report_figures.py`.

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

## Limitations & Known Failure Modes

We intentionally document where this architecture breaks today rather than cherry-picking around failure modes:

1. **Calibrated Extrinsics Required for Open-Loop RGB-D Synthesis (`R1_CamBump` nuance):** Single-shot metric deprojection uses camera intrinsics $K$ and extrinsics $T_{wc}$. In `R1_CamBump` (`-15° yaw, +5° pitch, +7.1 cm`), zero-shot execution succeeds when camera-mount extrinsics update (`freeze_extrinsics=False`), whereas an **uncalibrated** camera knock (`freeze_extrinsics=True`) biases 3D point clouds unless continuous calibration-free visual servoing (`OnlineBroydenVisualPullback`) runs inside every transport loop.
2. **Inter-Turn Visual Feedback vs. Mid-Flight Disturbances (`R4_MidShift`):** VLM replanning currently runs between primitives rather than at 30 Hz mid-trajectory. If a destination shifts *during* carry (`+8.9 cm` mid-air plate slide), the current placement lands at the pre-shift coordinate and requires subsequent closed-loop recovery turns (or continuous visual servoing) to correct.
3. **VLM 2D Instance Ambiguity & Cloud Latency:** Because RGB-D PCA executes accurately wherever the VLM places its 2D bounding box, visually repetitive scenes (e.g., 3 identical stacked cabinet handles in `libero_goal[0]`, or duplicate black bowls in `libero_spatial[1]`) can cause the VLM to box a sibling instance (such as the top handle instead of the middle handle) even when the physical pull succeeds (`14.5 cm @ 6.1 N`). Cloud VLM queries also add ~1–4 s latency between primitives (mitigated offline with `--backend qwen`).
4. **Severe Unmodeled Joint Friction & Narrow Container Walls (`R2_MassStiction`, `libero_object`):** Sensorless MIHC relies on nominal URDF dynamics $(M, \mathbf{h})$. Extreme unmodeled Coulomb stiction (`1.4 N·m` per joint) combined with `5×` payload mass elevates force-observer residuals and can trigger premature `EVENT_SLIP` on shallow thin-rim grasps (`< 12 mm`). Narrow tall-walled containers (such as woven LIBERO baskets) also leave tighter drop clearance than flat plates or bowls.
5. **Single-View Depth Noise & Rigid Parallel-Jaw Scope:** Single-view depth PCA assumes partial visibility of the target and support plane; glossy/transparent surfaces degrade raw RealSense depth without filtering (`denoise_depth=True`). The current 5 primitives target rigid and articulated single-arm parallel-jaw manipulation (not deformable cloth, bimanual tasks, or dexterous in-hand reorientation).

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
.venv/bin/python -m vmfl_v2.run_live_reasoner \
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
