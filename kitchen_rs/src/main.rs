mod agent;
mod app;
mod control;
mod dataset;
mod perception;
mod physics;
mod render;
mod scene;

use crate::agent::loop_agent::ClosedLoopKitchenAgent;
use crate::agent::vlm::VlmProvider;
use crate::app::{WorkerCommand, run_interactive_metal_window};
use crate::control::motion::DualArmController;
use crate::control::types::SharedRenderSnapshot;
use crate::dataset::recorder::EpisodeRecorder;
use crate::physics::mujoco::MujocoSim;
use crate::physics::types::{PANDA_LEFT_OBS_Q, PANDA_RIGHT_OBS_Q};
use crate::render::camera::OrbitCamera;
use crate::render::engine::KitchenRenderer;
use crate::scene::config::KitchenConfig;
use crate::scene::kitchen_mjcf::generate_full_kitchen_xml;
use crate::scene::mesh_gen::generate_kitchen_obj_assets;
use crate::scene::thermodynamics::KitchenThermalState;
use anyhow::Result;
use clap::Parser;
use image::{ImageBuffer, Rgb};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(
    name = "kitchen_rs",
    about = "Native Rust + Apple Metal PBR Dual-Arm Full-Kitchen Robotics Simulator"
)]
struct Cli {
    /// VLM backend for open-ended tasks: auto|gemini|vertex|openai|anthropic|claude-cli
    #[arg(long, default_value = "auto")]
    backend: String,

    /// Optional VLM model override (e.g. gemini-3.8-flash, gpt-4o, claude-sonnet-4-6, sonnet)
    #[arg(long)]
    model: Option<String>,

    /// Run headless M4 benchmark (Dual-Arm Physics Hz, RGB-D FPS, Live Metal Window FPS) and exit
    #[arg(long)]
    benchmark: bool,

    /// Run bimanual autonomous tea-making demo
    #[arg(long)]
    demo_tea: bool,

    /// Run a single natural-language task via VLM
    #[arg(long)]
    task: Option<String>,

    /// Render a 1280x820 Metal PBR preview PNG and exit
    #[arg(long)]
    render_preview: Option<PathBuf>,

    /// Optional PNG path saved right after --demo-tea finishes (for visual post-brew inspection!)
    #[arg(long)]
    post_tea_preview: Option<PathBuf>,

    /// Record LeRobot-compatible 16-DoF multi-camera VLA episodes into this directory
    #[arg(long)]
    record_dir: Option<PathBuf>,

    /// Run without opening a macOS GUI window
    #[arg(long)]
    headless: bool,

    /// Randomize kitchen object placements on startup
    #[arg(long)]
    randomize: bool,

    /// Random seed when --randomize is set
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Max VLM turns per task
    #[arg(long, default_value_t = 24)]
    max_turns: usize,
}

fn locate_panda_mesh_dir() -> PathBuf {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let p = manifest
        .parent()
        .unwrap()
        .join("vmfl_v2")
        .join("assets")
        .join("franka_emika_panda")
        .join("assets");
    assert!(p.is_dir(), "Missing Panda meshes at {:?}", p);
    p
}

fn build_kitchen_sim(cfg: &KitchenConfig) -> Result<MujocoSim> {
    let mesh_dir = locate_panda_mesh_dir();
    let target_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target");
    let custom_meshes = generate_kitchen_obj_assets(&target_dir.join("generated_assets"))?;
    let xml = generate_full_kitchen_xml(cfg, &mesh_dir, &custom_meshes);
    let gen_path = target_dir.join("generated_bimanual_kitchen.xml");
    if let Some(parent) = gen_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&gen_path, xml)?;
    let mut sim = MujocoSim::load_xml(&gen_path)?;
    sim.reset_dual(&PANDA_LEFT_OBS_Q, &PANDA_RIGHT_OBS_Q, 35);
    Ok(sim)
}

fn save_preview_png(
    gpu: &mut KitchenRenderer,
    sim: &MujocoSim,
    thermal: &KitchenThermalState,
    cam: &OrbitCamera,
    out_png: &Path,
) -> Result<()> {
    let geoms = sim.snapshot_geoms();
    let (vp, eye, fwd) = cam.view_proj(1280.0 / 820.0);
    let rgb = gpu.capture_rgb_from_view(vp, eye, fwd, 1280, 820, &geoms, thermal)?;
    let img: ImageBuffer<Rgb<u8>, Vec<u8>> =
        ImageBuffer::from_raw(1280, 820, rgb).expect("valid rgb buffer");
    img.save(out_png)?;
    println!("Saved 1280x820 Metal PBR preview PNG to {}", out_png.display());
    Ok(())
}

fn run_m4_benchmark(sim: &mut MujocoSim, cfg: &KitchenConfig) -> Result<()> {
    println!("==========================================================================");
    println!(" Apple Silicon M4 Benchmark — Dual-Arm Rust MuJoCo FFI + Metal PBR RGB-D");
    println!("==========================================================================");

    let dual0 = sim.get_dual_proprio();
    let q_l = dual0.left.q;
    let q_r = dual0.right.q;
    let t0 = Instant::now();
    for _ in 0..2000 {
        let d = sim.get_dual_proprio();
        let tl = d.left.h_bias + 60.0 * (q_l - d.left.q) - 12.0 * d.left.qdot;
        let tr = d.right.h_bias + 60.0 * (q_r - d.right.q) - 12.0 * d.right.qdot;
        sim.step_dual(&tl, 0.04, &tr, 0.04);
    }
    let dt_ctrl = t0.elapsed().as_secs_f64();
    println!(
        "  2000x Dual-Arm 16-DoF Control + Shadow Proprio + MuJoCo : {:6.1} ms ({:6.0} Hz)",
        dt_ctrl * 1000.0,
        2000.0 / dt_ctrl
    );

    let raw_meshes = sim.extract_all_meshes();
    let mut gpu = KitchenRenderer::new_headless(&raw_meshes)?;
    let cam = sim.get_camera("overhead_cam").expect("overhead_cam");
    let geoms = sim.snapshot_geoms();
    let mut thermal = KitchenThermalState::default();
    thermal.update(sim, cfg, 0.016);

    for _ in 0..3 {
        let _ = gpu.capture_rgbd(&cam, 640, 480, &geoms, &thermal, false)?;
    }
    let n_frames = 30usize;
    let t1 = Instant::now();
    for _ in 0..n_frames {
        let _ = gpu.capture_rgbd(&cam, 640, 480, &geoms, &thermal, false)?;
    }
    let ms_rgbd = (t1.elapsed().as_secs_f64() / n_frames as f64) * 1000.0;
    println!(
        "  640x480 Metal PBR + 2048 Shadow + Depth + 3D Unproject  : {:6.2} ms/frame ({:5.1} FPS)",
        ms_rgbd,
        1000.0 / ms_rgbd
    );

    let orbit = OrbitCamera::preset_overview();
    let (vp, eye, fwd) = orbit.view_proj(1280.0 / 820.0);
    let hd_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("BenchHD"),
        size: wgpu::Extent3d { width: 1280, height: 820, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: gpu.surface_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        texture_binding_view_dimension: None,
        view_formats: &[],
    });
    let hd_view = hd_tex.create_view(&Default::default());
    let t2 = Instant::now();
    let n_hd = 120usize;
    for _ in 0..n_hd {
        gpu.render_to_view(&hd_view, 1280, 820, vp, eye, fwd, &geoms, &thermal, None, 0.016);
    }
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    let ms_hd = (t2.elapsed().as_secs_f64() / n_hd as f64) * 1000.0;
    println!(
        "  1280x820 Live Dual-Arm Metal PBR + 2048 Soft Shadows    : {:6.2} ms/frame ({:5.0} FPS)",
        ms_hd,
        1000.0 / ms_hd
    );
    println!("==========================================================================");
    Ok(())
}

fn main() -> Result<()> {
    let repo_env = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join(".env");
    let _ = dotenvy::from_path(&repo_env);
    let _ = dotenvy::dotenv();

    let cli = Cli::parse();
    let mut cfg = if cli.randomize {
        KitchenConfig::randomized(cli.seed)
    } else {
        KitchenConfig::default()
    };

    let mut sim = build_kitchen_sim(&cfg)?;
    if cli.benchmark {
        return run_m4_benchmark(&mut sim, &cfg);
    }

    if let Some(out_png) = cli.render_preview {
        let raw_meshes = sim.extract_all_meshes();
        let mut gpu = KitchenRenderer::new_headless(&raw_meshes)?;
        let mut thermal = KitchenThermalState::default();
        thermal.update(&sim, &cfg, 0.016);
        thermal.burner_power = 0.90;
        thermal.water_temp_c = 98.0;
        thermal.steam_intensity = 0.95;
        thermal.faucet_flow = 0.85;
        save_preview_png(&mut gpu, &sim, &thermal, &OrbitCamera::preset_overview(), &out_png)?;
        return Ok(());
    }

    let raw_meshes = sim.extract_all_meshes();
    let initial_geoms = sim.snapshot_geoms();
    let mut initial_thermal = KitchenThermalState::default();
    initial_thermal.update(&sim, &cfg, 0.016);

    let snapshot = Arc::new(RwLock::new(SharedRenderSnapshot {
        geoms: initial_geoms,
        thermal: initial_thermal,
        ..Default::default()
    }));
    let sim_arc = Arc::new(Mutex::new(sim));

    if cli.headless {
        let offscreen = KitchenRenderer::new_headless(&raw_meshes)?;
        let recorder = match &cli.record_dir {
            Some(dir) => Some(EpisodeRecorder::new(dir)?),
            None => None,
        };
        let ctrl = DualArmController::new(sim_arc.clone(), cfg, snapshot.clone(), false);
        let mut agent = ClosedLoopKitchenAgent::new(ctrl, offscreen, recorder);
        if cli.demo_tea {
            agent.run_autonomous_make_tea_demo()?;
            if let Some(post_png) = cli.post_tea_preview {
                let thermal = snapshot.read().unwrap().thermal.clone();
                let sim_g = sim_arc.lock().unwrap();
                save_preview_png(
                    &mut agent.offscreen_gpu,
                    &sim_g,
                    &thermal,
                    &OrbitCamera::preset_tea_closeup(),
                    &post_png,
                )?;
            }
        } else if let Some(task) = cli.task {
            let provider = VlmProvider::from_mode(&cli.backend, cli.model)?;
            agent.run_vlm_task(&provider, &task, cli.max_turns)?;
        }
        return Ok(());
    }

    let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCommand>();
    let cmd_tx_stdin = cmd_tx.clone();
    let cmd_tx_boot = cmd_tx.clone();

    let worker_sim = sim_arc.clone();
    let worker_snap = snapshot.clone();
    let worker_meshes = raw_meshes.clone();
    let backend_mode = cli.backend.clone();
    let model_override = cli.model.clone();
    let record_dir = cli.record_dir.clone();
    let max_turns = cli.max_turns;
    let seed_base = cli.seed;

    std::thread::spawn(move || {
        let offscreen = match KitchenRenderer::new_headless(&worker_meshes) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("[Worker] Offscreen Metal init failed: {e}");
                return;
            }
        };
        let recorder = record_dir.and_then(|d| EpisodeRecorder::new(d).ok());
        let ctrl = DualArmController::new(worker_sim.clone(), cfg.clone(), worker_snap.clone(), true);
        let mut agent = ClosedLoopKitchenAgent::new(ctrl, offscreen, recorder);
        let provider = VlmProvider::from_mode(&backend_mode, model_override.clone());
        match &provider {
            Ok(p) => println!("[VLM] Connected dual-arm backend: {}", p.display_name()),
            Err(e) => println!("[VLM] Not configured yet ({e}) — press 'T' or type '/tea' for bimanual tea demo!"),
        }
        let mut rand_idx = 1u64;

        while let Ok(cmd) = cmd_rx.recv() {
            match cmd {
                WorkerCommand::Quit => break,
                WorkerCommand::RunMakeTeaDemo => {
                    if let Err(e) = agent.run_autonomous_make_tea_demo() {
                        eprintln!("[Tea Demo Error] {e}");
                    }
                }
                WorkerCommand::ResetScene(randomize) => {
                    cfg = if randomize {
                        rand_idx += 1;
                        KitchenConfig::randomized(seed_base + rand_idx)
                    } else {
                        KitchenConfig::default()
                    };
                    if let Ok(new_sim) = build_kitchen_sim(&cfg) {
                        *worker_sim.lock().unwrap() = new_sim;
                        agent.ctrl.cfg = cfg.clone();
                        agent.ctrl.observers[0].reset();
                        agent.ctrl.observers[1].reset();
                        agent.ctrl.arm_states = Default::default();
                        agent.ctrl.sync_hold_postures();
                        if let Ok(mut snap) = worker_snap.write() {
                            snap.viz = Default::default();
                            snap.thermal = Default::default();
                        }
                        agent.ctrl.publish_snapshot(None);
                        agent.ctrl.set_status("Dual-arm kitchen reset cleanly.");
                    }
                }
                WorkerCommand::RunTask(task) => match &provider {
                    Ok(p) => {
                        if let Err(e) = agent.run_vlm_task(p, &task, max_turns) {
                            eprintln!("[Task Error] {e}");
                        }
                    }
                    Err(e) => eprintln!("[VLM Missing] {e}"),
                },
            }
        }
    });

    if cli.demo_tea {
        let _ = cmd_tx_boot.send(WorkerCommand::RunMakeTeaDemo);
    } else if let Some(t) = cli.task {
        let _ = cmd_tx_boot.send(WorkerCommand::RunTask(t));
    }

    std::thread::spawn(move || {
        println!("==========================================================================");
        println!(" Kitchen-RS Dual-Arm Apple Metal PBR Console");
        println!(" Controls: Drag=Orbit | Right-Drag=Pan | Scroll=Zoom | 1-5=Cams | T=Tea | R=Reset");
        println!(" Commands: /tea | /reset | /randomize | /quit | or type ANY kitchen task!");
        println!("==========================================================================");
        let stdin = io::stdin();
        let mut stdout = io::stdout();
        loop {
            print!("\nDualKitchen> ");
            let _ = stdout.flush();
            let mut line = String::new();
            match stdin.lock().read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {
                    let s = line.trim();
                    if s.is_empty() {
                        continue;
                    }
                    match s {
                        "/quit" | "/exit" => {
                            let _ = cmd_tx_stdin.send(WorkerCommand::Quit);
                            break;
                        }
                        "/tea" => { let _ = cmd_tx_stdin.send(WorkerCommand::RunMakeTeaDemo); }
                        "/reset" => { let _ = cmd_tx_stdin.send(WorkerCommand::ResetScene(false)); }
                        "/randomize" => { let _ = cmd_tx_stdin.send(WorkerCommand::ResetScene(true)); }
                        _ => { let _ = cmd_tx_stdin.send(WorkerCommand::RunTask(s.to_string())); }
                    }
                }
                Err(_) => break,
            }
        }
    });

    run_interactive_metal_window(raw_meshes, snapshot, cmd_tx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::vlm::parse_decision_json;
    use crate::control::impedance::{inter_arm_repulsion_force, level_upright_frame, rot_axis_angle, so3_log_error};
    use crate::physics::types::ArmId;
    use crate::render::camera::{look_at_rh, orthographic_rh, perspective_rh};
    use glam::{Vec3, Vec4};
    use nalgebra::Vector3;

    #[test]
    fn test_dual_arm_kitchen_loads_and_both_arms_proprio_exact() {
        let cfg = KitchenConfig::default();
        let mut sim = build_kitchen_sim(&cfg).expect("load bimanual kitchen MJCF");
        assert_eq!(sim.num_arms(), 2);

        let dual = sim.get_dual_proprio();
        assert!(dual.left.ee_pos.y > 0.15, "left arm should sit on +Y side: {:?}", dual.left.ee_pos);
        assert!(dual.right.ee_pos.y < -0.15, "right arm should sit on -Y side: {:?}", dual.right.ee_pos);
        assert_eq!(dual.all_link_spheres().len(), 22);

        for arm in ArmId::ALL {
            let st = dual.arm(arm);
            let (p_fk, r_fk, _, _, _) = sim.compute_arm_kinematics(arm, &st.q);
            assert!((p_fk - st.ee_pos).norm() < 1e-4);
            assert!(so3_log_error(&st.ee_rot, &r_fk).norm() < 1e-4);
            assert!(sim.get_camera(arm.wrist_cam_name()).is_some());
        }
    }

    #[test]
    fn test_inter_arm_repulsion_and_level_upright_frame() {
        let fake_other = vec![(Vector3::new(0.45, 0.0, 0.20), 0.075); 11];
        let f_close = inter_arm_repulsion_force(Vector3::new(0.45, -0.10, 0.20), &fake_other);
        assert!(f_close.y < -1.0, "must push away from sibling arm along -Y: {:?}", f_close);
        let f_far = inter_arm_repulsion_force(Vector3::new(0.45, -0.40, 0.20), &fake_other);
        assert!(f_far.norm() < 1e-6);

        // Tilted frame re-levels back to exact z = -Z
        let r_base = level_upright_frame(&nalgebra::Matrix3::from_columns(&[Vector3::y(), Vector3::x(), -Vector3::z()]));
        let r_tilted = rot_axis_angle(Vector3::x(), 0.45) * r_base;
        let r_lvl = level_upright_frame(&r_tilted);
        assert!((r_lvl.column(2) - (-Vector3::z())).norm() < 1e-6);
    }

    #[test]
    fn test_camera_webgpu_depth_range_0_to_1() {
        let view = look_at_rh(Vec3::new(0.0, 0.0, 2.0), Vec3::ZERO, Vec3::Y);
        let vp = perspective_rh(60.0f32.to_radians(), 1.5, 0.5, 10.0) * view;
        let c_near = vp * Vec4::new(0.0, 0.0, 1.5, 1.0);
        let c_far = vp * Vec4::new(0.0, 0.0, -8.0, 1.0);
        assert!((c_near.z / c_near.w).abs() < 1e-5);
        assert!(((c_far.z / c_far.w) - 1.0).abs() < 1e-5);

        let ortho = orthographic_rh(-1.0, 1.0, -1.0, 1.0, 0.5, 5.5);
        assert!((ortho * Vec4::new(0.0, 0.0, -0.5, 1.0)).z.abs() < 1e-5);
        assert!(((ortho * Vec4::new(0.0, 0.0, -5.5, 1.0)).z - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_dual_arm_kitchen_appliances_and_thermodynamics() {
        let cfg = KitchenConfig::randomized(77);
        let sim = build_kitchen_sim(&cfg).expect("load randomized dual-arm kitchen");
        for j in ["stove_knob_joint", "stove_knob2_joint", "drawer_slide", "cabinet_hinge", "fridge_door_joint", "microwave_door_joint", "faucet_valve_joint"] {
            assert!(sim.get_joint_qpos(j).is_some(), "missing articulated joint {j}");
        }
        let mut thermal = KitchenThermalState::default();
        thermal.update(&sim, &cfg, 0.016);
        assert_eq!(thermal.burner_power, 0.0);
        assert_eq!(thermal.faucet_flow, 0.0);
        assert!((thermal.water_temp_c - 22.0).abs() < 1.0);
    }

    #[test]
    fn test_simultaneous_dual_arm_transit_both_arms_move() {
        let cfg = KitchenConfig::default();
        let sim = build_kitchen_sim(&cfg).expect("load kitchen for dual transit test");
        let snap = Arc::new(RwLock::new(SharedRenderSnapshot::default()));
        let mut ctrl = DualArmController::new(Arc::new(Mutex::new(sim)), cfg, snap, false);

        let d0 = ctrl.sim.lock().unwrap().get_dual_proprio();
        let goal_l = Vector3::new(0.42, 0.22, 0.28);
        let goal_r = Vector3::new(0.42, -0.22, 0.28);
        let tl = crate::control::motion::ArmTransitTarget {
            goal_pos: goal_l,
            r_des: d0.left.ee_rot,
            grip_half_m: 0.04,
            max_speed: 0.28,
            pos_tol: 0.018,
            f_comp: Vector3::zeros(),
            kp_ori: 70.0,
        };
        let tr = crate::control::motion::ArmTransitTarget {
            goal_pos: goal_r,
            r_des: d0.right.ee_rot,
            grip_half_m: 0.04,
            max_speed: 0.28,
            pos_tol: 0.018,
            f_comp: Vector3::zeros(),
            kp_ori: 70.0,
        };
        let (ok_l, ok_r, d1, steps) = ctrl.transit_both_arms(&tl, &tr, 1800.0, true);
        assert!(ok_l, "left arm should reach simultaneous goal: {:?}", d1.left.ee_pos);
        assert!(ok_r, "right arm should reach simultaneous goal: {:?}", d1.right.ee_pos);
        assert!(steps > 0);
        assert!((d1.left.ee_pos - goal_l).norm() < 0.035);
        assert!((d1.right.ee_pos - goal_r).norm() < 0.035);
    }

    #[test]
    fn test_bimanual_stabilize_and_pour_water_delivery() {
        let cfg = KitchenConfig::default();
        let sim = build_kitchen_sim(&cfg).expect("load kitchen");
        let snap = Arc::new(RwLock::new(SharedRenderSnapshot::default()));
        let mut ctrl = DualArmController::new(Arc::new(Mutex::new(sim)), cfg.clone(), snap, false);

        // Grasp kettle using exact `+x` jaw-pinch frame (jaws along X, pour_dir along +Y toward mug!)
        let r_grasp = nalgebra::Matrix3::from_columns(&[Vector3::y(), Vector3::x(), -Vector3::z()]);
        let pose = crate::control::types::GraspPose6D {
            position: Vector3::new(cfg.kettle_xy[0], cfg.kettle_xy[1], 0.056),
            rotation: r_grasp,
            gripper_width_m: 0.078,
            affordance_type: "body_pinch".into(),
            object_top_z: 0.092,
            object_bottom_z: 0.0085,
        };
        let g = ctrl.approach_and_grasp(ArmId::Right, &pose, 45.0);
        assert!(g.success, "kettle grasp failed: {}", g.message);

        let cup_rim = Vector3::new(cfg.cup_xy[0], cfg.cup_xy[1], 0.073);
        let rp = ctrl.bimanual_stabilize_and_pour(ArmId::Right, ArmId::Left, cup_rim, 2.22);
        assert!(rp.success);

        let sim = ctrl.sim.lock().unwrap();
        let (cup_p, _) = sim.get_body_pose("tea_cup").unwrap();
        let mut in_cup = 0usize;
        for k in 0..cfg.n_water_beads {
            let (wp, _) = sim.get_body_pose(&format!("water_{k}")).unwrap();
            let d_xy = ((wp.x - cup_p.x).powi(2) + (wp.y - cup_p.y).powi(2)).sqrt();
            if d_xy < 0.036 && wp.z < cup_p.z + 0.072 {
                in_cup += 1;
            }
        }
        assert!(in_cup >= 8, "expected >=8/10 water beads in mug, got {in_cup}");
    }

    #[test]
    fn test_vlm_json_parser_with_dual_arm_routing() {
        let raw = "```json\n{\"reasoning\": \"Use right arm to pour kettle into mug\", \"arm\": \"right\", \"primitive\": \"pivot_and_pour\", \"target_id\": 5, \"angle_rad\": 2.2}\n```";
        let dec = parse_decision_json(raw).expect("parse dual-arm VLM JSON");
        assert_eq!(dec.arm.as_deref(), Some("right"));
        assert_eq!(dec.primitive, "pivot_and_pour");
        assert_eq!(dec.target_id, Some(5));
        assert_eq!(ArmId::nearest_for_y(0.25), ArmId::Left);
        assert_eq!(ArmId::nearest_for_y(-0.25), ArmId::Right);

        // Parallel dual-arm decision + Claude CLI stream-json extraction
        let stream = "{\"type\":\"system\",\"subtype\":\"init\"}\n\
                      {\"type\":\"result\",\"result\":\"{\\\"mode\\\":\\\"parallel\\\",\\\"reasoning\\\":\\\"Grasp tea bag and knob together\\\",\\\"left_action\\\":{\\\"primitive\\\":\\\"approach_and_grasp\\\",\\\"target_id\\\":2},\\\"right_action\\\":{\\\"primitive\\\":\\\"approach_and_grasp\\\",\\\"target_id\\\":6}}\"}\n";
        let extracted = crate::agent::vlm::extract_claude_cli_stream_text(stream).expect("extract stream-json");
        let pdec = parse_decision_json(&extracted).expect("parse parallel decision");
        assert_eq!(pdec.mode.as_deref(), Some("parallel"));
        assert_eq!(pdec.left_action.as_ref().unwrap().target_id, Some(2));
        assert_eq!(pdec.right_action.as_ref().unwrap().target_id, Some(6));
    }
}
