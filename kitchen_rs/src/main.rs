mod agent;
mod app;
mod control;
mod dataset;
mod deformable;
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
use crate::deformable::mesh::DeformableRenderMesh;
use crate::deformable::world::DeformableWorld;
use crate::physics::mujoco::MujocoSim;
use crate::physics::types::{ArmId, PANDA_LEFT_OBS_Q, PANDA_RIGHT_OBS_Q};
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
    about = "Native Rust + Apple Metal Multi-Robot Studio Apartment Simulator"
)]
struct Cli {
    /// VLM backend for open-ended tasks: auto|gemini|vertex|openai|anthropic|claude-cli
    #[arg(long, default_value = "auto")]
    backend: String,

    /// Optional VLM model override (e.g. gemini-3.1-pro-preview, gemini-3-flash-preview, gpt-4o, claude-sonnet-4-6, sonnet)
    #[arg(long)]
    model: Option<String>,

    /// Run headless M4 benchmark (Dual-Arm Physics Hz, RGB-D FPS, Live Metal Window FPS) and exit
    #[arg(long)]
    benchmark: bool,

    /// Run bimanual autonomous tea-making demo
    #[arg(long)]
    demo_tea: bool,

    /// Run NeDO 113K neural deformable demo (bimanual cloth folding + plastic dough kneading)
    #[arg(long)]
    demo_fold: bool,

    /// Run full-apartment concurrent multi-robot demo (Chef making tea || Valet folding bed clothes + bedside delivery)
    #[arg(long)]
    demo_household: bool,

    /// Run a single natural-language task via VLM
    #[arg(long)]
    task: Option<String>,

    /// Render a 1280x820 Metal PBR preview PNG and exit
    #[arg(long)]
    render_preview: Option<PathBuf>,

    /// Render & save all 5 calibrated RGB-D studio cameras + SoM bounding boxes into this directory and exit
    #[arg(long)]
    render_cameras: Option<PathBuf>,

    /// Optional PNG path saved right after --demo-tea finishes (for visual post-brew inspection!)
    #[arg(long)]
    post_tea_preview: Option<PathBuf>,

    /// Optional PNG path saved right after --demo-fold finishes (close-up of folded cloth + dough!)
    #[arg(long)]
    post_fold_preview: Option<PathBuf>,

    /// Optional PNG path saved right after --demo-household finishes (bedroom view: folded bed shirt + bedside hot tea!)
    #[arg(long)]
    post_household_preview: Option<PathBuf>,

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
    use std::sync::atomic::{AtomicU64, Ordering};
    static BUILD_SEQ: AtomicU64 = AtomicU64::new(0);
    let mesh_dir = locate_panda_mesh_dir();
    let target_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target");
    let custom_meshes = generate_kitchen_obj_assets(&target_dir.join("generated_assets"))?;
    let xml = generate_full_kitchen_xml(cfg, &mesh_dir, &custom_meshes);
    let seq = BUILD_SEQ.fetch_add(1, Ordering::Relaxed);
    let gen_path = target_dir.join(format!("generated_studio_{}_{}.xml", std::process::id(), seq));
    if let Some(parent) = gen_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&gen_path, xml)?;
    let mut sim = MujocoSim::load_xml(&gen_path)?;
    let _ = std::fs::remove_file(&gen_path);
    sim.reset_dual(&PANDA_LEFT_OBS_Q, &PANDA_RIGHT_OBS_Q, 35);
    Ok(sim)
}

fn save_preview_png(
    gpu: &mut KitchenRenderer,
    sim: &MujocoSim,
    deformables: &[DeformableRenderMesh],
    thermal: &KitchenThermalState,
    cam: &OrbitCamera,
    out_png: &Path,
) -> Result<()> {
    let geoms = sim.snapshot_geoms();
    let (vp, eye, fwd) = cam.view_proj(1280.0 / 820.0);
    let rgb = gpu.capture_rgb_from_view(vp, eye, fwd, 1280, 820, &geoms, deformables, thermal)?;
    let img: ImageBuffer<Rgb<u8>, Vec<u8>> =
        ImageBuffer::from_raw(1280, 820, rgb).expect("valid rgb buffer");
    img.save(out_png)?;
    println!("Saved 1280x820 Metal PBR preview PNG to {}", out_png.display());
    Ok(())
}

fn run_m4_benchmark(sim: &mut MujocoSim, cfg: &KitchenConfig) -> Result<()> {
    println!("==========================================================================");
    println!(" Apple Silicon M4 Benchmark — Dual-Arm MuJoCo + NeDO 113K + Metal PBR");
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

    let mut def_world = DeformableWorld::new(cfg)?;
    let dual_bench = sim.get_dual_proprio();
    // Bind a cloth corner so NeDO runs full 5-iter neural + DAT steps across cloth, sponge & dough
    def_world.bind_arm(ArmId::Left, nalgebra::Vector3::new(0.255, 0.19, 0.02), nalgebra::Matrix3::identity(), 0.06, Some("kitchen_towel"));
    let t_nedo = Instant::now();
    let n_nedo = 100usize;
    for _ in 0..n_nedo {
        def_world.step_with_robots(&dual_bench, 0.01);
    }
    let ms_nedo = (t_nedo.elapsed().as_secs_f64() / n_nedo as f64) * 1000.0;
    println!(
        "  100x NeDO 113K 5-Iter Cloth+DAT + Soft/Plastic Tet Step : {:6.2} ms/step ({:5.0} Hz)",
        ms_nedo,
        1000.0 / ms_nedo
    );
    def_world.reset(cfg);
    let def_meshes = def_world.snapshot_render_meshes();

    let raw_meshes = sim.extract_all_meshes();
    let mut gpu = KitchenRenderer::new_headless(&raw_meshes)?;
    let cam = sim.get_camera("overhead_cam").expect("overhead_cam");
    let geoms = sim.snapshot_geoms();
    let mut thermal = KitchenThermalState::default();
    thermal.update(sim, cfg, 0.016);

    for _ in 0..3 {
        let _ = gpu.capture_rgbd(&cam, 640, 480, &geoms, &def_meshes, &thermal, false)?;
    }
    let n_frames = 30usize;
    let t1 = Instant::now();
    for _ in 0..n_frames {
        let _ = gpu.capture_rgbd(&cam, 640, 480, &geoms, &def_meshes, &thermal, false)?;
    }
    let ms_rgbd = (t1.elapsed().as_secs_f64() / n_frames as f64) * 1000.0;
    println!(
        "  640x480 Metal PBR + Deformables + Depth + 3D Unproject  : {:6.2} ms/frame ({:5.1} FPS)",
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
        gpu.render_to_view(&hd_view, 1280, 820, vp, eye, fwd, &geoms, &def_meshes, &thermal, None, 0.016);
    }
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    let ms_hd = (t2.elapsed().as_secs_f64() / n_hd as f64) * 1000.0;
    println!(
        "  1280x820 Live Dual-Arm Metal PBR + NeDO Soft Meshes     : {:6.2} ms/frame ({:5.0} FPS)",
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
        let def_meshes = DeformableWorld::new(&cfg)?.snapshot_render_meshes();
        let mut thermal = KitchenThermalState::default();
        thermal.update(&sim, &cfg, 0.016);
        thermal.burner_power = 0.90;
        thermal.water_temp_c = 98.0;
        thermal.steam_intensity = 0.95;
        thermal.faucet_flow = 0.85;
        save_preview_png(&mut gpu, &sim, &def_meshes, &thermal, &OrbitCamera::preset_apartment_hero(), &out_png)?;
        return Ok(());
    }

    if let Some(cam_dir) = cli.render_cameras {
        let raw_meshes = sim.extract_all_meshes();
        let initial_geoms = sim.snapshot_geoms();
        let initial_deformables = DeformableWorld::new(&cfg)?.snapshot_render_meshes();
        let mut initial_thermal = KitchenThermalState::default();
        initial_thermal.update(&sim, &cfg, 0.016);
        let snapshot = Arc::new(RwLock::new(SharedRenderSnapshot {
            geoms: initial_geoms,
            deformables: initial_deformables,
            thermal: initial_thermal,
            ..Default::default()
        }));
        let offscreen = KitchenRenderer::new_headless(&raw_meshes)?;
        let ctrl = DualArmController::new(Arc::new(Mutex::new(sim)), cfg, snapshot, false);
        let mut agent = ClosedLoopKitchenAgent::new(ctrl, offscreen, None);
        agent.save_debug_camera_views(&cam_dir)?;
        return Ok(());
    }

    let raw_meshes = sim.extract_all_meshes();
    let initial_geoms = sim.snapshot_geoms();
    let initial_deformables = DeformableWorld::new(&cfg)?.snapshot_render_meshes();
    let mut initial_thermal = KitchenThermalState::default();
    initial_thermal.update(&sim, &cfg, 0.016);

    let snapshot = Arc::new(RwLock::new(SharedRenderSnapshot {
        geoms: initial_geoms,
        deformables: initial_deformables,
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
                let def_meshes = agent.ctrl.deformables.snapshot_render_meshes();
                let sim_g = sim_arc.lock().unwrap();
                save_preview_png(
                    &mut agent.offscreen_gpu,
                    &sim_g,
                    &def_meshes,
                    &thermal,
                    &OrbitCamera::preset_tea_closeup(),
                    &post_png,
                )?;
            }
        } else if cli.demo_fold {
            agent.run_autonomous_fold_and_knead_demo()?;
            if let Some(post_png) = cli.post_fold_preview {
                let thermal = snapshot.read().unwrap().thermal.clone();
                let def_meshes = agent.ctrl.deformables.snapshot_render_meshes();
                let sim_g = sim_arc.lock().unwrap();
                save_preview_png(
                    &mut agent.offscreen_gpu,
                    &sim_g,
                    &def_meshes,
                    &thermal,
                    &OrbitCamera::preset_cloth_closeup(),
                    &post_png,
                )?;
            }
        } else if cli.demo_household {
            agent.run_autonomous_household_demo()?;
            if let Some(post_png) = cli.post_household_preview {
                let thermal = snapshot.read().unwrap().thermal.clone();
                let def_meshes = agent.ctrl.deformables.snapshot_render_meshes();
                let sim_g = sim_arc.lock().unwrap();
                save_preview_png(
                    &mut agent.offscreen_gpu,
                    &sim_g,
                    &def_meshes,
                    &thermal,
                    &OrbitCamera::preset_bedroom_closeup(),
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
                WorkerCommand::RunFoldClothDemo => {
                    if let Err(e) = agent.run_autonomous_fold_and_knead_demo() {
                        eprintln!("[NeDO Fold Demo Error] {e}");
                    }
                }
                WorkerCommand::RunHouseholdDemo => {
                    if let Err(e) = agent.run_autonomous_household_demo() {
                        eprintln!("[Household Multi-Robot Demo Error] {e}");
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
                        agent.ctrl.deformables.reset(&cfg);
                        agent.ctrl.valet.reset();
                        agent.ctrl.observers[0].reset();
                        agent.ctrl.observers[1].reset();
                        agent.ctrl.arm_states = Default::default();
                        agent.ctrl.sync_hold_postures();
                        if let Ok(mut snap) = worker_snap.write() {
                            snap.viz = Default::default();
                            snap.thermal = Default::default();
                        }
                        agent.ctrl.publish_snapshot(None);
                        agent.ctrl.set_status("Full studio apartment, Valet & NeDO deformables reset cleanly.");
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
    } else if cli.demo_fold {
        let _ = cmd_tx_boot.send(WorkerCommand::RunFoldClothDemo);
    } else if cli.demo_household {
        let _ = cmd_tx_boot.send(WorkerCommand::RunHouseholdDemo);
    } else if let Some(t) = cli.task {
        let _ = cmd_tx_boot.send(WorkerCommand::RunTask(t));
    }

    std::thread::spawn(move || {
        println!("==========================================================================");
        println!(" Studio-RS Multi-Robot Apartment + NeDO 113K [Apple Metal PBR Console]");
        println!(" Controls: Drag=Orbit | Right-Drag=Pan | Scroll=Zoom | 1-6=Cams | H=Household | T=Tea | F=Fold | R=Reset");
        println!(" Commands: /household | /tea | /fold | /reset | /randomize | /quit | or type ANY room task!");
        println!("==========================================================================");
        let stdin = io::stdin();
        let mut stdout = io::stdout();
        loop {
            print!("\nStudioRobot> ");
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
                        "/household" => { let _ = cmd_tx_stdin.send(WorkerCommand::RunHouseholdDemo); }
                        "/tea" => { let _ = cmd_tx_stdin.send(WorkerCommand::RunMakeTeaDemo); }
                        "/fold" => { let _ = cmd_tx_stdin.send(WorkerCommand::RunFoldClothDemo); }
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
        let mut sim = build_kitchen_sim(&cfg).expect("load studio apartment MJCF");
        assert_eq!(sim.num_arms(), 4);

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

    #[test]
    fn test_nedo_network_exact_checkpoint_parity() {
        use crate::deformable::network::{MeshGraphCsr, NedoNetwork, NedoScratch, OptimizerHistory};

        let net = NedoNetwork::load_embedded().expect("load embedded NeDO 2026-12-05 weights");
        let graph = MeshGraphCsr::from_undirected_edges(4, &[[0, 1], [1, 2], [2, 3], [3, 0]]);
        let g = [
            [0.1f32, -0.2, 0.3],
            [-0.4, 0.5, -0.6],
            [0.2, 0.1, -0.3],
            [-0.1, -0.2, 0.4],
        ];
        let mut hist = OptimizerHistory::zeros(4, net.initial_scale);
        hist.last_gradient = vec![
            [0.05, -0.1, 0.1],
            [-0.2, 0.2, -0.3],
            [0.1, 0.0, -0.1],
            [0.0, -0.1, 0.2],
        ];
        hist.last_update = vec![
            [0.0, 0.0, 0.0],
            [1e-4, -2e-4, 1e-4],
            [-1e-4, 1e-4, 2e-4],
            [2e-4, -1e-4, -1e-4],
        ];
        let pinned = [true, false, false, false];
        let mut scratch = NedoScratch::default();

        let (upd, new_ls, _raw_g) = net.forward(&g, &hist, &pinned, &graph, &mut scratch);

        let golden_ls = [-8.21034051f32, -8.2103409, -8.21034051];
        let golden_upd = [
            [7.1187e-5f32, -7.9478e-5, 2.3789e-5],
            [2.67965e-4, -2.71515e-4, 2.71422e-4],
            [-1.80137e-4, 4.372e-6, 2.71238e-4],
            [2.31031e-4, 7.1732e-5, -2.56252e-4],
        ];
        for c in 0..3 {
            assert!(
                (new_ls[c] - golden_ls[c]).abs() < 1e-5,
                "log_scale[{c}] mismatch: rust={} golden={}",
                new_ls[c],
                golden_ls[c]
            );
        }
        for i in 0..4 {
            for c in 0..3 {
                assert!(
                    (upd[i][c] - golden_upd[i][c]).abs() < 1e-5,
                    "update[{i}][{c}] mismatch: rust={} golden={}",
                    upd[i][c],
                    golden_upd[i][c]
                );
            }
        }
    }

    #[test]
    fn test_nedo_bimanual_cloth_fold_and_dough_plasticity() {
        use crate::perception::cloth_vision::{ClothFoldAxis, DetectedCloth3D};

        let cfg = KitchenConfig::default();
        let sim = build_kitchen_sim(&cfg).expect("load kitchen for NeDO test");
        let snap = Arc::new(RwLock::new(SharedRenderSnapshot::default()));
        let mut ctrl = DualArmController::new(Arc::new(Mutex::new(sim)), cfg, snap, false);

        let (span_before, cloth_det) = {
            let b = ctrl.deformables.body_by_name("kitchen_towel").unwrap();
            let (lo, hi, c) = b.aabb_and_center();
            let span_x = (hi[0] - lo[0]) as f64;
            let span_y = (hi[1] - lo[1]) as f64;
            let det = DetectedCloth3D {
                axis: ClothFoldAxis::FoldAlongX,
                min_xy: [lo[0] as f64, lo[1] as f64],
                max_xy: [hi[0] as f64, hi[1] as f64],
                center: Vector3::new(c[0] as f64, c[1] as f64, 0.0),
                surface_z: 0.0,
                span_x,
                span_y,
                grasp_left: Vector3::new(hi[0] as f64 - 0.008, hi[1] as f64 - 0.010, 0.014),
                grasp_right: Vector3::new(hi[0] as f64 - 0.008, lo[1] as f64 + 0.010, 0.014),
                place_left: Vector3::new(lo[0] as f64 + 0.016, hi[1] as f64 - 0.010, 0.028),
                place_right: Vector3::new(lo[0] as f64 + 0.016, lo[1] as f64 + 0.010, 0.028),
                mask_pixels: 400,
            };
            (hi[0] - lo[0], det)
        };
        let dough_before = {
            let b = ctrl.deformables.body_by_name("pastry_dough").unwrap();
            let (lo, hi, c) = b.aabb_and_center();
            (hi[2] - lo[2], [c[0] as f64, c[1] as f64])
        };

        let fold = ctrl.bimanual_fold_cloth_from_vision(&cloth_det);
        assert!(fold.success, "bimanual cloth fold failed: {}", fold.message);
        {
            let b = ctrl.deformables.body_by_name("kitchen_towel").unwrap();
            let (lo, hi, _) = b.aabb_and_center();
            let span_after = hi[0] - lo[0];
            assert!(
                span_after < span_before * 0.72,
                "expected >=28% X-span fold reduction: before={span_before:.4} after={span_after:.4}"
            );
            for p in &b.pos {
                assert!(p[0].is_finite() && p[1].is_finite() && p[2].is_finite());
                assert!(p[2] >= -0.001, "cloth vertex penetrated floor: {:?}", p);
            }
        }

        let knead = ctrl.knead_or_press_deformable(ArmId::Right, dough_before.1, 2);
        assert!(knead.success, "dough knead failed: {}", knead.message);
        {
            let b = ctrl.deformables.body_by_name("pastry_dough").unwrap();
            let (lo, hi, _) = b.aabb_and_center();
            let h_after = hi[2] - lo[2];
            assert!(
                h_after < dough_before.0 * 0.85,
                "expected >=15% permanent plastic flattening: before={:.4} after={:.4}",
                dough_before.0,
                h_after
            );
        }
    }

    #[test]
    fn test_studio_apartment_four_arms_and_valet_kinematics() {
        let cfg = KitchenConfig::default();
        let mut sim = build_kitchen_sim(&cfg).expect("load full studio apartment MJCF");
        assert_eq!(sim.num_arms(), 4);
        for cam in [
            "overhead_cam",
            "front_cam",
            "room_cam",
            "bedroom_cam",
            "bedroom_overhead_cam",
            "floor_cam_corridor",
            "floor_cam_kitchen",
            "valet_head_cam",
            "mob_left_wrist_cam",
            "mob_right_wrist_cam",
        ] {
            assert!(sim.get_camera(cam).is_some(), "missing camera {cam}");
        }
        let hh = sim.get_household_proprio();
        assert!((hh.valet_base.x - (-0.95)).abs() < 0.05);
        assert!((hh.valet_base.y - (-0.18)).abs() < 0.05);
        assert!(hh.all_robot_link_spheres().len() >= 48);
        for (idx, st) in hh.all_arms().iter().enumerate() {
            let (p_fk, r_fk, _, _, _) = sim.compute_arm_idx_kinematics(idx, &st.q);
            assert!((p_fk - st.ee_pos).norm() < 1e-4, "arm {idx} FK mismatch");
            assert!(so3_log_error(&st.ee_rot, &r_fk).norm() < 1e-4, "arm {idx} rot FK mismatch");
        }
    }

    #[test]
    fn test_valet_astar_room_navigation_avoids_furniture() {
        use crate::control::navigation::{RoomZone, is_point_free, plan_room_path};
        let zones = [
            RoomZone::CenterLounge,
            RoomZone::BedFolding,
            RoomZone::KitchenDock,
            RoomZone::Nightstand,
            RoomZone::CoffeeTable,
        ];
        for &z in &zones {
            let p = z.dock_pose();
            assert!(is_point_free(p[0], p[1]), "zone {:?} dock {:?} blocked!", z, p);
        }
        for &a in &zones {
            for &b in &zones {
                if a == b {
                    continue;
                }
                let pa = [a.dock_pose()[0], a.dock_pose()[1]];
                let pb = [b.dock_pose()[0], b.dock_pose()[1]];
                let path = plan_room_path(pa, pb);
                assert!(path.len() >= 2, "empty path {:?} -> {:?}", a, b);
                for seg in path.windows(2) {
                    for k in 0..=10 {
                        let t = (k as f64) / 10.0;
                        let x = seg[0][0] * (1.0 - t) + seg[1][0] * t;
                        let y = seg[0][1] * (1.0 - t) + seg[1][1] * t;
                        assert!(is_point_free(x, y), "path {:?}->{:?} collided at ({x:.2}, {y:.2})", a, b);
                    }
                }
            }
        }
    }

    #[test]
    fn test_concurrent_valet_bed_cloth_fold_and_navigation() {
        use crate::perception::cloth_vision::{ClothFoldAxis, DetectedCloth3D};
        use crate::scene::apartment::{BED_TOP_Z, VALET_KITCHEN_DOCK_POSE};
        let cfg = KitchenConfig::default();
        let sim = build_kitchen_sim(&cfg).expect("load studio apartment");
        let snap = Arc::new(RwLock::new(SharedRenderSnapshot::default()));
        let mut ctrl = DualArmController::new(Arc::new(Mutex::new(sim)), cfg, snap, false);

        let (span_before, shirt_det) = {
            let b = ctrl.deformables.body_by_name("bed_shirt").unwrap();
            let (lo, hi, c) = b.aabb_and_center();
            let det = DetectedCloth3D {
                axis: ClothFoldAxis::FoldAlongY,
                min_xy: [lo[0] as f64, lo[1] as f64],
                max_xy: [hi[0] as f64, hi[1] as f64],
                center: Vector3::new(c[0] as f64, c[1] as f64, BED_TOP_Z),
                surface_z: BED_TOP_Z,
                span_x: (hi[0] - lo[0]) as f64,
                span_y: (hi[1] - lo[1]) as f64,
                grasp_left: Vector3::new(lo[0] as f64 + 0.012, hi[1] as f64 - 0.008, BED_TOP_Z + 0.0185),
                grasp_right: Vector3::new(hi[0] as f64 - 0.012, hi[1] as f64 - 0.008, BED_TOP_Z + 0.0185),
                place_left: Vector3::new(lo[0] as f64 + 0.012, lo[1] as f64 + 0.014, BED_TOP_Z + 0.028),
                place_right: Vector3::new(hi[0] as f64 - 0.012, lo[1] as f64 + 0.014, BED_TOP_Z + 0.028),
                mask_pixels: 500,
            };
            (hi[1] - lo[1], det)
        };

        // Dispatch Valet CONCURRENTLY to Bed (from vision geometry) -> fold -> drive to Kitchen Dock
        assert!(ctrl.valet_enqueue_fold_from_vision(&shirt_det, Some(VALET_KITCHEN_DOCK_POSE)));

        // While Valet is driving & folding on the bed, Chef moves BOTH kitchen arms simultaneously!
        let d0 = ctrl.sim.lock().unwrap().get_dual_proprio();
        let tl = crate::control::motion::ArmTransitTarget {
            goal_pos: Vector3::new(0.42, 0.22, 0.28),
            r_des: d0.left.ee_rot,
            grip_half_m: 0.04,
            max_speed: 0.26,
            pos_tol: 0.018,
            f_comp: Vector3::zeros(),
            kp_ori: 70.0,
        };
        let tr = crate::control::motion::ArmTransitTarget {
            goal_pos: Vector3::new(0.42, -0.22, 0.28),
            r_des: d0.right.ee_rot,
            grip_half_m: 0.04,
            max_speed: 0.26,
            pos_tol: 0.018,
            f_comp: Vector3::zeros(),
            kp_ori: 70.0,
        };
        let (ok_l, ok_r, _, _) = ctrl.transit_both_arms(&tl, &tr, 1800.0, true);
        assert!(ok_l && ok_r);

        // Let Valet finish its bed fold + return leg to Kitchen Dock
        ctrl.valet_wait_until_idle(20000.0);
        assert!(ctrl.valet.is_idle(), "Valet did not finish concurrent queue in time");

        let b = ctrl.deformables.body_by_name("bed_shirt").unwrap();
        let (lo, hi, _) = b.aabb_and_center();
        let span_after = hi[1] - lo[1];
        assert!(
            span_after < span_before * 0.72,
            "expected >=28% bed_shirt Y-span fold reduction: before={span_before:.4} after={span_after:.4} (L={} R={})",
            ctrl.valet.last_bound_ok[0],
            ctrl.valet.last_bound_ok[1],
        );
        for p in &b.pos {
            assert!(p[0].is_finite() && p[1].is_finite() && p[2].is_finite());
            assert!(p[2] >= (BED_TOP_Z as f32) - 0.005, "bed_shirt penetrated mattress: {:?}", p);
        }

        let hh = ctrl.sim.lock().unwrap().get_household_proprio();
        let d_dock = ((hh.valet_base.x - VALET_KITCHEN_DOCK_POSE[0]).powi(2)
            + (hh.valet_base.y - VALET_KITCHEN_DOCK_POSE[1]).powi(2))
        .sqrt();
        assert!(d_dock < 0.08, "Valet should arrive at Kitchen Dock, err={d_dock:.3} m");
        assert!((hh.valet_base.lift - VALET_KITCHEN_DOCK_POSE[3]).abs() < 0.025);
    }

    #[test]
    fn test_valet_kitchen_to_nightstand_mug_delivery() {
        use crate::scene::apartment::{KITCHEN_SERVE_XY, NIGHTSTAND_COASTER_XYZ, NIGHTSTAND_TOP_Z};
        let cfg = KitchenConfig::default();
        let sim = build_kitchen_sim(&cfg).expect("load studio apartment");
        let snap = Arc::new(RwLock::new(SharedRenderSnapshot::default()));
        let mut ctrl = DualArmController::new(Arc::new(Mutex::new(sim)), cfg.clone(), snap, false);

        let mug_start = Vector3::new(cfg.cup_xy[0], cfg.cup_xy[1], 0.0);
        let serve_pt = Vector3::new(KITCHEN_SERVE_XY[0], KITCHEN_SERVE_XY[1], 0.0);
        let ns_pt = Vector3::new(NIGHTSTAND_COASTER_XYZ[0], NIGHTSTAND_COASTER_XYZ[1], NIGHTSTAND_TOP_Z);

        let mv = ctrl.chef_move_object_to_target(mug_start, serve_pt);
        assert!(mv.success, "Chef serve coaster placement failed: {}", mv.message);
        let dlv = ctrl.valet_pick_and_deliver_object(serve_pt, ns_pt, 0.0, NIGHTSTAND_TOP_Z);
        assert!(dlv.success, "Valet bedside delivery failed: {}", dlv.message);

        // Ground-truth test audit ONLY inside #[cfg(test)]
        let (cup_end, _) = ctrl.sim.lock().unwrap().get_body_pose("tea_cup").unwrap();
        let dist = ((cup_end.x - ns_pt.x).powi(2) + (cup_end.y - ns_pt.y).powi(2)).sqrt();
        assert!(dist < 0.14 && cup_end.z > NIGHTSTAND_TOP_Z - 0.03, "Mug missed nightstand: {:?} (err={dist:.3}m)", cup_end);
    }

    #[test]
    fn test_pure_rgbd_cloth_vision_and_shadow_invariance() {
        use crate::perception::cloth_vision::{
            ClothFoldAxis, detect_cloth_from_rgbd_box, detect_flat_surface_som,
            shadow_invariant_color_dist,
        };
        use crate::physics::types::CameraPose;
        use crate::render::engine::RgbdFrame;
        use glam::Mat3;

        // Verify shadow-invariance: dark oak shadow has near-zero distance, sage linen pops strongly!
        let oak = [184.0, 143.0, 100.0];
        let oak_shadow = [101.0, 79.0, 55.0];
        let sage_towel = [194.0, 214.0, 199.0];
        assert!(shadow_invariant_color_dist(oak_shadow, oak) < 12.0);
        assert!(shadow_invariant_color_dist(sage_towel, oak) > 65.0);

        // Build a synthetic top-down calibrated 320x240 RGB-D frame with oak counter, cast shadow,
        // and a shifted sage linen cloth at [0.31, -0.04] (size 12 cm x 20 cm)
        let w = 320u32;
        let h = 240u32;
        let cam = CameraPose {
            pos: Vec3::new(0.35, 0.0, 1.20),
            rot: Mat3::IDENTITY, // +X right, +Y up, -Z straight down
            fovy_deg: 50.0,
        };
        let half_h = (0.5 * cam.fovy_deg.to_radians()).tan();
        let half_w = half_h * (w as f32 / h as f32);
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        let mut depth_m = vec![1.20f32; (w * h) as usize];
        let mut points_world = vec![[0.0f64; 3]; (w * h) as usize];
        let mut valid_mask = vec![true; (w * h) as usize];

        for vy in 0..h as usize {
            for ux in 0..w as usize {
                let u = (ux as f32 + 0.5) / w as f32;
                let v = (vy as f32 + 0.5) / h as f32;
                let wx = (cam.pos.x + (u - 0.5) * 2.0 * half_w * 1.20) as f64;
                let wy = (cam.pos.y + (0.5 - v) * 2.0 * half_h * 1.20) as f64;
                let mut wz = 0.0;
                let mut col = [184u8, 143, 100]; // Warm oak butcher block

                // Cast dark shadow patch at [0.48, 0.22] (must NOT trigger a false cloth detection!)
                if (wx - 0.48).abs() < 0.07 && (wy - 0.22).abs() < 0.07 {
                    col = [101, 79, 55];
                }
                // Shifted sage linen towel at [0.31, -0.04], 12cm x 20cm, height 3mm
                if (wx - 0.31).abs() <= 0.06 && (wy - (-0.04)).abs() <= 0.10 {
                    col = [194, 214, 199];
                    wz = 0.003;
                }
                let idx = vy * w as usize + ux;
                points_world[idx] = [wx, wy, wz];
                depth_m[idx] = (1.20 - wz) as f32;
                rgb[idx * 3..idx * 3 + 3].copy_from_slice(&col);
                if wx < 0.05 || wx > 0.78 || wy < -0.68 || wy > 0.68 {
                    valid_mask[idx] = false;
                }
            }
        }
        let frame = RgbdFrame { width: w, height: h, rgb, depth_m, points_world, valid_mask, cam };

        let flat = detect_flat_surface_som(&frame, &[], 0.0, [0.06, -0.65], [0.76, 0.65], &[], 26.0, 0.34);
        assert_eq!(flat.len(), 1, "expected ONLY the sage towel (shadow ignored!), got {:?}", flat);
        let cloth = detect_cloth_from_rgbd_box(&frame, flat[0].box_yxyx, &[], 0.0, ClothFoldAxis::FoldAlongX)
            .expect("detect cloth corners purely from RGB-D");
        assert!((cloth.center.x - 0.31).abs() < 0.008, "center.x={}", cloth.center.x);
        assert!((cloth.center.y - (-0.04)).abs() < 0.008, "center.y={}", cloth.center.y);
        assert!((cloth.span_x - 0.12).abs() < 0.012, "span_x={}", cloth.span_x);
        assert!((cloth.span_y - 0.20).abs() < 0.012, "span_y={}", cloth.span_y);
    }

    #[test]
    fn test_floor_cameras_dynamic_obstacle_detection_and_astar_avoidance() {
        use crate::control::navigation::{is_point_free_with_obstacles, plan_room_path_with_obstacles};
        use crate::perception::floor_vision::scan_floor_from_cameras;
        use crate::physics::types::CameraPose;
        use crate::render::engine::RgbdFrame;
        use crate::scene::apartment::FLOOR_Z;
        use glam::Mat3;

        // Build a synthetic top-down floor scan frame containing:
        // 1) A dropped parcel on the open central lounge floor at [-1.00, -0.35] (16cm x 16cm, height 14cm)
        // 2) An overhead bed slab + leg underneath at [-2.00, 1.00] (must be excluded by overhead geometry!)
        let w = 240u32;
        let h = 240u32;
        let cam = CameraPose {
            pos: Vec3::new(-1.50, 0.0, 2.60),
            rot: Mat3::IDENTITY,
            fovy_deg: 68.0,
        };
        let mut points_world = Vec::with_capacity((w * h) as usize);
        let valid_mask = vec![true; (w * h) as usize];
        for vy in 0..h as usize {
            for ux in 0..w as usize {
                let wx = -2.95 + (ux as f64 / w as f64) * 2.65;
                let wy = -1.60 + (vy as f64 / h as f64) * 3.40;
                let mut wz = FLOOR_Z;
                // Open-air floor object right along the central corridor
                if (wx - (-1.00)).abs() < 0.08 && (wy - (-0.35)).abs() < 0.08 {
                    wz = FLOOR_Z + 0.14;
                }
                // Tall furniture (bed slab at +0.52m) with an interior low-leg patch -> must be excluded!
                if (wx - (-2.00)).abs() < 0.35 && (wy - 1.00).abs() < 0.35 {
                    wz = if (wx - (-1.95)).abs() < 0.03 && (wy - 0.95).abs() < 0.03 {
                        FLOOR_Z + 0.12
                    } else {
                        FLOOR_Z + 0.52
                    };
                }
                points_world.push([wx, wy, wz]);
            }
        }
        let frame = RgbdFrame {
            width: w,
            height: h,
            rgb: vec![120u8; (w * h * 3) as usize],
            depth_m: vec![2.5f32; (w * h) as usize],
            points_world,
            valid_mask,
            cam,
        };

        let scan = scan_floor_from_cameras(&[&frame], &[], FLOOR_Z);
        assert_eq!(scan.dynamic_obstacles_xy_r.len(), 1, "expected only open-air corridor object: {:?}", scan.dynamic_obstacles_xy_r);
        let (obs_xy, obs_r) = scan.dynamic_obstacles_xy_r[0];
        assert!((obs_xy[0] - (-1.00)).abs() < 0.04 && (obs_xy[1] - (-0.35)).abs() < 0.04);

        // Plan A* route straight across the dropped corridor object -> MUST dynamically detour cleanly!
        let path = plan_room_path_with_obstacles([-1.00, -0.95], [-1.00, 0.25], &scan.dynamic_obstacles_xy_r);
        assert!(path.len() >= 3, "expected detour around live floor obstacle, got {:?}", path);
        for seg in path.windows(2) {
            for k in 0..=10 {
                let t = k as f64 / 10.0;
                let px = seg[0][0] * (1.0 - t) + seg[1][0] * t;
                let py = seg[0][1] * (1.0 - t) + seg[1][1] * t;
                assert!(
                    is_point_free_with_obstacles(px, py, &scan.dynamic_obstacles_xy_r),
                    "detour clipped floor obstacle ({obs_xy:?}, r={obs_r:.2}) at ({px:.2}, {py:.2})"
                );
            }
        }

        // Verify nearest-side docking: approaching floor yoga block [-0.72, -1.28] from [-0.95, -0.18]
        // must dock on the open +Y front side (facing roughly -90 deg), NOT in the kitchen nook x > -0.34!
        let yoga_obs = [([-0.72, -1.28], 0.12)];
        let dock = crate::control::navigation::compute_dock_pose_for_target(
            [-0.72, -1.28, FLOOR_Z],
            FLOOR_Z,
            None,
            0.58,
            Some([-0.95, -0.18]),
            &yoga_obs,
        );
        assert!(dock[0] <= -0.34, "dock drifted into dead-end kitchen nook: {:?}", dock);
        assert!(dock[1] > -0.90, "expected front (+Y) approach toward Valet, got {:?}", dock);
        assert!(dock[2] < -0.5 && dock[2] > -2.6, "expected Valet facing block (~-90 deg), got yaw={:.1} deg", dock[2].to_degrees());
    }
}
