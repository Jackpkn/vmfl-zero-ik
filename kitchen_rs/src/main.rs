mod agent;
mod app;
mod control;
mod perception;
mod physics;
mod render;
mod scene;

use crate::agent::loop_agent::ClosedLoopKitchenAgent;
use crate::agent::vlm::VlmProvider;
use crate::app::{WorkerCommand, run_interactive_metal_window};
use crate::control::primitives::{SharedRenderSnapshot, UniversalPrimitives};
use crate::physics::mujoco::{MujocoSim, PANDA_OBSERVATION_Q};
use crate::render::camera::OrbitCamera;
use crate::render::engine::KitchenRenderer;
use crate::scene::kitchen_mjcf::{FullKitchenConfig, generate_full_kitchen_xml};
use anyhow::Result;
use clap::Parser;
use image::{ImageBuffer, Rgb};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::sync::mpsc;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(
    name = "kitchen_rs",
    about = "Native Rust + Apple Metal PBR Full-Kitchen Robotics Simulator (2,500+ Hz MuJoCo Physics + 120 FPS Metal Shadows)"
)]
struct Cli {
    /// VLM backend for open-ended natural-language tasks: auto|gemini|vertex|openai|anthropic
    #[arg(long, default_value = "auto")]
    backend: String,

    /// Optional VLM model override (e.g. gemini-3.8-flash, gemini-4-argon, gpt-4o, claude-sonnet-4-6)
    #[arg(long)]
    model: Option<String>,

    /// Run headless benchmark (Physics Hz, Full Control Hz, Metal PBR+Shadow+Depth FPS) and exit
    #[arg(long)]
    benchmark: bool,

    /// Run full autonomous tea-making demo (headless if --headless, else live in Metal window)
    #[arg(long)]
    demo_tea: bool,

    /// Run a single natural-language task via VLM and exit (headless if --headless)
    #[arg(long)]
    task: Option<String>,

    /// Render a high-res 1280x820 Metal PBR preview PNG (with soft shadows & glowing burner) and exit
    #[arg(long)]
    render_preview: Option<PathBuf>,

    /// Run without opening a macOS GUI window (for benchmarks, CI, or headless tea verification)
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

fn build_kitchen_sim(cfg: &FullKitchenConfig) -> Result<MujocoSim> {
    let mesh_dir = locate_panda_mesh_dir();
    let xml = generate_full_kitchen_xml(cfg, &mesh_dir);
    let gen_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("generated_full_kitchen.xml");
    if let Some(parent) = gen_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&gen_path, xml)?;
    let mut sim = MujocoSim::load_xml(&gen_path)?;
    sim.reset(&PANDA_OBSERVATION_Q, 30);
    Ok(sim)
}

fn run_m4_benchmark(sim: &mut MujocoSim, cfg: &FullKitchenConfig) -> Result<()> {
    println!("======================================================================");
    println!(" Apple Silicon M4 Benchmark — Native Rust MuJoCo FFI + Metal PBR RGB-D");
    println!("======================================================================");

    // 1. Raw C MuJoCo step throughput via Rust FFI
    let q_hold = sim.get_proprio().q;
    let t0 = Instant::now();
    for _ in 0..2000 {
        let st = sim.get_proprio();
        let tau = st.h_bias + 60.0 * (q_hold - st.q) - 12.0 * st.qdot;
        sim.step(&tau, 0.04);
    }
    let dt_ctrl = t0.elapsed().as_secs_f64();
    println!(
        "  2000x Full Rust Control + Shadow URDF Proprio + MuJoCo Step : {:6.1} ms ({:6.0} Hz)",
        dt_ctrl * 1000.0,
        2000.0 / dt_ctrl
    );

    // 2. Native Apple Metal PBR + 2048x2048 Soft Shadow Map + Linear Metric Depth RGB-D Capture!
    let raw_meshes = sim.extract_all_meshes();
    let mut gpu = KitchenRenderer::new_headless(&raw_meshes)?;
    let cam = sim.get_camera("overhead_cam").expect("overhead_cam");
    let geoms = sim.snapshot_geoms();
    let mut thermal = crate::scene::tea_thermodynamics::KitchenThermalState::default();
    thermal.update(sim, cfg, 0.016);

    // Warmup 3 frames
    for _ in 0..3 {
        let _ = gpu.capture_rgbd(&cam, 640, 480, &geoms, &thermal, false)?;
    }

    let n_frames = 30usize;
    let t1 = Instant::now();
    for _ in 0..n_frames {
        let _ = gpu.capture_rgbd(&cam, 640, 480, &geoms, &thermal, false)?;
    }
    let dt_rgbd = t1.elapsed().as_secs_f64();
    let ms_rgbd = (dt_rgbd / n_frames as f64) * 1000.0;
    println!(
        "  640x480 Metal PBR + 2048 Shadow + Depth + 3D Unproject      : {:6.2} ms/frame ({:5.1} FPS)",
        ms_rgbd,
        1000.0 / ms_rgbd
    );

    // 3. 1280x820 HD Metal PBR Render (without CPU readback, matching live window speed!)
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
    let dt_hd = t2.elapsed().as_secs_f64();
    let ms_hd = (dt_hd / n_hd as f64) * 1000.0;
    println!(
        "  1280x820 Live Metal PBR + 2048 Soft Shadow Window Pass      : {:6.2} ms/frame ({:5.0} FPS)",
        ms_hd,
        1000.0 / ms_hd
    );
    println!("======================================================================");
    Ok(())
}

fn main() -> Result<()> {
    // Load .env from repo root or current working dir cleanly
    let repo_env = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join(".env");
    let _ = dotenvy::from_path(&repo_env);
    let _ = dotenvy::dotenv();

    let cli = Cli::parse();
    let mut cfg = if cli.randomize {
        FullKitchenConfig::randomized(cli.seed)
    } else {
        FullKitchenConfig::default()
    };

    let mut sim = build_kitchen_sim(&cfg)?;

    if cli.benchmark {
        return run_m4_benchmark(&mut sim, &cfg);
    }

    if let Some(out_png) = cli.render_preview {
        let raw_meshes = sim.extract_all_meshes();
        let mut gpu = KitchenRenderer::new_headless(&raw_meshes)?;
        let geoms = sim.snapshot_geoms();
        let mut thermal = crate::scene::tea_thermodynamics::KitchenThermalState::default();
        thermal.update(&sim, &cfg, 0.016);
        // Showcase glowing burner + rising boiling steam in preview render!
        thermal.burner_power = 0.92;
        thermal.water_temp_c = 98.0;
        thermal.steam_intensity = 0.95;
        let cam = OrbitCamera::preset_overview();
        let (vp, eye, fwd) = cam.view_proj(1280.0 / 820.0);
        let rgb = gpu.capture_rgb_from_view(vp, eye, fwd, 1280, 820, &geoms, &thermal)?;
        let img: ImageBuffer<Rgb<u8>, Vec<u8>> =
            ImageBuffer::from_raw(1280, 820, rgb).expect("valid rgb buffer");
        img.save(&out_png)?;
        println!("Saved 1280x820 Metal PBR preview PNG to {}", out_png.display());
        return Ok(());
    }

    let raw_meshes = sim.extract_all_meshes();
    let initial_geoms = sim.snapshot_geoms();
    let mut initial_thermal = crate::scene::tea_thermodynamics::KitchenThermalState::default();
    initial_thermal.update(&sim, &cfg, 0.016);

    let snapshot = Arc::new(RwLock::new(SharedRenderSnapshot {
        geoms: initial_geoms,
        thermal: initial_thermal,
        ..Default::default()
    }));
    let sim_arc = Arc::new(Mutex::new(sim));

    if cli.headless {
        let offscreen = KitchenRenderer::new_headless(&raw_meshes)?;
        let prims = UniversalPrimitives::new(sim_arc, cfg, snapshot, false);
        let mut agent = ClosedLoopKitchenAgent::new(prims, offscreen);
        if cli.demo_tea {
            agent.run_autonomous_make_tea_demo()?;
        } else if let Some(task) = cli.task {
            let provider = VlmProvider::from_mode(&cli.backend, cli.model)?;
            agent.run_vlm_task(&provider, &task, cli.max_turns)?;
        }
        return Ok(());
    }

    // Live Interactive Mode: Metal 120 FPS window on main thread + Physics/VLM worker + Stdin console!
    let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCommand>();
    let cmd_tx_stdin = cmd_tx.clone();
    let cmd_tx_boot = cmd_tx.clone();

    let worker_sim = sim_arc.clone();
    let worker_snap = snapshot.clone();
    let worker_meshes = raw_meshes.clone();
    let backend_mode = cli.backend.clone();
    let model_override = cli.model.clone();
    let max_turns = cli.max_turns;
    let seed_base = cli.seed;

    std::thread::spawn(move || {
        let offscreen = match KitchenRenderer::new_headless(&worker_meshes) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("[Worker] Failed to init offscreen Metal RGB-D device: {e}");
                return;
            }
        };
        let prims = UniversalPrimitives::new(worker_sim.clone(), cfg.clone(), worker_snap.clone(), true);
        let mut agent = ClosedLoopKitchenAgent::new(prims, offscreen);
        let provider = VlmProvider::from_mode(&backend_mode, model_override.clone());
        match &provider {
            Ok(p) => println!("[VLM] Connected backend: {}", p.display_name()),
            Err(e) => println!("[VLM] Not configured yet ({e}) — press 'T' or type '/tea' to run autonomous tea demo!"),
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
                        FullKitchenConfig::randomized(seed_base + rand_idx)
                    } else {
                        FullKitchenConfig::default()
                    };
                    if let Ok(new_sim) = build_kitchen_sim(&cfg) {
                        *worker_sim.lock().unwrap() = new_sim;
                        agent.prims.cfg = cfg.clone();
                        agent.prims.observer.reset();
                        agent.prims.held_grip_half_m = 0.04;
                        if let Ok(mut snap) = worker_snap.write() {
                            snap.viz.executed_trail.clear();
                            snap.viz.planned_path.clear();
                            snap.thermal = Default::default();
                        }
                        agent.prims.publish_snapshot(None);
                        agent.prims.set_status("Scene reset cleanly.");
                    }
                }
                WorkerCommand::RunTask(task) => match &provider {
                    Ok(p) => {
                        if let Err(e) = agent.run_vlm_task(p, &task, max_turns) {
                            eprintln!("[Task Error] {e}");
                        }
                    }
                    Err(e) => {
                        eprintln!("[VLM Missing] {e}");
                    }
                },
            }
        }
    });

    // Startup triggers (--demo-tea or --task)
    if cli.demo_tea {
        let _ = cmd_tx_boot.send(WorkerCommand::RunMakeTeaDemo);
    } else if let Some(t) = cli.task {
        let _ = cmd_tx_boot.send(WorkerCommand::RunTask(t));
    }

    // Background interactive stdin prompt (type ANY kitchen task while watching 120 FPS Metal!)
    std::thread::spawn(move || {
        println!("======================================================================");
        println!(" Kitchen-RS Live Apple Metal PBR Robot Console");
        println!(" Window controls: Drag=Orbit | Right-Drag=Pan | Scroll=Zoom | 1/2/3=Cam | T=Make Tea | R=Reset");
        println!(" Terminal commands: /tea | /reset | /randomize | /quit | or type ANY task!");
        println!("======================================================================");
        let stdin = io::stdin();
        let mut stdout = io::stdout();
        loop {
            print!("\nKitchenTask> ");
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
                        "/tea" => {
                            let _ = cmd_tx_stdin.send(WorkerCommand::RunMakeTeaDemo);
                        }
                        "/reset" => {
                            let _ = cmd_tx_stdin.send(WorkerCommand::ResetScene(false));
                        }
                        "/randomize" => {
                            let _ = cmd_tx_stdin.send(WorkerCommand::ResetScene(true));
                        }
                        _ => {
                            let _ = cmd_tx_stdin.send(WorkerCommand::RunTask(s.to_string()));
                        }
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
    use crate::control::impedance::so3_log_error;
    use crate::render::camera::{look_at_rh, orthographic_rh, perspective_rh};
    use crate::scene::tea_thermodynamics::KitchenThermalState;
    use glam::{Vec3, Vec4};
    use nalgebra::{Matrix3, SVector};

    #[test]
    fn test_mujoco_kitchen_loads_and_proprio_is_exact() {
        let cfg = FullKitchenConfig::default();
        let mut sim = build_kitchen_sim(&cfg).expect("load full kitchen MJCF");
        let st = sim.get_proprio();
        assert!(st.ee_pos.z > 0.30 && st.ee_pos.z < 0.75, "ee_pos={:?}", st.ee_pos);
        assert!(st.finger_width_m > 0.065 && st.finger_width_m <= 0.085, "fw={}", st.finger_width_m);
        // Shadow kinematics must match live proprioception to sub-millimeter precision
        let (p_fk, r_fk, _, _, spheres) = sim.compute_arm_kinematics(&st.q);
        assert!((p_fk - st.ee_pos).norm() < 1e-4);
        assert!(so3_log_error(&st.ee_rot, &r_fk).norm() < 1e-4);
        assert_eq!(spheres.len(), 11);
        // Zero-drift hold step
        let q0 = st.q;
        let tau = st.h_bias + 80.0 * (q0 - st.q) - 16.0 * st.qdot;
        sim.step(&tau, 0.04);
        let st2 = sim.get_proprio();
        assert!((st2.q - q0).norm() < 0.02);
    }

    #[test]
    fn test_camera_webgpu_depth_range_0_to_1() {
        let eye = Vec3::new(0.0, 0.0, 2.0);
        let view = look_at_rh(eye, Vec3::ZERO, Vec3::Y);
        let proj = perspective_rh(60.0f32.to_radians(), 1.5, 0.5, 10.0);
        let vp = proj * view;
        // Point at z_near (distance 0.5 along -Z from eye => world z=1.5) -> ndc.z == 0.0
        let c_near = vp * Vec4::new(0.0, 0.0, 1.5, 1.0);
        assert!((c_near.z / c_near.w).abs() < 1e-5);
        // Point at z_far (distance 10.0 along -Z from eye => world z=-8.0) -> ndc.z == 1.0
        let c_far = vp * Vec4::new(0.0, 0.0, -8.0, 1.0);
        assert!(((c_far.z / c_far.w) - 1.0).abs() < 1e-5);

        let ortho = orthographic_rh(-1.0, 1.0, -1.0, 1.0, 0.5, 5.5);
        let o_near = ortho * Vec4::new(0.0, 0.0, -0.5, 1.0);
        let o_far = ortho * Vec4::new(0.0, 0.0, -5.5, 1.0);
        assert!(o_near.z.abs() < 1e-5);
        assert!((o_far.z - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_tea_thermodynamics_and_randomized_configs() {
        let cfg = FullKitchenConfig::randomized(123);
        let sim = build_kitchen_sim(&cfg).expect("load randomized kitchen MJCF");
        let mut thermal = KitchenThermalState::default();
        thermal.update(&sim, &cfg, 0.016);
        assert_eq!(thermal.burner_power, 0.0);
        assert!((thermal.water_temp_c - 22.0).abs() < 1.0);
        assert!(thermal.kettle_on_burner);
        assert_eq!(thermal.water_in_cup, 0);
        assert!(!thermal.tea_bag_in_cup);
    }

    #[test]
    fn test_vlm_json_parser_and_alias_hoisting() {
        let raw = "```json\n{\"reasoning\": \"Flip the terracotta cup\", \"primitive\": \"guarded_transport_and_place\", \"target_id\": 3, \"affordance_type\": \"flat_surface\", \"upside_down\": true, \"use_free_slot\": true}\n```";
        let dec = parse_decision_json(raw).expect("parse fenced VLM JSON");
        assert_eq!(dec.primitive, "guarded_transport_and_place");
        assert_eq!(dec.target_id, Some(3));
        assert_eq!(dec.params.get("invert").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(dec.params.get("use_free_slot").and_then(|v| v.as_bool()), Some(true));
        let _ = Matrix3::<f64>::identity();
        let _ = SVector::<f64, 7>::zeros();
    }
}
