//! Native 120+ FPS macOS Metal Interactive Dual-Arm Kitchen Window (`winit 0.30` + `wgpu 31`).

use crate::control::types::SharedRenderSnapshot;
use crate::physics::types::RawMeshData;
use crate::render::camera::OrbitCamera;
use crate::render::engine::KitchenRenderer;
use anyhow::Result;
use std::sync::mpsc::Sender;
use std::sync::{Arc, RwLock};
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowAttributes, WindowId};

#[derive(Clone, Debug)]
pub enum WorkerCommand {
    RunTask(String),
    RunMakeTeaDemo,
    RunFoldClothDemo,
    RunHouseholdDemo,
    ResetScene(bool),
    Quit,
}

struct WindowGpuState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    renderer: KitchenRenderer,
}

struct KitchenWindowApp {
    raw_meshes: Vec<RawMeshData>,
    snapshot: Arc<RwLock<SharedRenderSnapshot>>,
    cmd_tx: Sender<WorkerCommand>,
    gpu: Option<WindowGpuState>,
    camera: OrbitCamera,
    follow_valet: bool,
    dragging_left: bool,
    dragging_right: bool,
    last_cursor: Option<(f64, f64)>,
    last_frame: Instant,
    fps_accum_frames: u32,
    fps_accum_time: f32,
    live_fps: f32,
}

impl ApplicationHandler for KitchenWindowApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }
        let attrs = WindowAttributes::default()
            .with_title("Studio-RS Multi-Robot Apartment + NeDO [Apple Metal] (1-6: Cams | H: Household | T: Tea | F: Fold | R: Reset)")
            .with_inner_size(LogicalSize::new(1360.0, 840.0));
        let window = Arc::new(event_loop.create_window(attrs).expect("create macOS window"));
        let size = window.inner_size();

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle(
            Box::new(event_loop.owned_display_handle()),
        ));
        let surface = instance.create_surface(window.clone()).expect("create Metal surface");
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .expect("Metal adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("KitchenWindowMetal"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            default_queue: wgpu::QueueDescriptor::default(),
        }))
        .expect("Metal device");

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !matches!(f, wgpu::TextureFormat::Bgra8UnormSrgb | wgpu::TextureFormat::Rgba8UnormSrgb))
            .unwrap_or(caps.formats[0]);
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
            wgpu::PresentMode::Mailbox
        } else {
            wgpu::PresentMode::Fifo
        };
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let renderer = KitchenRenderer::from_device(device, queue, format, &self.raw_meshes)
            .expect("init KitchenRenderer");
        self.gpu = Some(WindowGpuState {
            window,
            surface,
            config,
            renderer,
        });
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                let _ = self.cmd_tx.send(WorkerCommand::Quit);
                event_loop.exit();
            }
            WindowEvent::Resized(new_size) => {
                if let Some(gpu) = &mut self.gpu {
                    if new_size.width > 0 && new_size.height > 0 {
                        gpu.config.width = new_size.width;
                        gpu.config.height = new_size.height;
                        gpu.surface.configure(&gpu.renderer.device, &gpu.config);
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                match button {
                    MouseButton::Left => self.dragging_left = pressed,
                    MouseButton::Right | MouseButton::Middle => self.dragging_right = pressed,
                    _ => {}
                }
                if !pressed {
                    self.last_cursor = None;
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some((lx, ly)) = self.last_cursor {
                    let dx = (position.x - lx) as f32;
                    let dy = (position.y - ly) as f32;
                    if self.dragging_left {
                        self.camera.orbit(dx, dy);
                    } else if self.dragging_right {
                        self.camera.pan(dx, dy);
                    }
                }
                if self.dragging_left || self.dragging_right {
                    self.last_cursor = Some((position.x, position.y));
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let scroll = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => (p.y as f32) * 0.02,
                };
                self.camera.zoom(scroll);
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if event.state == ElementState::Pressed {
                    if let PhysicalKey::Code(code) = event.physical_key {
                        match code {
                            KeyCode::Digit1 => {
                                self.follow_valet = false;
                                self.camera = OrbitCamera::preset_apartment_hero();
                            }
                            KeyCode::Digit2 => {
                                self.follow_valet = false;
                                self.camera = OrbitCamera::preset_overview();
                            }
                            KeyCode::Digit3 => {
                                self.follow_valet = false;
                                self.camera = OrbitCamera::preset_bedroom_closeup();
                            }
                            KeyCode::Digit4 => {
                                self.follow_valet = false;
                                self.camera = OrbitCamera::preset_overhead();
                            }
                            KeyCode::Digit5 => {
                                self.follow_valet = false;
                                self.camera = OrbitCamera::preset_tea_closeup();
                            }
                            KeyCode::Digit6 => {
                                self.follow_valet = !self.follow_valet;
                                println!("[UI] Follow-Valet camera: {}", if self.follow_valet { "ON" } else { "OFF" });
                            }
                            KeyCode::KeyH => {
                                println!("[UI] Triggered Concurrent Multi-Robot Household Demo (Chef Tea || Valet Bed Cloth Fold + Delivery)!");
                                let _ = self.cmd_tx.send(WorkerCommand::RunHouseholdDemo);
                            }
                            KeyCode::KeyT => {
                                println!("[UI] Triggered Bimanual Make-Tea demo!");
                                let _ = self.cmd_tx.send(WorkerCommand::RunMakeTeaDemo);
                            }
                            KeyCode::KeyF => {
                                println!("[UI] Triggered Bimanual NeDO Cloth Fold & Dough Knead demo!");
                                let _ = self.cmd_tx.send(WorkerCommand::RunFoldClothDemo);
                            }
                            KeyCode::KeyR => {
                                println!("[UI] Resetting full studio apartment scene...");
                                let _ = self.cmd_tx.send(WorkerCommand::ResetScene(false));
                            }
                            KeyCode::Escape => {
                                let _ = self.cmd_tx.send(WorkerCommand::Quit);
                                event_loop.exit();
                            }
                            _ => {}
                        }
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                let dt = self.last_frame.elapsed().as_secs_f32().min(0.05);
                self.last_frame = Instant::now();
                self.fps_accum_frames += 1;
                self.fps_accum_time += dt;
                if self.fps_accum_time >= 0.5 {
                    self.live_fps = self.fps_accum_frames as f32 / self.fps_accum_time;
                    self.fps_accum_frames = 0;
                    self.fps_accum_time = 0.0;
                    if let (Some(gpu), Ok(snap)) = (&self.gpu, self.snapshot.read()) {
                        gpu.window.set_title(&format!(
                            "Kitchen-RS Dual-Arm [Metal {:.0} FPS] | {} | {}",
                            self.live_fps,
                            snap.thermal.summary_line(),
                            snap.status_text
                        ));
                    }
                }

                if let Some(gpu) = &mut self.gpu {
                    let frame = match gpu.surface.get_current_texture() {
                        wgpu::CurrentSurfaceTexture::Success(f)
                        | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
                        _ => {
                            gpu.surface.configure(&gpu.renderer.device, &gpu.config);
                            return;
                        }
                    };
                    let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
                    let aspect = (gpu.config.width as f32) / (gpu.config.height.max(1) as f32);

                    if let Ok(snap) = self.snapshot.read() {
                        if self.follow_valet {
                            let target = glam::Vec3::new(
                                snap.viz.valet_base_xy[0],
                                snap.viz.valet_base_xy[1],
                                -0.22,
                            );
                            self.camera.target = self.camera.target.lerp(target, (dt * 6.0).min(1.0));
                            self.camera.distance = self.camera.distance.clamp(1.1, 2.3);
                        }
                        let (vp, eye, fwd) = self.camera.view_proj(aspect);
                        gpu.renderer.render_to_view(
                            &view,
                            gpu.config.width,
                            gpu.config.height,
                            vp,
                            eye,
                            fwd,
                            &snap.geoms,
                            &snap.deformables,
                            &snap.thermal,
                            Some(&snap.viz),
                            dt,
                        );
                    }
                    gpu.renderer.queue.present(frame);
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(gpu) = &self.gpu {
            gpu.window.request_redraw();
        }
    }
}

pub fn run_interactive_metal_window(
    raw_meshes: Vec<RawMeshData>,
    snapshot: Arc<RwLock<SharedRenderSnapshot>>,
    cmd_tx: Sender<WorkerCommand>,
) -> Result<()> {
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = KitchenWindowApp {
        raw_meshes,
        snapshot,
        cmd_tx,
        gpu: None,
        camera: OrbitCamera::preset_apartment_hero(),
        follow_valet: false,
        dragging_left: false,
        dragging_right: false,
        last_cursor: None,
        last_frame: Instant::now(),
        fps_accum_frames: 0,
        fps_accum_time: 0.0,
        live_fps: 60.0,
    };
    event_loop.run_app(&mut app)?;
    Ok(())
}
