//! Interactive Orbit Camera Presets + Exact WebGPU `[0..1]` Right-Handed Projection Math.

use crate::physics::types::CameraPose;
use glam::{Mat4, Vec3, Vec4};

pub fn look_to_rh(eye: Vec3, dir: Vec3, up: Vec3) -> Mat4 {
    let f = dir.normalize();
    let s = f.cross(up).normalize();
    let u = s.cross(f);
    Mat4::from_cols(
        Vec4::new(s.x, u.x, -f.x, 0.0),
        Vec4::new(s.y, u.y, -f.y, 0.0),
        Vec4::new(s.z, u.z, -f.z, 0.0),
        Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
    )
}

pub fn look_at_rh(eye: Vec3, center: Vec3, up: Vec3) -> Mat4 {
    look_to_rh(eye, center - eye, up)
}

/// Exact right-handed perspective projection into WebGPU/Metal `[0..1]` depth.
pub fn perspective_rh(fov_y_radians: f32, aspect_ratio: f32, z_near: f32, z_far: f32) -> Mat4 {
    let (sin_fov, cos_fov) = (0.5 * fov_y_radians).sin_cos();
    let h = cos_fov / sin_fov;
    let w = h / aspect_ratio;
    let r = z_far / (z_near - z_far);
    Mat4::from_cols(
        Vec4::new(w, 0.0, 0.0, 0.0),
        Vec4::new(0.0, h, 0.0, 0.0),
        Vec4::new(0.0, 0.0, r, -1.0),
        Vec4::new(0.0, 0.0, r * z_near, 0.0),
    )
}

/// Exact right-handed orthographic projection into WebGPU/Metal `[0..1]` depth.
pub fn orthographic_rh(left: f32, right: f32, bottom: f32, top: f32, near: f32, far: f32) -> Mat4 {
    let rcp_w = 1.0 / (right - left);
    let rcp_h = 1.0 / (top - bottom);
    let r = 1.0 / (near - far);
    Mat4::from_cols(
        Vec4::new(2.0 * rcp_w, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 2.0 * rcp_h, 0.0, 0.0),
        Vec4::new(0.0, 0.0, r, 0.0),
        Vec4::new(-(left + right) * rcp_w, -(top + bottom) * rcp_h, r * near, 1.0),
    )
}

#[derive(Clone, Debug)]
pub struct OrbitCamera {
    pub target: Vec3,
    pub distance: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub fovy_deg: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self::preset_apartment_hero()
    }
}

impl OrbitCamera {
    /// Full sunlit studio apartment hero view framing Kitchen + Chef, Bedroom + Bed + Valet, and Lounge!
    pub fn preset_apartment_hero() -> Self {
        Self {
            target: Vec3::new(-0.76, 0.08, -0.22),
            distance: 3.65,
            yaw: -2.68,
            pitch: 0.58,
            fovy_deg: 46.0,
        }
    }

    pub fn preset_overview() -> Self {
        Self {
            target: Vec3::new(0.45, -0.02, 0.18),
            distance: 1.92,
            yaw: -3.04,
            pitch: 0.56,
            fovy_deg: 45.0,
        }
    }

    pub fn preset_bedroom_closeup() -> Self {
        Self {
            target: Vec3::new(-1.62, 1.15, -0.22),
            distance: 1.75,
            yaw: -2.02,
            pitch: 0.52,
            fovy_deg: 46.0,
        }
    }

    pub fn preset_overhead() -> Self {
        Self {
            target: Vec3::new(-0.85, 0.10, -0.45),
            distance: 4.35,
            yaw: 0.0,
            pitch: 1.48,
            fovy_deg: 48.0,
        }
    }

    pub fn preset_tea_closeup() -> Self {
        Self {
            target: Vec3::new(0.46, -0.10, 0.09),
            distance: 0.74,
            yaw: -2.18,
            pitch: 0.42,
            fovy_deg: 42.0,
        }
    }

    pub fn preset_cloth_closeup() -> Self {
        Self {
            target: Vec3::new(0.25, 0.02, 0.03),
            distance: 0.72,
            yaw: -3.02,
            pitch: 0.62,
            fovy_deg: 44.0,
        }
    }

    #[allow(dead_code)]
    pub fn preset_left_station() -> Self {
        Self::preset_bedroom_closeup()
    }

    #[allow(dead_code)]
    pub fn preset_right_cooking() -> Self {
        Self::preset_overview()
    }

    pub fn eye_pos(&self) -> Vec3 {
        let cp = self.pitch.cos();
        let offset = Vec3::new(
            self.distance * cp * self.yaw.cos(),
            self.distance * cp * self.yaw.sin(),
            self.distance * self.pitch.sin(),
        );
        self.target + offset
    }

    pub fn view_proj(&self, aspect: f32) -> (Mat4, Vec3, Vec3) {
        let eye = self.eye_pos();
        let fwd = (self.target - eye).normalize();
        let view = look_at_rh(eye, self.target, Vec3::Z);
        let proj = perspective_rh(self.fovy_deg.to_radians(), aspect.max(0.1), 0.04, 14.0);
        (proj * view, eye, fwd)
    }

    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.007;
        self.pitch = (self.pitch + dy * 0.007).clamp(0.08, 1.52);
    }

    pub fn pan(&mut self, dx: f32, dy: f32) {
        let eye = self.eye_pos();
        let fwd = (self.target - eye).normalize();
        let right = fwd.cross(Vec3::Z).normalize_or_zero();
        let up = right.cross(fwd).normalize_or_zero();
        let scale = self.distance * 0.0014;
        self.target += (-right * dx + up * dy) * scale;
    }

    pub fn zoom(&mut self, delta: f32) {
        self.distance = (self.distance * (1.0 - delta * 0.10)).clamp(0.32, 6.8);
    }
}

/// Exact view-projection matching a MuJoCo OpenGL `CameraPose` (+X right, +Y up, -Z forward).
pub fn mujoco_camera_view_proj(cam: &CameraPose, aspect: f32) -> (Mat4, Vec3, Vec3) {
    let up = cam.rot.y_axis;
    let fwd = -cam.rot.z_axis;
    let view = look_to_rh(cam.pos, fwd, up);
    let proj = perspective_rh(cam.fovy_deg.to_radians(), aspect.max(0.1), 0.04, 8.0);
    (proj * view, cam.pos, fwd)
}
