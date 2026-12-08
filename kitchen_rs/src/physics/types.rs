//! Strongly-typed Robot & MuJoCo Scene Data Types (Dual-Arm Ready).

use glam::{Mat3, Vec3};
use nalgebra::{Matrix3, SMatrix, SVector, Vector3};
use serde::{Deserialize, Serialize};

pub const MAX_LINK_BODIES: usize = 11;

/// Conservative URDF link collision radii [m] for robot self-filtering & inter-arm safety.
pub const PANDA_LINK_RADII: [f64; MAX_LINK_BODIES] = [
    0.095, 0.085, 0.085, 0.085, 0.085, 0.075, 0.075, 0.068, 0.075, 0.036, 0.036,
];

pub const PANDA_Q_MIN: [f64; 7] = [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973];
pub const PANDA_Q_MAX: [f64; 7] = [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973];
pub const PANDA_TORQUE_LIMIT: [f64; 7] = [87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0];

/// Camera-clear tucked observation postures for Left (+Y) and Right (-Y) Panda arms.
pub const PANDA_LEFT_OBS_Q: [f64; 7] = [0.50, -0.46, 0.0, -2.35, 0.0, 1.90, 0.785];
pub const PANDA_RIGHT_OBS_Q: [f64; 7] = [-0.50, -0.46, 0.0, -2.35, 0.0, 1.90, 0.785];

/// Identifies either arm in the bimanual kitchen cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ArmId {
    Left = 0,
    Right = 1,
}

impl ArmId {
    #[allow(dead_code)]
    pub const ALL: [ArmId; 2] = [ArmId::Left, ArmId::Right];

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn other(self) -> ArmId {
        match self {
            ArmId::Left => ArmId::Right,
            ArmId::Right => ArmId::Left,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ArmId::Left => "left",
            ArmId::Right => "right",
        }
    }

    #[allow(dead_code)]
    pub fn wrist_cam_name(self) -> &'static str {
        match self {
            ArmId::Left => "left_wrist_cam",
            ArmId::Right => "right_wrist_cam",
        }
    }

    pub fn observation_q(self) -> [f64; 7] {
        match self {
            ArmId::Left => PANDA_LEFT_OBS_Q,
            ArmId::Right => PANDA_RIGHT_OBS_Q,
        }
    }

    pub fn home_q(self) -> [f64; 7] {
        match self {
            ArmId::Left => [0.12, -0.40, 0.0, -2.25, 0.0, 1.85, 0.785],
            ArmId::Right => [-0.12, -0.40, 0.0, -2.25, 0.0, 1.85, 0.785],
        }
    }

    /// Select the nearest arm for an arbitrary world-space `(x, y)` target.
    pub fn nearest_for_y(y_m: f64) -> ArmId {
        if y_m >= 0.0 {
            ArmId::Left
        } else {
            ArmId::Right
        }
    }
}

/// Robot-only single-arm proprioceptive snapshot (zero external scene ground-truth).
#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct ProprioState {
    pub q: SVector<f64, 7>,
    pub qdot: SVector<f64, 7>,
    pub finger_width_m: f64,
    pub timestamp_s: f64,
    pub ee_pos: Vector3<f64>,
    pub ee_rot: Matrix3<f64>,
    pub jp: SMatrix<f64, 3, 7>,
    pub jr: SMatrix<f64, 3, 7>,
    pub mass_m: SMatrix<f64, 7, 7>,
    pub h_bias: SVector<f64, 7>,
    pub link_spheres: Vec<(Vector3<f64>, f64)>,
}

/// Combined bimanual proprioceptive snapshot computed in one zero-collision pass.
#[derive(Clone, Debug)]
pub struct DualArmProprio {
    pub left: ProprioState,
    pub right: ProprioState,
}

impl DualArmProprio {
    pub fn arm(&self, id: ArmId) -> &ProprioState {
        match id {
            ArmId::Left => &self.left,
            ArmId::Right => &self.right,
        }
    }

    /// Combined URDF link spheres of BOTH arms for RGB-D self-filtering.
    pub fn all_link_spheres(&self) -> Vec<(Vector3<f64>, f64)> {
        let mut all = Vec::with_capacity(self.left.link_spheres.len() + self.right.link_spheres.len());
        all.extend_from_slice(&self.left.link_spheres);
        all.extend_from_slice(&self.right.link_spheres);
        all
    }
}

/// 4-DoF Holonomic Mobile Base + Torso Lift state for Valet (`x, y, yaw, lift`).
#[derive(Clone, Copy, Debug, Default)]
#[allow(dead_code)]
pub struct MobileBaseState {
    pub x: f64,
    pub y: f64,
    pub yaw: f64,
    pub lift: f64,
    pub vx: f64,
    pub vy: f64,
    pub vyaw: f64,
    pub vlift: f64,
}

impl MobileBaseState {
    #[allow(dead_code)]
    pub fn as_cmd4(self) -> [f64; 4] {
        [self.x, self.y, self.yaw, self.lift]
    }
}

/// Complete 2-Robot Household Proprioception (Chef Kitchen Dual-Arm + Valet Mobile Dual-Arm).
#[derive(Clone, Debug)]
pub struct HouseholdProprio {
    pub chef: DualArmProprio,
    pub valet_arms: DualArmProprio,
    pub valet_base: MobileBaseState,
}

impl HouseholdProprio {
    /// Returns all 4 arm proprio snapshots in index order `[left, right, mob_left, mob_right]`.
    pub fn all_arms(&self) -> [&ProprioState; 4] {
        [
            &self.chef.left,
            &self.chef.right,
            &self.valet_arms.left,
            &self.valet_arms.right,
        ]
    }

    /// Combined URDF link spheres for ALL 4 arms + Valet mobile chassis/column (100% robot proprioception!).
    pub fn all_robot_link_spheres(&self) -> Vec<(Vector3<f64>, f64)> {
        let mut all = Vec::with_capacity(52);
        all.extend_from_slice(&self.chef.left.link_spheres);
        all.extend_from_slice(&self.chef.right.link_spheres);
        all.extend_from_slice(&self.valet_arms.left.link_spheres);
        all.extend_from_slice(&self.valet_arms.right.link_spheres);
        // Valet mobile chassis, telescoping torso mast, shoulder bar & head mast from base proprioception
        let bx = self.valet_base.x;
        let by = self.valet_base.y;
        let lift = self.valet_base.lift;
        all.push((Vector3::new(bx, by, -0.70), 0.31));
        all.push((Vector3::new(bx, by, -0.45), 0.24));
        all.push((Vector3::new(bx, by, -0.22 + lift), 0.24));
        all.push((Vector3::new(bx, by, 0.02 + lift), 0.22));
        all.push((Vector3::new(bx, by, 0.22 + lift), 0.18));
        all
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeomType {
    Plane = 0,
    Sphere = 2,
    Capsule = 3,
    Cylinder = 5,
    Box = 6,
    Mesh = 7,
    Other = 99,
}

impl From<i32> for GeomType {
    fn from(v: i32) -> Self {
        match v {
            0 => GeomType::Plane,
            2 => GeomType::Sphere,
            3 => GeomType::Capsule,
            5 => GeomType::Cylinder,
            6 => GeomType::Box,
            7 => GeomType::Mesh,
            _ => GeomType::Other,
        }
    }
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct GeomSnapshot {
    pub pos: Vec3,
    pub rot: Mat3,
    pub size: Vec3,
    pub rgba: [f32; 4],
    pub geom_type: GeomType,
    pub dataid: i32,
    pub group: i32,
    pub body_id: i32,
    pub name: String,
}

#[derive(Clone, Debug)]
pub struct CameraPose {
    pub pos: Vec3,
    pub rot: Mat3, // MuJoCo OpenGL camera-to-world rotation (+X right, +Y up, -Z forward)
    pub fovy_deg: f32,
}

#[derive(Clone, Debug)]
pub struct RawMeshData {
    pub vertices_p3_n3: Vec<f32>,
}
