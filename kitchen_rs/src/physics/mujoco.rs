//! Safe Rust FFI wrapper over MuJoCo 3.17.0 via `csrc/mujoco_shim.c`.
//!
//! Strictly enforces the real-robot sensor boundary for control & perception:
//! `get_proprio()` and `compute_arm_kinematics()` query a robot-only shadow `mjData`
//! (`dyn_d`) so joint mass matrices, bias forces, and link spheres never leak external object poses.

use anyhow::{Result, bail};
use glam::{Mat3, Vec3};
use nalgebra::{Matrix3, SMatrix, SVector, Vector3};
use std::ffi::{CStr, CString, c_char, c_int};
use std::path::Path;

pub const MAX_LINK_BODIES: usize = 11;
const GEOM_NAME_LEN: usize = 48;

/// Conservative URDF link collision radii [m] for robot self-filtering in RGB-D point clouds.
pub const PANDA_LINK_RADII: [f64; MAX_LINK_BODIES] = [
    0.095, 0.085, 0.085, 0.085, 0.085, 0.075, 0.075, 0.068, 0.075, 0.036, 0.036,
];

pub const PANDA_Q_MIN: [f64; 7] = [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973];
pub const PANDA_Q_MAX: [f64; 7] = [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973];
pub const PANDA_TORQUE_LIMIT: [f64; 7] = [87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0];
pub const PANDA_OBSERVATION_Q: [f64; 7] = [-0.55, -0.45, 0.0, -2.35, 0.0, 1.90, 0.905];
pub const PANDA_HOME_Q: [f64; 7] = [0.0, -0.40, 0.0, -2.25, 0.0, 1.85, 0.785];

#[repr(C)]
struct MjShimRaw {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MjProprioRaw {
    q: [f64; 7],
    qdot: [f64; 7],
    finger_width_m: f64,
    timestamp_s: f64,
    ee_pos: [f64; 3],
    ee_mat: [f64; 9],
    jp: [f64; 21],
    jr: [f64; 21],
    mass_m: [f64; 49],
    h_bias: [f64; 7],
    link_pos: [f64; MAX_LINK_BODIES * 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MjGeomSnapshotRaw {
    pos: [f32; 3],
    mat: [f32; 9],
    size: [f32; 3],
    rgba: [f32; 4],
    geom_type: i32,
    dataid: i32,
    group: i32,
    body_id: i32,
    name: [c_char; GEOM_NAME_LEN],
}

unsafe extern "C" {
    fn mj_shim_load_xml(xml_path: *const c_char, err_buf: *mut c_char, err_len: c_int) -> *mut MjShimRaw;
    fn mj_shim_free(s: *mut MjShimRaw);
    fn mj_shim_timestep(s: *const MjShimRaw) -> f64;
    fn mj_shim_reset(s: *mut MjShimRaw, q7: *const f64, settle_steps: c_int);
    fn mj_shim_step(s: *mut MjShimRaw, tau7: *const f64, grip_half_m: f64);
    fn mj_shim_get_proprio(s: *mut MjShimRaw, out: *mut MjProprioRaw);
    fn mj_shim_compute_arm_kinematics(
        s: *mut MjShimRaw,
        q7: *const f64,
        ee_pos: *mut f64,
        ee_mat: *mut f64,
        jp: *mut f64,
        jr: *mut f64,
        link_pos: *mut f64,
    );
    fn mj_shim_ngeom(s: *const MjShimRaw) -> c_int;
    fn mj_shim_get_geoms(s: *const MjShimRaw, out: *mut MjGeomSnapshotRaw, max_n: c_int) -> c_int;
    fn mj_shim_nmesh(s: *const MjShimRaw) -> c_int;
    fn mj_shim_mesh_face_count(s: *const MjShimRaw, mesh_id: c_int) -> c_int;
    fn mj_shim_extract_mesh_triangles(
        s: *const MjShimRaw,
        mesh_id: c_int,
        out_buf: *mut f32,
        max_faces: c_int,
    ) -> c_int;
    fn mj_shim_get_camera(
        s: *const MjShimRaw,
        cam_name: *const c_char,
        pos_out: *mut f64,
        mat_out: *mut f64,
        fovy_out: *mut f64,
    ) -> c_int;
    fn mj_shim_get_body_pose(
        s: *const MjShimRaw,
        body_name: *const c_char,
        pos_out: *mut f64,
        mat_out: *mut f64,
    ) -> c_int;
    fn mj_shim_get_joint_qpos(
        s: *const MjShimRaw,
        joint_name: *const c_char,
        out_val: *mut f64,
    ) -> c_int;
    #[allow(dead_code)]
    fn mj_shim_set_body_free_pos(
        s: *mut MjShimRaw,
        joint_name: *const c_char,
        xyz: *const f64,
    ) -> c_int;
}

/// Robot-only proprioceptive snapshot (zero external scene ground-truth).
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

/// MuJoCo geom primitive types (matching `mjtGeom` enum in `mjmodel.h`).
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

/// Render-ready snapshot of a single MuJoCo geom in world coordinates.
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
    pub rot: Mat3, // MuJoCo OpenGL camera-to-world rotation matrix (+X right, +Y up, -Z forward)
    pub fovy_deg: f32,
}

/// Compiled MuJoCo triangle mesh (`[px, py, pz, nx, ny, nz]` per vertex, 3 vertices/face).
#[derive(Clone, Debug)]
pub struct RawMeshData {
    pub vertices_p3_n3: Vec<f32>,
}

/// Owned handle to a live MuJoCo 3.17.0 physics instance.
pub struct MujocoSim {
    raw: *mut MjShimRaw,
    dt: f64,
}

// SAFETY: `MujocoSim` owns its `mjModel`/`mjData` exclusively; caller synchronizes via `&mut self` / `Mutex`.
unsafe impl Send for MujocoSim {}

impl Drop for MujocoSim {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { mj_shim_free(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

impl MujocoSim {
    pub fn load_xml(xml_path: &Path) -> Result<Self> {
        let path_str = xml_path
            .to_str()
            .ok_or_else(|| anyhow::anyhow!("Invalid UTF-8 XML path"))?;
        let c_path = CString::new(path_str)?;
        let mut err_buf = vec![0i8; 1024];
        let raw = unsafe {
            mj_shim_load_xml(c_path.as_ptr(), err_buf.as_mut_ptr(), err_buf.len() as c_int)
        };
        if raw.is_null() {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                .to_string_lossy()
                .to_string();
            bail!("MuJoCo XML load failed for {}: {}", path_str, msg);
        }
        let dt = unsafe { mj_shim_timestep(raw) };
        Ok(Self { raw, dt })
    }

    pub fn dt(&self) -> f64 {
        self.dt
    }

    pub fn reset(&mut self, q_init: &[f64; 7], settle_steps: usize) {
        unsafe {
            mj_shim_reset(self.raw, q_init.as_ptr(), settle_steps as c_int);
        }
    }

    pub fn step(&mut self, tau: &SVector<f64, 7>, grip_half_m: f64) {
        let mut t_clamped = [0.0f64; 7];
        for i in 0..7 {
            t_clamped[i] = tau[i].clamp(-PANDA_TORQUE_LIMIT[i], PANDA_TORQUE_LIMIT[i]);
        }
        unsafe {
            mj_shim_step(self.raw, t_clamped.as_ptr(), grip_half_m);
        }
    }

    pub fn get_proprio(&mut self) -> ProprioState {
        let mut raw_p = unsafe { std::mem::zeroed::<MjProprioRaw>() };
        unsafe { mj_shim_get_proprio(self.raw, &mut raw_p) };

        let q = SVector::<f64, 7>::from_column_slice(&raw_p.q);
        let qdot = SVector::<f64, 7>::from_column_slice(&raw_p.qdot);
        let ee_pos = Vector3::new(raw_p.ee_pos[0], raw_p.ee_pos[1], raw_p.ee_pos[2]);
        let ee_rot = Matrix3::from_row_slice(&raw_p.ee_mat);
        let jp = SMatrix::<f64, 3, 7>::from_row_slice(&raw_p.jp);
        let jr = SMatrix::<f64, 3, 7>::from_row_slice(&raw_p.jr);
        let mass_m = SMatrix::<f64, 7, 7>::from_row_slice(&raw_p.mass_m);
        let h_bias = SVector::<f64, 7>::from_column_slice(&raw_p.h_bias);

        let mut link_spheres = Vec::with_capacity(MAX_LINK_BODIES);
        for i in 0..MAX_LINK_BODIES {
            let p = Vector3::new(
                raw_p.link_pos[3 * i],
                raw_p.link_pos[3 * i + 1],
                raw_p.link_pos[3 * i + 2],
            );
            link_spheres.push((p, PANDA_LINK_RADII[i]));
        }

        ProprioState {
            q,
            qdot,
            finger_width_m: raw_p.finger_width_m,
            timestamp_s: raw_p.timestamp_s,
            ee_pos,
            ee_rot,
            jp,
            jr,
            mass_m,
            h_bias,
            link_spheres,
        }
    }

    /// Robot-only URDF forward kinematics + Jacobians at an arbitrary joint config `q`.
    pub fn compute_arm_kinematics(
        &mut self,
        q: &SVector<f64, 7>,
    ) -> (Vector3<f64>, Matrix3<f64>, SMatrix<f64, 3, 7>, SMatrix<f64, 3, 7>, Vec<(Vector3<f64>, f64)>) {
        let q_arr: [f64; 7] = [q[0], q[1], q[2], q[3], q[4], q[5], q[6]];
        let mut ee_pos = [0.0f64; 3];
        let mut ee_mat = [0.0f64; 9];
        let mut jp = [0.0f64; 21];
        let mut jr = [0.0f64; 21];
        let mut link_pos = [0.0f64; MAX_LINK_BODIES * 3];
        unsafe {
            mj_shim_compute_arm_kinematics(
                self.raw,
                q_arr.as_ptr(),
                ee_pos.as_mut_ptr(),
                ee_mat.as_mut_ptr(),
                jp.as_mut_ptr(),
                jr.as_mut_ptr(),
                link_pos.as_mut_ptr(),
            );
        }
        let mut spheres = Vec::with_capacity(MAX_LINK_BODIES);
        for i in 0..MAX_LINK_BODIES {
            spheres.push((
                Vector3::new(link_pos[3 * i], link_pos[3 * i + 1], link_pos[3 * i + 2]),
                PANDA_LINK_RADII[i],
            ));
        }
        (
            Vector3::new(ee_pos[0], ee_pos[1], ee_pos[2]),
            Matrix3::from_row_slice(&ee_mat),
            SMatrix::<f64, 3, 7>::from_row_slice(&jp),
            SMatrix::<f64, 3, 7>::from_row_slice(&jr),
            spheres,
        )
    }

    pub fn snapshot_geoms(&self) -> Vec<GeomSnapshot> {
        let n = unsafe { mj_shim_ngeom(self.raw) } as usize;
        let mut buf = vec![unsafe { std::mem::zeroed::<MjGeomSnapshotRaw>() }; n];
        let got = unsafe { mj_shim_get_geoms(self.raw, buf.as_mut_ptr(), n as c_int) } as usize;
        let mut out = Vec::with_capacity(got);
        for r in &buf[..got] {
            let name = unsafe { CStr::from_ptr(r.name.as_ptr()) }
                .to_string_lossy()
                .to_string();
            // Convert row-major MuJoCo 3x3 to glam::Mat3 (column-major!)
            let rot = Mat3::from_cols(
                Vec3::new(r.mat[0], r.mat[3], r.mat[6]),
                Vec3::new(r.mat[1], r.mat[4], r.mat[7]),
                Vec3::new(r.mat[2], r.mat[5], r.mat[8]),
            );
            out.push(GeomSnapshot {
                pos: Vec3::from_array(r.pos),
                rot,
                size: Vec3::from_array(r.size),
                rgba: r.rgba,
                geom_type: GeomType::from(r.geom_type),
                dataid: r.dataid,
                group: r.group,
                body_id: r.body_id,
                name,
            });
        }
        out
    }

    pub fn extract_all_meshes(&self) -> Vec<RawMeshData> {
        let nmesh = unsafe { mj_shim_nmesh(self.raw) } as usize;
        let mut out = Vec::with_capacity(nmesh);
        for mid in 0..nmesh {
            let nfaces = unsafe { mj_shim_mesh_face_count(self.raw, mid as c_int) } as usize;
            let mut buf = vec![0.0f32; nfaces * 3 * 6];
            if nfaces > 0 {
                unsafe {
                    mj_shim_extract_mesh_triangles(
                        self.raw,
                        mid as c_int,
                        buf.as_mut_ptr(),
                        nfaces as c_int,
                    );
                }
            }
            out.push(RawMeshData { vertices_p3_n3: buf });
        }
        out
    }

    pub fn get_camera(&self, name: &str) -> Option<CameraPose> {
        let c_name = CString::new(name).ok()?;
        let mut pos = [0.0f64; 3];
        let mut mat = [0.0f64; 9];
        let mut fovy = 45.0f64;
        let ok = unsafe {
            mj_shim_get_camera(
                self.raw,
                c_name.as_ptr(),
                pos.as_mut_ptr(),
                mat.as_mut_ptr(),
                &mut fovy,
            )
        };
        if ok == 0 {
            return None;
        }
        let rot = Mat3::from_cols(
            Vec3::new(mat[0] as f32, mat[3] as f32, mat[6] as f32),
            Vec3::new(mat[1] as f32, mat[4] as f32, mat[7] as f32),
            Vec3::new(mat[2] as f32, mat[5] as f32, mat[8] as f32),
        );
        Some(CameraPose {
            pos: Vec3::new(pos[0] as f32, pos[1] as f32, pos[2] as f32),
            rot,
            fovy_deg: fovy as f32,
        })
    }

    /// Physical simulator truth query (strictly for thermodynamics, tea scoring, & tests — NEVER perception/control!).
    pub fn get_body_pose(&self, name: &str) -> Option<(Vector3<f64>, Matrix3<f64>)> {
        let c_name = CString::new(name).ok()?;
        let mut pos = [0.0f64; 3];
        let mut mat = [0.0f64; 9];
        let ok = unsafe {
            mj_shim_get_body_pose(self.raw, c_name.as_ptr(), pos.as_mut_ptr(), mat.as_mut_ptr())
        };
        if ok == 0 {
            return None;
        }
        Some((
            Vector3::new(pos[0], pos[1], pos[2]),
            Matrix3::from_row_slice(&mat),
        ))
    }

    pub fn get_joint_qpos(&self, name: &str) -> Option<f64> {
        let c_name = CString::new(name).ok()?;
        let mut val = 0.0f64;
        let ok = unsafe { mj_shim_get_joint_qpos(self.raw, c_name.as_ptr(), &mut val) };
        if ok == 0 { None } else { Some(val) }
    }

    #[allow(dead_code)]
    pub fn set_body_free_pos(&mut self, joint_name: &str, xyz: [f64; 3]) -> bool {
        let Ok(c_name) = CString::new(joint_name) else {
            return false;
        };
        unsafe { mj_shim_set_body_free_pos(self.raw, c_name.as_ptr(), xyz.as_ptr()) != 0 }
    }
}
