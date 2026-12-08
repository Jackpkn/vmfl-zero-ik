//! Safe Rust FFI Wrapper over MuJoCo 3.17.0 (`csrc/mujoco_shim.c`), Dual-Arm Ready.

use crate::physics::types::{
    ArmId, CameraPose, DualArmProprio, GeomSnapshot, GeomType, HouseholdProprio, MAX_LINK_BODIES,
    MobileBaseState, PANDA_LINK_RADII, PANDA_TORQUE_LIMIT, ProprioState, RawMeshData,
};
use anyhow::{Result, bail};
use glam::{Mat3, Vec3};
use nalgebra::{Matrix3, SMatrix, SVector, Vector3};
use std::ffi::{CStr, CString, c_char, c_int};
use std::path::Path;

const GEOM_NAME_LEN: usize = 48;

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

#[repr(C)]
#[derive(Clone, Copy)]
struct MjMobileBaseStateRaw {
    pos: [f64; 4],
    vel: [f64; 4],
}

unsafe extern "C" {
    fn mj_shim_load_xml(xml_path: *const c_char, err_buf: *mut c_char, err_len: c_int) -> *mut MjShimRaw;
    fn mj_shim_free(s: *mut MjShimRaw);
    fn mj_shim_timestep(s: *const MjShimRaw) -> f64;
    fn mj_shim_num_arms(s: *const MjShimRaw) -> c_int;
    fn mj_shim_reset_dual(
        s: *mut MjShimRaw,
        q_left: *const f64,
        q_right: *const f64,
        settle_steps: c_int,
    );
    fn mj_shim_reset_household(
        s: *mut MjShimRaw,
        q_left: *const f64,
        q_right: *const f64,
        q_mob_left: *const f64,
        q_mob_right: *const f64,
        valet_base4: *const f64,
        settle_steps: c_int,
    );
    fn mj_shim_step_dual(
        s: *mut MjShimRaw,
        tau_left: *const f64,
        grip_left: f64,
        tau_right: *const f64,
        grip_right: f64,
    );
    fn mj_shim_step_household(
        s: *mut MjShimRaw,
        tau_left: *const f64,
        grip_left: f64,
        tau_right: *const f64,
        grip_right: f64,
        tau_mob_left: *const f64,
        grip_mob_left: f64,
        tau_mob_right: *const f64,
        grip_mob_right: f64,
        valet_base_cmd4: *const f64,
    );
    fn mj_shim_get_dual_proprio(
        s: *mut MjShimRaw,
        left_out: *mut MjProprioRaw,
        right_out: *mut MjProprioRaw,
    );
    fn mj_shim_get_household_proprio(
        s: *mut MjShimRaw,
        arms_out4: *mut MjProprioRaw,
        base_out: *mut MjMobileBaseStateRaw,
    );
    fn mj_shim_compute_arm_kinematics(
        s: *mut MjShimRaw,
        arm_idx: c_int,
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
}

fn convert_proprio(raw_p: &MjProprioRaw) -> ProprioState {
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
        q: SVector::<f64, 7>::from_column_slice(&raw_p.q),
        qdot: SVector::<f64, 7>::from_column_slice(&raw_p.qdot),
        finger_width_m: raw_p.finger_width_m,
        timestamp_s: raw_p.timestamp_s,
        ee_pos: Vector3::new(raw_p.ee_pos[0], raw_p.ee_pos[1], raw_p.ee_pos[2]),
        ee_rot: Matrix3::from_row_slice(&raw_p.ee_mat),
        jp: SMatrix::<f64, 3, 7>::from_row_slice(&raw_p.jp),
        jr: SMatrix::<f64, 3, 7>::from_row_slice(&raw_p.jr),
        mass_m: SMatrix::<f64, 7, 7>::from_row_slice(&raw_p.mass_m),
        h_bias: SVector::<f64, 7>::from_column_slice(&raw_p.h_bias),
        link_spheres,
    }
}

fn clamp_torques(tau: &SVector<f64, 7>) -> [f64; 7] {
    let mut out = [0.0f64; 7];
    for i in 0..7 {
        out[i] = tau[i].clamp(-PANDA_TORQUE_LIMIT[i], PANDA_TORQUE_LIMIT[i]);
    }
    out
}

/// Owned handle to a live MuJoCo 3.17.0 dual-arm physics instance.
pub struct MujocoSim {
    raw: *mut MjShimRaw,
    dt: f64,
    #[allow(dead_code)]
    num_arms: usize,
}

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
        let num_arms = unsafe { mj_shim_num_arms(raw) }.max(0) as usize;
        Ok(Self { raw, dt, num_arms })
    }

    pub fn dt(&self) -> f64 {
        self.dt
    }

    #[allow(dead_code)]
    pub fn num_arms(&self) -> usize {
        self.num_arms
    }

    pub fn reset_dual(&mut self, q_left: &[f64; 7], q_right: &[f64; 7], settle_steps: usize) {
        unsafe {
            mj_shim_reset_dual(
                self.raw,
                q_left.as_ptr(),
                q_right.as_ptr(),
                settle_steps as c_int,
            );
        }
    }

    #[allow(dead_code)]
    pub fn reset_household(
        &mut self,
        q_left: &[f64; 7],
        q_right: &[f64; 7],
        q_mob_left: &[f64; 7],
        q_mob_right: &[f64; 7],
        valet_base4: &[f64; 4],
        settle_steps: usize,
    ) {
        unsafe {
            mj_shim_reset_household(
                self.raw,
                q_left.as_ptr(),
                q_right.as_ptr(),
                q_mob_left.as_ptr(),
                q_mob_right.as_ptr(),
                valet_base4.as_ptr(),
                settle_steps as c_int,
            );
        }
    }

    pub fn step_dual(
        &mut self,
        tau_left: &SVector<f64, 7>,
        grip_left: f64,
        tau_right: &SVector<f64, 7>,
        grip_right: f64,
    ) {
        let tl = clamp_torques(tau_left);
        let tr = clamp_torques(tau_right);
        unsafe {
            mj_shim_step_dual(self.raw, tl.as_ptr(), grip_left, tr.as_ptr(), grip_right);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_household(
        &mut self,
        tau_left: &SVector<f64, 7>,
        grip_left: f64,
        tau_right: &SVector<f64, 7>,
        grip_right: f64,
        tau_mob_left: &SVector<f64, 7>,
        grip_mob_left: f64,
        tau_mob_right: &SVector<f64, 7>,
        grip_mob_right: f64,
        valet_base_cmd: [f64; 4],
    ) {
        let tl = clamp_torques(tau_left);
        let tr = clamp_torques(tau_right);
        let tml = clamp_torques(tau_mob_left);
        let tmr = clamp_torques(tau_mob_right);
        unsafe {
            mj_shim_step_household(
                self.raw,
                tl.as_ptr(),
                grip_left,
                tr.as_ptr(),
                grip_right,
                tml.as_ptr(),
                grip_mob_left,
                tmr.as_ptr(),
                grip_mob_right,
                valet_base_cmd.as_ptr(),
            );
        }
    }

    pub fn get_dual_proprio(&mut self) -> DualArmProprio {
        let mut raw_l = unsafe { std::mem::zeroed::<MjProprioRaw>() };
        let mut raw_r = unsafe { std::mem::zeroed::<MjProprioRaw>() };
        unsafe { mj_shim_get_dual_proprio(self.raw, &mut raw_l, &mut raw_r) };
        DualArmProprio {
            left: convert_proprio(&raw_l),
            right: convert_proprio(&raw_r),
        }
    }

    pub fn get_household_proprio(&mut self) -> HouseholdProprio {
        let mut raw_arms = [unsafe { std::mem::zeroed::<MjProprioRaw>() }; 4];
        let mut raw_base = unsafe { std::mem::zeroed::<MjMobileBaseStateRaw>() };
        unsafe {
            mj_shim_get_household_proprio(self.raw, raw_arms.as_mut_ptr(), &mut raw_base);
        }
        HouseholdProprio {
            chef: DualArmProprio {
                left: convert_proprio(&raw_arms[0]),
                right: convert_proprio(&raw_arms[1]),
            },
            valet_arms: DualArmProprio {
                left: convert_proprio(&raw_arms[2]),
                right: convert_proprio(&raw_arms[3]),
            },
            valet_base: MobileBaseState {
                x: raw_base.pos[0],
                y: raw_base.pos[1],
                yaw: raw_base.pos[2],
                lift: raw_base.pos[3],
                vx: raw_base.vel[0],
                vy: raw_base.vel[1],
                vyaw: raw_base.vel[2],
                vlift: raw_base.vel[3],
            },
        }
    }

    #[allow(dead_code)]
    pub fn compute_arm_idx_kinematics(
        &mut self,
        arm_idx: usize,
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
                arm_idx as c_int,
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

    pub fn get_arm_proprio(&mut self, arm: ArmId) -> ProprioState {
        let dual = self.get_dual_proprio();
        match arm {
            ArmId::Left => dual.left,
            ArmId::Right => dual.right,
        }
    }

    pub fn compute_arm_kinematics(
        &mut self,
        arm: ArmId,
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
                arm.index() as c_int,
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
        let mut meshes = Vec::with_capacity(nmesh);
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
            meshes.push(RawMeshData { vertices_p3_n3: buf });
        }
        meshes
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

    /// Physical simulator truth query (strictly for thermodynamics, eval scoring & tests — NEVER perception/control!).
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
}
