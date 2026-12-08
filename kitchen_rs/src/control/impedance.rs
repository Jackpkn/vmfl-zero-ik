//! Operational-Space 7-DoF Torque Impedance Controller with SO(3) Orientation Control,
//! Low-Leakage Null-Space Regularization, and Inter-Arm URDF Link-Sphere Collision Repulsion.

use crate::physics::types::{ArmId, PANDA_Q_MAX, PANDA_Q_MIN, PANDA_TORQUE_LIMIT, ProprioState};
use nalgebra::{Matrix3, SMatrix, SVector, Vector3};

/// Exact SO(3) logarithm orientation error vector `w` driving `r_cur -> r_des`.
pub fn so3_log_error(r_des: &Matrix3<f64>, r_cur: &Matrix3<f64>) -> Vector3<f64> {
    let r_err = r_des * r_cur.transpose();
    let tr = ((r_err.trace() - 1.0) * 0.5).clamp(-1.0, 1.0);
    let theta = tr.acos();
    let vee = Vector3::new(
        r_err[(2, 1)] - r_err[(1, 2)],
        r_err[(0, 2)] - r_err[(2, 0)],
        r_err[(1, 0)] - r_err[(0, 1)],
    );
    if theta < 1e-5 {
        0.5 * vee
    } else if (std::f64::consts::PI - theta) < 1e-3 {
        let ax = Vector3::new(
            ((r_err[(0, 0)] + 1.0) * 0.5).max(0.0).sqrt(),
            ((r_err[(1, 1)] + 1.0) * 0.5).max(0.0).sqrt(),
            ((r_err[(2, 2)] + 1.0) * 0.5).max(0.0).sqrt(),
        );
        let n = ax.norm();
        if n > 1e-6 {
            (theta / n) * ax
        } else {
            Vector3::new(theta, 0.0, 0.0)
        }
    } else {
        (theta / (2.0 * theta.sin())) * vee
    }
}

/// Rodrigues rotation matrix around unit `axis` by `angle_rad`.
pub fn rot_axis_angle(axis: Vector3<f64>, angle_rad: f64) -> Matrix3<f64> {
    let n = axis.norm();
    if n < 1e-9 || angle_rad.abs() < 1e-12 {
        return Matrix3::identity();
    }
    let u = axis / n;
    let c = angle_rad.cos();
    let s = angle_rad.sin();
    let k = Matrix3::new(0.0, -u.z, u.y, u.z, 0.0, -u.x, -u.y, u.x, 0.0);
    Matrix3::identity() + s * k + (1.0 - c) * (k * k)
}

/// Orthonormal right-handed grasp frame `[x, y, z]` aligned with approach `z` and jaw `y`.
pub fn orthonormal_grasp_frame(
    approach_z: Vector3<f64>,
    jaw_y_hint: Vector3<f64>,
    ref_rot: Option<&Matrix3<f64>>,
) -> Matrix3<f64> {
    let z = approach_z.normalize();
    let mut y = jaw_y_hint - jaw_y_hint.dot(&z) * z;
    if y.norm() < 1e-4 {
        let fb = if z.x.abs() < 0.8 { Vector3::x() } else { Vector3::y() };
        y = fb - fb.dot(&z) * z;
    }
    y = y.normalize();
    let mut x = y.cross(&z).normalize();
    y = z.cross(&x).normalize();
    if let Some(rr) = ref_rot {
        if x.dot(&rr.column(0).into_owned()) < 0.0 {
            x = -x;
            y = -y;
        }
    }
    Matrix3::from_columns(&[x, y, z])
}

/// Projects any slightly tilted EE rotation back onto an exact upright vertical grasp (`z = -Z`),
/// preserving yaw so held kettles/pitchers always touch down flat & level on the stove or counter!
pub fn level_upright_frame(r_cur: &Matrix3<f64>) -> Matrix3<f64> {
    let jaw_y_horiz = Vector3::new(r_cur[(0, 1)], r_cur[(1, 1)], 0.0);
    let y_hint = if jaw_y_horiz.norm() > 0.15 {
        jaw_y_horiz.normalize()
    } else {
        Vector3::y()
    };
    orthonormal_grasp_frame(-Vector3::z(), y_hint, Some(r_cur))
}

/// Soft repulsive Cartesian force pushing an active EE safely away from the sibling arm's URDF links.
pub fn inter_arm_repulsion_force(
    ee_pos: Vector3<f64>,
    other_link_spheres: &[(Vector3<f64>, f64)],
) -> Vector3<f64> {
    let ee_rad = 0.065;
    let margin = 0.055;
    let mut f_rep = Vector3::zeros();
    for (center, r_other) in other_link_spheres.iter().skip(3) {
        let diff = ee_pos - *center;
        let dist = diff.norm();
        let safe_d = ee_rad + r_other + margin;
        if dist < safe_d && dist > 1e-4 {
            let pen = (safe_d - dist) / margin;
            f_rep += (diff / dist) * (18.0 * pen * pen).min(24.0);
        }
    }
    f_rep
}

pub struct OperationalSpaceController {
    pub q_home: SVector<f64, 7>,
}

impl OperationalSpaceController {
    pub fn for_arm(arm: ArmId) -> Self {
        Self {
            q_home: SVector::<f64, 7>::from_column_slice(&arm.home_q()),
        }
    }

    pub fn compute_torque(
        &self,
        st: &ProprioState,
        v_des: Vector3<f64>,
        k_spd: Vector3<f64>,
        r_des: &Matrix3<f64>,
        f_comp: Vector3<f64>,
        kp_ori: f64,
        other_arm_spheres: Option<&[(Vector3<f64>, f64)]>,
    ) -> SVector<f64, 7> {
        let v_cur = st.jp * st.qdot;
        let w_cur = st.jr * st.qdot;
        let e_ori = so3_log_error(r_des, &st.ee_rot);

        let f_avoid = other_arm_spheres
            .map(|sp| inter_arm_repulsion_force(st.ee_pos, sp))
            .unwrap_or_else(Vector3::zeros);

        let f_pos = Vector3::new(
            k_spd.x * (v_des.x - v_cur.x),
            k_spd.y * (v_des.y - v_cur.y),
            k_spd.z * (v_des.z - v_cur.z),
        ) + f_comp
            + f_avoid;
        let kd_ori = (2.0 * kp_ori.sqrt()).clamp(4.0, 20.0);
        let m_ori = kp_ori * e_ori - kd_ori * w_cur;

        let tau_task = st.jp.transpose() * f_pos + st.jr.transpose() * m_ori;

        let mut j = SMatrix::<f64, 6, 7>::zeros();
        j.fixed_view_mut::<3, 7>(0, 0).copy_from(&st.jp);
        j.fixed_view_mut::<3, 7>(3, 0).copy_from(&st.jr);

        let jjt = j * j.transpose() + SMatrix::<f64, 6, 6>::identity() * 0.0008;
        let j_pinv = jjt
            .try_inverse()
            .map(|inv| j.transpose() * inv)
            .unwrap_or_else(SMatrix::<f64, 7, 6>::zeros);
        let null_p = SMatrix::<f64, 7, 7>::identity() - j_pinv * j;

        let mut q_null = SVector::<f64, 7>::zeros();
        for i in 0..7 {
            let mut t_i = 1.8 * (self.q_home[i] - st.q[i]) - 1.2 * st.qdot[i];
            let margin_lo = st.q[i] - PANDA_Q_MIN[i];
            let margin_hi = PANDA_Q_MAX[i] - st.q[i];
            if margin_lo < 0.10 {
                t_i += 26.0 * (0.10 - margin_lo);
            }
            if margin_hi < 0.10 {
                t_i -= 26.0 * (0.10 - margin_hi);
            }
            q_null[i] = t_i;
        }

        let mut tau = st.h_bias + tau_task + null_p * q_null;
        for i in 0..7 {
            tau[i] = tau[i].clamp(-PANDA_TORQUE_LIMIT[i], PANDA_TORQUE_LIMIT[i]);
        }
        tau
    }

    /// Joint-space gravity-compensated PD posture hold for an idle or steadying arm.
    pub fn compute_joint_hold(&self, st: &ProprioState, q_target: &SVector<f64, 7>) -> SVector<f64, 7> {
        let mut tau = st.h_bias + 85.0 * (q_target - st.q) - 16.0 * st.qdot;
        for i in 0..7 {
            tau[i] = tau[i].clamp(-PANDA_TORQUE_LIMIT[i], PANDA_TORQUE_LIMIT[i]);
        }
        tau
    }
}
