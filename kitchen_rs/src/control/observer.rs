//! Generalized Momentum Observer (De Luca & Mattone) — Zero F/T Sensor Force Estimation.

use crate::physics::mujoco::ProprioState;
use nalgebra::{Matrix3, SVector, Vector3};

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct ForceEstimate {
    pub ee_force_raw: Vector3<f64>,
    pub ee_force_sustained: Vector3<f64>,
    pub ready: bool,
}

pub struct MomentumObserver {
    k_o: f64,
    tau_ext_hat: SVector<f64, 7>,
    integral_term: SVector<f64, 7>,
    sustained_f: Vector3<f64>,
    warmup_steps: usize,
    initialized: bool,
}

impl Default for MomentumObserver {
    fn default() -> Self {
        Self {
            k_o: 36.0,
            tau_ext_hat: SVector::zeros(),
            integral_term: SVector::zeros(),
            sustained_f: Vector3::zeros(),
            warmup_steps: 0,
            initialized: false,
        }
    }
}

impl MomentumObserver {
    pub fn reset(&mut self) {
        self.tau_ext_hat = SVector::zeros();
        self.integral_term = SVector::zeros();
        self.sustained_f = Vector3::zeros();
        self.warmup_steps = 0;
        self.initialized = false;
    }

    pub fn update(
        &mut self,
        st: &ProprioState,
        tau_cmd: &SVector<f64, 7>,
        dt: f64,
    ) -> ForceEstimate {
        let p = st.mass_m * st.qdot;
        if !self.initialized {
            self.integral_term = p;
            self.tau_ext_hat = SVector::zeros();
            self.sustained_f = Vector3::zeros();
            self.warmup_steps = 0;
            self.initialized = true;
            return ForceEstimate {
                ee_force_raw: Vector3::zeros(),
                ee_force_sustained: Vector3::zeros(),
                ready: false,
            };
        }

        // p_dot = tau_cmd - h_bias + tau_ext  =>  tau_ext_hat = K_o * (p - integral(tau_cmd - h_bias + tau_ext_hat))
        self.integral_term += (*tau_cmd - st.h_bias + self.tau_ext_hat) * dt;
        self.tau_ext_hat = self.k_o * (p - self.integral_term);

        // Map joint external torques -> Cartesian EE external force via damped pseudoinverse of Jp^T
        let jpjpt = st.jp * st.jp.transpose() + Matrix3::identity() * 0.004;
        let f_raw = jpjpt
            .try_inverse()
            .map(|inv| inv * (st.jp * self.tau_ext_hat))
            .unwrap_or_else(Vector3::zeros);

        // Exponential smoothing (tau ~ 28ms)
        let alpha = (dt / 0.028).clamp(0.02, 0.35);
        self.sustained_f = (1.0 - alpha) * self.sustained_f + alpha * f_raw;
        self.warmup_steps += 1;

        ForceEstimate {
            ee_force_raw: f_raw,
            ee_force_sustained: self.sustained_f,
            ready: self.warmup_steps >= 18,
        }
    }
}
