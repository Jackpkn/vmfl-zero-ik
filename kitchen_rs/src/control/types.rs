//! Shared Dual-Arm Control & Primitive Result Types.

use crate::deformable::mesh::DeformableRenderMesh;
use crate::physics::types::{ArmId, GeomSnapshot};
use crate::render::effects::VizOverlay;
use crate::scene::thermodynamics::KitchenThermalState;
use nalgebra::{Matrix3, Vector3};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrimitiveEvent {
    Success,
    UnexpectedContact,
    Jam,
    GraspMiss,
    Slip,
    Timeout,
}

impl PrimitiveEvent {
    pub fn as_str(&self) -> &'static str {
        match self {
            PrimitiveEvent::Success => "SUCCESS",
            PrimitiveEvent::UnexpectedContact => "EVENT_UNEXPECTED_CONTACT",
            PrimitiveEvent::Jam => "EVENT_JAM",
            PrimitiveEvent::GraspMiss => "EVENT_GRASP_MISS",
            PrimitiveEvent::Slip => "EVENT_SLIP",
            PrimitiveEvent::Timeout => "EVENT_TIMEOUT",
        }
    }
}

#[derive(Clone, Debug)]
pub struct GraspPose6D {
    pub position: Vector3<f64>,
    pub rotation: Matrix3<f64>,
    pub gripper_width_m: f64,
    pub affordance_type: String,
    pub object_top_z: f64,
    pub object_bottom_z: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct ExecutionResult {
    pub arm: ArmId,
    pub primitive: String,
    pub event: PrimitiveEvent,
    pub success: bool,
    pub message: String,
    pub jaw_width_mm: f64,
    pub payload_n: f64,
    pub peak_force_n: f64,
    pub steps_taken: usize,
}

/// Per-arm tracked grasp state (kept strictly from proprioception & RGB-D — zero sim truth!).
#[derive(Clone, Debug)]
pub struct ArmGraspState {
    pub held_grip_half_m: f64,
    pub estimated_payload_n: f64,
    pub last_grasp_affordance: String,
    pub held_bottom_offset_m: f64,
    pub held_top_offset_m: f64,
    pub is_holding: bool,
}

impl Default for ArmGraspState {
    fn default() -> Self {
        Self {
            held_grip_half_m: 0.04,
            estimated_payload_n: 0.0,
            last_grasp_affordance: String::new(),
            held_bottom_offset_m: 0.025,
            held_top_offset_m: 0.028,
            is_holding: false,
        }
    }
}

/// Shared live render snapshot read by the 120+ FPS Metal window thread.
#[derive(Clone)]
#[allow(dead_code)]
pub struct SharedRenderSnapshot {
    pub geoms: Vec<GeomSnapshot>,
    pub deformables: Vec<DeformableRenderMesh>,
    pub thermal: KitchenThermalState,
    pub viz: VizOverlay,
    pub status_text: String,
    pub sim_time_s: f64,
    pub physics_hz: f64,
}

impl Default for SharedRenderSnapshot {
    fn default() -> Self {
        Self {
            geoms: Vec::new(),
            deformables: Vec::new(),
            thermal: KitchenThermalState::default(),
            viz: VizOverlay::default(),
            status_text: "Ready — Dual-Arm NeDO Kitchen (T: Tea | F: Fold Cloth & Dough | R: Reset)".into(),
            sim_time_s: 0.0,
            physics_hz: 0.0,
        }
    }
}
