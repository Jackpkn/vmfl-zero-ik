//! Native Rust NeDO (Neural Deformable Optimizer) Hybrid Deformable Physics Engine.
//!
//! Runs the official pretrained 113K-parameter NeDO graph neural optimizer (`nedo_2026_12_05.bin`,
//! Apache 2.0) alongside analytical implicit Euler incremental potential gradients (StVK cloth
//! stretching, dihedral bending, volumetric Stable Neo-Hookean tetrahedra + Von Mises plasticity,
//! smooth C1 contact & friction) and Divide-and-Truncate (DAT) penetration-free projection —
//! directly coupled with the dual 7-DoF Franka Panda arms and Metal PBR / RGB-D pipeline.

pub mod contact;
pub mod energies;
pub mod mesh;
pub mod network;
pub mod world;
