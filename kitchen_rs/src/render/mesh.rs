//! Procedural unit meshes (Box, Sphere, Cylinder, Capsule, Plane) & MuJoCo compiled mesh upload.

use bytemuck::{Pod, Zeroable};
use std::f32::consts::PI;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
}

impl Vertex {
    pub fn desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
            ],
        }
    }
}

pub struct GpuMesh {
    pub vertex_buf: wgpu::Buffer,
    pub vertex_count: u32,
}

impl GpuMesh {
    pub fn from_vertices(device: &wgpu::Device, label: &str, verts: &[Vertex]) -> Self {
        use wgpu::util::DeviceExt;
        let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        Self {
            vertex_buf,
            vertex_count: verts.len() as u32,
        }
    }

    pub fn from_raw_p3_n3(device: &wgpu::Device, label: &str, raw: &[f32]) -> Self {
        let mut verts = Vec::with_capacity(raw.len() / 6);
        for chunk in raw.chunks_exact(6) {
            verts.push(Vertex {
                pos: [chunk[0], chunk[1], chunk[2]],
                normal: [chunk[3], chunk[4], chunk[5]],
            });
        }
        Self::from_vertices(device, label, &verts)
    }
}

/// Unit box spanning `[-1, +1]` on X, Y, Z (matches MuJoCo `size = half-extents` directly!).
pub fn unit_box_vertices() -> Vec<Vertex> {
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        ([0.0, 0.0, 1.0], [[-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]]),
        ([0.0, 0.0, -1.0], [[-1.0, 1.0, -1.0], [1.0, 1.0, -1.0], [1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]]),
        ([1.0, 0.0, 0.0], [[1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [1.0, 1.0, 1.0], [1.0, -1.0, 1.0]]),
        ([-1.0, 0.0, 0.0], [[-1.0, 1.0, -1.0], [-1.0, -1.0, -1.0], [-1.0, -1.0, 1.0], [-1.0, 1.0, 1.0]]),
        ([0.0, 1.0, 0.0], [[1.0, 1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]),
        ([0.0, -1.0, 0.0], [[-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, -1.0, 1.0], [-1.0, -1.0, 1.0]]),
    ];
    let mut out = Vec::with_capacity(36);
    for (n, q) in faces {
        for &idx in &[0, 1, 2, 0, 2, 3] {
            out.push(Vertex { pos: q[idx], normal: n });
        }
    }
    out
}

/// Unit cylinder with radius `1.0` and half-height `1.0` along Z (matches MuJoCo cylinder `size=(r, h)`!).
pub fn unit_cylinder_vertices(segments: usize) -> Vec<Vertex> {
    let mut out = Vec::with_capacity(segments * 12);
    for i in 0..segments {
        let a0 = 2.0 * PI * (i as f32) / (segments as f32);
        let a1 = 2.0 * PI * ((i + 1) as f32) / (segments as f32);
        let (c0, s0) = (a0.cos(), a0.sin());
        let (c1, s1) = (a1.cos(), a1.sin());
        // Side quad
        let v00 = Vertex { pos: [c0, s0, -1.0], normal: [c0, s0, 0.0] };
        let v10 = Vertex { pos: [c1, s1, -1.0], normal: [c1, s1, 0.0] };
        let v11 = Vertex { pos: [c1, s1, 1.0], normal: [c1, s1, 0.0] };
        let v01 = Vertex { pos: [c0, s0, 1.0], normal: [c0, s0, 0.0] };
        out.extend_from_slice(&[v00, v10, v11, v00, v11, v01]);
        // Top cap (+Z)
        let tc = Vertex { pos: [0.0, 0.0, 1.0], normal: [0.0, 0.0, 1.0] };
        let t0 = Vertex { pos: [c0, s0, 1.0], normal: [0.0, 0.0, 1.0] };
        let t1 = Vertex { pos: [c1, s1, 1.0], normal: [0.0, 0.0, 1.0] };
        out.extend_from_slice(&[tc, t0, t1]);
        // Bottom cap (-Z)
        let bc = Vertex { pos: [0.0, 0.0, -1.0], normal: [0.0, 0.0, -1.0] };
        let b0 = Vertex { pos: [c0, s0, -1.0], normal: [0.0, 0.0, -1.0] };
        let b1 = Vertex { pos: [c1, s1, -1.0], normal: [0.0, 0.0, -1.0] };
        out.extend_from_slice(&[bc, b1, b0]);
    }
    out
}

/// Unit UV sphere with radius `1.0` (matches MuJoCo sphere `size=(r, _, _)`!).
pub fn unit_sphere_vertices(stacks: usize, slices: usize) -> Vec<Vertex> {
    let mut out = Vec::with_capacity(stacks * slices * 6);
    for st in 0..stacks {
        let p0 = PI * (st as f32) / (stacks as f32);
        let p1 = PI * ((st + 1) as f32) / (stacks as f32);
        for sl in 0..slices {
            let t0 = 2.0 * PI * (sl as f32) / (slices as f32);
            let t1 = 2.0 * PI * ((sl + 1) as f32) / (slices as f32);
            let pt = |phi: f32, th: f32| -> Vertex {
                let p = [phi.sin() * th.cos(), phi.sin() * th.sin(), phi.cos()];
                Vertex { pos: p, normal: p }
            };
            let v00 = pt(p0, t0);
            let v10 = pt(p1, t0);
            let v11 = pt(p1, t1);
            let v01 = pt(p0, t1);
            out.extend_from_slice(&[v00, v10, v11, v00, v11, v01]);
        }
    }
    out
}

/// Unit plane at `z = 0`, spanning `[-1, +1]` in X and Y.
pub fn unit_plane_vertices() -> Vec<Vertex> {
    let n = [0.0, 0.0, 1.0];
    let q = [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]];
    [0, 1, 2, 0, 2, 3]
        .iter()
        .map(|&i| Vertex { pos: q[i], normal: n })
        .collect()
}
