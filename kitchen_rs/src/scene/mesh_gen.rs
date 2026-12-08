//! Deterministic Procedural Smooth 3D Wavefront `.obj` Generator for Real Kitchen Assets.
//!
//! Produces watertight, smooth-normal high-poly meshes (48-segment lathes & Bishop-frame swept
//! tubes along cubic Bezier curves) so the Metal PBR renderer and RGB-D perception see realistic
//! curved ceramics, brushed steel gooseneck spouts, cast-iron cookware, and organic fruit while
//! MuJoCo physics retains rock-solid `group="3"` watertight collision shells.

use anyhow::Result;
use std::f64::consts::PI;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// Paths to all generated sculpted kitchen `.obj` assets.
#[derive(Clone, Debug)]
pub struct KitchenMeshAssets {
    pub porcelain_mug_body: PathBuf,
    pub porcelain_mug_inner: PathBuf,
    pub porcelain_mug_handle: PathBuf,
    pub gooseneck_kettle_body: PathBuf,
    pub gooseneck_kettle_base: PathBuf,
    pub gooseneck_kettle_spout: PathBuf,
    pub gooseneck_kettle_handle: PathBuf,
    pub milk_carafe_body: PathBuf,
    pub milk_carafe_handle: PathBuf,
    pub cast_iron_skillet_body: PathBuf,
    pub cast_iron_skillet_handle: PathBuf,
    pub ceramic_bowl: PathBuf,
    pub dinner_plate: PathBuf,
    pub tea_canister_body: PathBuf,
    pub tea_canister_lid: PathBuf,
    pub sculpted_apple: PathBuf,
    pub apple_stem: PathBuf,
    pub faucet_goose: PathBuf,
    pub chilled_bottle: PathBuf,
}

impl KitchenMeshAssets {
    /// Emits MuJoCo `<mesh .../>` asset declarations using absolute paths so they coexist
    /// cleanly with the Franka Panda `meshdir`.
    pub fn mujoco_assets_xml(&self) -> String {
        let entries: [(&str, &PathBuf); 19] = [
            ("porcelain_mug_body", &self.porcelain_mug_body),
            ("porcelain_mug_inner", &self.porcelain_mug_inner),
            ("porcelain_mug_handle", &self.porcelain_mug_handle),
            ("gooseneck_kettle_body", &self.gooseneck_kettle_body),
            ("gooseneck_kettle_base", &self.gooseneck_kettle_base),
            ("gooseneck_kettle_spout", &self.gooseneck_kettle_spout),
            ("gooseneck_kettle_handle", &self.gooseneck_kettle_handle),
            ("milk_carafe_body", &self.milk_carafe_body),
            ("milk_carafe_handle", &self.milk_carafe_handle),
            ("cast_iron_skillet_body", &self.cast_iron_skillet_body),
            ("cast_iron_skillet_handle", &self.cast_iron_skillet_handle),
            ("ceramic_bowl", &self.ceramic_bowl),
            ("dinner_plate", &self.dinner_plate),
            ("tea_canister_body", &self.tea_canister_body),
            ("tea_canister_lid", &self.tea_canister_lid),
            ("sculpted_apple", &self.sculpted_apple),
            ("apple_stem", &self.apple_stem),
            ("faucet_goose", &self.faucet_goose),
            ("chilled_bottle", &self.chilled_bottle),
        ];
        let mut out = String::new();
        for (name, path) in entries {
            let _ = writeln!(
                out,
                "    <mesh name=\"{name}\" file=\"{}\"/>",
                path.to_string_lossy()
            );
        }
        out
    }
}

#[derive(Default)]
struct ObjBuilder {
    verts: Vec<[f64; 3]>,
    norms: Vec<[f64; 3]>,
    faces: Vec<[usize; 3]>,
}

impl ObjBuilder {
    fn push_vn(&mut self, p: [f64; 3], n: [f64; 3]) -> usize {
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        let nn = if len > 1e-9 {
            [n[0] / len, n[1] / len, n[2] / len]
        } else {
            [0.0, 0.0, 1.0]
        };
        let idx = self.verts.len() + 1; // Wavefront OBJ is 1-indexed
        self.verts.push(p);
        self.norms.push(nn);
        idx
    }

    /// Revolves a 2D `(radius, z)` profile around `+Z` with analytical smooth normals.
    /// Going UP (`dz > 0`) faces outward; going DOWN (`dz < 0`) faces inward (hollow cavities!).
    fn add_lathe(&mut self, profile: &[(f64, f64)], radial_segs: usize) {
        let m = profile.len();
        if m < 2 || radial_segs < 3 {
            return;
        }
        // Compute smooth 2D outward normal (nr, nz) at each profile sample.
        let mut prof_n = vec![(1.0f64, 0.0f64); m];
        for j in 0..m {
            let (dr, dz) = if j == 0 {
                (profile[1].0 - profile[0].0, profile[1].1 - profile[0].1)
            } else if j == m - 1 {
                (profile[m - 1].0 - profile[m - 2].0, profile[m - 1].1 - profile[m - 2].1)
            } else {
                let d0r = profile[j].0 - profile[j - 1].0;
                let d0z = profile[j].1 - profile[j - 1].1;
                let l0 = (d0r * d0r + d0z * d0z).sqrt().max(1e-9);
                let d1r = profile[j + 1].0 - profile[j].0;
                let d1z = profile[j + 1].1 - profile[j].1;
                let l1 = (d1r * d1r + d1z * d1z).sqrt().max(1e-9);
                (d0r / l0 + d1r / l1, d0z / l0 + d1z / l1)
            };
            let len = (dr * dr + dz * dz).sqrt().max(1e-9);
            let mut nr = dz / len;
            let mut nz = -dr / len;
            if profile[j].0.abs() < 1e-6 {
                nr = 0.0;
                nz = if nz >= 0.0 { 1.0 } else { -1.0 };
            }
            prof_n[j] = (nr, nz);
        }

        let mut rings = vec![vec![0usize; radial_segs]; m];
        for j in 0..m {
            let (r, z) = profile[j];
            let (nr, nz) = prof_n[j];
            for i in 0..radial_segs {
                let th = 2.0 * PI * (i as f64) / (radial_segs as f64);
                let (c, s) = (th.cos(), th.sin());
                rings[j][i] = self.push_vn([r * c, r * s, z], [nr * c, nr * s, nz]);
            }
        }

        for j in 0..(m - 1) {
            let r0 = profile[j].0;
            let r1 = profile[j + 1].0;
            if r0.abs() < 1e-6 && r1.abs() < 1e-6 {
                continue;
            }
            for i in 0..radial_segs {
                let inext = (i + 1) % radial_segs;
                let a = rings[j][i];
                let b = rings[j][inext];
                let c = rings[j + 1][inext];
                let d = rings[j + 1][i];
                if r0.abs() < 1e-6 {
                    self.faces.push([a, c, d]);
                } else if r1.abs() < 1e-6 {
                    self.faces.push([a, b, c]);
                } else {
                    self.faces.push([a, b, c]);
                    self.faces.push([a, c, d]);
                }
            }
        }
    }

    /// Sweeps an elliptical/circular tube along a 3D spine using twist-free parallel transport.
    fn add_swept_tube(
        &mut self,
        spine: &[[f64; 3]],
        radii_ab: &[(f64, f64)],
        tube_segs: usize,
        cap_ends: bool,
    ) {
        let n = spine.len();
        if n < 2 || radii_ab.len() != n || tube_segs < 4 {
            return;
        }
        let mut tangents = Vec::with_capacity(n);
        for k in 0..n {
            let t = if k == 0 {
                sub3(spine[1], spine[0])
            } else if k == n - 1 {
                sub3(spine[n - 1], spine[n - 2])
            } else {
                add3(norm3(sub3(spine[k], spine[k - 1])), norm3(sub3(spine[k + 1], spine[k])))
            };
            tangents.push(norm3(t));
        }

        // Initial reference normal orthogonal to tangents[0]
        let up = if tangents[0][0].abs() < 0.85 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let mut normal = norm3(cross3(tangents[0], up));
        let mut binormal = norm3(cross3(tangents[0], normal));

        let mut rings = vec![vec![0usize; tube_segs]; n];
        for k in 0..n {
            let t = tangents[k];
            if k > 0 {
                // Parallel transport previous normal onto plane orthogonal to current tangent
                let proj = dot3(normal, t);
                let cand = sub3(normal, scale3(t, proj));
                if len3(cand) > 1e-6 {
                    normal = norm3(cand);
                    binormal = norm3(cross3(t, normal));
                }
            }
            let (ra, rb) = radii_ab[k];
            for i in 0..tube_segs {
                let a = 2.0 * PI * (i as f64) / (tube_segs as f64);
                let (ca, sa) = (a.cos(), a.sin());
                let offset = add3(scale3(normal, ra * ca), scale3(binormal, rb * sa));
                let nrm = add3(scale3(normal, ca / ra.max(1e-5)), scale3(binormal, sa / rb.max(1e-5)));
                rings[k][i] = self.push_vn(add3(spine[k], offset), nrm);
            }
        }

        for k in 0..(n - 1) {
            for i in 0..tube_segs {
                let inext = (i + 1) % tube_segs;
                let a = rings[k][i];
                let b = rings[k][inext];
                let c = rings[k + 1][inext];
                let d = rings[k + 1][i];
                self.faces.push([a, b, c]);
                self.faces.push([a, c, d]);
            }
        }

        if cap_ends {
            let start_n = scale3(tangents[0], -1.0);
            let start_c = self.push_vn(spine[0], start_n);
            let end_n = tangents[n - 1];
            let end_c = self.push_vn(spine[n - 1], end_n);
            for i in 0..tube_segs {
                let inext = (i + 1) % tube_segs;
                self.faces.push([start_c, rings[0][inext], rings[0][i]]);
                self.faces.push([end_c, rings[n - 1][i], rings[n - 1][inext]]);
            }
        }
    }

    fn write_to(&self, path: &Path) -> Result<()> {
        let mut buf = String::with_capacity(self.verts.len() * 44 + self.faces.len() * 28);
        for v in &self.verts {
            let _ = writeln!(buf, "v {:.6} {:.6} {:.6}", v[0], v[1], v[2]);
        }
        for n in &self.norms {
            let _ = writeln!(buf, "vn {:.5} {:.5} {:.5}", n[0], n[1], n[2]);
        }
        for f in &self.faces {
            let _ = writeln!(
                buf,
                "f {}//{} {}//{} {}//{}",
                f[0], f[0], f[1], f[1], f[2], f[2]
            );
        }
        std::fs::write(path, buf)?;
        Ok(())
    }
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn len3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}
fn norm3(a: [f64; 3]) -> [f64; 3] {
    let l = len3(a);
    if l > 1e-9 {
        scale3(a, 1.0 / l)
    } else {
        [0.0, 0.0, 1.0]
    }
}

fn sample_cubic_bezier(
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
    p3: [f64; 3],
    steps: usize,
) -> Vec<[f64; 3]> {
    (0..=steps)
        .map(|i| {
            let t = i as f64 / steps as f64;
            let u = 1.0 - t;
            let b0 = u * u * u;
            let b1 = 3.0 * u * u * t;
            let b2 = 3.0 * u * t * t;
            let b3 = t * t * t;
            [
                b0 * p0[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0],
                b0 * p0[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1],
                b0 * p0[2] + b1 * p1[2] + b2 * p2[2] + b3 * p3[2],
            ]
        })
        .collect()
}

fn write_lathe(path: &Path, profile: &[(f64, f64)], segs: usize) -> Result<()> {
    let mut b = ObjBuilder::default();
    b.add_lathe(profile, segs);
    b.write_to(path)
}

/// Generates all smooth sculpted kitchen `.obj` assets into `out_dir` (idempotent & <10 ms).
pub fn generate_kitchen_obj_assets(out_dir: &Path) -> Result<KitchenMeshAssets> {
    std::fs::create_dir_all(out_dir)?;

    // 1. Artisan Stoneware Porcelain Tea Mug (terracotta exterior + glossy cream inner liner + C-handle)
    let porcelain_mug_body = out_dir.join("porcelain_mug_body.obj");
    write_lathe(
        &porcelain_mug_body,
        &[
            (0.0, 0.000),
            (0.0335, 0.000),
            (0.0365, 0.003),
            (0.0392, 0.011),
            (0.0405, 0.026),
            (0.0406, 0.044),
            (0.0400, 0.062),
            (0.0398, 0.072),
            (0.0386, 0.0748),
            (0.0364, 0.0752),
            (0.0342, 0.0740),
            (0.0332, 0.0715),
        ],
        48,
    )?;

    let porcelain_mug_inner = out_dir.join("porcelain_mug_inner.obj");
    write_lathe(
        &porcelain_mug_inner,
        &[
            (0.0358, 0.0748),
            (0.0338, 0.0736),
            (0.0329, 0.0700),
            (0.0326, 0.0460),
            (0.0322, 0.0200),
            (0.0300, 0.0090),
            (0.0250, 0.0062),
            (0.0, 0.0060),
        ],
        48,
    )?;

    let porcelain_mug_handle = out_dir.join("porcelain_mug_handle.obj");
    {
        // Classic ergonomic C-handle on +Y (clearly visible from overview & natural for Left Arm stabilization!)
        let spine = sample_cubic_bezier(
            [0.0, 0.036, 0.059],
            [0.0, 0.064, 0.064],
            [0.0, 0.064, 0.019],
            [0.0, 0.036, 0.018],
            22,
        );
        let radii: Vec<(f64, f64)> = (0..spine.len()).map(|_| (0.0046, 0.0062)).collect();
        let mut b = ObjBuilder::default();
        b.add_swept_tube(&spine, &radii, 16, true);
        b.write_to(&porcelain_mug_handle)?;
    }

    // 2. Brushed-Steel Pour-Over Gooseneck Kettle (tapered lathe + dark base ring + S-spout + handle)
    let gooseneck_kettle_body = out_dir.join("gooseneck_kettle_body.obj");
    write_lathe(
        &gooseneck_kettle_body,
        &[
            (0.0, 0.006),
            (0.0280, 0.006),
            (0.0285, 0.014),
            (0.0282, 0.034),
            (0.0276, 0.058),
            (0.0268, 0.076),
            (0.0276, 0.0825),
            (0.0268, 0.0850),
            (0.0245, 0.0852),
            (0.0226, 0.0830),
            (0.0224, 0.0550),
            (0.0224, 0.0120),
            (0.0205, 0.0070),
            (0.0, 0.0065),
        ],
        48,
    )?;

    let gooseneck_kettle_base = out_dir.join("gooseneck_kettle_base.obj");
    write_lathe(
        &gooseneck_kettle_base,
        &[
            (0.0, 0.000),
            (0.0275, 0.000),
            (0.0288, 0.002),
            (0.0288, 0.0075),
            (0.0272, 0.0085),
            (0.0, 0.0085),
        ],
        48,
    )?;

    let gooseneck_kettle_spout = out_dir.join("gooseneck_kettle_spout.obj");
    {
        // Classic graceful S-curved gooseneck spout along +Y
        let mut spine = sample_cubic_bezier(
            [0.0, 0.024, 0.020],
            [0.0, 0.046, 0.022],
            [0.0, 0.036, 0.056],
            [0.0, 0.041, 0.076],
            18,
        );
        let tip = sample_cubic_bezier(
            [0.0, 0.041, 0.076],
            [0.0, 0.043, 0.084],
            [0.0, 0.047, 0.087],
            [0.0, 0.051, 0.086],
            8,
        );
        spine.extend_from_slice(&tip[1..]);
        let n = spine.len();
        let radii: Vec<(f64, f64)> = (0..n)
            .map(|i| {
                let t = i as f64 / (n - 1) as f64;
                let r = 0.0056 * (1.0 - 0.36 * t);
                (r, r)
            })
            .collect();
        let mut b = ObjBuilder::default();
        b.add_swept_tube(&spine, &radii, 16, true);
        b.write_to(&gooseneck_kettle_spout)?;
    }

    let gooseneck_kettle_handle = out_dir.join("gooseneck_kettle_handle.obj");
    {
        let spine = sample_cubic_bezier(
            [0.0, -0.025, 0.072],
            [0.0, -0.052, 0.074],
            [0.0, -0.049, 0.022],
            [0.0, -0.025, 0.019],
            22,
        );
        let radii: Vec<(f64, f64)> = (0..spine.len()).map(|_| (0.0046, 0.0062)).collect();
        let mut b = ObjBuilder::default();
        b.add_swept_tube(&spine, &radii, 16, true);
        b.write_to(&gooseneck_kettle_handle)?;
    }

    // 3. Glazed Porcelain Milk Carafe (curved belly + tapered neck + flared lip + swept handle)
    let milk_carafe_body = out_dir.join("milk_carafe_body.obj");
    write_lathe(
        &milk_carafe_body,
        &[
            (0.0, 0.000),
            (0.0225, 0.000),
            (0.0250, 0.005),
            (0.0260, 0.022),
            (0.0252, 0.044),
            (0.0238, 0.060),
            (0.0256, 0.074),
            (0.0258, 0.0772),
            (0.0238, 0.0782),
            (0.0216, 0.0762),
            (0.0198, 0.0620),
            (0.0200, 0.0220),
            (0.0185, 0.0070),
            (0.0, 0.0055),
        ],
        48,
    )?;

    let milk_carafe_handle = out_dir.join("milk_carafe_handle.obj");
    {
        let spine = sample_cubic_bezier(
            [0.0, -0.022, 0.064],
            [0.0, -0.044, 0.064],
            [0.0, -0.044, 0.020],
            [0.0, -0.023, 0.017],
            20,
        );
        let radii: Vec<(f64, f64)> = (0..spine.len()).map(|_| (0.0036, 0.0048)).collect();
        let mut b = ObjBuilder::default();
        b.add_swept_tube(&spine, &radii, 14, true);
        b.write_to(&milk_carafe_handle)?;
    }

    // 4. Cast-Iron Skillet (Burner 2) + Swept Handle
    let cast_iron_skillet_body = out_dir.join("cast_iron_skillet_body.obj");
    write_lathe(
        &cast_iron_skillet_body,
        &[
            (0.0, 0.000),
            (0.044, 0.000),
            (0.048, 0.004),
            (0.053, 0.014),
            (0.056, 0.024),
            (0.056, 0.0265),
            (0.053, 0.0272),
            (0.051, 0.024),
            (0.047, 0.012),
            (0.043, 0.006),
            (0.0, 0.0055),
        ],
        48,
    )?;

    let cast_iron_skillet_handle = out_dir.join("cast_iron_skillet_handle.obj");
    {
        let spine = sample_cubic_bezier(
            [-0.052, 0.0, 0.020],
            [-0.076, 0.0, 0.025],
            [-0.104, 0.0, 0.032],
            [-0.128, 0.0, 0.036],
            14,
        );
        let radii: Vec<(f64, f64)> = (0..spine.len())
            .map(|i| {
                let t = i as f64 / (spine.len() - 1) as f64;
                (0.0042, 0.0095 - 0.0018 * t)
            })
            .collect();
        let mut b = ObjBuilder::default();
        b.add_swept_tube(&spine, &radii, 14, true);
        b.write_to(&cast_iron_skillet_handle)?;
    }

    // 5. Sculpted Ceramic Mixing Bowl & Porcelain Dinner Plate
    let ceramic_bowl = out_dir.join("ceramic_bowl.obj");
    write_lathe(
        &ceramic_bowl,
        &[
            (0.0, 0.000),
            (0.026, 0.000),
            (0.032, 0.005),
            (0.041, 0.018),
            (0.046, 0.034),
            (0.047, 0.046),
            (0.045, 0.0485),
            (0.0425, 0.046),
            (0.0405, 0.032),
            (0.034, 0.016),
            (0.024, 0.007),
            (0.0, 0.006),
        ],
        44,
    )?;

    let dinner_plate = out_dir.join("dinner_plate.obj");
    write_lathe(
        &dinner_plate,
        &[
            (0.0, 0.000),
            (0.044, 0.000),
            (0.054, 0.003),
            (0.068, 0.011),
            (0.071, 0.0135),
            (0.069, 0.0148),
            (0.065, 0.0132),
            (0.050, 0.0068),
            (0.038, 0.0048),
            (0.0, 0.0045),
        ],
        44,
    )?;

    // 6. Tea Canister + Turned Wood Lid
    let tea_canister_body = out_dir.join("tea_canister_body.obj");
    write_lathe(
        &tea_canister_body,
        &[
            (0.0, 0.000),
            (0.027, 0.000),
            (0.030, 0.005),
            (0.0305, 0.038),
            (0.030, 0.074),
            (0.0285, 0.078),
            (0.026, 0.078),
            (0.0, 0.078),
        ],
        40,
    )?;

    let tea_canister_lid = out_dir.join("tea_canister_lid.obj");
    write_lathe(
        &tea_canister_lid,
        &[
            (0.0, 0.076),
            (0.031, 0.076),
            (0.0318, 0.080),
            (0.0310, 0.087),
            (0.0260, 0.0895),
            (0.008, 0.090),
            (0.010, 0.095),
            (0.009, 0.100),
            (0.004, 0.102),
            (0.0, 0.1025),
        ],
        40,
    )?;

    // 7. Organic Dimpled Apple + Curved Stem (centered at z=0 matching r=0.022 physics sphere!)
    let sculpted_apple = out_dir.join("sculpted_apple.obj");
    write_lathe(
        &sculpted_apple,
        &[
            (0.0, -0.0175),
            (0.0075, -0.0215),
            (0.0155, -0.0205),
            (0.0210, -0.0130),
            (0.0235, -0.0015),
            (0.0230, 0.0100),
            (0.0188, 0.0185),
            (0.0112, 0.0220),
            (0.0050, 0.0195),
            (0.0, 0.0155),
        ],
        36,
    )?;

    let apple_stem = out_dir.join("apple_stem.obj");
    {
        let spine = sample_cubic_bezier(
            [0.0, 0.0, 0.015],
            [0.001, 0.0, 0.022],
            [0.004, 0.001, 0.027],
            [0.006, 0.002, 0.031],
            8,
        );
        let radii: Vec<(f64, f64)> = (0..spine.len()).map(|_| (0.0018, 0.0018)).collect();
        let mut b = ObjBuilder::default();
        b.add_swept_tube(&spine, &radii, 10, true);
        b.write_to(&apple_stem)?;
    }

    // 8. High-Arch Curved Gooseneck Kitchen Faucet (local origin at sink center z=0!)
    let faucet_goose = out_dir.join("faucet_goose.obj");
    {
        let mut spine = vec![[0.095, 0.0, 0.000], [0.095, 0.0, 0.065], [0.095, 0.0, 0.135]];
        let arch = sample_cubic_bezier(
            [0.095, 0.0, 0.135],
            [0.095, 0.0, 0.245],
            [-0.002, 0.0, 0.245],
            [-0.002, 0.0, 0.158],
            22,
        );
        spine.extend_from_slice(&arch[1..]);
        let radii: Vec<(f64, f64)> = (0..spine.len())
            .map(|i| {
                let r = if i <= 1 { 0.012 } else { 0.0085 };
                (r, r)
            })
            .collect();
        let mut b = ObjBuilder::default();
        b.add_swept_tube(&spine, &radii, 18, true);
        b.write_to(&faucet_goose)?;
    }

    // 9. Chilled Glass Milk/Juice Bottle (for inside the glass-front Mini-Fridge!)
    let chilled_bottle = out_dir.join("chilled_bottle.obj");
    write_lathe(
        &chilled_bottle,
        &[
            (0.0, 0.000),
            (0.020, 0.000),
            (0.0225, 0.005),
            (0.0225, 0.056),
            (0.0195, 0.068),
            (0.0125, 0.080),
            (0.0120, 0.096),
            (0.0135, 0.100),
            (0.0130, 0.106),
            (0.0, 0.106),
        ],
        36,
    )?;

    Ok(KitchenMeshAssets {
        porcelain_mug_body,
        porcelain_mug_inner,
        porcelain_mug_handle,
        gooseneck_kettle_body,
        gooseneck_kettle_base,
        gooseneck_kettle_spout,
        gooseneck_kettle_handle,
        milk_carafe_body,
        milk_carafe_handle,
        cast_iron_skillet_body,
        cast_iron_skillet_handle,
        ceramic_bowl,
        dinner_plate,
        tea_canister_body,
        tea_canister_lid,
        sculpted_apple,
        apple_stem,
        faucet_goose,
        chilled_bottle,
    })
}
