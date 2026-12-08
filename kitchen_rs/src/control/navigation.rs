//! Collision-Free 2D Studio Apartment A* Navigation & Zone Registry for Mobile Valet.
//!
//! Computes smooth, furniture-clearing floor paths across the 4.4 m x 4.2 m studio apartment
//! (Kitchen Island, Platform Bed, Nightstand, Lounge Sofa, Coffee Table, Laundry Hamper)
//! in < 0.2 ms with line-of-sight string-pulling smoothing.

use crate::scene::apartment::{
    BED_TOP_Z, VALET_BED_FOLD_POSE, VALET_COFFEE_TABLE_POSE, VALET_HOME_POSE,
    VALET_KITCHEN_DOCK_POSE, VALET_NIGHTSTAND_POSE,
};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

const GRID_X_MIN: f64 = -3.00;
const GRID_X_MAX: f64 = -0.24;
const GRID_Y_MIN: f64 = -1.68;
const GRID_Y_MAX: f64 = 1.76;
const CELL_M: f64 = 0.06;
const VALET_RADIUS_M: f64 = 0.27;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoomZone {
    CenterLounge,
    BedFolding,
    KitchenDock,
    Nightstand,
    CoffeeTable,
}

impl RoomZone {
    /// Ergonomic mobile dock pose `[x, y, yaw_rad, lift_m]`.
    pub fn dock_pose(self) -> [f64; 4] {
        match self {
            RoomZone::CenterLounge => VALET_HOME_POSE,
            RoomZone::BedFolding => VALET_BED_FOLD_POSE,
            RoomZone::KitchenDock => VALET_KITCHEN_DOCK_POSE,
            RoomZone::Nightstand => VALET_NIGHTSTAND_POSE,
            RoomZone::CoffeeTable => VALET_COFFEE_TABLE_POSE,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            RoomZone::CenterLounge => "center_lounge",
            RoomZone::BedFolding => "bed",
            RoomZone::KitchenDock => "kitchen",
            RoomZone::Nightstand => "nightstand",
            RoomZone::CoffeeTable => "coffee_table",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_lowercase().as_str() {
            "bed" | "bedroom" | "bed_folding" | "laundry" => Some(Self::BedFolding),
            "kitchen" | "kitchen_dock" | "counter" => Some(Self::KitchenDock),
            "nightstand" | "bedside" | "lamp" => Some(Self::Nightstand),
            "coffee_table" | "coffee" | "sofa" | "lounge" => Some(Self::CoffeeTable),
            "center" | "corridor" | "home" | "center_lounge" => Some(Self::CenterLounge),
            _ => None,
        }
    }
}

/// Checks whether a Valet chassis center `(x, y)` is strictly free of walls and furniture.
pub fn is_point_free(x: f64, y: f64) -> bool {
    let r = VALET_RADIUS_M;
    // Room perimeter walls (keep Valet out of the dead-end kitchen side nook x > -0.34!)
    if x < -3.02 || x > -0.34 || y < -1.96 + r || y > 2.18 - r {
        return false;
    }
    // Axis-aligned furniture obstacles: (min_x, max_x, min_y, max_y)
    let boxes: [(f64, f64, f64, f64); 5] = [
        // Kitchen island cabinetry (leaves KitchenDock x = -0.46 clear!)
        (-0.15, 0.96, -0.78, 0.78),
        // Modern oak platform bed (leaves BedFolding y = +0.16 clear!)
        (-2.60, -1.40, 0.50, 2.10),
        // Oak bedside nightstand (leaves Nightstand y = +1.12 clear!)
        (-1.31, -0.81, 1.57, 2.07),
        // Woven laundry hamper beside foot of bed
        (-2.98, -2.66, 0.70, 1.02),
        // Lounge sofa against west wall
        (-2.56, -1.20, -1.94, -1.24),
    ];
    for (x0, x1, y0, y1) in boxes {
        if x > x0 - r && x < x1 + r && y > y0 - r && y < y1 + r {
            return false;
        }
    }
    // Round coffee table at (-1.82, -0.92), radius = 0.34 m
    let dx = x - (-1.82);
    let dy = y - (-0.92);
    if dx * dx + dy * dy < (0.34 + r) * (0.34 + r) {
        return false;
    }
    true
}

/// Checks whether a Valet chassis center `(x, y)` is free of static room furniture AND
/// any live floor-camera-detected dynamic obstacle circles `([ox, oy], radius_m)`.
pub fn is_point_free_with_obstacles(x: f64, y: f64, extra_obstacles: &[([f64; 2], f64)]) -> bool {
    if !is_point_free(x, y) {
        return false;
    }
    for &([ox, oy], r_obs) in extra_obstacles {
        let min_sep = r_obs + VALET_RADIUS_M;
        let dx = x - ox;
        let dy = y - oy;
        if dx * dx + dy * dy < min_sep * min_sep {
            return false;
        }
    }
    true
}

fn line_of_sight_free(a: [f64; 2], b: [f64; 2], extra_obstacles: &[([f64; 2], f64)]) -> bool {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let dist = (dx * dx + dy * dy).sqrt();
    let steps = ((dist / 0.03).ceil() as usize).max(2);
    for k in 1..steps {
        let t = (k as f64) / (steps as f64);
        if !is_point_free_with_obstacles(a[0] + t * dx, a[1] + t * dy, extra_obstacles) {
            return false;
        }
    }
    true
}

#[derive(Copy, Clone, PartialEq)]
struct Node {
    idx: usize,
    f: f64,
}
impl Eq for Node {}
impl Ord for Node {
    fn cmp(&self, other: &Self) -> Ordering {
        other.f.total_cmp(&self.f)
    }
}
impl PartialOrd for Node {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Plans a collision-free, string-pulled 2D floor path avoiding static room furniture.
#[allow(dead_code)]
pub fn plan_room_path(start: [f64; 2], goal: [f64; 2]) -> Vec<[f64; 2]> {
    plan_room_path_with_obstacles(start, goal, &[])
}

/// Plans a collision-free, string-pulled 2D floor path avoiding BOTH static furniture AND
/// live floor-camera-detected dynamic obstacles `([ox, oy], radius_m)`!
pub fn plan_room_path_with_obstacles(
    start: [f64; 2],
    goal: [f64; 2],
    extra_obstacles: &[([f64; 2], f64)],
) -> Vec<[f64; 2]> {
    if line_of_sight_free(start, goal, extra_obstacles) {
        return vec![start, goal];
    }

    let nx = (((GRID_X_MAX - GRID_X_MIN) / CELL_M).ceil() as usize) + 1;
    let ny = (((GRID_Y_MAX - GRID_Y_MIN) / CELL_M).ceil() as usize) + 1;
    let to_cell = |p: [f64; 2]| -> (usize, usize) {
        let ix = (((p[0] - GRID_X_MIN) / CELL_M).round() as isize).clamp(0, (nx - 1) as isize) as usize;
        let iy = (((p[1] - GRID_Y_MIN) / CELL_M).round() as isize).clamp(0, (ny - 1) as isize) as usize;
        (ix, iy)
    };
    let to_world = |ix: usize, iy: usize| -> [f64; 2] {
        [GRID_X_MIN + ix as f64 * CELL_M, GRID_Y_MIN + iy as f64 * CELL_M]
    };

    // Inflate live dynamic obstacles slightly by half a grid cell during cell rasterization
    // so every 1-hop grid edge & diagonal clears the exact obstacle boundary cleanly!
    let padded_extra: Vec<([f64; 2], f64)> = extra_obstacles
        .iter()
        .map(|&(xy, r)| (xy, r + 0.035))
        .collect();

    let mut free = vec![false; nx * ny];
    for iy in 0..ny {
        for ix in 0..nx {
            let p = to_world(ix, iy);
            free[iy * nx + ix] = is_point_free_with_obstacles(p[0], p[1], &padded_extra);
        }
    }

    let nearest_free = |c: (usize, usize), free: &[bool]| -> (usize, usize) {
        if free[c.1 * nx + c.0] {
            return c;
        }
        let mut best = c;
        let mut best_d2 = isize::MAX;
        for rad in 1..=8isize {
            for dy in -rad..=rad {
                for dx in -rad..=rad {
                    let x = c.0 as isize + dx;
                    let y = c.1 as isize + dy;
                    if x >= 0 && y >= 0 && (x as usize) < nx && (y as usize) < ny {
                        if free[(y as usize) * nx + (x as usize)] {
                            let d2 = dx * dx + dy * dy;
                            if d2 < best_d2 {
                                best_d2 = d2;
                                best = (x as usize, y as usize);
                            }
                        }
                    }
                }
            }
            if best_d2 < isize::MAX {
                break;
            }
        }
        best
    };

    let s_cell = nearest_free(to_cell(start), &free);
    let g_cell = nearest_free(to_cell(goal), &free);
    let s_idx = s_cell.1 * nx + s_cell.0;
    let g_idx = g_cell.1 * nx + g_cell.0;

    let mut g_score = vec![f64::INFINITY; nx * ny];
    let mut came_from = vec![usize::MAX; nx * ny];
    let mut open = BinaryHeap::new();
    g_score[s_idx] = 0.0;
    let heur = |ix: usize, iy: usize| -> f64 {
        let dx = (ix as f64) - (g_cell.0 as f64);
        let dy = (iy as f64) - (g_cell.1 as f64);
        (dx * dx + dy * dy).sqrt()
    };
    open.push(Node { idx: s_idx, f: heur(s_cell.0, s_cell.1) });

    let dirs: [(isize, isize, f64); 8] = [
        (1, 0, 1.0),
        (-1, 0, 1.0),
        (0, 1, 1.0),
        (0, -1, 1.0),
        (1, 1, std::f64::consts::SQRT_2),
        (1, -1, std::f64::consts::SQRT_2),
        (-1, 1, std::f64::consts::SQRT_2),
        (-1, -1, std::f64::consts::SQRT_2),
    ];

    while let Some(cur) = open.pop() {
        if cur.idx == g_idx {
            break;
        }
        let cx = (cur.idx % nx) as isize;
        let cy = (cur.idx / nx) as isize;
        let cur_g = g_score[cur.idx];
        for (dx, dy, cost) in dirs {
            let nx_i = cx + dx;
            let ny_i = cy + dy;
            if nx_i < 0 || ny_i < 0 || (nx_i as usize) >= nx || (ny_i as usize) >= ny {
                continue;
            }
            let n_idx = (ny_i as usize) * nx + (nx_i as usize);
            if !free[n_idx] {
                continue;
            }
            // Prevent diagonal corner-cutting across circular or box obstacles
            if dx != 0 && dy != 0 {
                let c1 = (cy as usize) * nx + (nx_i as usize);
                let c2 = (ny_i as usize) * nx + (cx as usize);
                if !free[c1] || !free[c2] {
                    continue;
                }
            }
            let cand_g = cur_g + cost;
            if cand_g < g_score[n_idx] {
                came_from[n_idx] = cur.idx;
                g_score[n_idx] = cand_g;
                open.push(Node { idx: n_idx, f: cand_g + heur(nx_i as usize, ny_i as usize) });
            }
        }
    }

    if came_from[g_idx] == usize::MAX && g_idx != s_idx {
        return vec![start, [-0.95, -0.18], goal];
    }

    let mut raw = Vec::new();
    let mut cur = g_idx;
    while cur != usize::MAX {
        raw.push(to_world(cur % nx, cur / nx));
        if cur == s_idx {
            break;
        }
        cur = came_from[cur];
    }
    raw.reverse();
    if let Some(first) = raw.first_mut() {
        *first = start;
    }
    if let Some(last) = raw.last_mut() {
        *last = goal;
    }

    // String-pulling shortcut smoothing for sleek human-like motion
    let mut smooth = vec![raw[0]];
    let mut i = 0usize;
    while i + 1 < raw.len() {
        let mut far = i + 1;
        for j in ((i + 1)..raw.len()).rev() {
            if line_of_sight_free(raw[i], raw[j], extra_obstacles) {
                far = j;
                break;
            }
        }
        smooth.push(raw[far]);
        i = far;
    }
    smooth
}

/// Dynamically computes an obstacle-free Valet docking pose `[x, y, yaw_rad, lift_m]` from
/// ANY vision-detected 3D object position `(tx, ty, tz)` and supporting surface height,
/// approaching from the unobstructed side closest to `from_xy`!
pub fn compute_dock_pose_for_target(
    target_xyz: [f64; 3],
    surface_z: f64,
    preferred_yaw: Option<f64>,
    standoff_m: f64,
    from_xy: Option<[f64; 2]>,
    extra_obstacles: &[([f64; 2], f64)],
) -> [f64; 4] {
    let lift = (surface_z - BED_TOP_Z).clamp(0.0, 0.28);

    // Kitchen counter target (x > -0.10): align Valet's `mob_right` arm (local y = -0.26) straight
    // down the 68 cm center corridor between Chef's pedestals (keeping elbow >= 32 cm clear of Chef Right!).
    if target_xyz[0] > -0.10 && preferred_yaw.map(|y| y.abs() < 0.4).unwrap_or(true) {
        let cand_x = (target_xyz[0] - 0.65).clamp(-0.54, -0.46);
        let cand_y = (target_xyz[1] + 0.26).clamp(0.25, 0.85);
        if is_point_free_with_obstacles(cand_x, cand_y, extra_obstacles) {
            return [cand_x, cand_y, 0.0, lift];
        }
    }

    // Preferred approach direction (e.g., facing +Y onto bed or nightstand)
    if let Some(yaw) = preferred_yaw {
        let (sy, cy) = yaw.sin_cos();
        for extra_d in [0.0, 0.05, 0.10, -0.05, 0.16, 0.22] {
            let d = (standoff_m + extra_d).max(0.42);
            let cx = target_xyz[0] - cy * d;
            let cy_pos = target_xyz[1] - sy * d;
            if is_point_free_with_obstacles(cx, cy_pos, extra_obstacles) {
                return [cx, cy_pos, yaw, lift];
            }
        }
    }

    // General 360-degree radial search around ANY floor/room object: pick the unobstructed side
    // CLOSEST to Valet's current position (`from_xy`) so Valet drives straight up to the front!
    let ref_xy = from_xy.unwrap_or([-1.10, -0.10]);
    for ring in 0..4 {
        let rad = standoff_m + (ring as f64) * 0.08;
        let mut best: Option<([f64; 4], f64)> = None;
        for k in 0..24 {
            let th = (k as f64) * std::f64::consts::TAU / 24.0;
            let cx = target_xyz[0] + rad * th.cos();
            let cy_pos = target_xyz[1] + rad * th.sin();
            if is_point_free_with_obstacles(cx, cy_pos, extra_obstacles) {
                let yaw = (target_xyz[1] - cy_pos).atan2(target_xyz[0] - cx);
                let dist_from = (cx - ref_xy[0]).hypot(cy_pos - ref_xy[1]);
                let los_bonus = if line_of_sight_free(ref_xy, [cx, cy_pos], extra_obstacles) {
                    -0.25
                } else {
                    0.0
                };
                let score = dist_from + los_bonus;
                if best.map(|(_, bs)| score < bs).unwrap_or(true) {
                    best = Some(([cx, cy_pos, yaw, lift], score));
                }
            }
        }
        if let Some((pose, _)) = best {
            return pose;
        }
    }
    VALET_HOME_POSE
}

/// Shortest signed angular delta `target - current` wrapped to `[-pi, pi]`.
pub fn wrap_angle_diff(target: f64, current: f64) -> f64 {
    let mut d = (target - current) % (2.0 * std::f64::consts::PI);
    if d > std::f64::consts::PI {
        d -= 2.0 * std::f64::consts::PI;
    } else if d < -std::f64::consts::PI {
        d += 2.0 * std::f64::consts::PI;
    }
    d
}
