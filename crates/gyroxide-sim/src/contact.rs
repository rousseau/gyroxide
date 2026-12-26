//! Self-contact: penalty between surface points and surface triangles
//! (Tallinen et al. 2016), plus the optional repulsive midplane.
//!
//! Version 1 follows the plan of the design note: candidate pairs are built
//! on the CPU with a linked-cell grid (positions read back only at that
//! moment), uploaded, and the penalty forces are evaluated on the device
//! every step and gathered to the nodes through an ELL table built together
//! with the pairs. A rebuild is triggered when a surface node has moved by
//! more than half the gap between proximity and repulsive skins.

use crate::algebra::{floats, ints, I1, T1, V3};
use burn::tensor::Tensor;
use burn::tensor::{Bool, Device};
use gyroxide_mesh::topology::Ell;
use gyroxide_mesh::{add, dot, norm, scale, sub, TetMesh, Vec3};
use std::collections::HashMap;

/// Candidate (surface point, triangle) pairs on the device.
pub struct ContactPairs {
    pub n_pairs: usize,
    pub point: I1,
    pub tri: [I1; 3],
    /// 1.0 where `gr[pt] + gr[tri.n1] > 0` (the C code's condition), else 0.
    pub active: T1,
    /// Node <- (role, pair) incidence, slot = role * n_pairs + pair,
    /// role 0 = point, 1..3 = triangle vertices.
    pub ell: I1,
    pub ell_width: usize,
}

/// Surface neighbours of each node (nodes joined to it by a boundary edge), indexed by node.
fn surface_neighbours(mesh: &TetMesh) -> Vec<Vec<u32>> {
    let mut nb: Vec<Vec<u32>> = vec![Vec::new(); mesh.nodes.len()];
    for f in &mesh.faces {
        for (a, b) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
            if !nb[a as usize].contains(&b) {
                nb[a as usize].push(b);
            }
            if !nb[b as usize].contains(&a) {
                nb[b as usize].push(a);
            }
        }
    }
    nb
}

/// A triangle whose enlarged bounding box covers more grid cells than this is compared with every point instead
/// of being stored in the grid. It bounds the work when a diverging run stretches a triangle without limit.
const MAX_CELLS_PER_TRIANGLE: f64 = 4096.0;

/// Builds the candidate lists like `createNNLtriangle`: every (surface point, triangle) pair closer than `skin`,
/// except that a point is never paired with the triangles of its own surface neighbourhood: neither those that
/// contain it nor those that touch one of its surface neighbours (its two rings of triangles). On a degenerate
/// patch of the surface (a vertex with three very short edges), those triangles can lie closer than the
/// repulsive skin at rest, and the penalty then blows the patch apart on the first step (E124, a session at
/// 37.1 weeks).
///
/// Each triangle is stored in all the cells (side `cell`, unbounded hash grid) that its bounding box, enlarged
/// by `skin`, touches, and a point reads its own cell only. No pair is therefore missed, whatever the size of
/// the triangle: storing the centroid alone, as the C code does, loses triangles whose centroid is more than one
/// cell away from a point that touches them. `cell` changes the speed and the order of the pairs, not the pairs.
///
/// For each point, the pairs are sorted by the cell of the triangle's centroid, then by triangle. This is the
/// order of the centroid grid, so a run where that grid missed nothing gives the same sums, bit for bit.
pub fn build_pairs(mesh: &TetMesh, surface_nodes: &[u32], x: &[Vec3], cell: f64, skin: f64) -> Vec<(u32, u32)> {
    let nb = surface_neighbours(mesh);
    let key = |p: Vec3| -> [i64; 3] { std::array::from_fn(|k| (p[k] / cell).floor() as i64) };
    let corners = |tri: u32| mesh.faces[tri as usize].map(|v| x[v as usize]);
    let mut grid: HashMap<[i64; 3], Vec<u32>> = HashMap::new();
    let mut large: Vec<u32> = Vec::new();
    for i in 0..mesh.faces.len() as u32 {
        let t = corners(i);
        if t.iter().flatten().any(|c| !c.is_finite()) {
            continue;
        }
        let lo: Vec3 = std::array::from_fn(|k| t[0][k].min(t[1][k]).min(t[2][k]) - skin);
        let hi: Vec3 = std::array::from_fn(|k| t[0][k].max(t[1][k]).max(t[2][k]) + skin);
        let n_cells: f64 = (0..3)
            .map(|k| (hi[k] / cell).floor() - (lo[k] / cell).floor() + 1.0)
            .product();
        if n_cells > MAX_CELLS_PER_TRIANGLE {
            large.push(i);
            continue;
        }
        let (lo, hi) = (key(lo), key(hi));
        for cx in lo[0]..=hi[0] {
            for cy in lo[1]..=hi[1] {
                for cz in lo[2]..=hi[2] {
                    grid.entry([cx, cy, cz]).or_default().push(i);
                }
            }
        }
    }
    let mut pairs = Vec::new();
    let mut found: Vec<([i64; 3], u32)> = Vec::new();
    for &pt in surface_nodes {
        let p = x[pt as usize];
        let ring = &nb[pt as usize];
        found.clear();
        for &tri in grid.get(&key(p)).into_iter().flatten().chain(&large) {
            let f = mesh.faces[tri as usize];
            if f.iter().any(|v| *v == pt || ring.contains(v)) {
                continue;
            }
            let [a, b, c] = corners(tri);
            let (q, _) = closest_point_triangle(p, a, b, c);
            if norm(sub(q, p)) < skin {
                found.push((key(scale(add(add(a, b), c), 1.0 / 3.0)), tri));
            }
        }
        found.sort_unstable();
        pairs.extend(found.iter().map(|&(_, tri)| (pt, tri)));
    }
    pairs
}

pub fn upload_pairs(mesh: &TetMesh, gr: &[f64], pairs: &[(u32, u32)], device: &Device) -> Option<ContactPairs> {
    if pairs.is_empty() {
        return None;
    }
    let np = pairs.len();
    let point: Vec<u32> = pairs.iter().map(|p| p.0).collect();
    let tri: [Vec<u32>; 3] = std::array::from_fn(|k| pairs.iter().map(|p| mesh.faces[p.1 as usize][k]).collect());
    let active: Vec<f64> = pairs
        .iter()
        .map(|&(pt, t)| (gr[pt as usize] + gr[mesh.faces[t as usize][0] as usize] > 0.0) as u8 as f64)
        .collect();
    let incidence = (0..np).flat_map(|i| {
        let (pt, t) = pairs[i];
        let f = mesh.faces[t as usize];
        [
            (pt, i as u32),
            (f[0], (np + i) as u32),
            (f[1], (2 * np + i) as u32),
            (f[2], (3 * np + i) as u32),
        ]
    });
    let ell = Ell::from_pairs(mesh.n_nodes(), 4 * np, incidence.collect::<Vec<_>>().into_iter());
    Some(ContactPairs {
        n_pairs: np,
        point: ints(&point, device),
        tri: std::array::from_fn(|k| ints(&tri[k], device)),
        active: floats(&active, device),
        ell: ints(&ell.idx, device),
        ell_width: ell.width,
    })
}

/// Penalty forces on all nodes [N] for the current positions.
pub fn penalty_forces(pairs: &ContactPairs, x: &V3, n_nodes: usize, hc: f64, kc: f64, a: f64) -> V3 {
    let p = x.select(&pairs.point);
    let ta = x.select(&pairs.tri[0]);
    let tb = x.select(&pairs.tri[1]);
    let tc = x.select(&pairs.tri[2]);
    let (q, [u, v, w]) = closest_point_triangle_t(&p, &ta, &tb, &tc);
    let cc = q.sub(&p);
    let rc = cc.norm();
    let within = rc.clone().lower_elem(hc);
    let gate = pairs.active.clone().mask_fill(within.bool_not(), 0.0);
    let ntri = tb.sub(&ta).cross(&tc.sub(&ta)).normalized();
    let fn_ = cc.normalized().mul(&((rc - hc) * (kc * a * a / hc)));
    let fdn = fn_.dot(&ntri);
    let reflected = fn_.sub(&ntri.mul(&(fdn.clone() * 2.0)));
    let fn_ = fn_.where_(&fdn.lower_elem(0.0), &reflected).mul(&gate);
    let device = x.x.device();
    let mut out = [vec![], vec![], vec![]];
    let parts = [fn_.clone(), fn_.mul(&u).neg(), fn_.mul(&v).neg(), fn_.mul(&w).neg()];
    for part in parts {
        out[0].push(part.x);
        out[1].push(part.y);
        out[2].push(part.z);
    }
    let gather = |mut cols: Vec<T1>| -> T1 {
        cols.push(T1::zeros([1], &device));
        T1::cat(cols, 0)
            .select(0, pairs.ell.clone())
            .reshape([n_nodes, pairs.ell_width])
            .sum_dim(1)
            .reshape([n_nodes])
    };
    let [ox, oy, oz] = out;
    V3::new(gather(ox), gather(oy), gather(oz))
}

/// Gauss-Newton tangent of [`penalty_forces`] along `dx`: for each active pair, the
/// symmetric stiffness k' n n^T (k' = kc a^2 / hc, n the unit direction from the point to its
/// closest point) on the relative displacement of the point and of the closest point, with
/// the barycentric weights frozen at `x` (the reflection of the C code is left out, so that
/// the operator stays linear and symmetric). Returns dF.
pub fn penalty_tangent(pairs: &ContactPairs, x: &V3, dx: &V3, n_nodes: usize, hc: f64, kc: f64, a: f64) -> V3 {
    let p = x.select(&pairs.point);
    let ta = x.select(&pairs.tri[0]);
    let tb = x.select(&pairs.tri[1]);
    let tc = x.select(&pairs.tri[2]);
    let (q, [u, v, w]) = closest_point_triangle_t(&p, &ta, &tb, &tc);
    let cc = q.sub(&p);
    let rc = cc.norm();
    let within = rc.lower_elem(hc);
    let gate = pairs.active.clone().mask_fill(within.bool_not(), 0.0);
    let n = cc.normalized();
    let dq = dx
        .select(&pairs.tri[0])
        .mul(&u)
        .add(&dx.select(&pairs.tri[1]).mul(&v))
        .add(&dx.select(&pairs.tri[2]).mul(&w));
    let drc = n.dot(&dq.sub(&dx.select(&pairs.point)));
    let df = n.mul(&(drc * gate * (kc * a * a / hc)));
    let device = x.x.device();
    let mut out = [vec![], vec![], vec![]];
    let parts = [df.clone(), df.mul(&u).neg(), df.mul(&v).neg(), df.mul(&w).neg()];
    for part in parts {
        out[0].push(part.x);
        out[1].push(part.y);
        out[2].push(part.z);
    }
    let gather = |mut cols: Vec<T1>| -> T1 {
        cols.push(T1::zeros([1], &device));
        T1::cat(cols, 0)
            .select(0, pairs.ell.clone())
            .reshape([n_nodes, pairs.ell_width])
            .sum_dim(1)
            .reshape([n_nodes])
    };
    let [ox, oy, oz] = out;
    V3::new(gather(ox), gather(oy), gather(oz))
}

/// Tangent of [`midplane_force`] along `dy`, with the side flags frozen at `y`.
#[allow(clippy::too_many_arguments)]
pub fn midplane_tangent(
    y: &T1,
    dy: &T1,
    low: &T1,
    high: &T1,
    mpy: f64,
    hc: f64,
    k: f64,
    a: f64,
    restoring: bool,
) -> T1 {
    let above = y.clone().greater_elem(mpy).float();
    let below = y.clone().lower_elem(mpy).float();
    let on = low.clone() * above + high.clone() * below;
    let sign = if restoring { -1.0 } else { 1.0 };
    dy.clone() * (sign * a * a * k / hc) * on
}

/// Midplane force (y component only) on surface nodes that started on one
/// side and are now on the other. `restoring = false` is Brains.cpp's
/// `Ft.y -= (mpy - y)/hc * a^2 K`, which points away from the plane.
#[allow(clippy::too_many_arguments)]
pub fn midplane_force(y: &T1, low: &T1, high: &T1, mpy: f64, hc: f64, k: f64, a: f64, restoring: bool) -> T1 {
    let above = y.clone().greater_elem(mpy).float();
    let below = y.clone().lower_elem(mpy).float();
    let on = low.clone() * above + high.clone() * below;
    let sign = if restoring { -1.0 } else { 1.0 };
    (y.clone().sub_scalar(mpy) * (sign * a * a * k / hc)) * on
}

/// Ericson's closest point on triangle abc to p, with barycentric weights
/// (u, v, w) of (a, b, c). Same region order as Brains.cpp.
pub fn closest_point_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, [f64; 3]) {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let bp = sub(p, b);
    let (d3, d4) = (dot(ab, bp), dot(ac, bp));
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (add(a, scale(ab, v)), [1.0 - v, v, 0.0]);
    }
    let cp = sub(p, c);
    let (d5, d6) = (dot(ab, cp), dot(ac, cp));
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (add(a, scale(ac, w)), [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (add(b, scale(sub(c, b), w)), [0.0, 1.0 - w, w]);
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    (add(add(a, scale(ab, v)), scale(ac, w)), [1.0 - v - w, v, w])
}

/// Batched version: all regions are evaluated and the first matching one
/// (in Ericson's order) is selected, by overriding in reverse priority.
fn closest_point_triangle_t(p: &V3, a: &V3, b: &V3, c: &V3) -> (V3, [T1; 3]) {
    let ab = b.sub(a);
    let ac = c.sub(a);
    let ap = p.sub(a);
    let d1 = ab.dot(&ap);
    let d2 = ac.dot(&ap);
    let bp = p.sub(b);
    let d3 = ab.dot(&bp);
    let d4 = ac.dot(&bp);
    let cp = p.sub(c);
    let d5 = ab.dot(&cp);
    let d6 = ac.dot(&cp);
    let vc = d1.clone() * d4.clone() - d3.clone() * d2.clone();
    let vb = d5.clone() * d2.clone() - d1.clone() * d6.clone();
    let va = d3.clone() * d6.clone() - d5.clone() * d4.clone();
    let one = d1.ones_like();
    let zero = d1.zeros_like();

    let and = |m: Vec<Tensor<1, Bool>>| m.into_iter().reduce(|x, y| x.bool_and(y)).unwrap();

    // Interior (lowest priority).
    let denom = (va.clone() + vb.clone() + vc.clone()).recip();
    let v_in = vb.clone() * denom.clone();
    let w_in = vc.clone() * denom;
    let mut q = a.add(&ab.mul(&v_in)).add(&ac.mul(&w_in));
    let mut bary = [one.clone() - v_in.clone() - w_in.clone(), v_in, w_in];

    let mut apply = |mask: Tensor<1, Bool>, qq: V3, uvw: [T1; 3]| {
        q = q.where_(&mask, &qq);
        for k in 0..3 {
            bary[k] = bary[k].clone().mask_where(mask.clone(), uvw[k].clone());
        }
    };
    // Edge bc.
    let e43 = d4.clone() - d3.clone();
    let e56 = d5.clone() - d6.clone();
    let w_bc = e43.clone() / (e43.clone() + e56.clone());
    apply(
        and(vec![
            va.lower_equal_elem(0.0),
            e43.greater_equal_elem(0.0),
            e56.greater_equal_elem(0.0),
        ]),
        b.add(&c.sub(b).mul(&w_bc)),
        [zero.clone(), one.clone() - w_bc.clone(), w_bc],
    );
    // Edge ac.
    let w_ac = d2.clone() / (d2.clone() - d6.clone());
    apply(
        and(vec![
            vb.lower_equal_elem(0.0),
            d2.clone().greater_equal_elem(0.0),
            d6.clone().lower_equal_elem(0.0),
        ]),
        a.add(&ac.mul(&w_ac)),
        [one.clone() - w_ac.clone(), zero.clone(), w_ac],
    );
    // Vertex c.
    apply(
        and(vec![d6.clone().greater_equal_elem(0.0), d5.clone().lower_equal(d6)]),
        c.clone(),
        [zero.clone(), zero.clone(), one.clone()],
    );
    // Edge ab.
    let v_ab = d1.clone() / (d1.clone() - d3.clone());
    apply(
        and(vec![
            vc.lower_equal_elem(0.0),
            d1.clone().greater_equal_elem(0.0),
            d3.clone().lower_equal_elem(0.0),
        ]),
        a.add(&ab.mul(&v_ab)),
        [one.clone() - v_ab.clone(), v_ab, zero.clone()],
    );
    // Vertex b.
    apply(
        and(vec![d3.clone().greater_equal_elem(0.0), d4.lower_equal(d3)]),
        b.clone(),
        [zero.clone(), one.clone(), zero.clone()],
    );
    // Vertex a (highest priority).
    apply(
        and(vec![d1.lower_equal_elem(0.0), d2.lower_equal_elem(0.0)]),
        a.clone(),
        [one, zero.clone(), zero],
    );
    (q, bary)
}

/// Number of active contact pairs: points closer to their triangle than the repulsive skin `hc`
/// (the pairs that [`penalty_forces`] pushes apart; one scalar read).
pub fn count_active(pairs: &ContactPairs, x: &V3, hc: f64) -> usize {
    let p = x.select(&pairs.point);
    let ta = x.select(&pairs.tri[0]);
    let tb = x.select(&pairs.tri[1]);
    let tc = x.select(&pairs.tri[2]);
    let (q, _) = closest_point_triangle_t(&p, &ta, &tb, &tc);
    let within = q.sub(&p).norm().lower_elem(hc);
    let gate = pairs.active.clone().mask_fill(within.bool_not(), 0.0);
    crate::algebra::scalar(gate.sum()).round() as usize
}

/// Maximum displacement of the surface nodes since `x_old` (one scalar read).
pub fn max_surface_displacement(x: &V3, surface: &I1, x_old: &V3) -> f64 {
    crate::algebra::scalar(x.select(surface).sub(x_old).norm().max())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 3 x 3 grid of surface nodes (spacing 1) in the plane z = 0, two triangles per square, plus one
    /// separate triangle (nodes 9, 10, 11) at height `h` above the centre node 4.
    fn grid(h: f64) -> TetMesh {
        let mut nodes: Vec<Vec3> = (0..9).map(|i| [(i % 3) as f64, (i / 3) as f64, 0.0]).collect();
        nodes.extend([[0.5, 0.5, h], [1.5, 0.5, h], [1.0, 1.5, h]]);
        let mut faces = Vec::new();
        for j in 0..2u32 {
            for i in 0..2u32 {
                let a = j * 3 + i;
                faces.push([a, a + 1, a + 4]);
                faces.push([a, a + 4, a + 3]);
            }
        }
        faces.push([9, 10, 11]);
        TetMesh {
            nodes,
            tets: Vec::new(),
            faces,
        }
    }

    #[test]
    fn other_sheet_within_the_skin_is_paired() {
        let m = grid(0.01);
        let pairs = build_pairs(&m, &[4], &m.nodes, 2.0, 0.05);
        assert_eq!(
            pairs,
            vec![(4, 8)],
            "only the separate triangle, never the grid around the node"
        );
    }

    #[test]
    fn triangles_of_the_two_rings_are_not_paired() {
        // Fold the far corner (node 8) down onto the centre: the triangle (4, 5, 8) contains node 4 and the
        // triangle (8, 7, ...) touches its neighbours 5 and 7: none of them may be paired with node 4, however
        // close (the old rule only skipped the triangles containing the node).
        let mut m = grid(1.0);
        m.nodes[8] = [1.0, 1.0, 0.01];
        let pairs = build_pairs(&m, &[4], &m.nodes, 2.0, 0.05);
        assert!(pairs.is_empty(), "{pairs:?}");
    }

    /// Points and separate triangles in the unit box, the triangles with a size drawn between `min` and `max`
    /// (log-uniform). Nodes `0..n_points` are the points; each triangle has its own three nodes.
    fn soup(n_points: usize, n_tris: usize, min: f64, max: f64) -> (TetMesh, Vec<u32>) {
        let mut state = 7u64;
        let mut r = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut nodes: Vec<Vec3> = (0..n_points).map(|_| [r(), r(), r()]).collect();
        let mut faces = Vec::new();
        for _ in 0..n_tris {
            let c = [r(), r(), r()];
            let size = min * (max / min).powf(r());
            let first = nodes.len() as u32;
            for _ in 0..3 {
                nodes.push(std::array::from_fn(|k| c[k] + size * (r() - 0.5)));
            }
            faces.push([first, first + 1, first + 2]);
        }
        let mesh = TetMesh {
            nodes,
            tets: Vec::new(),
            faces,
        };
        (mesh, (0..n_points as u32).collect())
    }

    /// Every pair closer than the skin, by testing all of them (the soup has no neighbourhood to exclude).
    fn all_pairs(m: &TetMesh, points: &[u32], skin: f64) -> Vec<(u32, u32)> {
        let mut pairs = Vec::new();
        for &pt in points {
            for (i, f) in m.faces.iter().enumerate() {
                let [a, b, c] = f.map(|v| m.nodes[v as usize]);
                let p = m.nodes[pt as usize];
                if norm(sub(closest_point_triangle(p, a, b, c).0, p)) < skin {
                    pairs.push((pt, i as u32));
                }
            }
        }
        pairs
    }

    #[test]
    fn no_pair_is_missed_whatever_the_triangle_size() {
        // Spacing a = 0.005, cells and skin as in the simulation; triangles from one to 200 times a.
        let a = 0.005;
        let (m, points) = soup(2500, 2000, a, 200.0 * a);
        let want = all_pairs(&m, &points, 0.6 * a);
        assert!(want.len() > 100, "{} pairs", want.len());
        // The last cell size sends the large triangles to the list compared with every point.
        for cell in [8.0 * a, 50.0 * a, a] {
            let mut got = build_pairs(&m, &points, &m.nodes, cell, 0.6 * a);
            got.sort_unstable();
            assert_eq!(got, want, "cell {cell}");
        }
    }

    #[test]
    fn pairs_keep_the_order_of_the_centroid_grid() {
        // Triangles smaller than a cell: the centroid grid (27 cells read per point) missed nothing.
        let a = 0.02;
        let (cell, skin) = (8.0 * a, 0.6 * a);
        let (m, points) = soup(2000, 5000, a, 5.0 * a);
        let key = |p: Vec3| -> [i64; 3] { std::array::from_fn(|k| (p[k] / cell).floor() as i64) };
        let centroid = |t: u32| {
            let [a, b, c] = m.faces[t as usize].map(|v| m.nodes[v as usize]);
            scale(add(add(a, b), c), 1.0 / 3.0)
        };
        let mut want = all_pairs(&m, &points, skin);
        want.sort_by_key(|&(pt, t)| (pt, key(centroid(t)), t));
        assert!(want.len() > 100, "{} pairs", want.len());
        assert_eq!(build_pairs(&m, &points, &m.nodes, cell, skin), want);
    }

    #[test]
    fn diverged_positions_do_not_hang_the_search() {
        let mut m = grid(0.01);
        m.nodes[9] = [1e30, 0.5, 0.01];
        assert!(build_pairs(&m, &[4], &m.nodes, 2.0, 0.05).len() <= 1);
        m.nodes[9] = [f64::NAN, 0.5, 0.01];
        assert!(build_pairs(&m, &[4], &m.nodes, 2.0, 0.05).is_empty());
        m.nodes[9] = [f64::INFINITY, 0.5, 0.01];
        assert!(build_pairs(&m, &[4], &m.nodes, 2.0, 0.05).is_empty());
    }
}
