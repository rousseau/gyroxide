//! Simulated white surface (E144): the interface between the cortical layer and the core of the
//! tetrahedral mesh, written next to each simulated pial surface.
//!
//! The model has no white surface of its own: the cortical layer is the set of material points whose
//! distance `d` to the initial outer surface (`HostFields::d2s`, reference configuration) is below
//! the cortical thickness `H` (the indicator `g_m = gr / (1 + exp(10 (d / H - 1)))` of
//! `gyroxide-sim` switches at `d = H`). The white surface is the level set `phi = d / H - 1 = 0` of
//! the piecewise-linear field `phi` on the tetrahedra (marching tetrahedra), with `H` per node: the
//! schedule's `H(t)`, or the per-node values of a nodal law interpolated at `t` (their first knot
//! with thickening, as the simulation does). Its vertices lie on mesh edges at a fixed barycentric
//! weight, so they follow the deformation: at a given step, vertex = `(1 - w) x_a + w x_b`.
//!
//! Only the largest connected component is kept (pockets of core in thin parts of the mesh are
//! dropped); it is closed, since the level set of a piecewise-linear field at a value taken by no
//! node does not reach the outer surface where `d = 0`. Written like the pial surface: image space
//! (RAS mm), faces oriented outwards, `AnatomicalStructureSecondary` = `GrayWhite`.

use anyhow::{Context, Result};
use gyroxide_mesh::normalize::Transform;
use gyroxide_mesh::TetMesh;
use gyroxide_model::{NodalTable, Params};
use std::collections::HashMap;
use std::path::Path;
use surfoxide_core::TriMesh;
use surfoxide_io::gifti::{write_surface, SurfaceMeta};

/// Per-node thickness H(t) of the cortical layer, on the host.
pub struct Interface {
    /// Distance of each node to the initial outer surface (normalised units, as H).
    d: Vec<f64>,
    /// Knots, per-knot per-node H, thickening (a nodal law); None: the schedule's uniform H(t).
    nodal: Option<(Vec<f64>, Vec<Vec<f64>>, bool)>,
}

impl Interface {
    pub fn new(d: Vec<f64>, nodal: Option<&NodalTable>) -> Self {
        Self {
            d,
            nodal: nodal.map(|t| (t.t.clone(), t.h.clone(), t.thickening)),
        }
    }

    /// `phi = d / H - 1` per node at time `t` (core where `phi >= 0`); None if H is not defined.
    pub fn phi(&self, params: &Params, t: f64) -> Option<Vec<f64>> {
        let phi: Vec<f64> = match &self.nodal {
            None => {
                let h = params.schedule.thickness(t);
                if !(h.is_finite() && h > 0.0) {
                    return None;
                }
                self.d.iter().map(|d| d / h - 1.0).collect()
            }
            Some((ts, hs, thickening)) => {
                let (i0, i1, w) = if *thickening { (0, 0, 0.0) } else { bracket(ts, t) };
                self.d
                    .iter()
                    .enumerate()
                    .map(|(i, d)| d / ((1.0 - w) * hs[i0][i] + w * hs[i1][i]) - 1.0)
                    .collect()
            }
        };
        phi.iter().all(|p| p.is_finite()).then_some(phi)
    }
}

fn bracket(ts: &[f64], t: f64) -> (usize, usize, f64) {
    let n = ts.len();
    if n == 0 || t <= ts[0] {
        return (0, 0, 0.0);
    }
    if t >= ts[n - 1] {
        return (n - 1, n - 1, 0.0);
    }
    let i = ts.partition_point(|&x| x <= t);
    (i - 1, i, (t - ts[i - 1]) / (ts[i] - ts[i - 1]))
}

/// A vertex of the white surface: the two mesh nodes of its edge and the weight of the second.
type Edge = (u32, u32, f64);

/// White surface extracted from the mesh: its vertices on mesh edges, its faces.
pub struct WhiteSurface {
    /// Per vertex: the two mesh nodes of its edge and the weight of the second.
    edges: Vec<Edge>,
    faces: Vec<[u32; 3]>,
    transform: Transform,
    left: bool,
    /// Connected components dropped (all but the largest).
    pub dropped: usize,
}

impl WhiteSurface {
    /// Level set `phi = 0` of the mesh (marching tetrahedra); None if it is empty.
    pub fn extract(mesh: &TetMesh, phi: &[f64], transform: Transform, left: bool) -> Option<Self> {
        // A node exactly on the level set counts as core, nudged so that no vertex sits on a node.
        let phi: Vec<f64> = phi.iter().map(|&p| if p == 0.0 { 1e-12 } else { p }).collect();
        let inside = |n: u32| phi[n as usize] > 0.0;
        let mut index: HashMap<(u32, u32), u32> = HashMap::new();
        let mut edges = Vec::new();
        let mut faces = Vec::new();
        let x = &mesh.nodes;
        let mut vertex = |a: u32, b: u32| -> u32 {
            let (a, b) = if a < b { (a, b) } else { (b, a) };
            *index.entry((a, b)).or_insert_with(|| {
                let (pa, pb) = (phi[a as usize], phi[b as usize]);
                edges.push((a, b, pa / (pa - pb)));
                (edges.len() - 1) as u32
            })
        };
        for t in &mesh.tets {
            let (ins, outs): (Vec<u32>, Vec<u32>) = t.iter().partition(|&&n| inside(n));
            let quad: Vec<(u32, u32)> = match (ins.len(), outs.len()) {
                (1, 3) => outs.iter().map(|&o| (ins[0], o)).collect(),
                (3, 1) => ins.iter().map(|&i| (i, outs[0])).collect(),
                (2, 2) => vec![
                    (ins[0], outs[0]),
                    (ins[0], outs[1]),
                    (ins[1], outs[1]),
                    (ins[1], outs[0]),
                ],
                _ => continue,
            };
            // Outwards: from the core nodes towards the cortical ones (reference configuration).
            let mean = |ns: &[u32]| {
                let mut c = [0.0; 3];
                for &n in ns {
                    for d in 0..3 {
                        c[d] += x[n as usize][d] / ns.len() as f64;
                    }
                }
                c
            };
            let dir = sub(mean(&outs), mean(&ins));
            let pos = |(a, b): (u32, u32)| {
                let w = phi[a as usize] / (phi[a as usize] - phi[b as usize]);
                let (pa, pb) = (x[a as usize], x[b as usize]);
                [0, 1, 2].map(|d| (1.0 - w) * pa[d] + w * pb[d])
            };
            let v: Vec<u32> = quad.iter().map(|&(a, b)| vertex(a, b)).collect();
            let p: Vec<[f64; 3]> = quad.iter().map(|&e| pos(e)).collect();
            let tris: &[[usize; 3]] = if v.len() == 3 {
                &[[0, 1, 2]]
            } else {
                &[[0, 1, 2], [0, 2, 3]]
            };
            for &[i, j, k] in tris {
                let n = cross(sub(p[j], p[i]), sub(p[k], p[i]));
                faces.push(if dot(n, dir) >= 0.0 {
                    [v[i], v[j], v[k]]
                } else {
                    [v[i], v[k], v[j]]
                });
            }
        }
        if faces.is_empty() {
            return None;
        }
        let (edges, faces, dropped) = largest_component(edges, faces);
        let mut s = Self {
            edges,
            faces,
            transform,
            left,
            dropped,
        };
        // Outward orientation in the frame where the file is written (the inverse transform may
        // reverse handedness).
        if signed_volume(&s.vertices(x), &s.faces) < 0.0 {
            for f in &mut s.faces {
                f.swap(1, 2);
            }
        }
        Some(s)
    }

    /// Vertices in image space for the node positions `x` of the simulation.
    pub fn vertices(&self, x: &[[f64; 3]]) -> Vec<[f64; 3]> {
        self.edges
            .iter()
            .map(|&(a, b, w)| {
                let (pa, pb) = (x[a as usize], x[b as usize]);
                self.transform.inverse([0, 1, 2].map(|d| (1.0 - w) * pa[d] + w * pb[d]))
            })
            .collect()
    }

    #[cfg(test)]
    pub fn faces(&self) -> &[[u32; 3]] {
        &self.faces
    }

    /// Writes the surface as GIfTI (`GrayWhite`).
    pub fn write_gifti(&self, path: &Path, x: &[[f64; 3]]) -> Result<()> {
        let mesh = TriMesh::new(self.vertices(x), self.faces.clone()).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        write_surface(path, &mesh, &SurfaceMeta::hemisphere(self.left, "GrayWhite"))
            .with_context(|| format!("writing {}", path.display()))
    }
}

/// What `gyroxide run` needs to write the white surface of any state: the interface, the
/// (normalised) mesh, the way back to image space, the hemisphere.
pub struct WhiteOut<'a> {
    pub interface: Interface,
    pub mesh: &'a TetMesh,
    pub transform: Transform,
    pub left: bool,
}

impl WhiteOut<'_> {
    /// White surface at time `t` for the node positions `x`, written to `path`; a note on stdout,
    /// and no file, when there is none.
    pub fn write(&self, params: &Params, t: f64, x: &[[f64; 3]], path: &Path) -> Result<()> {
        let w = self
            .interface
            .phi(params, t)
            .and_then(|phi| WhiteSurface::extract(self.mesh, &phi, self.transform, self.left));
        match w {
            Some(w) => {
                if w.dropped > 0 {
                    println!(
                        "  white surface at t = {t:.4}: {} small components dropped (kept the largest)",
                        w.dropped
                    );
                }
                w.write_gifti(path, x)
            }
            None => {
                println!("  no white surface at t = {t:.4} (cortical thickness undefined or larger than the mesh)");
                Ok(())
            }
        }
    }
}

/// Keeps the connected component with the most faces, renumbering its vertices.
fn largest_component(edges: Vec<Edge>, faces: Vec<[u32; 3]>) -> (Vec<Edge>, Vec<[u32; 3]>, usize) {
    let mut parent: Vec<u32> = (0..edges.len() as u32).collect();
    fn find(p: &mut [u32], mut i: u32) -> u32 {
        while p[i as usize] != i {
            p[i as usize] = p[p[i as usize] as usize];
            i = p[i as usize];
        }
        i
    }
    for f in &faces {
        for k in 1..3 {
            let (a, b) = (find(&mut parent, f[0]), find(&mut parent, f[k]));
            if a != b {
                parent[a as usize] = b;
            }
        }
    }
    let mut count: HashMap<u32, usize> = HashMap::new();
    for f in &faces {
        *count.entry(find(&mut parent, f[0])).or_default() += 1;
    }
    let n_comp = count.len();
    let best = count
        .into_iter()
        .max_by_key(|&(r, c)| (c, std::cmp::Reverse(r)))
        .unwrap()
        .0;
    let mut renum = vec![u32::MAX; edges.len()];
    let mut kept = Vec::new();
    for (i, e) in edges.into_iter().enumerate() {
        if find(&mut parent, i as u32) == best {
            renum[i] = kept.len() as u32;
            kept.push(e);
        }
    }
    let faces = faces
        .into_iter()
        .filter(|f| renum[f[0] as usize] != u32::MAX)
        .map(|f| f.map(|v| renum[v as usize]))
        .collect();
    (kept, faces, n_comp - 1)
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn signed_volume(p: &[[f64; 3]], faces: &[[u32; 3]]) -> f64 {
    faces
        .iter()
        .map(|f| {
            let [a, b, c] = f.map(|i| p[i as usize]);
            dot(a, cross(b, c))
        })
        .sum::<f64>()
        / 6.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use gyroxide_mesh::{generate, normalize};

    /// Voxel ball of radius ~R; the level set d = H of the distance to its surface nodes is a closed,
    /// outward surface inside the pial, about H deeper: Euler characteristic 2, every edge shared by
    /// two faces, enclosed volume between the balls of radii R - H - (edge) and R - H + (edge).
    #[test]
    fn white_surface_of_a_ball_is_closed_and_inside() {
        let mut mesh = generate::voxel_ball(12, 1.0);
        for p in &mut mesh.nodes {
            *p = [20.0 * p[0] + 3.0, 20.0 * p[1] - 7.0, 20.0 * p[2] + 11.0];
        }
        let original = mesh.nodes.clone();
        let tr = normalize::apply(&mut mesh, normalize::Normalization::BrainGrowthWhole);
        let surf: Vec<_> = mesh.faces.iter().flatten().copied().collect();
        let d: Vec<f64> = mesh
            .nodes
            .iter()
            .map(|p| {
                surf.iter()
                    .map(|&s| {
                        let q = mesh.nodes[s as usize];
                        dot(sub(*p, q), sub(*p, q)).sqrt()
                    })
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();
        let h = 0.25 * d.iter().copied().fold(0.0, f64::max);
        let phi: Vec<f64> = d.iter().map(|x| x / h - 1.0).collect();
        let w = WhiteSurface::extract(&mesh, &phi, tr, true).expect("a level set");
        let v = w.vertices(&mesh.nodes);
        // closed 2-manifold of genus 0
        let mut count: HashMap<(u32, u32), usize> = HashMap::new();
        for f in w.faces() {
            for k in 0..3 {
                let (a, b) = (f[k], f[(k + 1) % 3]);
                *count.entry((a.min(b), a.max(b))).or_default() += 1;
            }
        }
        assert!(count.values().all(|&c| c == 2), "every edge shared by two faces");
        assert_eq!(v.len() as i64 - count.len() as i64 + w.faces().len() as i64, 2, "Euler");
        assert!(signed_volume(&v, w.faces()) > 0.0, "outwards");
        // inside the pial, in image space: radius below that of the ball
        let c = original
            .iter()
            .fold([0.0; 3], |a, p| [0, 1, 2].map(|d| a[d] + p[d] / original.len() as f64));
        let r_out = original
            .iter()
            .map(|p| dot(sub(*p, c), sub(*p, c)).sqrt())
            .fold(0.0, f64::max);
        let r_white = v.iter().map(|p| dot(sub(*p, c), sub(*p, c)).sqrt()).fold(0.0, f64::max);
        assert!(r_white < r_out - 0.5 * h * tr.maxd, "{r_white} vs {r_out}");
        // the vertices follow the nodes: a translated state gives a translated white surface
        let moved: Vec<[f64; 3]> = mesh.nodes.iter().map(|p| [p[0] + 0.1, p[1], p[2]]).collect();
        let v2 = w.vertices(&moved);
        let shift = tr.inverse([0.1, 0.0, 0.0]);
        let zero = tr.inverse([0.0, 0.0, 0.0]);
        for (a, b) in v.iter().zip(&v2) {
            for d in 0..3 {
                assert!((b[d] - a[d] - (shift[d] - zero[d])).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn no_white_surface_without_a_core() {
        let mesh = generate::voxel_ball(4, 1.0);
        let tr = Transform {
            origin: [0.0; 3],
            maxd: 1.0,
            sign: [1.0; 3],
        };
        assert!(WhiteSurface::extract(&mesh, &vec![-1.0; mesh.n_nodes()], tr, true).is_none());
    }

    #[test]
    fn nodal_thickness_interpolated_or_first_knot() {
        let i = Interface {
            d: vec![1.0, 2.0],
            nodal: Some((vec![0.0, 1.0], vec![vec![1.0, 1.0], vec![2.0, 4.0]], false)),
        };
        let p = gyroxide_model::Preset::from_key("tallinen2016").unwrap().params();
        assert_eq!(i.phi(&p, 0.5).unwrap(), vec![1.0 / 1.5 - 1.0, 2.0 / 2.5 - 1.0]);
        let j = Interface {
            nodal: i.nodal.clone().map(|(t, h, _)| (t, h, true)),
            ..i
        };
        assert_eq!(j.phi(&p, 0.5).unwrap(), vec![0.0, 1.0]);
    }
}
