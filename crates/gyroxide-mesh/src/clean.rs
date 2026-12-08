//! Cleaning of a tetrahedral mesh before a simulation (E78): removal of the flat tetrahedra whose four
//! nodes lie on the surface.
//!
//! With `Y` (surface kept), TetGen cannot split the surface triangles; where two surface edges almost
//! cross (narrow sulci of a folded cortex, 36 weeks), it may fill the gap with a tetrahedron spanned by
//! four surface vertices and almost no height (2e-5 mm on a session at 36.1 weeks, against 3e-2 mm at
//! 21 weeks). Such a tetrahedron has no interior node, its stiffness is huge for its mass, and the explicit
//! integration diverges on its four nodes within a few steps, whatever the global spacing. Removing it
//! changes the surface by its height only: its boundary faces are replaced by its other faces.

use crate::topology::extract_boundary;
use crate::{cross, norm, sub, TetMesh};
use std::collections::HashMap;

/// Default threshold of [`remove_boundary_slivers`]: height below 1 % of the median surface edge.
pub const DEFAULT_SLIVER_HEIGHT: f64 = 0.01;

/// Smallest height of tetrahedron `i` (three times its volume over its largest face area).
pub fn min_height(mesh: &TetMesh, i: usize) -> f64 {
    let p = mesh.tets[i].map(|n| mesh.nodes[n as usize]);
    let area = |a: usize, b: usize, c: usize| 0.5 * norm(cross(sub(p[b], p[a]), sub(p[c], p[a])));
    let largest = area(1, 2, 3).max(area(0, 2, 3)).max(area(0, 1, 3)).max(area(0, 1, 2));
    if largest == 0.0 {
        return 0.0;
    }
    3.0 * mesh.tet_volume(i).abs() / largest
}

/// Median edge length of the boundary triangles.
fn median_surface_edge(mesh: &TetMesh) -> f64 {
    let mut l: Vec<f64> = mesh
        .faces
        .iter()
        .flat_map(|f| {
            let p = f.map(|n| mesh.nodes[n as usize]);
            [(0, 1), (1, 2), (0, 2)].map(|(i, j)| norm(sub(p[j], p[i])))
        })
        .collect();
    if l.is_empty() {
        return 0.0;
    }
    let m = l.len() / 2;
    *l.select_nth_unstable_by(m, |a, b| a.total_cmp(b)).1
}

/// Every boundary edge in exactly two boundary triangles (closed, manifold surface).
fn closed_manifold(faces: &[[u32; 3]]) -> bool {
    let mut count: HashMap<(u32, u32), u32> = HashMap::with_capacity(faces.len() * 3 / 2);
    for f in faces {
        for (a, b) in [(f[0], f[1]), (f[1], f[2]), (f[0], f[2])] {
            *count.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    count.values().all(|&c| c == 2)
}

/// Outcome of [`remove_boundary_slivers`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Slivers {
    /// Flat surface tetrahedra removed.
    pub removed: usize,
    /// Flat surface tetrahedra kept, because removing them would open the surface or leave an orphan node.
    pub kept: usize,
}

/// Removes, one at a time (flattest first), the tetrahedra whose four nodes are on the surface and whose
/// smallest height is below `rel` times the median surface edge. Each is removed only if the surface stays a
/// closed manifold and no node becomes orphan once it is gone (with those already removed); the others are
/// kept and counted. The boundary is recomputed. Nodes are never removed.
pub fn remove_boundary_slivers(mesh: &mut TetMesh, rel: f64) -> Slivers {
    let mut on_surface = vec![false; mesh.n_nodes()];
    for &n in mesh.faces.iter().flatten() {
        on_surface[n as usize] = true;
    }
    let limit = rel * median_surface_edge(mesh);
    let mut flat: Vec<(f64, usize)> = (0..mesh.n_tets())
        .filter(|&i| mesh.tets[i].iter().all(|&n| on_surface[n as usize]))
        .map(|i| (min_height(mesh, i), i))
        .filter(|&(h, _)| h < limit)
        .collect();
    if flat.is_empty() {
        return Slivers::default();
    }
    flat.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut gone = vec![false; mesh.n_tets()];
    let mut report = Slivers::default();
    let mut faces = mesh.faces.clone();
    for &(_, i) in &flat {
        gone[i] = true;
        let candidate = TetMesh {
            nodes: mesh.nodes.clone(),
            tets: mesh
                .tets
                .iter()
                .zip(&gone)
                .filter(|(_, &g)| !g)
                .map(|(t, _)| *t)
                .collect(),
            faces: Vec::new(),
        };
        let mut used = vec![false; mesh.n_nodes()];
        for &n in candidate.tets.iter().flatten() {
            used[n as usize] = true;
        }
        let f = extract_boundary(&candidate);
        if used.iter().all(|&u| u) && closed_manifold(&f) {
            report.removed += 1;
            faces = f;
        } else {
            gone[i] = false;
            report.kept += 1;
        }
    }
    if report.removed > 0 {
        mesh.tets = mesh
            .tets
            .iter()
            .zip(&gone)
            .filter(|(_, &g)| !g)
            .map(|(t, _)| *t)
            .collect();
        mesh.faces = faces;
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate::voxel_ball;

    /// Two tetrahedra under a square (a, b, c, d) with apex e, plus the flat tetrahedron (a, b, c, d) on top
    /// (d lifted by `h`): all five nodes are on the surface, only the top one is flat.
    fn pyramid_with_sliver(h: f64) -> TetMesh {
        let mut m = TetMesh {
            nodes: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, h],
                [0.5, 0.5, -1.0],
            ],
            tets: vec![[0, 1, 2, 4], [0, 2, 3, 4], [0, 1, 2, 3]],
            faces: Vec::new(),
        };
        m.fix_tet_orientation();
        m.validate().unwrap();
        m.faces = extract_boundary(&m);
        m
    }

    #[test]
    fn mesh_without_slivers_is_unchanged() {
        let mut m = voxel_ball(4, 10.0);
        let (t, f) = (m.tets.clone(), m.faces.clone());
        assert_eq!(
            remove_boundary_slivers(&mut m, DEFAULT_SLIVER_HEIGHT),
            Slivers::default()
        );
        assert_eq!(m.tets, t);
        assert_eq!(m.faces, f);
    }

    #[test]
    fn min_height_of_a_right_tetrahedron() {
        let m = TetMesh {
            nodes: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            tets: vec![[0, 1, 2, 3]],
            faces: Vec::new(),
        };
        // volume 1/6, largest face the oblique one (area sqrt(3)/2): height 1/sqrt(3)
        assert!((min_height(&m, 0) - 1.0 / 3f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn closed_manifold_detects_an_open_surface() {
        let tet = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]];
        assert!(closed_manifold(&tet));
        assert!(!closed_manifold(&tet[..3]));
    }

    #[test]
    fn flat_surface_tetrahedron_is_removed() {
        let mut m = pyramid_with_sliver(1e-6);
        assert_eq!(m.n_faces(), 6);
        assert_eq!(
            remove_boundary_slivers(&mut m, DEFAULT_SLIVER_HEIGHT),
            Slivers { removed: 1, kept: 0 }
        );
        assert_eq!(m.n_tets(), 2);
        assert!(closed_manifold(&m.faces));
        assert_eq!(m.n_faces(), 6);
        assert!((0..m.n_tets()).all(|i| min_height(&m, i) > 0.1));
    }

    #[test]
    fn thick_surface_tetrahedron_is_kept() {
        let mut m = pyramid_with_sliver(0.3);
        assert_eq!(
            remove_boundary_slivers(&mut m, DEFAULT_SLIVER_HEIGHT),
            Slivers::default()
        );
        assert_eq!(m.n_tets(), 3);
    }

    #[test]
    fn sliver_that_would_open_the_surface_is_kept() {
        // A lone flat tetrahedron: removing it would leave its four nodes orphan.
        let mut m = TetMesh {
            nodes: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 1e-6]],
            tets: vec![[0, 1, 2, 3]],
            faces: Vec::new(),
        };
        m.fix_tet_orientation();
        m.faces = extract_boundary(&m);
        assert_eq!(
            remove_boundary_slivers(&mut m, DEFAULT_SLIVER_HEIGHT),
            Slivers { removed: 0, kept: 1 }
        );
        assert_eq!(m.n_tets(), 1);
    }
}
