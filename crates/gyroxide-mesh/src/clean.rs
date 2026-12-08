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
use crate::{cross, norm, sub, MeshError, TetMesh};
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

/// Removes the tetrahedra whose four nodes are on the surface and whose smallest height is below
/// `rel` times the median surface edge, then recomputes the boundary. Nodes are kept (none becomes
/// orphan: a removed tetrahedron only has surface nodes, which keep their surface triangles). Returns the
/// number of removed tetrahedra; the mesh is left unchanged, with an error, if the surface would stop
/// being a closed manifold.
pub fn remove_boundary_slivers(mesh: &mut TetMesh, rel: f64) -> Result<usize, MeshError> {
    let mut on_surface = vec![false; mesh.n_nodes()];
    for &n in mesh.faces.iter().flatten() {
        on_surface[n as usize] = true;
    }
    let limit = rel * median_surface_edge(mesh);
    let flat: Vec<bool> = (0..mesh.n_tets())
        .map(|i| mesh.tets[i].iter().all(|&n| on_surface[n as usize]) && min_height(mesh, i) < limit)
        .collect();
    let removed = flat.iter().filter(|&&f| f).count();
    if removed == 0 {
        return Ok(0);
    }
    let tets: Vec<[u32; 4]> = mesh
        .tets
        .iter()
        .zip(&flat)
        .filter(|(_, &f)| !f)
        .map(|(t, _)| *t)
        .collect();
    let candidate = TetMesh {
        nodes: mesh.nodes.clone(),
        tets,
        faces: Vec::new(),
    };
    let faces = extract_boundary(&candidate);
    if !closed_manifold(&faces) {
        return Err(MeshError::Invalid(format!(
            "removing {removed} flat surface tetrahedra would open the surface"
        )));
    }
    let mut used = vec![false; mesh.n_nodes()];
    for &n in candidate.tets.iter().flatten() {
        used[n as usize] = true;
    }
    if used.iter().any(|&u| !u) {
        return Err(MeshError::Invalid(format!(
            "removing {removed} flat surface tetrahedra would leave orphan nodes"
        )));
    }
    mesh.tets = candidate.tets;
    mesh.faces = faces;
    Ok(removed)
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
        assert_eq!(remove_boundary_slivers(&mut m, DEFAULT_SLIVER_HEIGHT).unwrap(), 0);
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
        assert_eq!(remove_boundary_slivers(&mut m, DEFAULT_SLIVER_HEIGHT).unwrap(), 1);
        assert_eq!(m.n_tets(), 2);
        assert!(closed_manifold(&m.faces));
        assert_eq!(m.n_faces(), 6);
        assert!((0..m.n_tets()).all(|i| min_height(&m, i) > 0.1));
    }

    #[test]
    fn thick_surface_tetrahedron_is_kept() {
        let mut m = pyramid_with_sliver(0.3);
        assert_eq!(remove_boundary_slivers(&mut m, DEFAULT_SLIVER_HEIGHT).unwrap(), 0);
        assert_eq!(m.n_tets(), 3);
    }
}
