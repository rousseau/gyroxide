//! Unit tests of the reference tensor implementation, in f64 on the CPU.

use burn::tensor::{Device, FloatDType};
use gyroxide_mesh::{generate::voxel_ball, topology::extract_boundary, TetMesh};
use gyroxide_model::{GrowthMask, Preset};
use gyroxide_sim::algebra::{floats, to_f64, M3, T1, V3};
use gyroxide_sim::elastic::{self, sym_eigen};
use gyroxide_sim::trace::NoTrace;
use gyroxide_sim::Simulation;

/// NdArray device in f64 (the arithmetic of `NdArray<f64>` before Burn 0.22). The precision is set
/// once, before the first tensor: it is global to the device and the tests run in parallel.
#[allow(deprecated)] // burn-ndarray is deprecated since Burn 0.22 (Device::flex() replaces it)
fn device() -> Device {
    static F64: std::sync::Once = std::sync::Once::new();
    let mut device = Device::ndarray();
    F64.call_once(|| device.configure(FloatDType::F64).expect("NdArray in f64"));
    device
}

fn rng(seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed;
    move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
}

fn single_tet() -> TetMesh {
    let mut m = TetMesh {
        nodes: vec![[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.01]],
        tets: vec![[0, 1, 2, 3]],
        faces: vec![],
    };
    m.faces = extract_boundary(&m);
    m
}

fn params_no_contact() -> gyroxide_model::Params {
    let mut p = Preset::Tallinen2016.params();
    p.growth_mask = GrowthMask::Uniform;
    p.contact.enabled = false;
    p.contact.midplane = None;
    p
}

fn max_abs(rows: &[[f64; 3]]) -> f64 {
    rows.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()))
}

#[test]
fn undeformed_mesh_has_zero_force() {
    let mesh = voxel_ball(5, 1.0);
    let sim = Simulation::new(mesh, params_no_contact(), device()).unwrap();
    let g = floats(&vec![0.0; sim.mesh.n_tets()], &device());
    let out = elastic::forces(sim.precomputed(), &sim.params.material, &sim.x, &g, 0.05, true);
    let f = out.force.to_rows();
    assert!(max_abs(&f) < 1e-12, "max |f| = {}", max_abs(&f));
    let (ue, ninv) = out.energy.unwrap();
    assert!(to_f64(ue)[0].abs() < 1e-14);
    assert_eq!(to_f64(ninv)[0], 0.0);
}

#[test]
fn free_growth_is_stress_free() {
    // One tetrahedron: every vertex has the same growth normal, so placing
    // the nodes at G X must cancel the force exactly (F = I, J = Ja = 1).
    let mesh = single_tet();
    let sim = Simulation::new(mesh.clone(), params_no_contact(), device()).unwrap();
    let n = sim.precomputed().growth_normal.to_rows()[0];
    let s = 0.7;
    let grown: Vec<[f64; 3]> = mesh
        .nodes
        .iter()
        .map(|x| {
            let d = n[0] * x[0] + n[1] * x[1] + n[2] * x[2];
            std::array::from_fn(|k| x[k] + s * (x[k] - n[k] * d))
        })
        .collect();
    let x = V3::from_rows(&grown, &device());
    let g = floats(&[s], &device());
    let out = elastic::forces(sim.precomputed(), &sim.params.material, &x, &g, 0.05, false);
    assert!(max_abs(&out.force.to_rows()) < 1e-12);
    // ... while the same growth without deformation pushes outwards.
    let out0 = elastic::forces(sim.precomputed(), &sim.params.material, &sim.x, &g, 0.05, false);
    assert!(max_abs(&out0.force.to_rows()) > 1e-6);
}

#[test]
fn inverted_tet_has_finite_restoring_force() {
    let mesh = single_tet();
    let sim = Simulation::new(mesh.clone(), params_no_contact(), device()).unwrap();
    let mut x = mesh.nodes.clone();
    x[3][2] = -0.005; // apex pushed through the opposite face
    let xv = V3::from_rows(&x, &device());
    let g = floats(&[0.0], &device());
    let out = elastic::forces(sim.precomputed(), &sim.params.material, &xv, &g, 0.05, true);
    let f = out.force.to_rows();
    assert!(f.iter().flatten().all(|v| v.is_finite()));
    assert!(f[3][2] > 0.0, "apex force should point back up, got {:?}", f[3]);
    assert_eq!(to_f64(out.energy.unwrap().1)[0], 1.0);
    // Forces are internal: they sum to zero.
    let sum: [f64; 3] = std::array::from_fn(|k| f.iter().map(|r| r[k]).sum());
    assert!(max_abs(&[sum]) < 1e-12);
}

#[test]
fn symmetric_eigen_decomposition() {
    let mut r = rng(7);
    let n = 200;
    let mut rows = vec![[[0.0; 3]; 3]; n];
    for (i, m) in rows.iter_mut().enumerate() {
        let g: [[f64; 3]; 3] = std::array::from_fn(|_| std::array::from_fn(|_| r()));
        for a in 0..3 {
            for b in 0..3 {
                m[a][b] = (0..3).map(|k| g[k][a] * g[k][b]).sum();
            }
        }
        if i % 10 == 0 {
            // Degenerate cases: multiples of identity and double eigenvalues.
            *m = [
                [2.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [0.0, 0.0, if i % 20 == 0 { 2.0 } else { 0.5 }],
            ];
        }
    }
    let comp = |a: usize, b: usize| floats(&rows.iter().map(|m| m[a][b]).collect::<Vec<_>>(), &device());
    let c = M3 {
        m: std::array::from_fn(|a| std::array::from_fn(|b| comp(a, b))),
    };
    let e = sym_eigen(&c);
    let vals: Vec<Vec<f64>> = e.values.iter().map(|v| to_f64(v.clone())).collect();
    let cols: Vec<Vec<[f64; 3]>> = (0..3).map(|k| e.vectors.col(k).to_rows()).collect();
    let lmin = to_f64(e.lambda_min.clone());
    for i in 0..n {
        assert!(
            vals[0][i] <= vals[1][i] + 1e-12 && vals[1][i] <= vals[2][i] + 1e-12,
            "not sorted at {i}"
        );
        assert!((lmin[i] - vals[0][i]).abs() < 1e-9 * (1.0 + vals[2][i]));
        for k in 0..3 {
            let v = cols[k][i];
            let cv: [f64; 3] = std::array::from_fn(|a| (0..3).map(|b| rows[i][a][b] * v[b]).sum());
            let res = (0..3).map(|a| (cv[a] - vals[k][i] * v[a]).powi(2)).sum::<f64>().sqrt();
            assert!(res < 1e-9 * (1.0 + vals[2][i]), "residual {res} at {i},{k}");
            assert!(((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) - 1.0).abs() < 1e-12);
        }
    }
}

#[test]
fn branches_agree_at_the_stretch_floor() {
    // At l1 = eps the diagonalised branch is the first-order expansion of the
    // regular one around that point: both must give the same P.
    let mesh = single_tet();
    let p = params_no_contact();
    let sim = Simulation::new(mesh.clone(), p.clone(), device()).unwrap();
    let eps = p.material.eps;
    // F = R diag(eps, 1.1, 0.9) with a rotation R about (1,1,1).
    let (c, s) = (0.6f64.cos(), 0.6f64.sin());
    let k = [1.0 / 3f64.sqrt(); 3];
    let r: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let kron = if i == j { 1.0 } else { 0.0 };
            let cross = [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]];
            c * kron + s * cross[i][j] + (1.0 - c) * k[i] * k[j]
        })
    });
    let d = [eps, 1.1, 0.9];
    let f: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| r[i][j] * d[j]));
    let x: Vec<[f64; 3]> = mesh
        .nodes
        .iter()
        .map(|x0| std::array::from_fn(|i| (0..3).map(|j| f[i][j] * x0[j]).sum()))
        .collect();
    let xv = V3::from_rows(&x, &device());
    let g = floats(&[0.0], &device());
    // Just above and just below the floor: forces must be continuous.
    let out = elastic::forces(sim.precomputed(), &p.material, &xv, &g, 0.05, false)
        .force
        .to_rows();
    let mut x2 = x.clone();
    let shrink = 1.0 - 1e-7;
    for p in x2.iter_mut() {
        // scale along R e_x by (1 - 1e-7): crosses lambda_min = eps^2
        let ax: [f64; 3] = std::array::from_fn(|i| r[i][0]);
        let dd = p[0] * ax[0] + p[1] * ax[1] + p[2] * ax[2];
        for i in 0..3 {
            p[i] -= (1.0 - shrink) * dd * ax[i];
        }
    }
    let x2v = V3::from_rows(&x2, &device());
    let out2 = elastic::forces(sim.precomputed(), &p.material, &x2v, &g, 0.05, false)
        .force
        .to_rows();
    let scale = max_abs(&out);
    let diff = out
        .iter()
        .zip(&out2)
        .map(|(a, b)| max_abs(&[[a[0] - b[0], a[1] - b[1], a[2] - b[2]]]))
        .fold(0.0, f64::max);
    assert!(diff < 1e-4 * scale, "jump {diff} vs scale {scale}");
}

#[test]
fn contact_closest_point_matches_scalar() {
    use gyroxide_sim::contact::closest_point_triangle;
    // Indirectly through penalty forces: compare against a CPU evaluation.
    let mut r = rng(3);
    let a = 0.01;
    let mesh = voxel_ball(4, 1.0);
    let x: Vec<[f64; 3]> = mesh
        .nodes
        .iter()
        .map(|p| std::array::from_fn(|k| p[k] + 0.01 * r()))
        .collect();
    let surf: Vec<u32> = gyroxide_mesh::topology::Surface::new(&mesh).nodes;
    let pairs = gyroxide_sim::contact::build_pairs(&mesh, &surf, &x, 1.0, 10.0);
    assert!(!pairs.is_empty());
    let gr = vec![1.0; mesh.n_nodes()];
    let dev = device();
    let gp = gyroxide_sim::contact::upload_pairs(&mesh, &gr, &pairs, &dev).unwrap();
    let hc = 0.3; // large skin so that most pairs are active
    let kc = 50.0;
    let got = gyroxide_sim::contact::penalty_forces(&gp, &V3::from_rows(&x, &dev), mesh.n_nodes(), hc, kc, a).to_rows();
    let mut want = vec![[0.0; 3]; mesh.n_nodes()];
    for &(pt, tri) in &pairs {
        let f = mesh.faces[tri as usize];
        let p = x[pt as usize];
        let (q, uvw) = closest_point_triangle(p, x[f[0] as usize], x[f[1] as usize], x[f[2] as usize]);
        let cc = gyroxide_mesh::sub(q, p);
        let rc = gyroxide_mesh::norm(cc);
        if rc >= hc {
            continue;
        }
        let nt = gyroxide_mesh::normalize(gyroxide_mesh::cross(
            gyroxide_mesh::sub(x[f[1] as usize], x[f[0] as usize]),
            gyroxide_mesh::sub(x[f[2] as usize], x[f[0] as usize]),
        ));
        let mut fnv = gyroxide_mesh::scale(gyroxide_mesh::normalize(cc), (rc - hc) / hc * kc * a * a);
        let d = gyroxide_mesh::dot(fnv, nt);
        if d < 0.0 {
            fnv = gyroxide_mesh::sub(fnv, gyroxide_mesh::scale(nt, 2.0 * d));
        }
        for k in 0..3 {
            for (j, &n) in f.iter().enumerate() {
                want[n as usize][k] -= fnv[k] * uvw[j];
            }
            want[pt as usize][k] += fnv[k];
        }
    }
    let diff = got
        .iter()
        .zip(&want)
        .map(|(g, w)| max_abs(&[[g[0] - w[0], g[1] - w[1], g[2] - w[2]]]))
        .fold(0.0, f64::max);
    assert!(diff < 1e-12 * (1.0 + max_abs(&want)), "diff {diff}");
}

#[test]
fn growing_ball_smoke_run() {
    let mesh = voxel_ball(6, 1.0);
    let mut p = Preset::BrainGrowth.params();
    p.growth_mask = GrowthMask::Uniform;
    p.dynamics.mesh_spacing = 2.0 / 6.0; // coarse mesh: a sets dt and the contact skins
    let mut sim = Simulation::new(mesh, p, device()).unwrap();
    sim.run(Some(200), &mut NoTrace).unwrap();
    let snap = sim.step_recorded();
    let x = &snap.x;
    assert!(x.iter().flatten().all(|v| v.is_finite()));
    assert!(snap.diagnostics.elastic > 0.0);
    assert!(sim.n_rebuilds >= 1);
}

#[test]
fn force_tangent_matches_finite_differences() {
    // Tallinen's nodal-averaged pressure, then with the element-J stabilisation.
    for beta in [0.0, 0.3] {
        force_tangent_case(beta);
    }
}

fn force_tangent_case(beta: f64) {
    let mesh = voxel_ball(5, 1.0);
    let mut params = params_no_contact();
    params.material.wm_growth = 0.3;
    params.material.vol_stab = beta;
    let sim = Simulation::new(mesh, params, device()).unwrap();
    let mut r = rng(7);
    let x0 = sim.x.to_rows();
    let x: Vec<[f64; 3]> = x0.iter().map(|p| [0, 1, 2].map(|d| p[d] + 0.01 * r())).collect();
    let v: Vec<[f64; 3]> = x0.iter().map(|_| [r(), r(), r()]).collect();
    let g: Vec<f64> = (0..sim.mesh.n_tets()).map(|_| 0.15 + 0.15 * r()).collect();
    let (pre, mat) = (sim.precomputed(), &sim.params.material);
    let gt = floats(&g, &device());
    let th = elastic::Thickness::Uniform(0.05);
    let nt = sim.mesh.n_tets();
    let comp =
        |d: f64, r: &mut dyn FnMut() -> f64| floats(&(0..nt).map(|_| d + 0.1 * r()).collect::<Vec<_>>(), &device());
    let (xx, yy, zz) = (comp(1.3, &mut r), comp(1.2, &mut r), comp(1.4, &mut r));
    let (xy, xz, yz) = (comp(0.0, &mut r), comp(0.0, &mut r), comp(0.0, &mut r));
    let core = M3 {
        m: [[xx, xy.clone(), xz.clone()], [xy, yy, yz.clone()], [xz, yz, zz]],
    };
    let rad = comp(-0.2, &mut r);
    let f = |y: &[[f64; 3]]| {
        elastic::forces_regular(
            pre,
            mat,
            &V3::from_rows(y, &device()),
            &gt,
            &th,
            Some(&core),
            Some(&rad),
        )
        .to_rows()
    };
    let eps = 1e-6;
    let shift = |s: f64| -> Vec<[f64; 3]> {
        x.iter()
            .zip(&v)
            .map(|(a, b)| [0, 1, 2].map(|d| a[d] + s * b[d]))
            .collect()
    };
    let (fp, fm) = (f(&shift(eps)), f(&shift(-eps)));
    let fd: Vec<[f64; 3]> = fp
        .iter()
        .zip(&fm)
        .map(|(a, b)| [0, 1, 2].map(|d| (a[d] - b[d]) / (2.0 * eps)))
        .collect();
    let an = elastic::force_tangent(
        pre,
        mat,
        &V3::from_rows(&x, &device()),
        &V3::from_rows(&v, &device()),
        &gt,
        &th,
        Some(&core),
        Some(&rad),
    )
    .to_rows();
    let err = an
        .iter()
        .zip(&fd)
        .flat_map(|(a, b)| (0..3).map(move |d| (a[d] - b[d]).abs()))
        .fold(0.0f64, f64::max);
    assert!(
        err < 1e-6 * max_abs(&fd),
        "beta {beta}: max error {err:.3e}, max |fd| {:.3e}",
        max_abs(&fd)
    );
}

#[test]
fn core_growth_is_stress_free() {
    // G = I + s (I - n n^T) + (1 - g_m) b I: nodes placed at G X carry no force.
    let mesh = single_tet();
    let mut params = params_no_contact();
    params.material.wm_growth = 0.4;
    let sim = Simulation::new(mesh.clone(), params, device()).unwrap();
    let n = sim.precomputed().growth_normal.to_rows()[0];
    let (s, h) = (0.3, 0.0004);
    let g = floats(&[s], &device());
    let mat = &sim.params.material;
    let gm = to_f64(elastic::forces(sim.precomputed(), mat, &sim.x, &g, h, false).gm)[0];
    assert!(gm > 0.0 && gm < 1.0, "g_m = {gm}");
    let b = (1.0 - gm) * mat.wm_growth;
    let grown: Vec<[f64; 3]> = mesh
        .nodes
        .iter()
        .map(|x| {
            let d = n[0] * x[0] + n[1] * x[1] + n[2] * x[2];
            std::array::from_fn(|k| x[k] + s * (x[k] - n[k] * d) + b * x[k])
        })
        .collect();
    let x = V3::from_rows(&grown, &device());
    let out = elastic::forces(sim.precomputed(), mat, &x, &g, h, false);
    assert!(max_abs(&out.force.to_rows()) < 1e-12, "{:?}", out.force.to_rows());
}

#[test]
fn thickening_is_stress_free() {
    // G = I + s (I - n n^T) + g_m c n n^T: nodes placed at G X carry no force.
    let mesh = single_tet();
    let sim = Simulation::new(mesh.clone(), params_no_contact(), device()).unwrap();
    let n = sim.precomputed().growth_normal.to_rows()[0];
    let (s, c, h) = (0.3, -0.25, 0.05);
    let g = floats(&[s], &device());
    let mat = &sim.params.material;
    let th = elastic::Thickness::Uniform(h);
    let gm = to_f64(elastic::forces(sim.precomputed(), mat, &sim.x, &g, h, false).gm)[0];
    let grown: Vec<[f64; 3]> = mesh
        .nodes
        .iter()
        .map(|x| {
            let d = n[0] * x[0] + n[1] * x[1] + n[2] * x[2];
            std::array::from_fn(|k| x[k] + s * (x[k] - n[k] * d) + gm * c * n[k] * d)
        })
        .collect();
    let x = V3::from_rows(&grown, &device());
    let rad = floats(&[c], &device());
    let out = elastic::forces_full(sim.precomputed(), mat, &x, &g, None, None, Some(&rad), &th, false);
    assert!(max_abs(&out.force.to_rows()) < 1e-12, "{:?}", out.force.to_rows());
}

#[test]
fn dirichlet_nodes_stay_fixed_and_decouple() {
    // Nodes of the lower half fixed (a sub-mesh cut): no force, no motion, identity rows of K.
    let mesh = voxel_ball(5, 1.0);
    let mut params = params_no_contact();
    params.dynamics.mesh_spacing = 2.0 / 5.0;
    let mut sim = Simulation::new(mesh, params, device()).unwrap();
    let x0 = sim.x.to_rows();
    let fixed: Vec<bool> = x0.iter().map(|p| p[2] < -0.3).collect();
    let mut r = rng(3);
    let g: Vec<f64> = (0..sim.mesh.n_tets()).map(|_| 0.2 + 0.1 * r()).collect();
    let x: Vec<[f64; 3]> = x0.iter().map(|p| [0, 1, 2].map(|d| p[d] + 0.01 * r())).collect();
    sim.set_dirichlet(Some((&fixed, &x)));
    sim.set_state(&x, &vec![[0.0; 3]; x.len()], &g);
    sim.set_fixed_growth(Some(&g));
    for _ in 0..20 {
        sim.step();
    }
    let xs = sim.positions();
    for (i, f) in fixed.iter().enumerate() {
        if *f {
            assert_eq!(xs[i], x[i], "fixed node {i} moved");
        }
    }
    let f = sim.total_force(&xs);
    assert!(fixed.iter().zip(&f).all(|(&m, r)| !m || r.iter().all(|v| *v == 0.0)));
    let v: Vec<[f64; 3]> = xs.iter().map(|_| [r(), r(), r()]).collect();
    let kv = sim.stiffness_product(&xs, &v);
    for (i, &m) in fixed.iter().enumerate() {
        if m {
            assert!(
                (0..3).all(|d| (kv[i][d] - v[i][d]).abs() < 1e-12),
                "row {i} is not the identity"
            );
        }
    }
    // Free rows: K v = -(F(x + e v_free) - F(x - e v_free)) / 2e.
    let vf: Vec<[f64; 3]> = v
        .iter()
        .zip(&fixed)
        .map(|(a, &m)| if m { [0.0; 3] } else { *a })
        .collect();
    let e = 1e-6;
    let sh = |s: f64| -> Vec<[f64; 3]> {
        xs.iter()
            .zip(&vf)
            .map(|(a, b)| [0, 1, 2].map(|d| a[d] + s * b[d]))
            .collect()
    };
    let (fp, fm) = (sim.total_force(&sh(e)), sim.total_force(&sh(-e)));
    let fd: Vec<[f64; 3]> = fp
        .iter()
        .zip(&fm)
        .map(|(a, b)| [0, 1, 2].map(|d| -(a[d] - b[d]) / (2.0 * e)))
        .collect();
    let err = kv
        .iter()
        .zip(&fd)
        .zip(&fixed)
        .filter(|(_, &m)| !m)
        .flat_map(|((a, b), _)| (0..3).map(move |d| (a[d] - b[d]).abs()))
        .fold(0.0f64, f64::max);
    assert!(
        err < 1e-5 * max_abs(&fd),
        "max error {err:.3e}, max |fd| {:.3e}",
        max_abs(&fd)
    );
}

/// Ball squeezed along a tilted axis to the stretch `q`, with a random perturbation: elements in both branches of
/// the law, some of them turned inside out.
fn crushed_ball(sim: &Simulation, q: f64, noise: f64, r: &mut dyn FnMut() -> f64) -> Vec<[f64; 3]> {
    let n = [0.36, 0.48, 0.8];
    sim.x
        .to_rows()
        .iter()
        .map(|p| {
            let d = n[0] * p[0] + n[1] * p[1] + n[2] * p[2];
            std::array::from_fn(|k| 1.1 * p[k] + (q - 1.1) * d * n[k] + noise * r())
        })
        .collect()
}

#[test]
fn force_tangent_is_exact_in_every_branch() {
    // The tangent must be that of the force the dynamics uses, crushed and inverted elements included. With the
    // regular formula everywhere, the error was 5 to 200 times the product itself.
    for (beta, k_inverted) in [(0.0, 0.0), (0.3, 2.0)] {
        for (q, noise) in [(0.12, 0.004), (0.08, 0.002), (0.05, 0.002), (0.05, 0.02), (0.02, 0.01)] {
            let mut params = params_no_contact();
            params.material.vol_stab = beta;
            params.material.k_inverted = k_inverted;
            let sim = Simulation::new(voxel_ball(5, 1.0), params, device()).unwrap();
            let (pre, mat) = (sim.precomputed(), &sim.params.material);
            let mut r = rng(11);
            let x = crushed_ball(&sim, q, noise, &mut r);
            let nt = sim.mesh.n_tets();
            let gt = floats(&(0..nt).map(|_| 0.05 + 0.05 * r()).collect::<Vec<_>>(), &device());
            let th = elastic::Thickness::Uniform(0.05);
            let v: Vec<[f64; 3]> = x.iter().map(|_| [r(), r(), r()]).collect();
            let w: Vec<[f64; 3]> = x.iter().map(|_| [r(), r(), r()]).collect();
            let rows = |y: &[[f64; 3]]| V3::from_rows(y, &device());
            let xs: [V3; 4] = std::array::from_fn(|k| rows(&x).select(&pre.tet_nodes[k]));
            let irregular = elastic::n_irregular_split(pre, mat, &xs, &gt, &th, None, None);
            let out = elastic::forces_with(pre, mat, &rows(&x), &gt, &th, true);
            let inverted = to_f64(out.energy.unwrap().1)[0];

            // Round-off of the force where l1 is close to -l2 dominates below 1e-6.
            let e = 1e-6;
            let f = |s: f64| {
                let y: Vec<[f64; 3]> = x
                    .iter()
                    .zip(&v)
                    .map(|(a, b)| [0, 1, 2].map(|d| a[d] + s * b[d]))
                    .collect();
                elastic::forces_with(pre, mat, &rows(&y), &gt, &th, false)
                    .force
                    .to_rows()
            };
            let fd: Vec<[f64; 3]> = f(e)
                .iter()
                .zip(&f(-e))
                .map(|(a, b)| [0, 1, 2].map(|d| (a[d] - b[d]) / (2.0 * e)))
                .collect();
            let tangent =
                |v: &[[f64; 3]]| elastic::force_tangent(pre, mat, &rows(&x), &rows(v), &gt, &th, None, None).to_rows();
            let (kv, kw) = (tangent(&v), tangent(&w));
            let err = kv
                .iter()
                .zip(&fd)
                .flat_map(|(a, b)| (0..3).map(move |d| (a[d] - b[d]).abs()))
                .fold(0.0f64, f64::max)
                / max_abs(&fd);
            let dot = |a: &[[f64; 3]], b: &[[f64; 3]]| -> f64 {
                a.iter()
                    .zip(b)
                    .map(|(p, q)| p[0] * q[0] + p[1] * q[1] + p[2] * q[2])
                    .sum()
            };
            let (wkv, vkw) = (dot(&w, &kv), dot(&v, &kw));
            let scale = (dot(&w, &w) * dot(&kv, &kv)).sqrt();
            println!(
                "beta {beta} q {q} noise {noise}: {irregular} irregular, {inverted} inverted of {nt}; error {err:.2e}, asymmetry {:.2e}",
                (wkv - vkw).abs() / scale
            );
            assert!(irregular > 0, "q {q}: every element is regular, the test shows nothing");
            assert!(
                err < 1e-5,
                "beta {beta}, q {q}, noise {noise}: relative error {err:.2e}"
            );
            assert!((wkv - vkw).abs() < 1e-10 * scale, "q {q}: K is not symmetric");
        }
    }
}

#[test]
fn growth_adjoint_matches_finite_differences_in_every_branch() {
    // d(lam . F)/d(growth, core, radial) for a crushed ball, against central differences of the force of the dynamics.
    for (beta, q, noise) in [(0.0, 0.7, 0.004), (0.0, 0.08, 0.002), (0.3, 0.02, 0.005)] {
        let mut params = params_no_contact();
        params.material.vol_stab = beta;
        params.material.k_inverted = 2.0;
        let sim = Simulation::new(voxel_ball(5, 1.0), params.clone(), device()).unwrap();
        let ad_device = device().autodiff();
        let ad = Simulation::new(sim.mesh.clone(), params, ad_device.clone()).unwrap();
        let mat = &sim.params.material;
        let mut r = rng(5);
        let x = crushed_ball(&sim, q, noise, &mut r);
        let lam: Vec<[f64; 3]> = x.iter().map(|_| [r(), r(), r()]).collect();
        let nt = sim.mesh.n_tets();
        let mut rand = |mean: f64, amp: f64| (0..nt).map(|_| mean + amp * r()).collect::<Vec<f64>>();
        // Growth, trace of the core growth, thickening; and one direction for each.
        let base = [rand(0.1, 0.05), rand(1.05, 0.02), rand(-0.1, 0.05)];
        let dir = [rand(0.0, 1.0), rand(0.0, 1.0), rand(0.0, 1.0)];
        let core = |t: &T1| {
            let zero = t.zeros_like();
            let e = |r: usize, c: usize| if r == c { t.clone() } else { zero.clone() };
            M3 {
                m: std::array::from_fn(|r| std::array::from_fn(|c| e(r, c))),
            }
        };
        let th = |d: &Device| elastic::Thickness::PerTet(floats(&vec![0.3; nt], d));

        let t: [T1; 3] = std::array::from_fn(|k| floats(&base[k], &ad_device).require_grad());
        let work = elastic::growth_adjoint(
            ad.precomputed(),
            mat,
            &V3::from_rows(&x, &ad_device),
            &V3::from_rows(&lam, &ad_device),
            &t[0],
            &th(&ad_device),
            Some(&core(&t[1])),
            Some(&t[2]),
        );
        let grads = work.backward();
        for k in 0..3 {
            let g = to_f64(t[k].grad(&grads).expect("gradient"));
            let adjoint: f64 = g.iter().zip(&dir[k]).map(|(a, b)| a * b).sum();
            let e = 1e-4;
            let value = |s: f64| -> f64 {
                let p: [T1; 3] = std::array::from_fn(|i| {
                    let step = if i == k { s } else { 0.0 };
                    let v: Vec<f64> = base[i].iter().zip(&dir[i]).map(|(a, b)| a + step * b).collect();
                    floats(&v, &device())
                });
                let f = elastic::forces_full(
                    sim.precomputed(),
                    mat,
                    &V3::from_rows(&x, &device()),
                    &p[0],
                    None,
                    Some(&core(&p[1])),
                    Some(&p[2]),
                    &th(&device()),
                    false,
                )
                .force
                .to_rows();
                f.iter()
                    .zip(&lam)
                    .map(|(a, b)| a[0] * b[0] + a[1] * b[1] + a[2] * b[2])
                    .sum()
            };
            let fd = (value(e) - value(-e)) / (2.0 * e);
            // Error relative to the size of the terms of the sum, which may cancel.
            let scale = g.iter().zip(&dir[k]).map(|(a, b)| (a * b).powi(2)).sum::<f64>().sqrt();
            let err = (adjoint - fd).abs() / scale;
            println!("beta {beta} q {q} input {k}: adjoint {adjoint:.8e}, finite difference {fd:.8e}, error {err:.1e}");
            assert!(err < 1e-5, "beta {beta}, q {q}, input {k}: {adjoint} against {fd}");
        }
    }
}
