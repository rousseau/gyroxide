//! Tetrahedral elasticity of Tallinen et al. (2016), reference tensor
//! implementation. Line-by-line port of the "Deformations" loop of
//! Brains.cpp, vectorised over tetrahedra.

use crate::algebra::{M3, T1, V3};
use crate::setup::Precomputed;
use burn::tensor::Tensor;
use gyroxide_model::Material;

/// Branches of the constitutive law evaluated by `forces_impl`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Branches {
    /// Regular (neo-Hookean) branch only, for reverse-mode differentiation away from inverted elements.
    Regular,
    /// Both branches, selected per element (the dynamics).
    All,
    /// Both branches, each evaluated on inputs replaced where it is not selected (identity for the regular
    /// branch, a fixed well-separated stretch for the inverted one), so that reverse mode gets no NaN from
    /// the unselected branch. Same values as `All`.
    AllSafe,
}

/// What one evaluation of the elastic forces produces.
pub struct ElasticOutput {
    /// Assembled nodal forces [N].
    pub force: V3,
    /// Grown reference nodal volumes Vn0 [N] (also the lumped masses / rho).
    pub vn0: T1,
    /// Deformed nodal volumes Vn [N].
    pub vn: T1,
    /// Cortical indicator g_m per tetrahedron [T].
    pub gm: T1,
    /// Elastic energy and number of inverted elements, when requested.
    pub energy: Option<(T1, T1)>,
    /// Cauchy stress of the regular branch and J = det F per tetrahedron, with the energy.
    pub stress: Option<(M3, T1)>,
}

/// `x^(2/3)` for `x >= 0`, computed as `exp(ln x * 2/3)` in the precision of the backend. `powf_scalar(2.0 / 3.0)`
/// rounds the exponent to f32 even on an f64 device (relative error 2e-8 on the exponent), which spoils the
/// patch test at 2e-10 on the stress. Same domain as `powf_scalar` (NaN for `x < 0`, 0 for `x = 0`).
fn pow23(x: T1) -> T1 {
    (x.log() * (2.0 / 3.0)).exp()
}

/// Sums per-vertex tetrahedral contributions into nodes through the ELL
/// incidence table (gather, deterministic, no atomics).
pub fn gather_nodes(pre: &Precomputed, per_vertex: [T1; 4]) -> T1 {
    let device = per_vertex[0].device();
    let mut parts: Vec<T1> = per_vertex.into();
    parts.push(T1::zeros([pre.ell_tet_pad], &device)); // padding slots, one per padding entry
    let flat = T1::cat(parts, 0).select(0, pre.ell_tet.clone());
    let n = pre.n_nodes;
    flat.reshape([n, pre.ell_tet_width]).sum_dim(1).reshape([n])
}

pub fn gather_v3(pre: &Precomputed, f: [V3; 4]) -> V3 {
    let [a, b, c, d] = f;
    V3::new(
        gather_nodes(pre, [a.x, b.x, c.x, d.x]),
        gather_nodes(pre, [a.y, b.y, c.y, d.y]),
        gather_nodes(pre, [a.z, b.z, c.z, d.z]),
    )
}

/// Nodal forces of the first Piola-Kirchhoff stress `p` on the grown reference
/// edges `ar`: P (N_a + N_b + N_c) / 6 per vertex, then gathered.
fn nodal_forces(pre: &Precomputed, ar: &M3, p: &M3) -> V3 {
    gather_v3(pre, local_forces(ar, p))
}

/// Per-vertex contributions P (N_a + N_b + N_c) / 6 of each tetrahedron, before gathering.
fn local_forces(ar: &M3, p: &M3) -> [V3; 4] {
    // Undeformed (grown) face normals.
    let (xr1, xr2, xr3) = (ar.col(0), ar.col(1), ar.col(2));
    let n1 = xr3.cross(&xr1);
    let n2 = xr2.cross(&xr3);
    let n3 = xr1.cross(&xr2);
    let n4 = xr2.sub(&xr3).cross(&xr1.sub(&xr3));
    let sixth = 1.0 / 6.0;
    [
        p.mul_vec(&n1.add(&n2).add(&n3)).mul_scalar(sixth),
        p.mul_vec(&n1.add(&n3).add(&n4)).mul_scalar(sixth),
        p.mul_vec(&n2.add(&n3).add(&n4)).mul_scalar(sixth),
        p.mul_vec(&n1.add(&n2).add(&n4)).mul_scalar(sixth),
    ]
}

/// Grown reference edges `ar` per tetrahedron (G A0) and the indicator g_m, as in [`forces_impl`] (no tensor growth).
fn grown_reference(
    pre: &Precomputed,
    mat: &Material,
    growth: &T1,
    thickness: &Thickness,
    core: Option<&M3>,
    radial: Option<&T1>,
) -> (M3, T1) {
    let device = growth.device();
    let d_over_h = match thickness {
        Thickness::Uniform(h) => pre.d_mean.clone() / *h,
        Thickness::PerTet(h) => pre.d_mean.clone() / h.clone(),
    };
    let gm = pre.gr_mean.clone() / ((d_over_h - 1.0) * 10.0).exp().add_scalar(1.0);
    let n = &pre.growth_normal;
    let nn = M3::from_cols(&n.mul(&n.x), &n.mul(&n.y), &n.mul(&n.z));
    let eye = M3::identity(pre.n_tets, &device);
    let mut g = eye.add(&eye.sub(&nn).mul_s(growth));
    if mat.wm_growth != 0.0 {
        g = g.add(&eye.mul_s(&((-gm.clone()).add_scalar(1.0) * mat.wm_growth)));
    }
    if let Some(u) = core {
        g = g.add(&u.sub(&eye).mul_s(&(-gm.clone()).add_scalar(1.0)));
    }
    if let Some(c) = radial {
        g = g.add(&nn.mul_s(&(gm.clone() * c.clone())));
    }
    (g.matmul(&pre.ar0), gm)
}

/// Quarter volumes (grown reference q0, deformed q) of each tetrahedron from its vertex positions `xs`, the
/// inputs of the nodal volumes Vn0 and Vn. Per-tetrahedron only (no gather): see [`tet_forces_split`].
pub fn tet_volumes_split(
    pre: &Precomputed,
    mat: &Material,
    xs: &[V3; 4],
    growth: &T1,
    thickness: &Thickness,
    core: Option<&M3>,
    radial: Option<&T1>,
) -> (T1, T1) {
    let (ar, _) = grown_reference(pre, mat, growth, thickness, core, radial);
    let a = M3::from_cols(&xs[1].sub(&xs[0]), &xs[2].sub(&xs[0]), &xs[3].sub(&xs[0]));
    (ar.det() / 24.0, a.det() / 24.0)
}

/// Number of tetrahedra outside the regular branch (smallest stretch below eps, or J <= 0) for vertex positions `xs`.
pub fn n_irregular_split(
    pre: &Precomputed,
    mat: &Material,
    xs: &[V3; 4],
    growth: &T1,
    thickness: &Thickness,
    core: Option<&M3>,
    radial: Option<&T1>,
) -> usize {
    let (ar, _) = grown_reference(pre, mat, growth, thickness, core, radial);
    let a = M3::from_cols(&xs[1].sub(&xs[0]), &xs[2].sub(&xs[0]), &xs[3].sub(&xs[0]));
    let f = a.matmul(&ar.inverse());
    let j = f.det();
    let eig = sym_eigen(&f.transpose().matmul(&f));
    let regular = eig
        .lambda_min
        .greater_equal_elem(mat.eps * mat.eps)
        .bool_and(j.greater_elem(0.0));
    crate::algebra::scalar(regular.bool_not().float().sum()) as usize
}

/// 1 pour les tétraèdres dans la branche régulière, 0 pour les autres (même critère que [`n_irregular_split`]).
pub fn regular_mask_split(
    pre: &Precomputed,
    mat: &Material,
    xs: &[V3; 4],
    growth: &T1,
    thickness: &Thickness,
    core: Option<&M3>,
    radial: Option<&T1>,
) -> T1 {
    let (ar, _) = grown_reference(pre, mat, growth, thickness, core, radial);
    let a = M3::from_cols(&xs[1].sub(&xs[0]), &xs[2].sub(&xs[0]), &xs[3].sub(&xs[0]));
    let f = a.matmul(&ar.inverse());
    let j = f.det();
    let eig = sym_eigen(&f.transpose().matmul(&f));
    eig.lambda_min
        .greater_equal_elem(mat.eps * mat.eps)
        .bool_and(j.greater_elem(0.0))
        .float()
}

/// Per-vertex force contributions of each tetrahedron (before gathering into nodes) from its vertex positions `xs`
/// and its nodal-averaged volume ratio `ja` (mean of Vn/Vn0 over its 4 nodes), with the same law as
/// [`forces_regular_out`] (every branch, the unselected one on safe inputs). Without any select or gather, its
/// reverse-mode derivative needs no scatter: on Metal, the float atomics of a scatter-add are emulated and made a
/// backward pass 200 times slower than the forward one (examples/adjoint_dyn.rs chains the gathers by hand).
#[allow(clippy::too_many_arguments)]
pub fn tet_forces_split(
    pre: &Precomputed,
    mat: &Material,
    xs: &[V3; 4],
    growth: &T1,
    thickness: &Thickness,
    core: Option<&M3>,
    radial: Option<&T1>,
    ja: &T1,
    inverted: bool,
) -> [V3; 4] {
    let (ar, gm) = grown_reference(pre, mat, growth, thickness, core, radial);
    let mu = (gm * (mat.mu_gray - mat.mu_white)).add_scalar(mat.mu_white);
    let eye = M3::identity(pre.n_tets, &growth.device());
    let a = M3::from_cols(&xs[1].sub(&xs[0]), &xs[2].sub(&xs[0]), &xs[3].sub(&xs[0]));
    let f = a.matmul(&ar.inverse());
    let j = f.det();
    let beta = mat.vol_stab;
    if !inverted {
        // Regular branch only (the caller checked that no element leaves it).
        let b = f.matmul(&f.transpose());
        let kja = (ja.clone() - 1.0) * (mat.bulk * (1.0 - beta)) + (j.clone() - 1.0) * (mat.bulk * beta);
        let coef = mu / (j.clone() * pow23(j));
        let sig = b.sub(&eye.mul_s(&(b.trace() / 3.0))).mul_s(&coef).add(&eye.mul_s(&kja));
        return local_forces(&ar, &sig.matmul(&f.adjugate().transpose()));
    }
    let c = f.transpose().matmul(&f);
    let eig = sym_eigen(&c);
    let regular = eig
        .lambda_min
        .clone()
        .greater_equal_elem(mat.eps * mat.eps)
        .bool_and(j.greater_elem(0.0));
    let irr = regular.clone().bool_not();
    let f_r = f.where_(&irr, &eye);
    let j_r = f_r.det();
    let b_r = f_r.matmul(&f_r.transpose());
    let tr_r = b_r.trace();
    let kja_r = (ja.clone() - 1.0) * (mat.bulk * (1.0 - beta)) + (j_r.clone() - 1.0) * (mat.bulk * beta);
    let coef_r = mu.clone() / (j_r.clone() * pow23(j_r));
    let sig_r = b_r
        .sub(&eye.mul_s(&(tr_r / 3.0)))
        .mul_s(&coef_r)
        .add(&eye.mul_s(&kja_r));
    let p_reg_r = sig_r.matmul(&f_r.adjugate().transpose());
    let mut dsafe = eye.clone();
    dsafe.m[0][0] = eye.m[0][0].clone() * 0.7;
    dsafe.m[2][2] = eye.m[2][2].clone() * 1.3;
    let f_i = f.where_(&regular, &dsafe);
    let j_i = f_i.det();
    let kja_i = (ja.clone() - 1.0) * (mat.bulk * (1.0 - beta)) + (j_i.clone() - 1.0) * (mat.bulk * beta);
    let eig_i = sym_eigen(&f_i.transpose().matmul(&f_i));
    let (p_inv_i, _, _) = inverted_branch(&f_i, &j_i, &eig_i, &mu, &kja_i, mat);
    local_forces(&ar, &p_inv_i.where_(&regular, &p_reg_r))
}

/// Thickness H of the growing layer: one value, or one per tetrahedron.
#[allow(clippy::large_enum_variant)] // a Burn 0.22 tensor is a 256-byte handle; one value per simulation
pub enum Thickness {
    Uniform(f64),
    PerTet(T1),
}

/// Elastic forces for positions `x`, given the growth stretch `growth_prev`
/// (= g_m a_t of the previous step, as in the C code where G is updated at
/// the end of the loop and used at the next step) and thickness `h`.
pub fn forces(
    pre: &Precomputed,
    mat: &Material,
    x: &V3,
    growth_prev: &T1,
    thickness: f64,
    with_energy: bool,
) -> ElasticOutput {
    forces_with(pre, mat, x, growth_prev, &Thickness::Uniform(thickness), with_energy)
}

/// [`forces`] with a uniform or per-tetrahedron thickness.
pub fn forces_with(
    pre: &Precomputed,
    mat: &Material,
    x: &V3,
    growth_prev: &T1,
    thickness: &Thickness,
    with_energy: bool,
) -> ElasticOutput {
    forces_impl(
        pre,
        mat,
        x,
        growth_prev,
        None,
        None,
        None,
        thickness,
        with_energy,
        Branches::All,
    )
}

/// [`forces_with`] with an anisotropic growth tensor T per tetrahedron:
/// G = I + g T, with `g` (= g_m of the previous step) in `growth_prev`.
pub fn forces_tensor(
    pre: &Precomputed,
    mat: &Material,
    x: &V3,
    growth_prev: &T1,
    tensor: &M3,
    thickness: &Thickness,
    with_energy: bool,
) -> ElasticOutput {
    forces_impl(
        pre,
        mat,
        x,
        growth_prev,
        Some(tensor),
        None,
        None,
        thickness,
        with_energy,
        Branches::All,
    )
}

/// Nodal forces from the regular (neo-Hookean) branch only, for every
/// tetrahedron. Equal to [`forces_with`] when no element is inverted or below
/// the stretch floor; meant for reverse-mode differentiation, where the
/// unselected inverted branch would otherwise propagate NaN (0 * NaN).
pub fn forces_regular(
    pre: &Precomputed,
    mat: &Material,
    x: &V3,
    growth: &T1,
    thickness: &Thickness,
    core: Option<&M3>,
    radial: Option<&T1>,
) -> V3 {
    forces_impl(
        pre,
        mat,
        x,
        growth,
        None,
        core,
        radial,
        thickness,
        false,
        Branches::Regular,
    )
    .force
}

/// Forces like [`forces_regular`] (`regular_only`) or with every branch, with the whole output: the grown reference nodal volumes `vn0`
/// (lumped masses / rho) are needed to differentiate one step of the dynamics (examples/adjoint_dyn.rs).
#[allow(clippy::too_many_arguments)]
pub fn forces_regular_out(
    pre: &Precomputed,
    mat: &Material,
    x: &V3,
    growth: &T1,
    thickness: &Thickness,
    core: Option<&M3>,
    radial: Option<&T1>,
    regular_only: bool,
) -> ElasticOutput {
    forces_impl(
        pre,
        mat,
        x,
        growth,
        None,
        core,
        radial,
        thickness,
        false,
        if regular_only {
            Branches::Regular
        } else {
            Branches::AllSafe
        },
    )
}

/// Elastic forces with every growth term: tangential growth (scalar `growth_prev` along
/// I - n n^T, or the anisotropic `tensor`), thickening c of the cortex and the growth tensor
/// U of the core, G = I + g_m a (I - n n^T) + g_m c n n^T + (1 - g_m)(U - I).
#[allow(clippy::too_many_arguments)]
pub fn forces_full(
    pre: &Precomputed,
    mat: &Material,
    x: &V3,
    growth_prev: &T1,
    tensor: Option<&M3>,
    core: Option<&M3>,
    radial: Option<&T1>,
    thickness: &Thickness,
    with_energy: bool,
) -> ElasticOutput {
    forces_impl(
        pre,
        mat,
        x,
        growth_prev,
        tensor,
        core,
        radial,
        thickness,
        with_energy,
        Branches::All,
    )
}

/// Directional derivative dF_reg/dx . v of the regular-branch elastic force (forward mode,
/// exact): K v = -force_tangent(..). Same growth and thickness conventions as
/// [`forces_regular`]; elements outside the regular branch use its formula too.
#[allow(clippy::too_many_arguments)]
pub fn force_tangent(
    pre: &Precomputed,
    mat: &Material,
    x: &V3,
    v: &V3,
    growth: &T1,
    thickness: &Thickness,
    core: Option<&M3>,
    radial: Option<&T1>,
) -> V3 {
    let nt = pre.n_tets;
    let device = x.x.device();
    let frob = |a: &M3, b: &M3| -> T1 {
        (0..3)
            .flat_map(|r| (0..3).map(move |c| (r, c)))
            .map(|(r, c)| a.get(r, c) * b.get(r, c))
            .reduce(|s, t| s + t)
            .unwrap()
    };
    let d_over_h = match thickness {
        Thickness::Uniform(h) => pre.d_mean.clone() / *h,
        Thickness::PerTet(h) => pre.d_mean.clone() / h.clone(),
    };
    let gm = pre.gr_mean.clone() / ((d_over_h - 1.0) * 10.0).exp().add_scalar(1.0);
    let mu = (gm.clone() * (mat.mu_gray - mat.mu_white)).add_scalar(mat.mu_white);
    let n = &pre.growth_normal;
    let nn = M3::from_cols(&n.mul(&n.x), &n.mul(&n.y), &n.mul(&n.z));
    let eye = M3::identity(nt, &device);
    let mut g = eye.add(&eye.sub(&nn).mul_s(growth));
    if mat.wm_growth != 0.0 {
        g = g.add(&eye.mul_s(&((-gm.clone()).add_scalar(1.0) * mat.wm_growth)));
    }
    if let Some(u) = core {
        g = g.add(&u.sub(&eye).mul_s(&(-gm.clone()).add_scalar(1.0)));
    }
    if let Some(c) = radial {
        g = g.add(&nn.mul_s(&(gm * c.clone())));
    }
    let ar = g.matmul(&pre.ar0);

    let xs: [V3; 4] = std::array::from_fn(|k| x.select(&pre.tet_nodes[k]));
    let vs: [V3; 4] = std::array::from_fn(|k| v.select(&pre.tet_nodes[k]));
    let a = M3::from_cols(&xs[1].sub(&xs[0]), &xs[2].sub(&xs[0]), &xs[3].sub(&xs[0]));
    let da = M3::from_cols(&vs[1].sub(&vs[0]), &vs[2].sub(&vs[0]), &vs[3].sub(&vs[0]));

    // Nodal-averaged J and its derivative (d det A = adj(A)^T : dA).
    let q0 = ar.det() / 24.0;
    let q = a.det() / 24.0;
    let dq = frob(&a.adjugate().transpose(), &da) / 24.0;
    let vn0 = gather_nodes(pre, [q0.clone(), q0.clone(), q0.clone(), q0]);
    let vn = gather_nodes(pre, [q.clone(), q.clone(), q.clone(), q]);
    let dvn = gather_nodes(pre, [dq.clone(), dq.clone(), dq.clone(), dq]);
    let jn = vn / vn0.clone();
    let djn = dvn / vn0;
    let mean4 = |t: &T1| {
        let s: [T1; 4] = std::array::from_fn(|k| t.clone().select(0, pre.tet_nodes[k].clone()));
        (s[0].clone() + s[1].clone() + s[2].clone() + s[3].clone()) / 4.0
    };
    let ari = ar.inverse();
    let f = a.matmul(&ari);
    let df = da.matmul(&ari);
    let j = f.det();
    let adjf = f.adjugate();
    let dj = frob(&adjf.transpose(), &df);
    let beta = mat.vol_stab;
    let kja = (mean4(&jn) - 1.0) * (mat.bulk * (1.0 - beta)) + (j.clone() - 1.0) * (mat.bulk * beta);
    let dkja = mean4(&djn) * (mat.bulk * (1.0 - beta)) + dj.clone() * (mat.bulk * beta);
    let b = f.matmul(&f.transpose());
    let db = df.matmul(&f.transpose()).add(&f.matmul(&df.transpose()));
    let coef = mu / (j.clone() * pow23(j.clone()));
    let dcoef = coef.clone() * dj.clone() / j.clone() * (-5.0 / 3.0);
    let dev_b = b.sub(&eye.mul_s(&(b.trace() / 3.0)));
    let ddev_b = db.sub(&eye.mul_s(&(db.trace() / 3.0)));
    let sigma = dev_b.mul_s(&coef).add(&eye.mul_s(&kja));
    let dsigma = dev_b.mul_s(&dcoef).add(&ddev_b.mul_s(&coef)).add(&eye.mul_s(&dkja));
    // d adj(F) = adj(F) tr(F^-1 dF) - F^-1 dF adj(F), F^-1 = adj(F) / J.
    let finv = adjf.mul_s(&j.clone().recip());
    let dadj = adjf.mul_s(&(dj / j.clone())).sub(&finv.matmul(&df).matmul(&adjf));
    let dp = dsigma.matmul(&adjf.transpose()).add(&sigma.matmul(&dadj.transpose()));
    // Inverted or collapsed elements (J <= 0): J^(2/3) and 1/J are not finite there; their tangent
    // is dropped (their force uses the inverted branch) so that NaN does not reach the Newton and
    // adjoint solves.
    let bad = j.lower_equal_elem(1e-6);
    let dp = M3 {
        m: dp.m.map(|row| row.map(|e| e.mask_fill(bad.clone(), 0.0))),
    };
    nodal_forces(pre, &ar, &dp)
}

#[allow(clippy::too_many_arguments)]
fn forces_impl(
    pre: &Precomputed,
    mat: &Material,
    x: &V3,
    growth_prev: &T1,
    tensor: Option<&M3>,
    core: Option<&M3>,
    radial: Option<&T1>,
    thickness: &Thickness,
    with_energy: bool,
    mode: Branches,
) -> ElasticOutput {
    let regular_only = mode == Branches::Regular;
    let nt = pre.n_tets;
    let device = x.x.device();

    // Grey / white matter indicator and shear modulus.
    let d_over_h = match thickness {
        Thickness::Uniform(h) => pre.d_mean.clone() / *h,
        Thickness::PerTet(h) => pre.d_mean.clone() / h.clone(),
    };
    let gm = pre.gr_mean.clone() / ((d_over_h - 1.0) * 10.0).exp().add_scalar(1.0);
    let mu = (gm.clone() * (mat.mu_gray - mat.mu_white)).add_scalar(mat.mu_white);

    // Growth tensor G = I + s (I - n n^T), applied to the reference edges.
    let n = &pre.growth_normal;
    let nn = M3::from_cols(&n.mul(&n.x), &n.mul(&n.y), &n.mul(&n.z));
    let eye = M3::identity(nt, &device);
    let mut g = match tensor {
        None => eye.add(&eye.sub(&nn).mul_s(growth_prev)),
        Some(t) => eye.add(&t.mul_s(growth_prev)),
    };
    if mat.wm_growth != 0.0 {
        g = g.add(&eye.mul_s(&((-gm.clone()).add_scalar(1.0) * mat.wm_growth)));
    }
    if let Some(u) = core {
        g = g.add(&u.sub(&eye).mul_s(&(-gm.clone()).add_scalar(1.0)));
    }
    if let Some(c) = radial {
        g = g.add(&nn.mul_s(&(gm.clone() * c.clone())));
    }
    let ar = g.matmul(&pre.ar0);

    // Current edges.
    let xs: [V3; 4] = std::array::from_fn(|k| x.select(&pre.tet_nodes[k]));
    let a = M3::from_cols(&xs[1].sub(&xs[0]), &xs[2].sub(&xs[0]), &xs[3].sub(&xs[0]));

    // Nodal volumes (reference grown and deformed) for the averaged J.
    let vol0 = ar.det() / 6.0;
    let vol = a.det() / 6.0;
    let q0 = vol0 / 4.0;
    let q = vol.clone() / 4.0;
    let vn0 = gather_nodes(pre, [q0.clone(), q0.clone(), q0.clone(), q0]);
    let vn = gather_nodes(pre, [q.clone(), q.clone(), q.clone(), q]);
    let jn = vn.clone() / vn0.clone();
    let js: [T1; 4] = std::array::from_fn(|k| jn.clone().select(0, pre.tet_nodes[k].clone()));
    let ja = (js[0].clone() + js[1].clone() + js[2].clone() + js[3].clone()) / 4.0;
    // Kinematics.
    let f = a.matmul(&ar.inverse());
    let j = f.det();
    // K [(1 - beta)(Ja - 1) + beta (J - 1)] (beta = 0: Tallinen's nodal-averaged pressure).
    let beta = mat.vol_stab;
    let kja = (ja.clone() - 1.0) * (mat.bulk * (1.0 - beta)) + (j.clone() - 1.0) * (mat.bulk * beta);
    let b = f.matmul(&f.transpose());
    let c = f.transpose().matmul(&f);
    let tr_b = b.trace();

    // --- Regular branch: sigma = mu/J^{5/3} dev(B) + K (Ja - 1) I,  P = J sigma F^{-T}.
    // J F^{-T} = adj(F)^T, so P = sigma' adj(F)^T without dividing by J again.
    let pow_j23 = pow23(j.clone());
    let coef = mu.clone() / (j.clone() * pow_j23.clone());
    let dev_b = b.sub(&eye.mul_s(&(tr_b.clone() / 3.0)));
    let sigma = dev_b.mul_s(&coef).add(&eye.mul_s(&kja));
    let p_reg = sigma.matmul(&f.adjugate().transpose());

    if regular_only {
        let force = nodal_forces(pre, &ar, &p_reg);
        return ElasticOutput {
            force,
            vn0,
            vn,
            gm,
            energy: None,
            stress: None,
        };
    }

    // --- Inverted / strongly compressed branch (diagonalised, stretch floor eps).
    let eig = sym_eigen(&c);
    let (p_inv, w_inv_dev, ninv_mask) = inverted_branch(&f, &j, &eig, &mu, &kja, mat);

    let lambda_min = eig.lambda_min.clone();
    let regular = lambda_min
        .greater_equal_elem(mat.eps * mat.eps)
        .bool_and(j.clone().greater_elem(0.0));
    let p = if mode == Branches::AllSafe {
        // Regular branch on F where selected, I elsewhere; inverted branch on F where selected, diag(0.7, 1, 1.3)
        // elsewhere: the unselected branch sees finite, non-degenerate inputs.
        let irr = regular.clone().bool_not();
        let f_r = f.where_(&irr, &eye);
        let j_r = f_r.det();
        let b_r = f_r.matmul(&f_r.transpose());
        let tr_r = b_r.trace();
        let kja_r = (ja.clone() - 1.0) * (mat.bulk * (1.0 - beta)) + (j_r.clone() - 1.0) * (mat.bulk * beta);
        let coef_r = mu.clone() / (j_r.clone() * pow23(j_r));
        let sig_r = b_r
            .sub(&eye.mul_s(&(tr_r / 3.0)))
            .mul_s(&coef_r)
            .add(&eye.mul_s(&kja_r));
        let p_reg_r = sig_r.matmul(&f_r.adjugate().transpose());
        let mut dsafe = eye.clone();
        dsafe.m[0][0] = eye.m[0][0].clone() * 0.7;
        dsafe.m[2][2] = eye.m[2][2].clone() * 1.3;
        let f_i = f.where_(&regular, &dsafe);
        let j_i = f_i.det();
        let kja_i = (ja.clone() - 1.0) * (mat.bulk * (1.0 - beta)) + (j_i.clone() - 1.0) * (mat.bulk * beta);
        let eig_i = sym_eigen(&f_i.transpose().matmul(&f_i));
        let (p_inv_i, _, _) = inverted_branch(&f_i, &j_i, &eig_i, &mu, &kja_i, mat);
        p_inv_i.where_(&regular, &p_reg_r)
    } else {
        p_inv.where_(&regular, &p_reg)
    };

    let force = nodal_forces(pre, &ar, &p);

    let energy = with_energy.then(|| {
        let vol_term = js
            .iter()
            .map(|ji| (ji.clone() - 1.0).powf_scalar(2.0))
            .reduce(|s, v| s + v)
            .unwrap()
            * (0.125 * mat.bulk * (1.0 - mat.vol_stab)) // 0.5 K (1 - beta) mean((Ji - 1)^2)
            + (j.clone() - 1.0).powf_scalar(2.0) * (0.5 * mat.bulk * mat.vol_stab);
        let w_reg = (tr_b / pow_j23 - 3.0) * mu.clone() * 0.5;
        let w = w_inv_dev.mask_where(regular.clone(), w_reg) + vol_term;
        let ok = (j.clone() * j.clone()).greater_elem(1e-50);
        let ue = (w * vol / j.clone()).mask_fill(ok.bool_not(), 0.0).sum();
        let ninv = ninv_mask.bool_and(regular.bool_not()).float().sum();
        (ue, ninv)
    });

    ElasticOutput {
        force,
        vn0,
        vn,
        gm,
        stress: energy.as_ref().map(|_| (sigma, j)),
        energy,
    }
}

/// Eigen-decomposition of a batch of symmetric 3x3 matrices.
pub struct SymEigen {
    /// Eigenvalues in ascending order (Rayleigh quotients of `vectors`).
    pub values: [T1; 3],
    /// Unit eigenvectors as columns, same order as `values`.
    pub vectors: M3,
    /// Smallest eigenvalue from the closed form (`Matrix::EV().z` in vema.h),
    /// used for the branch test exactly as in the C code.
    pub lambda_min: T1,
}

/// Closed-form eigenvalues (Kopp's trigonometric form, as `EV()` in vema.h)
/// plus robust eigenvectors: the best-separated eigenvalue's vector from the
/// largest cross product of the rows of (C - lambda I), the two others from
/// the 2x2 problem in its orthogonal complement (Eberly's construction).
pub fn sym_eigen(c: &M3) -> SymEigen {
    let (a, b, cc) = (c.get(0, 0), c.get(0, 1), c.get(0, 2));
    let (e, f, i) = (c.get(1, 1), c.get(1, 2), c.get(2, 2));
    let tr = a.clone() + e.clone() + i.clone();
    let c1 = a.clone() * e.clone() + a.clone() * i.clone() + e.clone() * i.clone()
        - b.clone() * b.clone()
        - f.clone() * f.clone()
        - cc.clone() * cc.clone();
    let c0 =
        i.clone() * b.clone() * b.clone() + a.clone() * f.clone() * f.clone() + e.clone() * cc.clone() * cc.clone()
            - a.clone() * e.clone() * i.clone()
            - cc.clone() * b.clone() * f.clone() * 2.0;
    let p = tr.clone() * tr.clone() - c1.clone() * 3.0;
    let q = tr.clone() * (p.clone() - c1.clone() * 1.5) - c0.clone() * 13.5;
    let phi = ((c1.clone() * c1.clone() * 0.25 * (p.clone() - c1.clone())
        + c0.clone() * (q.clone() + c0.clone() * 6.75))
        * 27.0)
        .abs()
        .sqrt()
        .atan2(q)
        / 3.0;
    let sp = p.abs().sqrt();
    let t = sp.clone() * phi.clone().cos();
    let s = sp * phi.sin() / 3f64.sqrt();
    let l_lo = (tr - t.clone()) / 3.0 - s.clone();
    let l_mid = l_lo.clone() + s.clone() * 2.0;
    let l_hi = l_lo.clone() + t + s;

    // Which end of the spectrum is better separated.
    let low_first = (l_mid.clone() - l_lo.clone()).greater_equal(l_hi.clone() - l_mid);
    let lam = l_hi.clone().mask_where(low_first.clone(), l_lo.clone());
    let v = eigvec_from_rows(c, &lam);

    // Orthonormal complement {u, w} of v.
    let x_dominant = v.x.clone().abs().greater(v.y.clone().abs());
    let zero = v.x.zeros_like();
    let u_a = V3::new(-v.z.clone(), zero.clone(), v.x.clone());
    let u_b = V3::new(zero, v.z.clone(), -v.y.clone());
    let u = u_b.where_(&x_dominant, &u_a).normalized();
    let w = v.cross(&u);

    // 2x2 problem.
    let cu = c.mul_vec(&u);
    let cw = c.mul_vec(&w);
    let m00 = u.dot(&cu);
    let m01 = u.dot(&cw);
    let m11 = w.dot(&cw);
    let theta = (m01 * 2.0).atan2(m00 - m11) / 2.0;
    let (ct, st) = (theta.clone().cos(), theta.sin());
    let ea = u.mul(&ct).add(&w.mul(&st));
    let eb = w.mul(&ct).sub(&u.mul(&st));
    let ra = ea.dot(&c.mul_vec(&ea));
    let rb = eb.dot(&c.mul_vec(&eb));
    let a_lower = ra.clone().lower(rb.clone());
    let lo2 = eb.where_(&a_lower, &ea);
    let hi2 = ea.where_(&a_lower, &eb);

    // Ascending columns: [v, lo2, hi2] if the low end was solved first, else [lo2, hi2, v].
    let c0_ = lo2.where_(&low_first, &v);
    let c1_ = hi2.where_(&low_first, &lo2);
    let c2_ = v.where_(&low_first, &hi2);
    let vectors = M3::from_cols(&c0_, &c1_, &c2_);
    let values = std::array::from_fn(|k| {
        let col = vectors.col(k);
        col.dot(&c.mul_vec(&col))
    });
    SymEigen {
        values,
        vectors,
        lambda_min: l_lo,
    }
}

/// Unit eigenvector of symmetric `c` for eigenvalue `lam`: the largest of the
/// cross products of the rows of (C - lam I); e_x if all vanish.
fn eigvec_from_rows(c: &M3, lam: &T1) -> V3 {
    let row = |r: usize| {
        let mut v = [c.get(r, 0), c.get(r, 1), c.get(r, 2)];
        v[r] = v[r].clone() - lam.clone();
        V3::new(v[0].clone(), v[1].clone(), v[2].clone())
    };
    let (r0, r1, r2) = (row(0), row(1), row(2));
    let x01 = r0.cross(&r1);
    let x02 = r0.cross(&r2);
    let x12 = r1.cross(&r2);
    let (d01, d02, d12) = (x01.dot(&x01), x02.dot(&x02), x12.dot(&x12));
    let pick02 = d02.clone().greater(d01.clone());
    let best = x01.where_(&pick02, &x02);
    let dbest = d01.mask_where(pick02, d02);
    let pick12 = d12.clone().greater(dbest.clone());
    let best = best.where_(&pick12, &x12);
    let dbest = dbest.mask_where(pick12, d12);
    let degenerate = dbest.lower_equal_elem(0.0);
    let ex = V3::new(best.x.ones_like(), best.x.zeros_like(), best.x.zeros_like());
    best.normalized().where_(&degenerate, &ex)
}

/// Port of the "Needs SVD" branch of Brains.cpp. Returns P, the deviatoric +
/// floor part of W (the volumetric term is added by the caller), and the
/// mask of truly inverted elements (det F < 0).
pub fn inverted_branch(
    f: &M3,
    j: &T1,
    eig: &SymEigen,
    mu: &T1,
    kja: &T1,
    mat: &Material,
) -> (M3, T1, Tensor<1, burn::tensor::Bool>) {
    let eps = mat.eps;
    let tiny = 1e-25;
    let l: [T1; 3] = std::array::from_fn(|k| eig.values[k].clone().clamp_min(0.0).sqrt());

    // Right-handed eigenvector basis.
    let mut v = eig.vectors.clone();
    let flip_v = v.det().lower_elem(0.0);
    v.set_col(0, &v.col(0).where_(&flip_v, &v.col(0).neg()));

    let l1_small = l[0].clone().lower_elem(tiny);
    let inv_l1 = l[0].clone().recip().mask_fill(l1_small.clone(), 0.0);
    let mut u = f
        .matmul(&v)
        .scale_cols([&inv_l1, &l[1].clone().recip(), &l[2].clone().recip()]);
    let u_c0 = u.col(1).cross(&u.col(2));
    u.set_col(0, &u.col(0).where_(&l1_small, &u_c0));

    let inverted = j.clone().lower_elem(0.0);
    let l1 = l[0].clone().mask_where(inverted.clone(), -l[0].clone());
    u.set_col(0, &u.col(0).where_(&inverted, &u.col(0).neg()));

    let (l2, l3) = (l[1].clone(), l[2].clone());
    let l2s = l2.clone() * l2.clone();
    let l3s = l3.clone() * l3.clone();
    let p23 = pow23((l2.clone() * l3.clone()) * eps);
    let m3 = mu.clone() / p23 / 3.0; // mu / (3 p23)
    let m9 = m3.clone() / 3.0; // mu / (9 p23)
    let dl1 = l1.clone() - eps;
    let pa = m3.clone() * (-(l2s.clone() + l3s.clone()) / eps + 2.0 * eps)
        + dl1.clone() * mat.k_inverted
        + kja.clone() * l2.clone() * l3.clone();
    let pe = m3.clone() * ((-l3s.clone() - eps * eps) / l2.clone() + l2.clone() * 2.0)
        + m9.clone() * ((l3s.clone() * (2.0 / eps) - 4.0 * eps) / l2.clone() - l2.clone() * (4.0 / eps)) * dl1.clone()
        + kja.clone() * l1.clone() * l3.clone();
    let pi = m3.clone() * ((-l2s.clone() - eps * eps) / l3.clone() + l3.clone() * 2.0)
        + m9 * ((l2s.clone() * (2.0 / eps) - 4.0 * eps) / l3.clone() - l3.clone() * (4.0 / eps)) * dl1.clone()
        + kja.clone() * l1 * l2;
    let w = (m3.clone() * 1.5 * (l2s.clone() + l3s.clone()).add_scalar(eps * eps)) - mu.clone() * 1.5
        + m3 * (-(l2s + l3s) / eps + 2.0 * eps) * dl1.clone()
        + dl1.clone() * dl1 * (0.5 * mat.k_inverted);
    let p = u.scale_cols([&pa, &pe, &pi]).matmul(&v.transpose());
    (p, w, inverted)
}
