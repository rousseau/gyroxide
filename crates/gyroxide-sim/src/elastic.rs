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

/// Frobenius product A : B per tetrahedron.
fn frob(a: &M3, b: &M3) -> T1 {
    (0..3)
        .flat_map(|r| (0..3).map(move |c| (r, c)))
        .map(|(r, c)| a.get(r, c) * b.get(r, c))
        .reduce(|s, t| s + t)
        .unwrap()
}

/// Mean over the 4 nodes of each tetrahedron of a nodal field.
fn mean4(pre: &Precomputed, t: &T1) -> T1 {
    let s: [T1; 4] = std::array::from_fn(|k| t.clone().select(0, pre.tet_nodes[k].clone()));
    (s[0].clone() + s[1].clone() + s[2].clone() + s[3].clone()) / 4.0
}

/// Edges of each tetrahedron from its first node, as columns.
fn edges(pre: &Precomputed, x: &V3) -> M3 {
    let xs: [V3; 4] = std::array::from_fn(|k| x.select(&pre.tet_nodes[k]));
    M3::from_cols(&xs[1].sub(&xs[0]), &xs[2].sub(&xs[0]), &xs[3].sub(&xs[0]))
}

/// Derivative of the cofactor matrix adj(F)^T along dF: exact and without division by J (the cofactors are
/// quadratic in F), so that flat and inverted elements need no special case.
fn cofactor_tangent(f: &M3, df: &M3) -> M3 {
    let (f0, f1, f2) = (f.col(0), f.col(1), f.col(2));
    let (d0, d1, d2) = (df.col(0), df.col(1), df.col(2));
    M3::from_cols(
        &d1.cross(&f2).add(&f1.cross(&d2)),
        &d2.cross(&f0).add(&f2.cross(&d0)),
        &d0.cross(&f1).add(&f0.cross(&d1)),
    )
}

/// First Piola-Kirchhoff stress of one evaluation point and what its derivative needs.
struct StressPoint<'a> {
    mat: &'a Material,
    f: M3,
    cof: M3,
    j: T1,
    mu: T1,
    /// Pressure K [(1 - beta)(Ja - 1) + beta (J - 1)].
    kja: T1,
    eig: SymEigen,
    /// Elements in the regular branch (same criterion as the forces).
    regular: Tensor<1, burn::tensor::Bool>,
}

impl<'a> StressPoint<'a> {
    fn new(mat: &'a Material, f: M3, ja: &T1, mu: T1) -> Self {
        let j = f.det();
        let beta = mat.vol_stab;
        let kja = (ja.clone() - 1.0) * (mat.bulk * (1.0 - beta)) + (j.clone() - 1.0) * (mat.bulk * beta);
        let eig = sym_eigen(&f.transpose().matmul(&f));
        let regular = eig
            .lambda_min
            .clone()
            .greater_equal_elem(mat.eps * mat.eps)
            .bool_and(j.clone().greater_elem(0.0));
        let cof = f.adjugate().transpose();
        Self {
            mat,
            f,
            cof,
            j,
            mu,
            kja,
            eig,
            regular,
        }
    }

    /// J in the regular branch, 1 elsewhere: the powers of J of the unselected formula stay finite.
    fn j_regular(&self) -> T1 {
        self.j.clone().mask_fill(self.regular.clone().bool_not(), 1.0)
    }

    /// P, with the branch of each element.
    fn piola(&self) -> M3 {
        let j = self.j_regular();
        let b = self.f.matmul(&self.f.transpose());
        let eye = M3::identity(self.j.dims()[0], &self.j.device());
        let sigma = b
            .sub(&eye.mul_s(&(b.trace() / 3.0)))
            .mul_s(&(self.mu.clone() / (j.clone() * pow23(j))))
            .add(&eye.mul_s(&self.kja));
        let (p_inv, _, _) = inverted_branch(&self.f, &self.j, &self.eig, &self.mu, &self.kja, self.mat);
        p_inv.where_(&self.regular, &sigma.matmul(&self.cof))
    }

    /// dP along dF at fixed nodal-averaged Ja (the J of the element itself, weight `vol_stab`, does vary).
    fn tangent(&self, df: &M3) -> M3 {
        let dcof = cofactor_tangent(&self.f, df);
        let dj = frob(&self.cof, df);
        // Volumetric part, common to both branches: d(kja cof F).
        let vol = dcof
            .mul_s(&self.kja)
            .add(&self.cof.mul_s(&(dj.clone() * (self.mat.bulk * self.mat.vol_stab))));
        // Deviatoric part of the regular branch: d(mu J^(-5/3) dev(B) cof F).
        let j = self.j_regular();
        let eye = M3::identity(self.j.dims()[0], &self.j.device());
        let dev = |b: &M3| b.sub(&eye.mul_s(&(b.trace() / 3.0)));
        let dev_b = dev(&self.f.matmul(&self.f.transpose()));
        let ddev_b = dev(&df.matmul(&self.f.transpose()).add(&self.f.matmul(&df.transpose())));
        let coef = self.mu.clone() / (j.clone() * pow23(j.clone()));
        let dcoef = coef.clone() * dj / j * (-5.0 / 3.0);
        let reg = dev_b
            .mul_s(&dcoef)
            .add(&ddev_b.mul_s(&coef))
            .matmul(&self.cof)
            .add(&dev_b.mul_s(&coef).matmul(&dcof));
        inverted_deviatoric_tangent(&self.f, df, &self.eig, &self.mu, self.mat)
            .where_(&self.regular, &reg)
            .add(&vol)
    }
}

/// Derivative along dF of the deviatoric + floor part of [`inverted_branch`] (its volumetric part is kja cof F).
///
/// With the signed principal stretches l1 <= l2 <= l3 (F = U diag(l) V^T), that part derives from
/// W = mu/(3 p23) [3/2 (s + eps^2) + (2 eps - s/eps) d] + k/2 d^2, d = l1 - eps, s = l2^2 + l3^2, q = l2 l3,
/// p23 = (eps q)^(2/3). In the principal frame, dP is the Hessian of W on the diagonal and, for each pair (i, j),
/// the divided differences (p_i -+ p_j) / (l_i -+ l_j) off the diagonal. W depends on l2 and l3 through s and q
/// only: the pair (2, 3) has a closed form, regular at l2 = l3. The law is not symmetric in (l1, l2): P jumps where
/// l1 = +-l2, and the denominators of the pairs (1, 2) and (1, 3) are floored there.
fn inverted_deviatoric_tangent(f: &M3, df: &M3, eig: &SymEigen, mu: &T1, mat: &Material) -> M3 {
    const FLOOR: f64 = 1e-3; // smallest stretch and stretch difference in a denominator
    let (eps, k) = (mat.eps, mat.k_inverted);
    let mut v = eig.vectors.clone();
    let flip = v.det().lower_elem(0.0);
    v.set_col(0, &v.col(0).where_(&flip, &v.col(0).neg()));
    let l2 = eig.values[1].clone().clamp_min(FLOOR * FLOOR).sqrt();
    let l3 = eig.values[2].clone().clamp_min(FLOOR * FLOOR).sqrt();
    let u1 = f.mul_vec(&v.col(1)).mul(&l2.clone().recip());
    let u2 = f.mul_vec(&v.col(2)).mul(&l3.clone().recip());
    // U and V right-handed: l1 carries the sign of J and goes smoothly through 0.
    let u0 = u1.cross(&u2);
    let l1 = u0.dot(&f.mul_vec(&v.col(0)));
    let u = M3::from_cols(&u0, &u1, &u2);

    let d = l1.clone() - eps;
    let s = l2.clone() * l2.clone() + l3.clone() * l3.clone();
    let q = l2.clone() * l3.clone();
    let m3 = mu.clone() / pow23(q.clone() * eps) / 3.0;
    let mq = m3.clone() / q.clone() * (-2.0 / 3.0); // d m3 / dq
    let e1 = (-s.clone() / eps).add_scalar(2.0 * eps);
    let bracket = s.add_scalar(eps * eps) * 1.5 + e1.clone() * d.clone();
    let slope = (-d.clone() / eps).add_scalar(1.5);
    // First and second derivatives of W(d, s, q); W_ss = 0, W_dd = k.
    let (w_d, w_s, w_q) = (
        m3.clone() * e1.clone() + d * k,
        m3.clone() * slope.clone(),
        mq.clone() * bracket.clone(),
    );
    let (w_ds, w_dq, w_sq) = (-m3.clone() / eps, mq.clone() * e1, mq * slope);
    let w_qq = m3 * bracket / (q.clone() * q) * (10.0 / 9.0);
    let p1 = w_d;
    let p2 = l2.clone() * w_s.clone() * 2.0 + l3.clone() * w_q.clone();
    let p3 = l3.clone() * w_s.clone() * 2.0 + l2.clone() * w_q.clone();

    let h = u.transpose().matmul(df).matmul(&v);
    let (d1, d2, d3) = (h.get(0, 0), h.get(1, 1), h.get(2, 2));
    let ds = (l2.clone() * d2.clone() + l3.clone() * d3.clone()) * 2.0;
    let dq = l3.clone() * d2.clone() + l2.clone() * d3.clone();
    let dws = w_ds.clone() * d1.clone() + w_sq.clone() * dq.clone();
    let dwq = w_dq.clone() * d1.clone() + w_sq * ds.clone() + w_qq * dq.clone();
    let r11 = d1 * k + w_ds * ds + w_dq * dq;
    let r22 = (d2.clone() * w_s.clone() + l2.clone() * dws.clone()) * 2.0
        + d3.clone() * w_q.clone()
        + l3.clone() * dwq.clone();
    let r33 = (d3 * w_s.clone() + l3.clone() * dws) * 2.0 + d2 * w_q.clone() + l2.clone() * dwq;
    // Pair (i, j): dP_ij = a h_ij + b h_ji, dP_ji = a h_ji + b h_ij.
    let pair = |a: &T1, b: &T1, i: usize, j: usize| {
        (
            a.clone() * h.get(i, j) + b.clone() * h.get(j, i),
            a.clone() * h.get(j, i) + b.clone() * h.get(i, j),
        )
    };
    let with_l1 = |p: &T1, l: &T1| {
        let diff = (p.clone() - p1.clone()) / (l.clone() - l1.clone()).clamp_min(FLOOR);
        let sum = (p.clone() + p1.clone()) / (l.clone() + l1.clone()).clamp_min(FLOOR);
        ((diff.clone() + sum.clone()) / 2.0, (diff - sum) / 2.0)
    };
    let (a12, b12) = with_l1(&p2, &l2);
    let (a13, b13) = with_l1(&p3, &l3);
    let (r12, r21) = pair(&a12, &b12, 0, 1);
    let (r13, r31) = pair(&a13, &b13, 0, 2);
    let (r23, r32) = pair(&(w_s * 2.0), &(-w_q), 1, 2);
    let r = M3 {
        m: [[r11, r12, r13], [r21, r22, r23], [r31, r32, r33]],
    };
    u.matmul(&r).matmul(&v.transpose())
}

/// Directional derivative dF/dx . v of the elastic force (forward mode, exact, each element in its own
/// branch): K v = -force_tangent(..). Same growth and thickness conventions as [`forces_regular`].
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
    let (ar, gm) = grown_reference(pre, mat, growth, thickness, core, radial);
    let mu = (gm * (mat.mu_gray - mat.mu_white)).add_scalar(mat.mu_white);
    let (a, da) = (edges(pre, x), edges(pre, v));

    // Nodal-averaged J and its derivative (d det A = cof(A) : dA).
    let q0 = ar.det() / 24.0;
    let q = a.det() / 24.0;
    let dq = frob(&a.adjugate().transpose(), &da) / 24.0;
    let vn0 = gather_nodes(pre, [q0.clone(), q0.clone(), q0.clone(), q0]);
    let vn = gather_nodes(pre, [q.clone(), q.clone(), q.clone(), q]);
    let dvn = gather_nodes(pre, [dq.clone(), dq.clone(), dq.clone(), dq]);
    let ari = ar.inverse();
    let pt = StressPoint::new(mat, a.matmul(&ari), &mean4(pre, &(vn / vn0.clone())), mu);
    let dja = mean4(pre, &(dvn / vn0));
    let dp = pt
        .tangent(&da.matmul(&ari))
        .add(&pt.cof.mul_s(&(dja * (mat.bulk * (1.0 - mat.vol_stab)))));
    nodal_forces(pre, &ar, &dp)
}

/// Scalar whose reverse-mode derivative with respect to `growth`, `core` and `radial` is that of lam . F(x), F the
/// elastic force with each element in its own branch (its value is not lam . F). For the adjoint: gradient of the
/// loss with respect to the growth, given the adjoint field `lam`.
///
/// lam . F = -sum_e V0 P(F, Ja) : L with L = dA(lam) A_r^-1. The derivative of P is applied by hand, by the
/// symmetry of the elastic tangent (dP[dF] : L = dP[L] : dF): reverse mode only sees A_r, never the
/// eigenvectors of the inverted branch, whose derivative is singular where two stretches are equal.
#[allow(clippy::too_many_arguments)]
pub fn growth_adjoint(
    pre: &Precomputed,
    mat: &Material,
    x: &V3,
    lam: &V3,
    growth: &T1,
    thickness: &Thickness,
    core: Option<&M3>,
    radial: Option<&T1>,
) -> T1 {
    let detach = |m: &M3| M3 {
        m: std::array::from_fn(|r| std::array::from_fn(|c| m.get(r, c).detach())),
    };
    let (ar, gm) = grown_reference(pre, mat, growth, thickness, core, radial);
    let mu = (gm.detach() * (mat.mu_gray - mat.mu_white)).add_scalar(mat.mu_white);
    let (a, da) = (edges(pre, x), edges(pre, lam));
    let v0 = ar.det() / 6.0;
    let (q0, q) = (v0.clone() / 4.0, a.det() / 24.0);
    let vn0 = gather_nodes(pre, [q0.clone(), q0.clone(), q0.clone(), q0]);
    let vn = gather_nodes(pre, [q.clone(), q.clone(), q.clone(), q]);
    let ja = mean4(pre, &(vn / vn0));
    let ari = ar.inverse();
    let (f, l) = (a.matmul(&ari), da.matmul(&ari));

    // Frozen factors: stress P, tangent dP[L], pressure term.
    let (v0c, lc) = (v0.clone().detach(), detach(&l));
    let pt = StressPoint::new(mat, detach(&f), &ja.clone().detach(), mu);
    let p = pt.piola();
    let dp = pt.tangent(&lc);
    let dpress = frob(&pt.cof, &lc) * (mat.bulk * (1.0 - mat.vol_stab));
    let work = v0 * frob(&p, &lc) + v0c * (frob(&p, &l) + frob(&dp, &f) + dpress * ja);
    -work.sum()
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
