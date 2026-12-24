//! MINRES solver of `adjoint_week`, tested by tests/minres.rs.

/// Preconditioned MINRES (Paige and Saunders 1975; Elman, Silvester and Wathen 2014) for `a` x = b,
/// `a` symmetric but possibly indefinite, `m` the inverse of a positive definite preconditioner. Stops when the
/// Euclidean residual is below `target` or after `iters` products; returns the iterate of smallest residual, the
/// number of products and that residual. The residual is updated with the products of the search directions.
pub fn minres(
    a: impl Fn(&[[f64; 3]]) -> Vec<[f64; 3]>,
    m: impl Fn(&[[f64; 3]]) -> Vec<[f64; 3]>,
    b: Vec<[f64; 3]>,
    target: f64,
    iters: usize,
) -> (Vec<[f64; 3]>, usize, f64) {
    let dot = |p: &[[f64; 3]], q: &[[f64; 3]]| -> f64 {
        p.iter()
            .zip(q)
            .map(|(p, q)| p[0] * q[0] + p[1] * q[1] + p[2] * q[2])
            .sum()
    };
    // c0 u + c1 v + c2 w
    let combine = |c: [f64; 3], u: &[[f64; 3]], v: &[[f64; 3]], w: &[[f64; 3]]| -> Vec<[f64; 3]> {
        (0..u.len())
            .map(|i| std::array::from_fn(|d| c[0] * u[i][d] + c[1] * v[i][d] + c[2] * w[i][d]))
            .collect()
    };
    let zero = vec![[0.0; 3]; b.len()];
    let mut x = zero.clone();
    let mut r = b.clone();
    let mut rn = dot(&r, &r).sqrt();
    let (mut best, mut best_rn) = (x.clone(), rn);
    // Lanczos vectors v and z = M v, their norms, search directions w and their products a w.
    let (mut v0, mut v1) = (zero.clone(), b);
    let mut z1 = m(&v1);
    let (mut g0, mut g1) = (1.0, dot(&z1, &v1).max(0.0).sqrt());
    let (mut w0, mut w1, mut aw0, mut aw1) = (zero.clone(), zero.clone(), zero.clone(), zero);
    let (mut c0, mut c1, mut s0, mut s1) = (1.0, 1.0, 0.0, 0.0);
    let mut eta = g1;
    let mut it = 0;
    while it < iters && rn > target && g1 > 0.0 {
        for z in z1.iter_mut().flatten() {
            *z /= g1;
        }
        let az = a(&z1);
        it += 1;
        let delta = dot(&az, &z1);
        let v2 = combine([1.0, -delta / g1, -g1 / g0], &az, &v1, &v0);
        let z2 = m(&v2);
        let g2 = dot(&z2, &v2).max(0.0).sqrt();
        let a0 = c1 * delta - c0 * s1 * g1;
        let a1 = a0.hypot(g2);
        let a2 = s1 * delta + c0 * c1 * g1;
        let a3 = s0 * g1;
        if !(a1 > 0.0 && a1.is_finite()) {
            break;
        }
        let (c2, s2) = (a0 / a1, g2 / a1);
        let coef = [1.0 / a1, -a2 / a1, -a3 / a1];
        let w2 = combine(coef, &z1, &w1, &w0);
        let aw2 = combine(coef, &az, &aw1, &aw0);
        let step = c2 * eta;
        x = combine([1.0, step, 0.0], &x, &w2, &w2);
        r = combine([1.0, -step, 0.0], &r, &aw2, &aw2);
        rn = dot(&r, &r).sqrt();
        if !rn.is_finite() {
            break;
        }
        if rn < best_rn {
            best_rn = rn;
            best.clone_from(&x);
        }
        eta *= -s2;
        (v0, v1, z1) = (v1, v2, z2);
        (w0, w1, aw0, aw1) = (w1, w2, aw1, aw2);
        (g0, g1, c0, c1, s0, s1) = (g1, g2, c1, c2, s1, s2);
    }
    (best, it, best_rn)
}
