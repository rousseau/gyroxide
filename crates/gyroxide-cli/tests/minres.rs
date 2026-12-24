//! MINRES of `examples/adjoint_week.rs` on an indefinite system.

#[path = "../examples/minres/mod.rs"]
mod minres;

use minres::minres;

/// Tridiagonal symmetric indefinite system of 60 unknowns (eigenvalues of both signs), diagonal preconditioner.
#[test]
fn minres_solves_an_indefinite_system() {
    let n = 20;
    let diag = |i: usize| if i % 7 == 3 { -1.5 } else { 2.0 + 0.1 * i as f64 };
    let flat = |v: &[[f64; 3]]| v.iter().flatten().copied().collect::<Vec<f64>>();
    let rows = |v: Vec<f64>| v.chunks(3).map(|c| [c[0], c[1], c[2]]).collect::<Vec<_>>();
    let a = |v: &[[f64; 3]]| {
        let v = flat(v);
        rows(
            (0..v.len())
                .map(|i| {
                    let left = if i > 0 { v[i - 1] } else { 0.0 };
                    diag(i) * v[i] - 0.7 * (left + v.get(i + 1).copied().unwrap_or(0.0))
                })
                .collect(),
        )
    };
    let m = |v: &[[f64; 3]]| rows(flat(v).iter().enumerate().map(|(i, v)| v / diag(i).abs()).collect());
    let b: Vec<[f64; 3]> = (0..n).map(|i| [1.0, (i as f64).sin(), 0.3 * i as f64]).collect();
    let (x, it, res) = minres(a, m, b.clone(), 1e-10, 200);
    let err = flat(&a(&x))
        .iter()
        .zip(flat(&b))
        .map(|(p, q)| (p - q).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(
        err < 1e-9 && res < 1e-10,
        "{it} iterations, residual {res:.1e}, recomputed {err:.1e}"
    );
}
