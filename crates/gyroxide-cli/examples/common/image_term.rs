//! E147, niveau 2 : terme de similarité d'image dans la perte d'adjoint_week (17 décembre 2026, demande de François :
//! « une similarité au sein du maillage 3D », sur les intensités, par information mutuelle, avec un peu de régularisation).
//!
//! Points d'échantillonnage : les nœuds du tétraèdre et le barycentre de chaque tétraèdre, fixés dans la configuration de
//! référence (état de départ de la semaine) par leurs coordonnées barycentriques. À chaque point k : intensité source s_k lue
//! une fois dans l'image de départ (âge w) à la position de référence ; intensité cible t_k lue dans l'image de l'âge visé à la
//! position courante p_k(x) = Σ λ_kj x_j (repère de calcul -> mm par une affinité donnée). Perte :
//!
//!   J = −w_img · IMN(s, t) + w_jac · Σ_e φ(J_e),   IMN = (H(s) + H(t)) / H(s, t),
//!
//! l'histogramme conjoint étant à répartition bilinéaire (Parzen d'ordre 1, comme `medoxide-bounti/src/recalage.rs`) : dérivable
//! par morceaux en t_k, donc en x par le gradient de l'image cible (interpolation trilinéaire). φ est une barrière sur le jacobien
//! des tétraèdres, J_e = det(D_e(x)) / det(D_e(X)), nulle au-dessus du seuil τ et égale à −log(J_e / τ) en dessous (la croissance
//! fait légitimement grandir J_e : la barrière ne pénalise que l'écrasement). La perte ne dépend que de x : son gradient entre
//! tel quel dans le second membre de l'adjoint.

/// Volume scalaire (ordre x le plus rapide) et ses affinités voxel -> mm et mm -> voxel (lignes de 4).
pub struct Image {
    pub dims: [usize; 3],
    pub data: Vec<f32>,
    /// mm -> voxel, 3 lignes de 4.
    pub mm_vox: [[f64; 4]; 3],
}

impl Image {
    fn at(&self, i: i64, j: i64, k: i64) -> f64 {
        let [nx, ny, nz] = self.dims;
        if i < 0 || j < 0 || k < 0 || i >= nx as i64 || j >= ny as i64 || k >= nz as i64 {
            return 0.0;
        }
        self.data[i as usize + nx * (j as usize + ny * k as usize)] as f64
    }

    fn to_vox(&self, p: [f64; 3]) -> [f64; 3] {
        let m = &self.mm_vox;
        std::array::from_fn(|r| m[r][0] * p[0] + m[r][1] * p[1] + m[r][2] * p[2] + m[r][3])
    }

    /// Valeur trilinéaire en p (mm) et son gradient par rapport à p (mm), nul hors du volume.
    pub fn sample(&self, p: [f64; 3]) -> (f64, [f64; 3]) {
        let v = self.to_vox(p);
        let f = v.map(|c| c.floor());
        let (i, j, k) = (f[0] as i64, f[1] as i64, f[2] as i64);
        let (u, w, z) = (v[0] - f[0], v[1] - f[1], v[2] - f[2]);
        let c = |a, b, cc| self.at(i + a, j + b, k + cc);
        let (c000, c100, c010, c110) = (c(0, 0, 0), c(1, 0, 0), c(0, 1, 0), c(1, 1, 0));
        let (c001, c101, c011, c111) = (c(0, 0, 1), c(1, 0, 1), c(0, 1, 1), c(1, 1, 1));
        let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
        let val = lerp(
            lerp(lerp(c000, c100, u), lerp(c010, c110, u), w),
            lerp(lerp(c001, c101, u), lerp(c011, c111, u), w),
            z,
        );
        // dérivées en coordonnées voxel
        let du = lerp(lerp(c100 - c000, c110 - c010, w), lerp(c101 - c001, c111 - c011, w), z);
        let dw = lerp(lerp(c010 - c000, c110 - c100, u), lerp(c011 - c001, c111 - c101, u), z);
        let dz = lerp(lerp(c001 - c000, c101 - c100, u), lerp(c011 - c010, c111 - c110, u), w);
        let gv = [du, dw, dz];
        // vers les mm : dv/dp = mm_vox[:3, :3]
        let m = &self.mm_vox;
        let g = std::array::from_fn(|c| (0..3).map(|r| gv[r] * m[r][c]).sum());
        (val, g)
    }
}

/// Classe d'une intensité : indice i (0..CLASSES-2), fraction f et du/dt.
fn classe(t: f64, lo: f64, hi: f64, n: usize) -> (usize, f64, f64) {
    let s = (n - 1) as f64 / (hi - lo).max(1e-12);
    let u = ((t - lo) * s).clamp(0.0, (n - 1) as f64);
    let inside = t > lo && t < hi;
    let i = (u.floor() as usize).min(n - 2);
    (i, u - i as f64, if inside { s } else { 0.0 })
}

/// IMN (H(a) + H(b)) / H(a, b) à histogramme bilinéaire, et sa dérivée par rapport à chaque b_k.
pub fn nmi_and_grad(a: &[f64], b: &[f64], range_a: (f64, f64), range_b: (f64, f64), n: usize) -> (f64, Vec<f64>) {
    let m = a.len() as f64;
    let ca: Vec<_> = a.iter().map(|&x| classe(x, range_a.0, range_a.1, n)).collect();
    let cb: Vec<_> = b.iter().map(|&x| classe(x, range_b.0, range_b.1, n)).collect();
    let mut p = vec![0.0; n * n];
    for (&(ia, fa, _), &(ib, fb, _)) in ca.iter().zip(&cb) {
        for (da, wa) in [(0, 1.0 - fa), (1, fa)] {
            for (db, wb) in [(0, 1.0 - fb), (1, fb)] {
                p[(ia + da) * n + ib + db] += wa * wb / m;
            }
        }
    }
    let mut pa = vec![0.0; n];
    let mut pb = vec![0.0; n];
    for i in 0..n {
        for j in 0..n {
            pa[i] += p[i * n + j];
            pb[j] += p[i * n + j];
        }
    }
    let ent = |q: &[f64]| -q.iter().filter(|&&x| x > 0.0).map(|&x| x * x.ln()).sum::<f64>();
    let (ha, hb, hab) = (ent(&pa), ent(&pb), ent(&p));
    let nmi = (ha + hb) / hab;
    // dH/dq = −(ln q + 1)
    let gq = |q: f64| if q > 0.0 { -(q.ln() + 1.0) } else { 0.0 };
    let grad = ca
        .iter()
        .zip(&cb)
        .map(|(&(ia, fa, _), &(ib, _, s))| {
            if s == 0.0 {
                return 0.0;
            }
            // d w_b0 / db = −s, d w_b1 / db = +s ; p reçoit wa · wb / m
            let dhb = (gq(pb[ib + 1]) - gq(pb[ib])) * s / m;
            let mut dhab = 0.0;
            for (da, wa) in [(0, 1.0 - fa), (1, fa)] {
                dhab += wa * (gq(p[(ia + da) * n + ib + 1]) - gq(p[(ia + da) * n + ib])) * s / m;
            }
            (dhb * hab - (ha + hb) * dhab) / (hab * hab)
        })
        .collect();
    (nmi, grad)
}

pub struct ImageTerm {
    pub target: Image,
    /// Repère de calcul -> mm : p_mm = A · x + b.
    pub a: [[f64; 3]; 3],
    pub b: [f64; 3],
    /// Points : (nœuds, poids barycentriques).
    pub points: Vec<([usize; 4], [f64; 4])>,
    pub source: Vec<f64>,
    pub range_s: (f64, f64),
    pub range_t: (f64, f64),
    pub classes: usize,
    pub w_img: f64,
    /// Barrière : tétraèdres, inverse de D(X) de référence, seuil τ, poids.
    pub tets: Vec<[usize; 4]>,
    pub dref_inv: Vec<[[f64; 3]; 3]>,
    pub tau: f64,
    pub w_jac: f64,
}

fn det3(m: [[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn inv3(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let d = det3(m);
    if d.abs() < 1e-300 {
        return None;
    }
    let c = |r0: usize, c0: usize, r1: usize, c1: usize| m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0];
    Some([
        [c(1, 1, 2, 2) / d, -c(0, 1, 2, 2) / d, c(0, 1, 1, 2) / d],
        [-c(1, 0, 2, 2) / d, c(0, 0, 2, 2) / d, -c(0, 0, 1, 2) / d],
        [c(1, 0, 2, 1) / d, -c(0, 0, 2, 1) / d, c(0, 0, 1, 1) / d],
    ])
}

/// D_e(x) : colonnes x1 − x0, x2 − x0, x3 − x0.
fn edges(x: &[[f64; 3]], t: [usize; 4]) -> [[f64; 3]; 3] {
    std::array::from_fn(|r| std::array::from_fn(|c| x[t[c + 1]][r] - x[t[0]][r]))
}

impl ImageTerm {
    /// Construit le terme : points aux nœuds et aux barycentres, intensités source lues à la position de référence `xref`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        source: &Image,
        target: Image,
        a: [[f64; 3]; 3],
        b: [f64; 3],
        xref: &[[f64; 3]],
        tets: &[[usize; 4]],
        w_img: f64,
        w_jac: f64,
        tau: f64,
    ) -> Self {
        let mut points: Vec<([usize; 4], [f64; 4])> =
            (0..xref.len()).map(|i| ([i, i, i, i], [1.0, 0.0, 0.0, 0.0])).collect();
        points.extend(tets.iter().map(|&t| (t, [0.25; 4])));
        let mm =
            |p: [f64; 3]| -> [f64; 3] { std::array::from_fn(|r| (0..3).map(|c| a[r][c] * p[c]).sum::<f64>() + b[r]) };
        let pos = |(n, l): &([usize; 4], [f64; 4])| -> [f64; 3] {
            std::array::from_fn(|d| (0..4).map(|j| l[j] * xref[n[j]][d]).sum())
        };
        let src: Vec<f64> = points.iter().map(|q| source.sample(mm(pos(q))).0).collect();
        let tgt: Vec<f64> = points.iter().map(|q| target.sample(mm(pos(q))).0).collect();
        let range = |v: &[f64]| {
            let mut s: Vec<f64> = v.to_vec();
            s.sort_by(f64::total_cmp);
            (s[s.len() / 200], s[s.len() - 1 - s.len() / 200])
        };
        let dref_inv = tets
            .iter()
            .map(|&t| inv3(edges(xref, t)).unwrap_or([[0.0; 3]; 3]))
            .collect();
        ImageTerm {
            range_s: range(&src),
            range_t: range(&tgt),
            target,
            a,
            b,
            points,
            source: src,
            classes: 32,
            w_img,
            tets: tets.to_vec(),
            dref_inv,
            tau,
            w_jac,
        }
    }

    /// Perte et gradient par rapport à x (repère de calcul).
    pub fn eval(&self, x: &[[f64; 3]]) -> (f64, Vec<[f64; 3]>) {
        let mut g = vec![[0.0; 3]; x.len()];
        let mut loss = 0.0;
        if self.w_img > 0.0 {
            let mut t = Vec::with_capacity(self.points.len());
            let mut gt = Vec::with_capacity(self.points.len());
            for (n, l) in &self.points {
                let p: [f64; 3] = std::array::from_fn(|d| (0..4).map(|j| l[j] * x[n[j]][d]).sum());
                let pm: [f64; 3] =
                    std::array::from_fn(|r| (0..3).map(|c| self.a[r][c] * p[c]).sum::<f64>() + self.b[r]);
                let (v, gm) = self.target.sample(pm);
                t.push(v);
                // d t / d p = A^T ∇T(mm)
                gt.push(std::array::from_fn::<f64, 3, _>(|c| {
                    (0..3).map(|r| self.a[r][c] * gm[r]).sum()
                }));
            }
            let (nmi, dn) = nmi_and_grad(&self.source, &t, self.range_s, self.range_t, self.classes);
            loss -= self.w_img * nmi;
            for (k, (n, l)) in self.points.iter().enumerate() {
                for j in 0..4 {
                    for d in 0..3 {
                        g[n[j]][d] -= self.w_img * dn[k] * l[j] * gt[k][d];
                    }
                }
            }
        }
        if self.w_jac > 0.0 {
            for (e, &t) in self.tets.iter().enumerate() {
                let dx = edges(x, t);
                let ri = self.dref_inv[e];
                let jac = det3(dx) * det3(ri);
                if jac >= self.tau {
                    continue;
                }
                if jac <= 0.0 {
                    loss += f64::INFINITY;
                    continue;
                }
                loss += -self.w_jac * (jac / self.tau).ln();
                // d(−ln det D)/dD = −D^{-T}
                let Some(di) = inv3(dx) else { continue };
                for c in 0..3 {
                    for r in 0..3 {
                        let v = -self.w_jac * di[c][r];
                        g[t[c + 1]][r] += v;
                        g[t[0]][r] -= v;
                    }
                }
            }
        }
        (loss, g)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image_lisse(n: usize, shift: f64) -> Image {
        let mut data = Vec::with_capacity(n * n * n);
        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    let (x, y, z) = (i as f64 - shift, j as f64, k as f64);
                    data.push((100.0 * (0.3 * x).sin() * (0.2 * y).cos() + 2.0 * z + 50.0) as f32);
                }
            }
        }
        Image {
            dims: [n; 3],
            data,
            mm_vox: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        }
    }

    fn cube() -> (Vec<[f64; 3]>, Vec<[usize; 4]>) {
        let mut x = Vec::new();
        for k in 0..4 {
            for j in 0..4 {
                for i in 0..4 {
                    x.push([4.0 + 3.0 * i as f64, 4.0 + 3.0 * j as f64, 4.0 + 3.0 * k as f64]);
                }
            }
        }
        let id = |i: usize, j: usize, k: usize| i + 4 * (j + 4 * k);
        let mut t = Vec::new();
        for k in 0..3 {
            for j in 0..3 {
                for i in 0..3 {
                    let c = [
                        id(i, j, k),
                        id(i + 1, j, k),
                        id(i, j + 1, k),
                        id(i + 1, j + 1, k),
                        id(i, j, k + 1),
                        id(i + 1, j, k + 1),
                        id(i, j + 1, k + 1),
                        id(i + 1, j + 1, k + 1),
                    ];
                    for tt in [
                        [0, 1, 3, 7],
                        [0, 1, 5, 7],
                        [0, 2, 3, 7],
                        [0, 2, 6, 7],
                        [0, 4, 5, 7],
                        [0, 4, 6, 7],
                    ] {
                        t.push([c[tt[0]], c[tt[1]], c[tt[2]], c[tt[3]]]);
                    }
                }
            }
        }
        // orientation positive
        for e in t.iter_mut() {
            if det3(edges(&x, *e)) < 0.0 {
                e.swap(2, 3);
            }
        }
        (x, t)
    }

    #[test]
    fn imn_maximale_pour_des_images_identiques() {
        let (x, t) = cube();
        let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let same = ImageTerm::new(
            &image_lisse(20, 0.0),
            image_lisse(20, 0.0),
            id,
            [0.0; 3],
            &x,
            &t,
            1.0,
            0.0,
            0.2,
        );
        let shifted = ImageTerm::new(
            &image_lisse(20, 0.0),
            image_lisse(20, 3.0),
            id,
            [0.0; 3],
            &x,
            &t,
            1.0,
            0.0,
            0.2,
        );
        assert!(
            same.eval(&x).0 < shifted.eval(&x).0,
            "−IMN plus basse quand les images coïncident"
        );
    }

    #[test]
    fn gradient_contre_differences_finies() {
        let (x, t) = cube();
        let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let term = ImageTerm::new(
            &image_lisse(20, 0.0),
            image_lisse(20, 1.5),
            id,
            [0.0; 3],
            &x,
            &t,
            1.0,
            0.0,
            0.2,
        );
        // direction lisse, déplacement petit
        let d: Vec<[f64; 3]> = x
            .iter()
            .map(|p| [(0.1 * p[1]).sin(), (0.13 * p[2]).cos(), (0.07 * p[0]).sin()])
            .collect();
        let (_, g) = term.eval(&x);
        let an: f64 = g
            .iter()
            .zip(&d)
            .map(|(a, b)| a[0] * b[0] + a[1] * b[1] + a[2] * b[2])
            .sum();
        let h = 1e-4;
        let xp: Vec<[f64; 3]> = x
            .iter()
            .zip(&d)
            .map(|(p, q)| std::array::from_fn(|k| p[k] + h * q[k]))
            .collect();
        let xm: Vec<[f64; 3]> = x
            .iter()
            .zip(&d)
            .map(|(p, q)| std::array::from_fn(|k| p[k] - h * q[k]))
            .collect();
        let fd = (term.eval(&xp).0 - term.eval(&xm).0) / (2.0 * h);
        assert!(
            (fd / an - 1.0).abs() < 2e-2,
            "différence finie {fd:e}, analytique {an:e}"
        );
    }

    #[test]
    fn barriere_nulle_au_repos_et_gradient() {
        let (x, t) = cube();
        let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let term = ImageTerm::new(
            &image_lisse(20, 0.0),
            image_lisse(20, 0.0),
            id,
            [0.0; 3],
            &x,
            &t,
            0.0,
            1.0,
            0.5,
        );
        assert_eq!(term.eval(&x).0, 0.0);
        // écrasement d'un nœud intérieur vers un voisin : la barrière s'active
        let mut y = x.clone();
        let i = 1 + 4 * (1 + 4);
        y[i] = [y[i][0] + 2.4, y[i][1] + 2.4, y[i][2] + 2.4];
        let (l, g) = term.eval(&y);
        assert!(l > 0.0);
        let d: Vec<[f64; 3]> = (0..y.len())
            .map(|k| if k == i { [1.0, -0.5, 0.3] } else { [0.0; 3] })
            .collect();
        let an: f64 = g
            .iter()
            .zip(&d)
            .map(|(a, b)| a[0] * b[0] + a[1] * b[1] + a[2] * b[2])
            .sum();
        let h = 1e-6;
        let mv = |s: f64| -> Vec<[f64; 3]> {
            y.iter()
                .zip(&d)
                .map(|(p, q)| std::array::from_fn(|k| p[k] + s * q[k]))
                .collect()
        };
        let fd = (term.eval(&mv(h)).0 - term.eval(&mv(-h)).0) / (2.0 * h);
        assert!(
            (fd / an - 1.0).abs() < 1e-4,
            "différence finie {fd:e}, analytique {an:e}"
        );
    }
}
