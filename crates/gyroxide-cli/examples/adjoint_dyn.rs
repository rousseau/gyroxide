//! Adjoint discret de la dynamique : gradient d'une perte sur l'état final d'un intervalle par rapport à la
//! croissance a de la table (ligne du nœud de fin) et à l'état de départ (positions, vitesses).
//!
//! Brique du multiple shooting (raccord des états entre intervalles) : `adjoint_week` dérive l'équilibre ; ici on
//! dérive la trajectoire elle-même, pas par pas.
//!
//!     adjoint_dyn <config.toml> <mesh.mesh> <checkpoint> <prep> <sortie> --steps N
//!         [--every M] [--backend wgpu|ndarray] [--fd eps] [--fd-state eps]
//!
//! Schéma avant (gyroxide-sim, Euler semi-implicite amorti, masse rho Vn0) :
//!     v' = c v + (dt / rho) F(x, s) / Vn0(s),   c = 1 - dt d / rho,      x' = x + dt v'
//! où s = g_m a_t est la croissance par tétraèdre de l'étape (calculée au pas précédent). L'état transporté se réduit
//! à (x, v) : g_m ne dépend que de la configuration de référence et de t. Adjoint, du dernier pas au premier :
//!     g = lv + dt lx,  mu = (dt / rho) g,
//!     lx <- lx + [d(F / Vn0)/dx]^T mu,   lv <- c g,   ls += [d(F / Vn0)/ds]^T mu
//! La partie élastique se dérive par l'autodiff de Burn (un `backward()` par pas, sur la branche régulière) ; le
//! contact et le plan médian, symétriques, par différences finies centrées de `non_elastic_force`. Les listes de
//! contact sont tenues fixes. Les états sont gardés tous les M pas et chaque tranche est rejouée en remontant.
//!
//! Perte : 0,5 somme |x_i - y_i|^2 sur les sommets de surface (cible `prep/target.npy`, unités du maillage).
//! Sorties : `grad_a.npy` (par sommet de surface, via `prep/owner.npy`), `grad_x0.npy`, `grad_v0.npy`, `loss.json`.
//! `--fd eps` vérifie le gradient en a sur une direction lisse ; `--fd-state eps` celui en x0.

use burn::tensor::{Device, DeviceKind, FloatDType};
use gyroxide_mesh::netgen;
use gyroxide_model::{NodalTable, Params, Schedule};
use gyroxide_sim::algebra::{floats, to_f64, V3};
use gyroxide_sim::elastic::{forces_regular_out, Thickness};
use gyroxide_sim::Simulation;
use gyroxide_validate::npy;
use std::path::{Path, PathBuf};
use std::time::Instant;

type Rows = Vec<[f64; 3]>;

struct Run {
    sim: Simulation,
    ad: Simulation,
    /// Table a (lignes par nœud de temps, non mises à l'échelle) et son nœud de fin, modifiable.
    a_rows: Vec<f64>,
    h_rows: Vec<f64>,
    core: Option<Vec<f64>>,
    knots: Vec<f64>,
    knot: usize,
    a_scale: f64,
    n_nodes: usize,
    gp0: Vec<f64>,
    t0: f64,
    step0: usize,
}

impl Run {
    fn set_table(&mut self, params: &Params) {
        for s in [&mut self.sim, &mut self.ad] {
            let t = NodalTable::new(&params.schedule, &self.a_rows, &self.h_rows, self.n_nodes).unwrap();
            let t = match &self.core {
                Some(c) => t.with_core(c).unwrap(),
                None => t,
            };
            s.set_nodal_table(t);
        }
    }

    fn reset(&mut self, x0: &Rows, v0: &Rows) {
        self.sim.restore(x0, v0, &self.gp0, self.t0, self.step0);
    }

    /// Poids de la ligne `knot` dans a(t) (interpolation linéaire entre nœuds de temps).
    fn weight(&self, t: f64) -> f64 {
        let (k, kn) = (self.knot, &self.knots);
        if k == 0 && t <= kn[0] {
            return 1.0;
        }
        if k > 0 && t >= kn[k - 1] && t <= kn[k] {
            return (t - kn[k - 1]) / (kn[k] - kn[k - 1]);
        }
        if k + 1 < kn.len() && t > kn[k] && t <= kn[k + 1] {
            return (kn[k + 1] - t) / (kn[k + 1] - kn[k]);
        }
        0.0
    }
}

fn read(p: &Path) -> Vec<f64> {
    npy::read(p).unwrap().data
}

fn dot(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(u, v)| u[0] * v[0] + u[1] * v[1] + u[2] * v[2])
        .sum()
}

fn axpy(y: &mut [[f64; 3]], a: f64, x: &[[f64; 3]]) {
    for (u, v) in y.iter_mut().zip(x) {
        for d in 0..3 {
            u[d] += a * v[d];
        }
    }
}

/// Perte sur l'état final et son gradient en x.
fn loss(x: &[[f64; 3]], target: &[[f64; 3]]) -> (f64, Rows) {
    let mut g = vec![[0.0; 3]; x.len()];
    let mut l = 0.0;
    for (i, y) in target.iter().enumerate() {
        for d in 0..3 {
            let e = x[i][d] - y[d];
            l += 0.5 * e * e;
            g[i][d] = e;
        }
    }
    (l, g)
}

/// Dynamique de `n` pas depuis l'état de départ ; renvoie l'état final et, si `every > 0`, les états
/// (x, v, croissance, t, pas) au début de chaque tranche de `every` pas.
#[allow(clippy::type_complexity)]
fn forward(
    r: &mut Run,
    x0: &Rows,
    v0: &Rows,
    n: usize,
    every: usize,
) -> (Rows, Vec<(Rows, Rows, Vec<f64>, f64, usize)>) {
    r.reset(x0, v0);
    let mut cks = Vec::new();
    for i in 0..n {
        if every > 0 && i % every == 0 {
            cks.push((
                r.sim.positions(),
                r.sim.v.to_rows(),
                r.sim.growth_state(),
                r.sim.t,
                r.sim.step,
            ));
        }
        r.sim.step();
    }
    (r.sim.positions(), cks)
}

/// [d(F/Vn0)/dx]^T mu et [d(F/Vn0)/ds]^T mu (partie élastique, autodiff), et Vn0.
fn vjp_elastic(
    ad: &mut Simulation,
    x: &[[f64; 3]],
    s: &[f64],
    t: f64,
    mu: &[[f64; 3]],
    nonel: &[[f64; 3]],
) -> (Rows, Vec<f64>, Vec<f64>) {
    ad.t = t; // la croissance du cœur dépend du temps
    let dev = ad.device.clone();
    let xv = V3::from_rows(x, &dev);
    let xv = V3 {
        x: xv.x.require_grad(),
        y: xv.y.require_grad(),
        z: xv.z.require_grad(),
    };
    let st = floats(s, &dev).require_grad();
    let h = floats(&ad.tet_thickness(t), &dev);
    let mat = ad.params.material_at(t);
    let out = forces_regular_out(
        ad.precomputed(),
        &mat,
        &xv,
        &st,
        &Thickness::PerTet(h),
        ad.core_growth().as_ref(),
        ad.radial_growth().as_ref(),
        std::env::var("ADJ_REGULAR").is_ok(),
    );
    let mv = V3::from_rows(mu, &dev);
    // Le contact et le plan médian ne dépendent pas de s mais sont divisés par la masse Vn0(s) : ils entrent dans
    // la dérivée en s (leur dérivée en x est faite à part, vjp_contact).
    let ne = V3::from_rows(nonel, &dev);
    let inv = out.vn0.clone().recip();
    let l = ((out.force.x.clone() + ne.x) * mv.x * inv.clone()).sum()
        + ((out.force.y + ne.y) * mv.y * inv.clone()).sum()
        + ((out.force.z + ne.z) * mv.z * inv).sum();
    let vn0 = to_f64(out.vn0.clone().detach());
    if std::env::var("ADJ_DEBUG").is_ok() {
        let fx = to_f64(out.force.x.clone().detach());
        println!(
            "    debug : force NaN {}, vn0 NaN {}",
            fx.iter().filter(|v| !v.is_finite()).count(),
            vn0.iter().filter(|v| !v.is_finite()).count()
        );
    }
    let grads = l.backward();
    let gx: [Vec<f64>; 3] = [&xv.x, &xv.y, &xv.z].map(|c| to_f64(c.grad(&grads).expect("gradient en x")));
    // Éléments retournés : la branche régulière y donne NaN, mis à zéro (comme adjoint_week).
    let f0 = |v: f64| if v.is_finite() { v } else { 0.0 };
    if std::env::var("ADJ_DEBUG").is_ok() {
        let gs_raw = to_f64(st.grad(&grads).expect("gradient en s"));
        println!(
            "    debug : gs non finis {} / {}, gx non finis {}",
            gs_raw.iter().filter(|v| !v.is_finite()).count(),
            gs_raw.len(),
            gx[0].iter().filter(|v| !v.is_finite()).count()
        );
    }
    let gx = (0..x.len())
        .map(|i| [f0(gx[0][i]), f0(gx[1][i]), f0(gx[2][i])])
        .collect();
    let gs = to_f64(st.grad(&grads).expect("gradient en s"))
        .into_iter()
        .map(f0)
        .collect();
    (gx, gs, vn0)
}

/// [dN/dx]^T w pour les forces non élastiques (contact, plan médian), symétriques : différences centrées.
fn vjp_contact(sim: &Simulation, x: &[[f64; 3]], w: &[[f64; 3]]) -> Rows {
    let nw = dot(w, w).sqrt();
    if nw == 0.0 {
        return vec![[0.0; 3]; x.len()];
    }
    let e = 1e-6 / nw;
    let mut xp = x.to_vec();
    axpy(&mut xp, e, w);
    let mut xm = x.to_vec();
    axpy(&mut xm, -e, w);
    let (fp, fm) = (sim.non_elastic_force(&xp), sim.non_elastic_force(&xm));
    fp.iter()
        .zip(&fm)
        .map(|(a, b)| std::array::from_fn(|d| (a[d] - b[d]) / (2.0 * e)))
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let pos: Vec<&String> = args.iter().skip(1).filter(|a| !a.starts_with("--")).collect();
    let opt = |k: &str| args.iter().position(|a| a == k).map(|i| args[i + 1].clone());
    let flag = |k: &str, d: f64| opt(k).map_or(d, |v| v.parse().unwrap());
    let (cfg, mesh_path, ckpt, prep, out) = (
        PathBuf::from(pos[0]),
        PathBuf::from(pos[1]),
        PathBuf::from(pos[2]),
        PathBuf::from(pos[3]),
        PathBuf::from(pos[4]),
    );
    std::fs::create_dir_all(&out).unwrap();
    let n = flag("--steps", 1000.0) as usize;
    let every = flag("--every", 200.0) as usize;
    let params = Params::load(&cfg).unwrap();
    let Schedule::Nodal {
        t: knots,
        a: a_path,
        h: h_path,
        core: core_path,
        a_scale,
        ..
    } = &params.schedule
    else {
        panic!("adjoint_dyn : table nodale (law = \"nodal\") attendue");
    };
    let device = match opt("--backend").as_deref() {
        None | Some("wgpu") => Device::wgpu(DeviceKind::DefaultDevice),
        Some("ndarray") => {
            #[allow(deprecated)]
            let mut d = Device::ndarray();
            d.configure(FloatDType::F64).expect("NdArray en f64");
            d
        }
        Some(b) => panic!("--backend {b} : wgpu ou ndarray"),
    };
    let mesh = netgen::read(&mesh_path).unwrap();
    let n_nodes = mesh.n_nodes();
    let sim = Simulation::new(mesh.clone(), params.clone(), device.clone()).unwrap();
    let ad = Simulation::new(mesh.clone(), params.clone(), device.autodiff()).unwrap();
    let x0 = npy::read(ckpt.join("x.npy")).unwrap().rows3().unwrap();
    let v0 = npy::read(ckpt.join("v.npy")).unwrap().rows3().unwrap();
    let st: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(ckpt.join("state.json")).unwrap()).unwrap();
    let t0 = st["t"].as_f64().unwrap();
    let mut r = Run {
        sim,
        ad,
        a_rows: read(Path::new(a_path)),
        h_rows: read(Path::new(h_path)),
        core: core_path.as_ref().map(|p| read(Path::new(p))),
        knots: knots.clone(),
        knot: 0,
        a_scale: *a_scale,
        n_nodes,
        gp0: read(&ckpt.join("growth_prev.npy")),
        t0,
        step0: st["step"].as_u64().unwrap() as usize,
    };
    // Nœud de temps dérivé : le premier après le départ (fin de l'intervalle).
    r.knot = match opt("--knot") {
        Some(k) => k.parse().unwrap(),
        None => knots
            .iter()
            .position(|&k| k > t0 + 1e-9)
            .expect("aucun nœud après le départ"),
    };
    r.set_table(&params);
    let dt = r.sim.dt();
    let (rho, damp) = (params.dynamics.density, params.dynamics.damping);
    let c = 1.0 - dt * damp / rho;
    let target = npy::read(prep.join("target.npy")).unwrap().rows3().unwrap();
    let owner: Vec<usize> = read(&prep.join("owner.npy")).iter().map(|&v| v as usize).collect();
    let n_surf = owner.iter().max().unwrap() + 1;
    let tets: Vec<[u32; 4]> = mesh.tets.clone();
    println!(
        "{} nœuds, {} tétraèdres, {n} pas (dt = {dt:.3e}), tranches de {every}, nœud de temps {} (t = {:.4})",
        n_nodes,
        tets.len(),
        r.knot,
        knots[r.knot]
    );

    if std::env::var("ADJ_STEPTEST").is_ok() {
        // Un pas : v1 = c v0 + (dt/rho) F(x0, s)/Vn0(s) ; contrôle de [d v1 / d s]^T m par différences finies en s.
        let (x0, v0, s0, t0) = if std::env::var("ADJ_AT1").is_ok() {
            r.reset(&x0, &v0);
            r.sim.step();
            (r.sim.positions(), r.sim.v.to_rows(), r.sim.growth_state(), r.sim.t)
        } else {
            (x0.clone(), v0.clone(), r.gp0.clone(), t0)
        };
        let ns_m: usize = std::env::var("ADJ_STEPTEST").unwrap().parse().unwrap_or(n_nodes);
        let m: Rows = (0..n_nodes)
            .map(|i| {
                if i < ns_m {
                    [((i as f64) * 0.37).sin(), ((i as f64) * 0.11).cos(), 0.3]
                } else {
                    [0.0; 3]
                }
            })
            .collect();
        let d: Vec<f64> = (0..s0.len()).map(|j| ((j as f64) * 0.61).sin()).collect();
        let mu: Rows = m.iter().map(|v| v.map(|a| a * dt / rho)).collect();
        let (_, gs, _) = vjp_elastic(&mut r.ad, &x0, &s0, t0, &mu, &r.sim.non_elastic_force(&x0));
        let an: f64 = gs.iter().zip(&d).map(|(a, b)| a * b).sum();
        let e = 1e-4;
        let mut val = [0.0; 2];
        for (k, sg) in [1.0, -1.0].iter().enumerate() {
            let sp: Vec<f64> = s0.iter().zip(&d).map(|(a, b)| a + sg * e * b).collect();
            r.sim.restore(&x0, &v0, &sp, t0, r.step0);
            r.sim.step();
            val[k] = dot(&r.sim.v.to_rows(), &m);
        }
        println!(
            "contrôle d'un pas en s : différences finies {:.6e}, autodiff {an:.6e}",
            (val[0] - val[1]) / (2.0 * e)
        );
        return;
    }
    if std::env::var("ADJ_GROWTHTEST").is_ok() {
        // s_1 = g_m(t0) a_tet(t0) : variation mesurée contre prédite pour une perturbation de la ligne `knot`.
        let d: Vec<f64> = (0..n_surf).map(|i| ((i as f64) * 0.618).sin()).collect();
        let e = 1e-2;
        let row = r.knot * n_nodes;
        let base = r.a_rows.clone();
        let mut s1 = Vec::new();
        for sg in [1.0, -1.0] {
            r.a_rows = base.clone();
            for i in 0..n_nodes {
                r.a_rows[row + i] += sg * e * d[owner[i]];
            }
            r.set_table(&params);
            r.reset(&x0, &v0);
            r.sim.step();
            s1.push(r.sim.growth_state());
        }
        let gm = r.sim.cortical_indicator(t0);
        let wgt = r.weight(t0) * r.a_scale;
        let (mut num, mut den, mut cr) = (0.0, 0.0, 0.0);
        for (j, t) in tets.iter().enumerate() {
            let meas = (s1[0][j] - s1[1][j]) / (2.0 * e);
            let pred = gm[j] * wgt * 0.25 * t.iter().map(|&i| d[owner[i as usize]]).sum::<f64>();
            num += meas * pred;
            den += pred * pred;
            cr += meas * meas;
        }
        println!(
            "croissance : pente mesurée/prédite {:.4}, corrélation {:.4}, poids {wgt:.4}",
            num / den,
            num / (den * cr).sqrt()
        );
        return;
    }
    if std::env::var("ADJ_S1TEST").is_ok() {
        // Deux pas : dL/ds1 par différences finies (s1 imposé au second pas) contre l'adjoint.
        r.reset(&x0, &v0);
        r.sim.step();
        let (x1, v1, s1, t1, st1) = (
            r.sim.positions(),
            r.sim.v.to_rows(),
            r.sim.growth_state(),
            r.sim.t,
            r.sim.step,
        );
        r.sim.step();
        let (_, lx) = loss(&r.sim.positions(), &target);
        let mu: Rows = lx.iter().map(|v| v.map(|a| a * dt * dt / rho)).collect();
        let (_, gs, _) = vjp_elastic(&mut r.ad, &x1, &s1, t1, &mu, &r.sim.non_elastic_force(&x1));
        let d: Vec<f64> = (0..s1.len()).map(|j| ((j as f64) * 0.61).sin()).collect();
        let an: f64 = gs.iter().zip(&d).map(|(a, b)| a * b).sum();
        for e in [1e-2, 1e-3] {
            let mut val = [0.0; 2];
            for (k, sg) in [1.0, -1.0].iter().enumerate() {
                let sp: Vec<f64> = s1.iter().zip(&d).map(|(a, b)| a + sg * e * b).collect();
                r.sim.restore(&x1, &v1, &sp, t1, st1);
                r.sim.step();
                val[k] = loss(&r.sim.positions(), &target).0;
            }
            println!(
                "dL/ds1 : différences finies (e = {e}) {:.6e}, adjoint {an:.6e}",
                (val[0] - val[1]) / (2.0 * e)
            );
        }
        return;
    }
    // Avant.
    let tf = Instant::now();
    let (xn, cks) = forward(&mut r, &x0, &v0, n, every);
    let (l0, gxn) = loss(&xn, &target);
    println!("avant : {:.1} s, perte {l0:.6e}", tf.elapsed().as_secs_f64());

    // Arrière.
    let tb = Instant::now();
    let mut lx = gxn;
    let mut lv = vec![[0.0; 3]; n_nodes];
    let mut g_tet = vec![0.0; tets.len()];
    for (seg, (xc, vc, gc, tc, sc)) in cks.iter().enumerate().rev() {
        let len = every.min(n - seg * every);
        // Rejeu de la tranche : états x_i et croissances s_i en début de pas, temps t_i.
        r.sim.restore(xc, vc, gc, *tc, *sc);
        let mut hist: Vec<(Rows, Vec<f64>, f64)> = Vec::with_capacity(len);
        for _ in 0..len {
            hist.push((r.sim.positions(), r.sim.growth_state(), r.sim.t));
            r.sim.step();
        }
        for (k, (x, s, t)) in hist.iter().enumerate().rev() {
            let mut g = lv.clone();
            axpy(&mut g, dt, &lx);
            let mu: Rows = g.iter().map(|v| v.map(|a| a * dt / rho)).collect();
            let (gx, gs, vn0) = vjp_elastic(&mut r.ad, x, s, *t, &mu, &r.sim.non_elastic_force(x));
            let w: Rows = mu.iter().zip(&vn0).map(|(m, v)| m.map(|a| a / v)).collect();
            let gc_ = vjp_contact(&r.sim, x, &w);
            axpy(&mut lx, 1.0, &gx);
            axpy(&mut lx, 1.0, &gc_);
            lv = g.iter().map(|v| v.map(|a| a * c)).collect();
            // s_i = g_m(t_{i-1}) a(t_{i-1}) : dépend de la table sauf au premier pas (croissance du point de reprise).
            let global = seg * every + k;
            if global > 0 {
                let tp = t - dt;
                let wgt = r.weight(tp) * r.a_scale;
                if wgt != 0.0 {
                    let gm = r.sim.cortical_indicator(tp);
                    for (j, gsj) in gs.iter().enumerate() {
                        g_tet[j] += gsj * gm[j] * wgt;
                    }
                }
            }
        }
        if seg % 10 == 0 {
            println!(
                "  tranche {seg} : |lx| {:.3e} |lv| {:.3e}, {:.0} s",
                dot(&lx, &lx).sqrt(),
                dot(&lv, &lv).sqrt(),
                tb.elapsed().as_secs_f64()
            );
        }
    }
    // Gradient par nœud (moyenne de tétraèdre) puis par sommet de surface (owner).
    let mut g_node = vec![0.0; n_nodes];
    for (t, g) in tets.iter().zip(&g_tet) {
        for &i in t {
            g_node[i as usize] += 0.25 * g;
        }
    }
    let mut g_a = vec![0.0; n_surf];
    for (i, g) in g_node.iter().enumerate() {
        g_a[owner[i]] += g;
    }
    println!(
        "arrière : {:.1} s, |grad a| {:.3e}",
        tb.elapsed().as_secs_f64(),
        dot_s(&g_a, &g_a).sqrt()
    );
    let w3 = |p: PathBuf, x: &Rows| {
        let flat: Vec<f64> = x.iter().flatten().copied().collect();
        npy::write_f64(p, &[x.len(), 3], &flat).unwrap();
    };
    npy::write_f64(out.join("grad_a.npy"), &[n_surf], &g_a).unwrap();
    w3(out.join("grad_x0.npy"), &lx);
    w3(out.join("grad_v0.npy"), &lv);
    w3(out.join("x_final.npy"), &xn);
    let mut report = serde_json::json!({"loss": l0, "steps": n, "dt": dt});

    // Vérification par différences finies.
    if let Some(eps) = opt("--fd").map(|v| v.parse::<f64>().unwrap()) {
        let d: Vec<f64> = (0..n_surf).map(|i| ((i as f64) * 0.618).sin()).collect();
        let row = r.knot * n_nodes;
        let base = r.a_rows.clone();
        let mut lf = [0.0; 2];
        for (k, sg) in [1.0, -1.0].iter().enumerate() {
            r.a_rows = base.clone();
            for i in 0..n_nodes {
                r.a_rows[row + i] += sg * eps * d[owner[i]];
            }
            r.set_table(&params);
            lf[k] = loss(&forward(&mut r, &x0, &v0, n, 0).0, &target).0;
        }
        r.a_rows = base;
        r.set_table(&params);
        let fd = (lf[0] - lf[1]) / (2.0 * eps);
        let an = dot_s(&g_a, &d);
        println!(
            "contrôle a : différences finies {fd:.6e}, adjoint {an:.6e}, écart relatif {:.2e}",
            (fd - an).abs() / fd.abs().max(1e-30)
        );
        report["fd_a"] = serde_json::json!({"eps": eps, "fd": fd, "adjoint": an});
    }
    if let Some(eps) = opt("--fd-state").map(|v| v.parse::<f64>().unwrap()) {
        let d: Rows = (0..n_nodes)
            .map(|i| {
                let p = x0[i];
                [(7.0 * p[1]).sin(), (5.0 * p[2]).sin(), (6.0 * p[0]).sin()]
            })
            .collect();
        let mut lf = [0.0; 2];
        for (k, sg) in [1.0, -1.0].iter().enumerate() {
            let mut xp = x0.clone();
            axpy(&mut xp, sg * eps, &d);
            lf[k] = loss(&forward(&mut r, &xp, &v0, n, 0).0, &target).0;
        }
        let fd = (lf[0] - lf[1]) / (2.0 * eps);
        let an = dot(&lx, &d);
        println!(
            "contrôle x0 : différences finies {fd:.6e}, adjoint {an:.6e}, écart relatif {:.2e}",
            (fd - an).abs() / fd.abs().max(1e-30)
        );
        report["fd_x0"] = serde_json::json!({"eps": eps, "fd": fd, "adjoint": an});
    }
    std::fs::write(out.join("loss.json"), serde_json::to_string_pretty(&report).unwrap()).unwrap();
}

fn dot_s(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
