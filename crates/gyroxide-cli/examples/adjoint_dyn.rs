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
//! Sorties : `grad_a.npy` (ligne de fin, par sommet de surface, via `prep/owner.npy`), `grad_a_start.npy` (ligne de départ), `grad_x0.npy`, `grad_v0.npy`, `loss.json`.
//! `--fd eps` vérifie le gradient en a sur une direction lisse ; `--fd-state eps` celui en x0.

use burn::tensor::{Device, DeviceKind, FloatDType};
use gyroxide_mesh::netgen;
use gyroxide_model::{NodalTable, Params, Schedule};
use gyroxide_sim::algebra::{floats, scalar, to_f64, T1, V3};
use gyroxide_sim::elastic::{
    forces_regular_out, gather_nodes, gather_v3, n_irregular_split, regular_mask_split, tet_forces_split,
    tet_volumes_split, Thickness,
};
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
    /// Calendrier de pas fixé d'avance : facteur de pas de base, et (M, f) = facteur multiplié par f à partir du pas M
    /// de l'intervalle (--dt-switch M --dt-mult f). Le même calendrier sert à l'aller, au rejeu et à l'adjoint.
    sf0: f64,
    sched: Option<(usize, f64)>,
}

impl Run {
    /// Facteur de pas du pas `i` de l'intervalle (compté depuis le départ).
    fn sf_at(&self, i: usize) -> f64 {
        match self.sched {
            Some((m, f)) if i >= m => self.sf0 * f,
            _ => self.sf0,
        }
    }
    /// Règle le pas de la simulation pour le pas `i` et le renvoie.
    fn set_step(&mut self, i: usize) -> f64 {
        self.sim.params.dynamics.step_factor = self.sf_at(i);
        self.sim.dt()
    }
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
        self.weight_of(self.knot, t)
    }

    fn weight_of(&self, k: usize, t: f64) -> f64 {
        let kn = &self.knots;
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

/// Perte du multiple shooting sur l'état final : w_data/2 |x_surf - y|^2 + w_junction/2 |x - z|^2 (raccord à
/// l'état de départ z de l'intervalle suivant, tous les nœuds).
struct Loss {
    target: Rows,
    w_data: f64,
    junction: Option<(Rows, f64)>,
}

impl Loss {
    fn eval(&self, x: &[[f64; 3]]) -> (f64, Rows) {
        let (mut l, mut g) = loss(x, &self.target);
        l *= self.w_data;
        for v in g.iter_mut() {
            *v = v.map(|a| a * self.w_data);
        }
        if let Some((z, w)) = &self.junction {
            for (i, zi) in z.iter().enumerate() {
                for d in 0..3 {
                    let e = x[i][d] - zi[d];
                    l += 0.5 * w * e * e;
                    g[i][d] += w * e;
                }
            }
        }
        (l, g)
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
        r.set_step(i);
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

/// Version sur le device (sans relecture) de `vjp_elastic` : x, s, mu, nonel sur le device de la simulation ;
/// renvoie [d(F/Vn0)/dx]^T mu, [d(F/Vn0)/ds]^T mu et Vn0, sur ce device.
fn vjp_elastic_dev(ad: &mut Simulation, x: &V3, s: &T1, t: f64, mu: &V3, nonel: &V3, h: &T1) -> (V3, T1, T1) {
    ad.t = t;
    let xa = V3 {
        x: x.x.clone().autodiff().require_grad(),
        y: x.y.clone().autodiff().require_grad(),
        z: x.z.clone().autodiff().require_grad(),
    };
    let st = s.clone().autodiff().require_grad();
    let h = h.clone().autodiff();
    let mat = ad.params.material_at(t);
    let out = forces_regular_out(
        ad.precomputed(),
        &mat,
        &xa,
        &st,
        &Thickness::PerTet(h),
        ad.core_growth().as_ref(),
        ad.radial_growth().as_ref(),
        false,
    );
    let (mv, ne) = (mu.clone(), nonel.clone());
    let au = |t: &T1| t.clone().autodiff();
    let inv = out.vn0.clone().recip();
    let l = ((out.force.x.clone() + au(&ne.x)) * au(&mv.x) * inv.clone()).sum()
        + ((out.force.y.clone() + au(&ne.y)) * au(&mv.y) * inv.clone()).sum()
        + ((out.force.z.clone() + au(&ne.z)) * au(&mv.z) * inv).sum();
    let vn0 = out.vn0.clone().detach().inner();
    let prof = std::env::var("ADJ_PROF").is_ok();
    let tq = Instant::now();
    if prof {
        let _ = scalar(l.clone().inner());
        eprintln!("    avant autodiff {:.2} s", tq.elapsed().as_secs_f64());
    }
    let tq = Instant::now();
    let grads = l.backward();
    if prof {
        let _ = scalar(st.grad(&grads).unwrap().inner().sum());
        eprintln!("    backward {:.2} s", tq.elapsed().as_secs_f64());
    }
    let clean = |t: T1| {
        let t = t.inner();
        let bad = t.clone().is_nan().bool_or(t.clone().is_inf());
        t.mask_fill(bad, 0.0)
    };
    let gx = V3 {
        x: clean(xa.x.grad(&grads).expect("gradient en x")),
        y: clean(xa.y.grad(&grads).expect("gradient en x")),
        z: clean(xa.z.grad(&grads).expect("gradient en x")),
    };
    (gx, clean(st.grad(&grads).expect("gradient en s")), vn0)
}

/// Même produit que `vjp_elastic_dev`, sans select ni gather dans le graphe d'autodiff : les rassemblements
/// tétraèdres -> nœuds (Vn0, Vn, forces) et nœuds -> tétraèdres (positions, Ja) sont dérivés à la main, par des gathers
/// (la transposée d'un gather par la table ELL est un select par les sommets des tétraèdres, et inversement).
fn vjp_split(ad: &mut Simulation, x: &V3, s: &T1, t: f64, mu: &V3, nonel: &V3, h: &T1) -> (V3, T1, T1) {
    ad.t = t;
    let pre = ad.precomputed();
    let mat = ad.params.material_at(t);
    let th = Thickness::PerTet(h.clone());
    let (core, radial) = (ad.core_growth(), ad.radial_growth());
    let tn = &pre.tet_nodes;
    let xs: [V3; 4] = std::array::from_fn(|k| x.select(&tn[k]));
    let sel = |v: &T1, k: usize| v.clone().select(0, tn[k].clone());
    let mean4 = |v: &T1| (sel(v, 0) + sel(v, 1) + sel(v, 2) + sel(v, 3)) / 4.0;
    let g4 = |v: &T1| gather_nodes(pre, [v.clone(), v.clone(), v.clone(), v.clone()]);
    // Valeurs (sans graphe) : volumes nodaux et Ja.
    let (q0, q) = tet_volumes_split(pre, &mat, &xs, s, &th, core.as_ref(), radial.as_ref());
    let (vn0, vn) = (g4(&q0), g4(&q));
    let ja = mean4(&(vn.clone() / vn0.clone()));
    // Branche inverse (coûteuse en arrière) seulement s'il y a des éléments hors de la branche régulière.
    let n_irr = n_irregular_split(pre, &mat, &xs, s, &th, core.as_ref(), radial.as_ref());
    if n_irr > 0 && std::env::var("ADJ_DEBUG").is_ok() {
        eprintln!("    t = {t:.6} : {n_irr} éléments hors branche régulière");
    }
    let au = |t: &T1| t.clone().autodiff();
    let leaf = |v: &V3| V3 {
        x: v.x.clone().autodiff().require_grad(),
        y: v.y.clone().autodiff().require_grad(),
        z: v.z.clone().autodiff().require_grad(),
    };
    let clean = |t: T1| {
        let t = t.inner();
        let bad = t.clone().is_nan().bool_or(t.clone().is_inf());
        t.mask_fill(bad, 0.0)
    };
    let grad_v3 = |v: &V3, g: &burn::tensor::Gradients| V3 {
        x: clean(v.x.grad(g).expect("gradient")),
        y: clean(v.y.grad(g).expect("gradient")),
        z: clean(v.z.grad(g).expect("gradient")),
    };
    // Passe B : contributions des tétraèdres, pondérées par mu / Vn0 de leurs nœuds.
    let xb: [V3; 4] = std::array::from_fn(|k| leaf(&xs[k]));
    let sb = s.clone().autodiff().require_grad();
    let jab = ja.clone().autodiff().require_grad();
    let hb = au(h);
    let thb = Thickness::PerTet(hb);
    let cb = tet_forces_split(
        pre,
        &mat,
        &xb,
        &sb,
        &thb,
        core.as_ref(),
        radial.as_ref(),
        &jab,
        n_irr > 0,
    );
    let w = mu.mul(&vn0.clone().recip());
    // ADJ_IRR=gel : la force des tétraèdres hors branche régulière (quasi dégénérés) est tenue pour constante dans
    // l'adjoint. Leur dérivée exacte (valeurs propres presque confondues) fait diverger l'adjoint sur les longs intervalles.
    let mut gel = (n_irr > 0 && std::env::var("ADJ_IRR").as_deref() == Ok("gel")).then(|| {
        au(&regular_mask_split(
            pre,
            &mat,
            &xs,
            s,
            &th,
            core.as_ref(),
            radial.as_ref(),
        ))
    });
    // ADJ_FREEZE=<masque.npy> : 1 par tétraèdre gardé, 0 pour ceux (lames très plates) dont la force est tenue pour
    // constante dans l'adjoint. Leur raideur tangente dépasse la limite de stabilité du pas de temps linéarisé.
    if let Ok(p) = std::env::var("ADJ_FREEZE") {
        static FREEZE: std::sync::OnceLock<Vec<f64>> = std::sync::OnceLock::new();
        let m = au(&floats(FREEZE.get_or_init(|| read(Path::new(&p))), &s.device()));
        gel = Some(match gel {
            Some(g) => g * m,
            None => m,
        });
    }
    let mut lb = None;
    for (k, ck) in cb.iter().enumerate() {
        let wk = w.select(&tn[k]);
        let mut term3 = ck.x.clone() * au(&wk.x) + ck.y.clone() * au(&wk.y) + ck.z.clone() * au(&wk.z);
        if let Some(m) = &gel {
            term3 = term3 * m.clone();
        }
        let term = term3.sum();
        lb = Some(match lb {
            None => term,
            Some(a) => a + term,
        });
    }
    let force = gather_v3(
        pre,
        std::array::from_fn(|k| V3 {
            x: cb[k].x.clone().inner(),
            y: cb[k].y.clone().inner(),
            z: cb[k].z.clone().inner(),
        }),
    );
    let gb = lb.unwrap().backward();
    let gxb: [V3; 4] = std::array::from_fn(|k| grad_v3(&xb[k], &gb));
    let gsb = clean(sb.grad(&gb).expect("gradient en s"));
    let gja = clean(jab.grad(&gb).expect("gradient en Ja"));
    // Rassemblements à la main : Ja = moyenne des Vn/Vn0 des 4 nœuds ; perte = sum mu (F + N) / Vn0.
    let djn = g4(&(gja / 4.0));
    let fne = force.add(nonel);
    let inv0 = vn0.clone().recip();
    let dvn = djn.clone() * inv0.clone();
    let dvn0 = -(mu.dot(&fne) + djn * vn.clone()) * inv0.clone() * inv0;
    // q0, q entrent par les 4 nœuds du tétraèdre.
    let wq = mean4(&dvn) * 4.0;
    let wq0 = mean4(&dvn0) * 4.0;
    let xa: [V3; 4] = std::array::from_fn(|k| leaf(&xs[k]));
    let sa = s.clone().autodiff().require_grad();
    let tha = Thickness::PerTet(au(h));
    let (q0a, qa) = tet_volumes_split(pre, &mat, &xa, &sa, &tha, core.as_ref(), radial.as_ref());
    let ga = (q0a * au(&wq0) + qa * au(&wq)).sum().backward();
    let gxa: [V3; 4] = std::array::from_fn(|k| grad_v3(&xa[k], &ga));
    let gsa = clean(sa.grad(&ga).expect("gradient en s"));
    let gx = gather_v3(pre, std::array::from_fn(|k| gxb[k].add(&gxa[k])));
    (gx, gsb + gsa, vn0)
}

/// [dN/dx]^T w sur le device (différences centrées ; une relecture scalaire pour |w|).
fn vjp_contact_dev(sim: &Simulation, x: &V3, w: &V3) -> V3 {
    let nw = scalar(w.dot(w).sum()).sqrt();
    if nw == 0.0 || !nw.is_finite() {
        return V3::zeros(x.len(), &sim.device);
    }
    let e = 1e-6 / nw;
    let fp = sim.non_elastic_v(&x.add(&w.mul_scalar(e)));
    let fm = sim.non_elastic_v(&x.sub(&w.mul_scalar(e)));
    fp.sub(&fm).mul_scalar(0.5 / e)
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
        #[cfg(feature = "cuda")]
        Some("cuda") => Device::cuda(0),
        Some(b) => panic!("--backend {b} : wgpu, cuda (compilé avec --features cuda) ou ndarray"),
    };
    let mesh = netgen::read(&mesh_path).unwrap();
    let n_nodes = mesh.n_nodes();
    let sim = Simulation::new(mesh.clone(), params.clone(), device.clone()).unwrap();
    let ad = Simulation::new(mesh.clone(), params.clone(), device.autodiff()).unwrap();
    // État de départ : celui du point de reprise, ou --x0 / --v0 (variables du multiple shooting).
    let x0 = npy::read(opt("--x0").map_or(ckpt.join("x.npy"), PathBuf::from))
        .unwrap()
        .rows3()
        .unwrap();
    let v0 = npy::read(opt("--v0").map_or(ckpt.join("v.npy"), PathBuf::from))
        .unwrap()
        .rows3()
        .unwrap();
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
        sf0: params.dynamics.step_factor,
        sched: opt("--dt-switch").map(|m| {
            (
                m.parse().expect("--dt-switch : un nombre de pas"),
                flag("--dt-mult", 2.0),
            )
        }),
    };
    // Nœud de temps dérivé : le premier après le départ (fin de l'intervalle).
    r.knot = match opt("--knot") {
        Some(k) => k.parse().unwrap(),
        None => knots
            .iter()
            .position(|&k| k > t0 + 1e-9)
            .expect("aucun nœud après le départ"),
    };
    let owner: Vec<usize> = read(&prep.join("owner.npy")).iter().map(|&v| v as usize).collect();
    if let Some(p) = opt("--theta") {
        // Croissance de la ligne `knot` par sommet de surface (non mise à l'échelle), étendue aux nœuds par owner.
        let th = read(Path::new(&p));
        for (i, &o) in owner.iter().enumerate() {
            r.a_rows[r.knot * n_nodes + i] = th[o];
        }
    }
    r.set_table(&params);
    let dt = r.sim.dt();
    let dt0 = dt; // pas de base (le calendrier le multiplie)
    let (rho, damp) = (params.dynamics.density, params.dynamics.damping);
    // Cible : prep/target.npy, ou --target (déjà alignée sur le repère de la simulation, sommets de surface).
    let target = npy::read(opt("--target").map_or(prep.join("target.npy"), PathBuf::from))
        .unwrap()
        .rows3()
        .unwrap();
    let lo = Loss {
        target: target.clone(),
        w_data: flag("--w-data", 1.0),
        junction: opt("--junction").map(|p| (npy::read(&p).unwrap().rows3().unwrap(), flag("--w-junction", 1.0))),
    };
    let n_surf = owner.iter().max().unwrap() + 1;
    let tets: Vec<[u32; 4]> = mesh.tets.clone();
    println!(
        "{} nœuds, {} tétraèdres, {n} pas (dt = {dt:.3e}), tranches de {every}, nœud de temps {} (t = {:.4})",
        n_nodes,
        tets.len(),
        r.knot,
        knots[r.knot]
    );

    if std::env::var("ADJ_MICRO").is_ok() {
        // Micro-tests du coût de la rétropropagation sur le device.
        let dev = r.sim.device.clone();
        let x = r.sim.x.clone();
        let idx = burn::tensor::Tensor::<1, burn::tensor::Int>::from_data(
            burn::tensor::TensorData::new(tets.iter().map(|t| t[0] as i32).collect::<Vec<_>>(), [tets.len()]),
            &dev,
        );
        for rep in 0..3 {
            let xa = x.x.clone().autodiff().require_grad();
            let tq = Instant::now();
            let l = (xa.clone().select(0, idx.clone()) * 1.5).sum();
            let g = l.backward();
            let _ = scalar(xa.grad(&g).unwrap().inner().sum());
            eprintln!("select/scatter {rep} : {:.3} s", tq.elapsed().as_secs_f64());
            let tq = Instant::now();
            let l = (xa.clone().exp() * xa.clone().sin()).sum();
            let g = l.backward();
            let _ = scalar(xa.grad(&g).unwrap().inner().sum());
            eprintln!("élémentaire {rep} : {:.3} s", tq.elapsed().as_secs_f64());
            let tq = Instant::now();
            let mut y = xa.clone();
            for _ in 0..200 {
                y = (y * 1.0001).sin();
            }
            let g = y.sum().backward();
            let _ = scalar(xa.grad(&g).unwrap().inner().sum());
            eprintln!("200 opérations {rep} : {:.3} s", tq.elapsed().as_secs_f64());
        }
        return;
    }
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
        let (_, lx) = lo.eval(&r.sim.positions());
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
                val[k] = lo.eval(&r.sim.positions()).0;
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
    let (l0, gxn) = lo.eval(&xn);
    println!("avant : {:.1} s, perte {l0:.6e}", tf.elapsed().as_secs_f64());
    if std::env::var("ADJ_LIN").is_ok() {
        // Linéarité de la dynamique en l'état de départ : écart final / eps, et dL/deps par différences centrées.
        let d: Rows = (0..n_nodes)
            .map(|i| {
                let p = x0[i];
                [(7.0 * p[1]).sin(), (5.0 * p[2]).sin(), (6.0 * p[0]).sin()]
            })
            .collect();
        let nd = dot(&d, &d).sqrt();
        let (xr, _) = forward(&mut r, &x0, &v0, n, 0);
        let rep: f64 = xr
            .iter()
            .zip(&xn)
            .map(|(a, b)| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>())
            .sum();
        println!("répétition sans perturbation : |dx| {:.3e}", rep.sqrt());
        for eps in [1e-7, 1e-6, 1e-5, 1e-4, 1e-3] {
            let mut lf = [0.0; 2];
            let mut dx = 0.0;
            for (k, sg) in [1.0, -1.0].iter().enumerate() {
                let mut xp = x0.clone();
                axpy(&mut xp, sg * eps, &d);
                let (xe, _) = forward(&mut r, &xp, &v0, n, 0);
                lf[k] = lo.eval(&xe).0;
                if k == 0 {
                    dx = xe
                        .iter()
                        .zip(&xn)
                        .map(|(a, b)| (0..3).map(|j| (a[j] - b[j]).powi(2)).sum::<f64>())
                        .sum::<f64>()
                        .sqrt();
                }
            }
            println!(
                "eps {eps:.0e} : amplification |dx_fin| / |dx_0| {:.3e}, dL/deps {:.6e}",
                dx / (eps * nd),
                (lf[0] - lf[1]) / (2.0 * eps)
            );
        }
        return;
    }

    // Arrière.
    let tb = Instant::now();
    let dev = r.sim.device.clone();
    let mut lx = V3::from_rows(&gxn, &dev);
    let mut lv = V3::zeros(n_nodes, &dev);
    let mut g_tet = T1::zeros([tets.len()], &dev);
    // Gradient de la ligne de départ (knot - 1) : sa part dans a(t) décroît sur l'intervalle.
    let mut g_tet0 = T1::zeros([tets.len()], &dev);
    // g_m ne dépend que de l'épaisseur H(t) : recalculé tous les `every` pas.
    let mut gm_cache: Option<(f64, T1)> = None;
    let mut h_cache: Option<(f64, T1)> = None;
    let prof = std::env::var("ADJ_DEBUG").is_ok();
    let clip: Option<f64> = std::env::var("ADJ_CLIP")
        .ok()
        .map(|v| v.parse().expect("ADJ_CLIP : un nombre"));
    let (mut t_ad, mut t_ct) = (0.0, 0.0);
    for (seg, (xc, vc, gc, tc, sc)) in cks.iter().enumerate().rev() {
        let len = every.min(n - seg * every);
        // Rejeu de la tranche : états x_i et croissances s_i en début de pas, temps t_i (sur le device).
        r.sim.restore(xc, vc, gc, *tc, *sc);
        let mut hist: Vec<(V3, T1, f64)> = Vec::with_capacity(len);
        for k in 0..len {
            hist.push((r.sim.x.clone(), r.sim.growth_tensor(), r.sim.t));
            r.set_step(seg * every + k);
            r.sim.step();
        }
        for (k, (x, s, t)) in hist.iter().enumerate().rev() {
            // Pas de ce pas (calendrier) : dt et amortissement c en dépendent.
            r.set_step(seg * every + k);
            let dt = r.sim.dt();
            let c = 1.0 - dt * damp / rho;
            let g = lv.add(&lx.mul_scalar(dt));
            let mu = g.mul_scalar(dt / rho);
            let tq = Instant::now();
            let ne = r.sim.non_elastic_v(x);
            // H(t) par tétraèdre, relu tous les `every` pas (varie lentement).
            if h_cache
                .as_ref()
                .is_none_or(|(tc, _)| (tc - t).abs() > every as f64 * dt)
            {
                h_cache = Some((*t, floats(&r.sim.tet_thickness(*t), &dev)));
            }
            let hc = &h_cache.as_ref().unwrap().1;
            let (gx, gs, vn0) = if std::env::var("ADJ_OLD").is_ok() {
                vjp_elastic_dev(&mut r.ad, x, s, *t, &mu, &ne, hc)
            } else {
                vjp_split(&mut r.ad, x, s, *t, &mu, &ne, hc)
            };
            if prof {
                let _ = scalar(gs.clone().sum());
                t_ad += tq.elapsed().as_secs_f64();
            }
            let tq = Instant::now();
            let w = mu.mul(&vn0.recip());
            // Dérivée en x du contact et du plan médian : laissée de côté par défaut. Au pas de temps de la chaîne, le
            // contact rend la dynamique instable à très petite échelle (perturbation de 1e-7 amplifiée 150 fois sur
            // 4 000 pas, contractante au-dessus de 1e-4) : l'adjoint exact suit cette instabilité (x 1 500) et contredit
            // les différences finies à l'échelle utile ; sans ce terme, écart de 7 % en x0 et 0,8 % en croissance
            // (120 -> 126 j, Bibi gauche). ADJ_CONTACT=gn : tangente de Gauss-Newton ; fd : différences centrées.
            let gc_ = match std::env::var("ADJ_CONTACT").as_deref() {
                Ok("gn") => r.sim.non_elastic_tangent_v(x, &w),
                Ok("fd") => vjp_contact_dev(&r.sim, x, &w),
                _ => V3::zeros(n_nodes, &dev),
            };
            if prof {
                let _ = scalar(gc_.x.clone().sum());
                t_ct += tq.elapsed().as_secs_f64();
            }
            lx = lx.add(&gx).add(&gc_);
            lv = g.mul_scalar(c);
            // ADJ_CLIP=k : écrêtage de l'adjoint aux nœuds où il dépasse k fois sa moyenne quadratique. Des zones de
            // tétraèdres très plats rendent la dynamique linéarisée instable sur place (la dynamique directe, elle, y
            // reste bornée) ; sans écrêtage, l'adjoint y diverge sur les longs intervalles.
            if let Some(kc) = clip {
                let cl = |w: V3| {
                    let n2 = w.dot(&w);
                    let rms = (scalar(n2.clone().mean()).max(1e-300)).sqrt();
                    let f = (n2.sqrt().add_scalar(1e-30).recip() * (kc * rms)).clamp_max(1.0);
                    w.mul(&f)
                };
                lx = cl(lx);
                lv = cl(lv);
            }
            // s_i = g_m(t_{i-1}) a(t_{i-1}) : dépend de la table sauf au premier pas (croissance du point de reprise).
            let global = seg * every + k;
            if global > 0 {
                // Temps du pas précédent, avec son propre pas.
                let tp = t - r.sf_at(global - 1) / r.sf0 * dt0;
                let wgt = r.weight(tp) * r.a_scale;
                let wgt0 = if r.knot > 0 {
                    r.weight_of(r.knot - 1, tp) * r.a_scale
                } else {
                    0.0
                };
                if wgt != 0.0 || wgt0 != 0.0 {
                    if gm_cache
                        .as_ref()
                        .is_none_or(|(tc, _)| (tc - tp).abs() > every as f64 * dt)
                    {
                        gm_cache = Some((tp, floats(&r.sim.cortical_indicator(tp), &dev)));
                    }
                    let gsm = gs * gm_cache.as_ref().unwrap().1.clone();
                    g_tet = g_tet + gsm.clone() * wgt;
                    g_tet0 = g_tet0 + gsm * wgt0;
                }
            }
        }
        if std::env::var("ADJ_TOP").is_ok() {
            // Nœuds où l'adjoint est le plus grand : localise un mode instable.
            let r3 = lx.to_rows();
            let mut idx: Vec<(f64, usize)> = r3
                .iter()
                .enumerate()
                .map(|(i, p)| ((p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt(), i))
                .collect();
            idx.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            let top: Vec<String> = idx.iter().take(8).map(|(v, i)| format!("{i}:{v:.1e}")).collect();
            println!("  tranche {seg} : nœuds {}", top.join(" "));
        }
        if seg % 10 == 0 || std::env::var("ADJ_DEBUG").is_ok() {
            println!(
                "  tranche {seg} : |lx| {:.3e} |lv| {:.3e}, {:.0} s (autodiff {t_ad:.0} s, contact {t_ct:.0} s)",
                scalar(lx.dot(&lx).sum()).sqrt(),
                scalar(lv.dot(&lv).sum()).sqrt(),
                tb.elapsed().as_secs_f64()
            );
        }
    }
    let (g_tet, g_tet0) = (to_f64(g_tet), to_f64(g_tet0));
    let (lx, lv) = (lx.to_rows(), lv.to_rows());
    // Gradient par nœud (moyenne de tétraèdre) puis par sommet de surface (owner).
    let to_surf = |gt: &[f64]| {
        let mut g_node = vec![0.0; n_nodes];
        for (t, g) in tets.iter().zip(gt) {
            for &i in t {
                g_node[i as usize] += 0.25 * g;
            }
        }
        let mut g_a = vec![0.0; n_surf];
        for (i, g) in g_node.iter().enumerate() {
            g_a[owner[i]] += g;
        }
        g_a
    };
    let g_a = to_surf(&g_tet);
    npy::write_f64(out.join("grad_a_start.npy"), &[n_surf], &to_surf(&g_tet0)).unwrap();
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
            lf[k] = lo.eval(&forward(&mut r, &x0, &v0, n, 0).0).0;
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
            lf[k] = lo.eval(&forward(&mut r, &xp, &v0, n, 0).0).0;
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
