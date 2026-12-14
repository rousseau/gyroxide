//! Reparametrised fit of one week (adjoint_week --reparam free|smooth|mlp): the parameters are
//! theta = theta_base + band(u), u = (u_a, u_k) per surface vertex given by a parametrisation whose
//! own variables are optimised by Adam from the adjoint gradient dL/dtheta (chain rule through the
//! band and the parametrisation). One equilibrium and one adjoint per iteration, warm-started from
//! the last equilibrium without inverted elements.
//!
//! - free: u per vertex (the free fit, here by Adam);
//! - smooth: u = S^m z, S the mean over a vertex and its surface neighbours, m = --reparam-smooth
//!   (default 10): a spatially smooth correction;
//! - mlp: u = MLP(features) (Burn, CPU, autodiff), a neural field over the surface: random Fourier
//!   features of the rest position (frequencies of norm <= --reparam-fmax cycles per unit of the
//!   normalised mesh, default 4), plus the optional per-vertex columns of --reparam-features f.npy
//!   ([n_surface, d], standardised); last layer at zero, so that the first iterate is theta_base.
//!
//! Bands as in the free fit: a in theta_base_a +- 50 % (|theta_base_a|, tanh), fields k in +- the
//! --field-band (tanh). Outputs in <out>: reparam.tsv (iteration, loss, rigid rms of the finest mm
//! level, inverted elements, seconds), theta_best.npy (lowest rigid rms without inverted elements),
//! best/ (its equilibrium as a restart point), best.vtk (its surface).

use super::*;
use burn::module::Module;
use burn::nn::{Initializer, Linear, LinearConfig};
use burn::optim::{AdamConfig, GradientsParams};
use burn::tensor::activation::silu;

#[derive(Module, Debug)]
struct Mlp {
    l1: Linear,
    l2: Linear,
    l3: Linear,
}

impl Mlp {
    fn new(d_in: usize, width: usize, device: &Device) -> Self {
        Mlp {
            l1: LinearConfig::new(d_in, width).init(device),
            l2: LinearConfig::new(width, width).init(device),
            l3: LinearConfig::new(width, 2)
                .with_initializer(Initializer::Zeros)
                .init(device),
        }
    }
    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        self.l3.forward(silu(self.l2.forward(silu(self.l1.forward(x)))))
    }
}

/// Adam on a plain vector (free and smooth parametrisations).
struct Adam {
    m: Vec<f64>,
    v: Vec<f64>,
    t: i32,
}

impl Adam {
    fn new(n: usize) -> Self {
        Adam {
            m: vec![0.0; n],
            v: vec![0.0; n],
            t: 0,
        }
    }
    fn step(&mut self, z: &mut [f64], g: &[f64], lr: f64) {
        let (b1, b2, eps) = (0.9_f64, 0.999_f64, 1e-8);
        self.t += 1;
        let (c1, c2) = (1.0 - b1.powi(self.t), 1.0 - b2.powi(self.t));
        for i in 0..z.len() {
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g[i];
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g[i] * g[i];
            z[i] -= lr * (self.m[i] / c1) / ((self.v[i] / c2).sqrt() + eps);
        }
    }
}

#[allow(clippy::large_enum_variant)] // une seule instance par ajustement
enum Param {
    Free {
        z: Vec<f64>,
        adam: Adam,
    },
    Smooth {
        z: Vec<f64>,
        adam: Adam,
        m: usize,
    },
    Mlp {
        net: Box<Mlp>,
        opt: burn::optim::ModuleOptimizer,
        input: Tensor<2>,
        device: Device,
    },
}

/// S y over the two fields (layout [field][vertex]): mean over the vertex and its neighbours.
fn smooth_once(nbr: &[Vec<usize>], y: &[f64]) -> Vec<f64> {
    let n = nbr.len();
    let mut out = vec![0.0; y.len()];
    for f in 0..y.len() / n {
        let (o, yy) = (&mut out[f * n..(f + 1) * n], &y[f * n..(f + 1) * n]);
        for i in 0..n {
            o[i] = (yy[i] + nbr[i].iter().map(|&j| yy[j]).sum::<f64>()) / (1 + nbr[i].len()) as f64;
        }
    }
    out
}

/// S^T v (the neighbourhoods are symmetric): w = v / (1 + deg), (S^T v)_j = w_j + sum_{i in N(j)} w_i.
fn smooth_once_t(nbr: &[Vec<usize>], v: &[f64]) -> Vec<f64> {
    let n = nbr.len();
    let w: Vec<f64> = v
        .iter()
        .enumerate()
        .map(|(k, x)| x / (1 + nbr[k % n].len()) as f64)
        .collect();
    smooth_sum(nbr, &w)
}

fn smooth_sum(nbr: &[Vec<usize>], w: &[f64]) -> Vec<f64> {
    let n = nbr.len();
    let mut out = vec![0.0; w.len()];
    for f in 0..w.len() / n {
        let (o, ww) = (&mut out[f * n..(f + 1) * n], &w[f * n..(f + 1) * n]);
        for j in 0..n {
            o[j] = ww[j] + nbr[j].iter().map(|&i| ww[i]).sum::<f64>();
        }
    }
    out
}

impl Param {
    /// u, layout [field][vertex] (field 0: a, field 1: k).
    fn u(&self, nbr: &[Vec<usize>]) -> Vec<f64> {
        match self {
            Param::Free { z, .. } => z.clone(),
            Param::Smooth { z, m, .. } => (0..*m).fold(z.clone(), |y, _| smooth_once(nbr, &y)),
            Param::Mlp { net, input, .. } => {
                let out = net.forward(input.clone()); // [n, 2]
                let d: Vec<f32> = out.into_data().try_to_vec::<f32>().unwrap();
                let n = d.len() / 2;
                (0..2 * n)
                    .map(|k| f64::from(d[2 * (k % n) + k / n]))
                    .collect::<Vec<_>>()
            }
        }
    }
    fn step(&mut self, nbr: &[Vec<usize>], gu: &[f64], lr: f64) {
        match self {
            Param::Free { z, adam } => adam.step(z, gu, lr),
            Param::Smooth { z, adam, m } => {
                let gz = (0..*m).fold(gu.to_vec(), |v, _| smooth_once_t(nbr, &v));
                adam.step(z, &gz, lr)
            }
            Param::Mlp {
                net,
                opt,
                input,
                device,
            } => {
                let n = gu.len() / 2;
                let gt: Vec<f32> = (0..n).flat_map(|i| [gu[i] as f32, gu[n + i] as f32]).collect();
                let g = Tensor::<2>::from_data(TensorData::new(gt, [n, 2]), &*device);
                // surrogate s = <u, dL/du>: its gradient with respect to the weights is dL/dw
                let s = (net.forward(input.clone()) * g).sum();
                let grads = GradientsParams::from_grads(s.backward(), &**net);
                **net = opt.step(lr, (**net).clone(), grads);
            }
        }
    }
}

/// Deterministic standard normal draws (Box-Muller on a 64-bit LCG): the Fourier frequencies.
fn normals(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    let mut uni = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| {
            let (a, b) = (uni(), uni());
            (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
        })
        .collect()
}

pub struct Ctx<'a> {
    pub kind: String,
    pub iters: usize,
    pub lr: Option<f64>,
    pub smooth: usize,
    pub fmax: f64,
    pub features: Option<PathBuf>,
    /// Prep dir of the previous week (--reparam-descr): surface descriptors as MLP inputs.
    pub descr: Option<PathBuf>,
    /// Measured a and thickness H at the knot, surface vertices.
    pub a_row: Vec<f64>,
    pub h_row: Vec<f64>,
    pub rest: &'a [[f64; 3]],
    pub relax: usize,
    pub sigma: f64,
    pub cg: usize,
    pub field_band: f64,
    pub mm_level: usize,
    pub out: &'a Path,
    pub step: serde_json::Value,
    pub t: f64,
}

pub fn run(p: &mut Problem, x0: Vec<[f64; 3]>, base: &[f64], c: Ctx, mesh: &gyroxide_mesh::TetMesh) {
    let ns = p.na;
    assert_eq!(
        base.len(),
        2 * ns,
        "--reparam: theta = a and one field (--fit-fields k)"
    );
    let nbr = p.nbr.clone();
    let band_a: Vec<f64> = base[..ns].iter().map(|v| 0.5 * v.abs()).collect();
    let mut par = match c.kind.as_str() {
        "free" => Param::Free {
            z: vec![0.0; 2 * ns],
            adam: Adam::new(2 * ns),
        },
        "smooth" => Param::Smooth {
            z: vec![0.0; 2 * ns],
            adam: Adam::new(2 * ns),
            m: c.smooth,
        },
        "mlp" => {
            #[allow(deprecated)] // burn-ndarray is deprecated since Burn 0.22 (Device::flex() replaces it)
            let device = Device::ndarray().autodiff();
            let r = &c.rest[..ns];
            let mean = [0, 1, 2].map(|k| r.iter().map(|v| v[k]).sum::<f64>() / ns as f64);
            let scale = r
                .iter()
                .flat_map(|v| (0..3).map(move |k| (v[k] - mean[k]).abs()))
                .fold(0.0, f64::max);
            let nb = 64;
            // frequencies: random directions, norm uniform in the disc of radius fmax (in cycles per unit)
            let w = normals(3 * nb, 1);
            let rad = normals(nb, 2);
            let mut freq = vec![[0.0; 3]; nb];
            for j in 0..nb {
                let d = [w[3 * j], w[3 * j + 1], w[3 * j + 2]];
                let nd = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                let u01 = 0.5 * (1.0 + libm_erf(rad[j] / std::f64::consts::SQRT_2));
                freq[j] = d.map(|v| v / nd * c.fmax * u01.sqrt());
            }
            // extra inputs, row-major [ns, d]: surface descriptors (--reparam-descr), then --reparam-features
            let mut cols: Vec<Vec<f64>> = Vec::new();
            if let Some(dir) = &c.descr {
                cols.push(c.a_row.clone());
                cols.push(c.h_row.clone());
                let y: Vec<[f64; 3]> = read(&dir.join("target.npy"))
                    .chunks(3)
                    .map(|r| [r[0], r[1], r[2]])
                    .collect();
                let faces: Vec<[usize; 3]> = read(&dir.join("faces.npy"))
                    .chunks(3)
                    .map(|r| [r[0] as usize, r[1] as usize, r[2] as usize])
                    .collect();
                let (curv, depth) = descriptors(&nbr, &faces, &y);
                cols.push(curv);
                cols.push(depth);
            }
            if let Some(f) = &c.features {
                let a = npy::read(f).unwrap();
                assert_eq!(a.shape[0], ns, "--reparam-features: {} rows, expected {ns}", a.shape[0]);
                let d = if a.shape.len() > 1 { a.shape[1] } else { 1 };
                cols.extend((0..d).map(|k| (0..ns).map(|i| a.data[i * d + k]).collect::<Vec<f64>>()));
            }
            let extra: Option<(Vec<f64>, usize)> = (!cols.is_empty()).then(|| {
                let d = cols.len();
                let mut v: Vec<f64> = (0..ns).flat_map(|i| cols.iter().map(move |c| c[i])).collect();
                for k in 0..d {
                    let col: Vec<f64> = (0..ns).map(|i| v[i * d + k]).collect();
                    let m = col.iter().sum::<f64>() / ns as f64;
                    let s = (col.iter().map(|x| (x - m).powi(2)).sum::<f64>() / ns as f64)
                        .sqrt()
                        .max(1e-12);
                    (0..ns).for_each(|i| v[i * d + k] = (v[i * d + k] - m) / s);
                }
                (v, d)
            });
            let de = extra.as_ref().map_or(0, |e| e.1);
            let din = 2 * nb + de;
            let mut feat = Vec::with_capacity(ns * din);
            for (i, v) in r.iter().enumerate() {
                let q = [0, 1, 2].map(|k| (v[k] - mean[k]) / scale);
                for f in &freq {
                    let ph = 2.0 * std::f64::consts::PI * (q[0] * f[0] + q[1] * f[1] + q[2] * f[2]);
                    feat.push(ph.sin() as f32);
                    feat.push(ph.cos() as f32);
                }
                if let Some((e, d)) = &extra {
                    feat.extend((0..*d).map(|k| e[i * d + k] as f32));
                }
            }
            let input = Tensor::<2>::from_data(TensorData::new(feat, [ns, din]), &device);
            println!(
                "reparam mlp: {din} inputs ({nb} Fourier frequencies <= {}, {de} extra features)",
                c.fmax
            );
            Param::Mlp {
                net: Box::new(Mlp::new(din, 128, &device)),
                opt: AdamConfig::new().init(),
                input,
                device,
            }
        }
        k => panic!("--reparam {k}: free, smooth or mlp"),
    };
    let lr = c.lr.unwrap_or(match c.kind.as_str() {
        "free" => 0.02,
        "smooth" => 0.05,
        _ => 3e-3,
    });
    let _ = mesh;
    let fb = c.field_band;
    let theta_of = |u: &[f64]| -> Vec<f64> {
        (0..2 * ns)
            .map(|i| {
                if i < ns {
                    base[i] + band_a[i] * u[i].tanh()
                } else {
                    base[i] + fb * u[i].tanh()
                }
            })
            .collect()
    };
    let mut log = String::from("it\tloss\trigid_mm\tinverted\ts\n");
    let mut xw = x0.clone();
    let mut best: (f64, Vec<f64>, Vec<[f64; 3]>) = (f64::INFINITY, Vec::new(), Vec::new());
    for it in 0..=c.iters {
        let t0 = Instant::now();
        let u = par.u(&nbr);
        let theta = theta_of(&u);
        let x = if it == 0 {
            x0.clone()
        } else {
            p.equilibrium(&theta, &xw, c.relax)
        };
        let (ls, lr_, gx) = p.loss(&x, &theta);
        let (g, _, _) = p.gradient(&x, &theta, &gx, c.sigma, c.cg);
        let rigid = p.deviation_mm(&x, c.mm_level).1[0];
        let n_inv = p.n_inverted(&x, &theta);
        let secs = t0.elapsed().as_secs_f64();
        println!(
            "reparam {} it {it:4}: loss {:.5e}, rigid rms {rigid:.3} mm, inverted {n_inv}, {secs:.0}s",
            c.kind,
            ls + lr_
        );
        log.push_str(&format!("{it}\t{:.6e}\t{rigid:.4}\t{n_inv}\t{secs:.0}\n", ls + lr_));
        std::fs::write(c.out.join("reparam.tsv"), &log).unwrap();
        if n_inv == 0 {
            if rigid < best.0 {
                best = (rigid, theta.clone(), x.clone());
                npy::write_f64(c.out.join("theta_best.npy"), &[theta.len()], &theta).unwrap();
            }
            xw = x;
        }
        if it == c.iters {
            break;
        }
        // dL/du = dL/dtheta * dtheta/du
        let gu: Vec<f64> = (0..2 * ns)
            .map(|i| {
                let th = u[i].tanh();
                g[i] * (1.0 - th * th) * if i < ns { band_a[i] } else { fb }
            })
            .collect();
        par.step(&nbr, &gu, lr);
    }
    if !best.1.is_empty() {
        let dir = c.out.join("best");
        std::fs::create_dir_all(&dir).unwrap();
        save_rows(dir.join("x.npy"), &best.2);
        save_rows(dir.join("v.npy"), &p.v0);
        let s = p.growth(&best.1);
        npy::write_f64(dir.join("growth_prev.npy"), &[s.len()], &s).unwrap();
        std::fs::write(
            dir.join("state.json"),
            serde_json::json!({ "step": c.step, "t": c.t }).to_string(),
        )
        .unwrap();
        vtk::write_surface(c.out.join("best.vtk"), mesh, &best.2, &[]).unwrap();
        println!("reparam {}: best rigid rms {:.3} mm", c.kind, best.0);
    }
}

/// Per-vertex descriptors of a surface y (surface vertices, layout of the mesh): mean curvature
/// proxy (x - S x) . n smoothed 8 times, and depth (x - S^30 x) . n of the smoothed surface, n the
/// area-weighted vertex normal (the sign follows the face orientation).
fn descriptors(nbr: &[Vec<usize>], faces: &[[usize; 3]], y: &[[f64; 3]]) -> (Vec<f64>, Vec<f64>) {
    let n = nbr.len();
    let sm = |x: &[[f64; 3]]| -> Vec<[f64; 3]> {
        (0..n)
            .map(|i| {
                let k = (1 + nbr[i].len()) as f64;
                [0, 1, 2].map(|d| (x[i][d] + nbr[i].iter().map(|&j| x[j][d]).sum::<f64>()) / k)
            })
            .collect()
    };
    let normals = |x: &[[f64; 3]]| -> Vec<[f64; 3]> {
        let mut nv = vec![[0.0; 3]; n];
        for f in faces {
            let (a, b, c) = (x[f[0]], x[f[1]], x[f[2]]);
            let (u, v) = ([0, 1, 2].map(|d| b[d] - a[d]), [0, 1, 2].map(|d| c[d] - a[d]));
            let cr = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            for &i in f {
                (0..3).for_each(|d| nv[i][d] += cr[d]);
            }
        }
        nv.iter()
            .map(|r| {
                let l = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt().max(1e-30);
                r.map(|v| v / l)
            })
            .collect()
    };
    let y = &y[..n];
    let nrm = normals(y);
    let s1 = sm(y);
    let mut curv: Vec<f64> = (0..n)
        .map(|i| (0..3).map(|d| (y[i][d] - s1[i][d]) * nrm[i][d]).sum::<f64>())
        .collect();
    for _ in 0..8 {
        curv = (0..n)
            .map(|i| (curv[i] + nbr[i].iter().map(|&j| curv[j]).sum::<f64>()) / (1 + nbr[i].len()) as f64)
            .collect();
    }
    let ys = (0..30).fold(y.to_vec(), |x, _| sm(&x));
    let ns_ = normals(&ys);
    let depth = (0..n)
        .map(|i| (0..3).map(|d| (y[i][d] - ys[i][d]) * ns_[i][d]).sum::<f64>())
        .collect();
    (curv, depth)
}

/// erf (Abramowitz-Stegun 7.1.26, |error| < 1.5e-7): uniform radius of the Fourier frequencies.
fn libm_erf(x: f64) -> f64 {
    let s = x.signum();
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592)
            * t
            * (-x * x).exp();
    s * y
}
