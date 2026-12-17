#!/usr/bin/env python3
"""Mode trajectoire de P07 (E125, reprise d'E61) : croissance a_i(t) par sommet, sigmoïde (ou Gompertz) normalisée,
ajustée conjointement sur SG 22 à 30 (conception et décisions : « Trajectoires de croissance », docs/adjoint_slab.md).

    python3 tools/trajectory_fit.py <sortie> [--weeks 22-30] [--stage A|At0|full] [--curve sigmoide|gompertz]
        [--iters 60] [--parallel 3] [--beta 1e-4] [--alpha 0] [--check 0.05,0.25] [--init <params.npz>]
        [--depart <depart.npz>]

Par sommet i : a_i(t) = A_i [u((t - t0_i) / r_i) - u(-t0_i / r_i)] / [u((1 - t0_i) / r_i) - u(-t0_i / r_i)], u la sigmoïde
(ou exp(-exp(-z)), Gompertz) ; a_i(1) = A_i (SG 36) ; t = (SG - 21) / 15. Paramètres adimensionnés z = (A / 0,8, t0 / 0,5,
ln(r / 0,2)). Étages imbriqués (décision du 18 novembre) : A par sommet, t0 et r communs (« A ») ; puis t0 par sommet
(« At0 ») ; puis r par sommet (« full »). Correction du 15 décembre (échec du 11 décembre) : bornes de domaine dans L-BFGS-B
(A >= 0,05, t0 dans [0,2 ; 0,8], r dans [0,05 ; 0,3]) ; à l'étage A, t0 et r sont fixes (valeurs de --init) ; une
composante commune a pour gradient la moyenne, non la somme, sur les sommets ; un équilibre non atteint (code 3
d'adjoint_week --eval-grad) donne une perte infinie au lieu d'un arrêt.

Coût joint : J = Σ_n w_n L_n(a(t_n)) + R, L_n la perte de la semaine n de la chaîne `paper_r0857` (multi-échelle cumulative,
normalisée comme dans la chaîne par --level-norm), à l'état de départ fixe de la chaîne (`ckpt_w<n>_from_lbm<n>`), c et k
gelés aux coefficients de la chaîne pour la semaine n ; w_n = 1 / L_n(départ) ; R = (β/2) Σ_arêtes |δz_i - δz_j|² +
(α/2) |δz|², δz l'écart au départ. L_n et dL_n/da (adjoint) viennent de `adjoint_week --eval-grad`, une semaine par
processus, `--parallel` à la fois. Départ : ajustement par sommet de la croissance mesurée (table nodale de l'atlas).

`--check h1,h2` : contrôle du gradient de J par différences finies centrées dans une direction lisse aléatoire (critère :
rapport 1 ± 0,01), puis arrêt. Sorties : log.tsv (une ligne par évaluation), params_<k>.npz, params_final.npz, eval/.
"""
import argparse
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
NS = 32492
SCALE = np.array([0.8, 0.5])  # A, t0 ; r par ln(r / R0)
R0 = 0.2
EQUILIBRE_RATE = 3  # code de sortie d'adjoint_week --eval-grad quand l'équilibre n'est pas atteint


# --- courbes ---------------------------------------------------------------------------------------------------------
def _u(kind, z):
    if kind == "sigmoide":
        s = 1.0 / (1.0 + np.exp(-z))
        return s, s * (1.0 - s)
    g = np.exp(-np.exp(-z))
    return g, g * np.exp(-z)


def curve(kind, A, t0, r, t):
    """a(t) et ses dérivées en (A, t0, r), par sommet (tableaux de même forme)."""
    z, z0, z1 = (t - t0) / r, -t0 / r, (1.0 - t0) / r
    (u, du), (u0, du0), (u1, du1) = _u(kind, z), _u(kind, z0), _u(kind, z1)
    num, den = u - u0, u1 - u0
    f = num / den
    # dz/dt0 = -1/r pour les trois ; dz/dr = -z/r
    dnum_t0 = (-du + du0) / r
    dden_t0 = (-du1 + du0) / r
    dnum_r = (-du * z + du0 * z0) / r
    dden_r = (-du1 * z1 + du0 * z0) / r
    df_t0 = (dnum_t0 * den - num * dden_t0) / den**2
    df_r = (dnum_r * den - num * dden_r) / den**2
    return A * f, f, A * df_t0, A * df_r


# --- paramètres adimensionnés et étages ----------------------------------------------------------------------------
def to_z(A, t0, r):
    return np.stack([A / SCALE[0], t0 / SCALE[1], np.log(r / R0)])


def from_z(z):
    return z[0] * SCALE[0], z[1] * SCALE[1], R0 * np.exp(z[2])


# Bornes de domaine (correction du 15 décembre après l'échec du 11 : un essai de L-BFGS-B à t0 ≈ 1,06, r ≈ 0,03 annulait la
# croissance de SG 22 à 30 et l'équilibre divergeait) : A >= 0,05 ; t0 dans [0,2 ; 0,8] ; r dans [0,05 ; 0,3].
BOUNDS = ((0.05, None), (0.2, 0.8), (0.05, 0.3))


def z_bounds():
    """Bornes en z (A / 0,8, t0 / 0,5, ln(r / 0,2)) : [(bas, haut)] pour les trois composantes."""
    (a_lo, _), (t_lo, t_hi), (r_lo, r_hi) = BOUNDS
    return [(a_lo / SCALE[0], None), (t_lo / SCALE[1], t_hi / SCALE[1]), (np.log(r_lo / R0), np.log(r_hi / R0))]


class Stage:
    """Correspondance entre le vecteur libre d'un étage et z (3 × n). Chaque composante est par sommet (« v »), commune
    à tous les sommets (« c ») ou fixe (« f », valeur de `zref`, le point de départ de l'étage).

    - A : A par sommet ; t0 et r fixes (correction du 15 décembre : communs et libres, leur gradient, somme sur les
      32 492 sommets, écrasait celui des A et leurs pas sortaient du domaine) ;
    - At0 : A et t0 par sommet ; r commun ;
    - full : tout par sommet.

    Une composante commune est portée par la variable libre N · z (N sommets) : son gradient est la moyenne, et non la
    somme, des gradients par sommet, à la même échelle que les composantes par sommet."""

    MODES = {"A": "vff", "At0": "vvc", "full": "vvv"}

    def __init__(self, name, n, zref=None):
        self.modes = self.MODES[name]
        self.per_vertex = [m == "v" for m in self.modes]
        self.n = n
        self.zref = None if zref is None else np.array(zref, dtype=float).reshape(3, n)
        if "f" in self.modes and self.zref is None:
            self.zref = np.zeros((3, n))

    def size(self):
        return sum({"v": self.n, "c": 1, "f": 0}[m] for m in self.modes)

    def unpack(self, v):
        z, o = np.empty((3, self.n)), 0
        for k, m in enumerate(self.modes):
            if m == "v":
                z[k] = v[o:o + self.n]
                o += self.n
            elif m == "c":
                z[k] = v[o] / self.n
                o += 1
            else:
                z[k] = self.zref[k]
        return z

    def pack(self, z):
        parts = []
        for k, m in enumerate(self.modes):
            if m == "v":
                parts.append(z[k])
            elif m == "c":
                parts.append([z[k].mean() * self.n])
        return np.concatenate(parts)

    def pack_grad(self, gz):
        """Gradient en z (3 × n) -> gradient du vecteur libre (z = v / N pour une composante commune : somme / N)."""
        parts = []
        for k, m in enumerate(self.modes):
            if m == "v":
                parts.append(gz[k])
            elif m == "c":
                parts.append([gz[k].sum() / self.n])
        return np.concatenate(parts)

    def bounds(self):
        """Bornes du vecteur libre pour L-BFGS-B (`bounds` de scipy), dans l'ordre de pack."""
        out = []
        for (lo, hi), m in zip(z_bounds(), self.modes):
            if m == "v":
                out += [(lo, hi)] * self.n
            elif m == "c":
                out.append((None if lo is None else lo * self.n, None if hi is None else hi * self.n))
        return out

    def clip(self, z):
        """z ramené dans les bornes de domaine (départ d'un étage)."""
        z = np.array(z, dtype=float)
        for k, (lo, hi) in enumerate(z_bounds()):
            z[k] = np.clip(z[k], -np.inf if lo is None else lo, np.inf if hi is None else hi)
        return z


# --- régularisation --------------------------------------------------------------------------------------------------
def regularisation(z, z0, edges, beta, alpha):
    d = z - z0
    e = d[:, edges[:, 0]] - d[:, edges[:, 1]]
    r = 0.5 * beta * (e**2).sum() + 0.5 * alpha * (d**2).sum()
    g = alpha * d
    np.add.at(g, (slice(None), edges[:, 0]), beta * e)
    np.add.at(g, (slice(None), edges[:, 1]), -beta * e)
    return r, g


# --- coût joint -----------------------------------------------------------------------------------------------------
def joint(kind, z, z0, ts, evaluate, weights, edges, beta, alpha):
    """J et dJ/dz. `evaluate(list de a par semaine)` rend [(L_n, dL_n/da), ...]."""
    A, t0, r = from_z(z)
    curves = [curve(kind, A, t0, r, t) for t in ts]
    res = evaluate([c[0] for c in curves])
    J, gz = 0.0, np.zeros_like(z)
    for w, (L, ga), (_, dA, dt0, dr) in zip(weights, res, curves):
        J += w * L
        gz[0] += w * ga * dA * SCALE[0]
        gz[1] += w * ga * dt0 * SCALE[1]
        gz[2] += w * ga * dr * r  # dr/dz = r
    R, gR = regularisation(z, z0, edges, beta, alpha)
    return J + R, gz + gR, [L for L, _ in res], R


# --- départ : ajustement par sommet de la croissance mesurée --------------------------------------------------------
def start(kind, ts, Y, stage):
    """Y (semaines × sommets). Grille sur (t0, r) commune, A par sommet en moindres carrés ; pour les étages à t0 ou r
    par sommet, la meilleure grille par sommet."""
    best, par = np.full(Y.shape[1], np.inf), np.zeros((3, Y.shape[1]))
    tot = []
    for t0 in np.linspace(0.0, 1.2, 25):
        for r in np.geomspace(0.03, 0.6, 20):
            f = curve(kind, 1.0, t0, r, ts)[1]
            ff = (f * f).sum()
            A = (f[:, None] * Y).sum(0) / ff
            res = ((Y - A[None, :] * f[:, None]) ** 2).sum(0)
            tot.append((res.sum(), t0, r))
            m = res < best
            best[m] = res[m]
            par[:, m] = np.stack([A[m], np.full(m.sum(), t0), np.full(m.sum(), r)])
    if not stage.per_vertex[1]:  # t0 et r communs (ou fixes) : la meilleure grille globale
        _, t0, r = min(tot)
        f = curve(kind, 1.0, t0, r, ts)[1]
        par = np.stack([(f[:, None] * Y).sum(0) / (f * f).sum(), np.full(Y.shape[1], t0), np.full(Y.shape[1], r)])
    return to_z(*par)


# --- évaluation par adjoint_week ------------------------------------------------------------------------------------
class Weeks:
    def __init__(self, weeks, out, binary, parallel, chain="out/paper_r0857", data="data/full_paper_r0857",
                 law="data/full/law", mesh="data/meshes/w21_left_610k_s.mesh", root=ROOT):
        self.weeks, self.out, self.bin, self.parallel = weeks, Path(out).resolve(), binary, parallel
        self.root = Path(root).resolve()
        self.chain, self.data, self.law, self.mesh = (self.root / x for x in (chain, data, law, mesh))
        self.theta = {n: np.load(self.chain / f"fit{n}_lbm" / "theta_final.npy") for n in weeks}
        self.norm = {}
        for n in weeks:
            log = (self.chain / f"fit{n}_lbm.log").read_text()
            self.norm[n] = ",".join(re.findall(r"level k=\s*\d+: start loss ([0-9.eE+-]+)", log)[:2])
        self.lb = ",".join(str(p) for p in sorted((self.law / "lb40").glob("basis_lb*_s100.npy")))
        self.calls = 0

    def args(self, n, theta_file, d):
        cfg = self.chain / "configs" / (f"mu2_full_paper_r0857_carry_lbm{n}.toml" if n > 22 else "mu2_full_paper_r0857.toml")
        ck = self.data / (f"ckpt_w{n}_from_lbm{n}" if n > 22 else "ckpt_w22")
        law = f"{self.law}/basis_d30_w{n - 1}_s100.npy,{self.law}/basis_d3o_w{n - 1}_s100.npy,{self.law}/basis_one_s100.npy"
        a = [str(self.bin), str(cfg), str(self.mesh), str(ck), str(self.data / "prep" / f"w{n}"), str(d),
             "--absolute", "--multiscale", "10:30,0:30", "--cumulative", "--theta0-table", "--relax0", "3000",
             "--newton", "40", "--min-growth", "0", "--max-step", "0.05", "--cg", "600", "--w-vertex", "1",
             "--w-normal", "1", "--w-lap", "1", "--w-area", "0.5", "--growth-band", "0.5", "--fit-fields", "c,k",
             "--field-band", "50", "--field-law", law, "--field-law-k", self.lb, "--thick-mult",
             "--level-norm", self.norm[n], "--beta", "0", "--alpha", "0", "--theta-init", str(theta_file),
             "--eval-grad", str(d)]
        if n == 22:
            a += ["--relax", "300", "--newton-cg", "600", "--force-tol", "5e-5", "--ls-tol", "3e-3"]
        return a

    def one(self, n, a_n):
        d = self.out / "eval" / f"c{self.calls:04d}" / f"w{n}"
        d.mkdir(parents=True, exist_ok=True)
        th = self.theta[n].copy()
        th[:NS] = a_n
        np.save(d / "theta.npy", th)
        with open(d / "run.log", "w") as log:
            rc = subprocess.run(self.args(n, d / "theta.npy", d), stdout=log, stderr=subprocess.STDOUT, cwd=self.root).returncode
        if rc == EQUILIBRE_RATE:  # équilibre non atteint ou non fini : perte infinie, la recherche linéaire recule
            (d / "theta.npy").rename(d / "theta_rate.npy")
            return np.inf, np.zeros(NS)
        if rc != 0:
            raise RuntimeError(f"adjoint_week, semaine {n} : code {rc} ({d / 'run.log'})")
        e = json.loads((d / "eval.json").read_text())
        g = np.load(d / "grad.npy")[:NS]
        for f in ("x_eq.npy", "theta.npy"):
            (d / f).unlink(missing_ok=True)
        return e["loss"], g

    def __call__(self, a_by_week):
        with ThreadPoolExecutor(self.parallel) as ex:
            res = list(ex.map(self.one, self.weeks, a_by_week))
        self.calls += 1
        return res


# --- validation temporelle -----------------------------------------------------------------------------------------
def mm_absolu(log, tag):
    """Écart rigide rms (mm, k = 0 ; comme la persistance de reference/scorecard) d'une ligne « <tag> mm k=  0 » d'un journal d'adjoint_week (dernière occurrence)."""
    v = None
    for ligne in open(log):
        if ligne.startswith(tag) and "mm k=  0" in ligne:
            v = float(re.search(r"rigid rms ([0-9.]+)", ligne).group(1))
    return v


def evaluer(args, weeks, ts, z_mes, ev, out, racine):
    """Validation temporelle (--evaluer params.npz --weeks 31-36) : la trajectoire ajustée (sur SG 22–30) prolongée aux
    semaines demandées, à l'équilibre depuis l'état de départ de la chaîne, contre (1) la chaîne ajustée semaine par semaine
    (son départ et sa fin), (2) la croissance mesurée de l'atlas (même courbe ajustée sur les semaines demandées), (3) la
    persistance de l'atlas (semaine n − 1 contre n, reference/scorecard). Écrit validation.tsv."""
    import json as js
    rangs = {}
    for nom, z in (("trajectoire", np.load(args.evaluer)["z"]), ("mesure", z_mes)):
        A, t0, r = from_z(z)
        base = ev.calls
        ev([curve(args.curve, A, t0, r, t)[0] for t in ts])
        rangs[nom] = base
    lignes = ["SG\tdepart_chaine\tchaine\ttrajectoire\tcroissance_mesuree\tpersistance_atlas\ttrajectoire/chaine"]
    for n in weeks:
        logc = racine / f"out/paper_r0857/fit{n}_lbm.log"
        dep, fin = mm_absolu(logc, "start"), mm_absolu(logc, "final")
        tr = mm_absolu(out / "eval" / f"c{rangs['trajectoire']:04d}" / f"w{n}" / "run.log", "start")
        me = mm_absolu(out / "eval" / f"c{rangs['mesure']:04d}" / f"w{n}" / "run.log", "start")
        pf = racine / f"reference/scorecard/persistence_sg{n}.json"
        if not pf.is_file():
            pf = ROOT / f"reference/scorecard/persistence_sg{n}.json"
        pe = js.load(open(pf))["metrics"]["dev_rigid_mm"]["vertex"]["rms"] if pf.is_file() else float("nan")
        lignes.append(f"{n}\t{dep:.3f}\t{fin:.3f}\t{tr:.3f}\t{me:.3f}\t{pe:.3f}\t{tr / fin:.3f}")
    (out / "validation.tsv").write_text("\n".join(lignes) + "\n")
    print("\n".join(lignes), flush=True)
    return 0


# --- programme ------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--weeks", default="22-30")
    ap.add_argument("--stage", default="A", choices=["A", "At0", "full"])
    ap.add_argument("--curve", default="sigmoide", choices=["sigmoide", "gompertz"])
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--beta", type=float, default=1e-4)
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--check", default=None, help="pas h de la vérification du gradient, ex. 0.05,0.25")
    ap.add_argument("--init", default=None, help="params.npz d'un étage précédent (z), sinon départ mesuré")
    ap.add_argument("--evaluer", default=None, help="params.npz : validation temporelle, la trajectoire évaluée aux semaines "
                    "--weeks (ex. 31-36) contre la chaîne, la croissance mesurée et la persistance ; validation.tsv")
    ap.add_argument("--depart", default=None, help="depart.npz d'un passage précédent : reprend ses poids w_n (mêmes semaines)")
    ap.add_argument("--bin", default=str(ROOT / "target/release/examples/adjoint_week"))
    ap.add_argument("--law", default="data/full/law", help="cartes de la loi de champs de la chaîne (relatif à la racine)")
    ap.add_argument("--racine", default=str(ROOT), help="racine des données de la chaîne (data/, out/paper_r0857/) et dossier de "
                    "travail d'adjoint_week ; défaut : le dépôt")
    args = ap.parse_args()
    lo, hi = map(int, args.weeks.split("-"))
    weeks = list(range(lo, hi + 1))
    ts = (np.array(weeks) - 21) / 15.0
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    racine = Path(args.racine)
    Y = np.load(racine / "data/meshes/w21_left_610k.nodal_a.npy")[np.array(weeks) - 21, :NS]
    z_mes = start(args.curve, ts, Y, Stage("A", NS))  # point de référence de la régularisation : le départ mesuré
    z0 = np.load(args.init)["z"] if args.init else z_mes
    # départ ramené dans les bornes ; les composantes fixes de l'étage (t0 et r à l'étage A) prennent sa valeur
    z0 = Stage("full", NS).clip(z0)
    stage = Stage(args.stage, NS, zref=z0)
    z0 = stage.unpack(stage.pack(z0))
    edges = np.load(racine / "data/full_paper_r0857/prep/w22/edges.npy").astype(int)
    ev = Weeks(weeks, out, args.bin, args.parallel, law=args.law, root=racine)
    log = open(out / "log.tsv", "a")
    print("eval\tJ\tR\t" + "\t".join(f"L{n}" for n in weeks) + "\tsecondes", file=log, flush=True)

    if args.evaluer:
        return evaluer(args, weeks, ts, z_mes, ev, out, racine)

    t = time.time()
    # w_n = 1 / L_n au départ mesuré (décision du 18 novembre), le même pour tous les étages ; --depart reprend ceux
    # d'un passage précédent (depart.npz) sans réévaluer le départ mesuré
    if args.depart:
        dep = np.load(args.depart)
        if list(dep["weeks"]) != weeks:
            sys.exit(f"{args.depart} : semaines {list(dep['weeks'])}, attendu {weeks}")
        L0, weights = list(dep["L"]), np.array(dep["weights"])
    else:
        _, _, L0, _ = joint(args.curve, z_mes, z_mes, ts, ev, np.ones(len(weeks)), edges, 0.0, 0.0)
        weights = 1.0 / np.array(L0)
    np.savez(out / "depart.npz", z=z0, L=L0, weights=weights, weeks=weeks)
    print(f"départ : L = {L0} ({time.time() - t:.0f} s)", flush=True)

    def fun(v):
        t = time.time()
        z = stage.unpack(v)
        J, gz, L, R = joint(args.curve, z, z_mes, ts, ev, weights, edges, args.beta, args.alpha)
        print(f"{ev.calls}\t{J:.10e}\t{R:.3e}\t" + "\t".join(f"{x:.6e}" for x in L) + f"\t{time.time() - t:.0f}", file=log, flush=True)
        return J, stage.pack_grad(gz)

    v0 = stage.pack(z0)
    if args.check:
        rng = np.random.default_rng(0)
        d = rng.standard_normal(v0.shape)
        # direction lisse : quelques passes de moyenne sur le graphe pour les composantes par sommet
        nb_sum = np.zeros(NS)
        deg = np.bincount(edges.ravel(), minlength=NS).astype(float)
        dz = stage.unpack(d)
        for _ in range(20):
            for k in range(3):
                nb_sum[:] = 0
                np.add.at(nb_sum, edges[:, 0], dz[k, edges[:, 1]])
                np.add.at(nb_sum, edges[:, 1], dz[k, edges[:, 0]])
                dz[k] = 0.5 * dz[k] + 0.5 * nb_sum / np.maximum(deg, 1)
        d = stage.pack(dz)
        d /= np.abs(d).max()
        J0, g0 = fun(v0)
        an = g0 @ d
        for h in map(float, args.check.split(",")):
            Jp, _ = fun(v0 + h * d)
            Jm, _ = fun(v0 - h * d)
            fd = (Jp - Jm) / (2 * h)
            line = f"check h = {h}: différence finie {fd:.6e}, adjoint {an:.6e}, rapport {fd / an:.6f}"
            print(line, flush=True)
            print("# " + line, file=log, flush=True)
        return

    from scipy.optimize import minimize

    k = [0]

    def callback(v):
        k[0] += 1
        np.savez(out / f"params_{k[0]:03d}.npz", z=stage.unpack(v))

    r = minimize(fun, v0, jac=True, method="L-BFGS-B", callback=callback, bounds=stage.bounds(),
                 options={"maxiter": args.iters, "maxcor": 5, "maxls": 6})
    np.savez(out / "params_final.npz", z=stage.unpack(r.x), J=r.fun, message=str(r.message))
    print(f"fin : J = {r.fun:.6e}, {r.nit} itérations, {r.message}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
