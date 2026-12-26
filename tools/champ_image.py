#!/usr/bin/env python3
"""E147, niveau 1 : le champ de déformation produit par la simulation, comparé à l'image (17 décembre 2026, demande de François :
« vérifier le champ de déformation produit par la simulation avec l'image sous-jacente »).

    python3 tools/champ_image.py --maillage <tet.vtu> --t2-source <T2 âge w> --t2-cible <T2 âge w'> \
        [--labels-source <dseg w> --labels-cible <dseg w'>] [--trace <run/trace> --pas <n>] [--demons] [--json sortie.json]

- **Simulation** (--trace, --pas) : positions des nœuds du tétraèdre au pas n (trace/step_<n>/x.npy, repère normalisé), ramenées
  en mm par l'affinité qui envoie le pas 0 sur les nœuds du maillage (.vtu, mm, repère de l'image). Pour chaque voxel de la
  cible dans le maillage déformé : tétraèdre qui le contient, coordonnées barycentriques, point de référence ; on y lit l'image
  source (T2 trilinéaire, labels au plus proche) : image source tirée par la mécanique.
- **Identité** : la source telle quelle (persistance de l'image).
- **Recalage de référence** (--demons) : démons difféomorphes de SimpleITK (source -> cible, T2), jacobien du champ contrôlé.
- **Démons composés** (--demons-composes T2_1,T2_2,…, âges intermédiaires dans l'ordre ; 18 décembre) : démons entre âges consécutifs
  (source -> T2_1 -> … -> cible, histogrammes appariés, repère physique de chaque image), champs composés ; référence juste quand
  l'écart d'âge est grand (les démons en une fois ne suivent pas la croissance). --cache-demons : champs de chaque paire gardés.
Mesures dans le masque de l'hémisphère du maillage déformé (ou du masque cible) : NCC globale, NCC locale moyenne (fenêtre 5³),
information mutuelle (64 classes) et information mutuelle normalisée (histogramme à répartition bilinéaire, comme medoxide),
Dice par tissu (BOUNTI-19 : cortex 3/4, substance blanche 5/6, LCS 1/2) ; pour comparer à Scalvini et al. (ConvNetODE) :
pourcentage de jacobiens négatifs (tétraèdres de la simulation, voxels des démons) et amplitude moyenne du déplacement.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


def lire_vtu(path):
    """Nœuds (mm) et tétraèdres d'un .vtu ASCII de gyroxide."""
    t = Path(path).read_text()

    def bloc(nom):
        m = re.search(r'<DataArray[^>]*Name="%s"[^>]*>(.*?)</DataArray>' % nom, t, re.S)
        return np.array(m.group(1).split(), dtype=float)

    pts = re.search(r"<Points>\s*<DataArray[^>]*>(.*?)</DataArray>", t, re.S).group(1)
    x = np.array(pts.split(), dtype=float).reshape(-1, 3)
    conn = bloc("connectivity").astype(int).reshape(-1, 4)
    return x, conn


def affine(a, b):
    """Matrice M (4 x 3) telle que [a, 1] @ M ≈ b (moindres carrés) : le repère normalisé de gyroxide retourne des axes."""
    h = np.hstack([a, np.ones((len(a), 1))])
    return np.linalg.lstsq(h, b, rcond=None)[0]


def localiser(pts, x, tets, k=24):
    """Pour chaque point : indice du tétraèdre déformé (x[tets]) qui le contient (-1 sinon) et coordonnées barycentriques."""
    c = x[tets].mean(1)
    _, cand = cKDTree(c).query(pts, k=k)
    idx = np.full(len(pts), -1)
    bary = np.zeros((len(pts), 4))
    for j in range(k):
        reste = idx < 0
        if not reste.any():
            break
        t = tets[cand[reste, j]]
        a, b_, c_, d = (x[t[:, i]] for i in range(4))
        m = np.stack([b_ - a, c_ - a, d - a], -1)
        ok = np.abs(np.linalg.det(m)) > 1e-12
        lam = np.zeros((len(t), 3))
        lam[ok] = np.linalg.solve(m[ok], (pts[reste] - a)[ok][..., None])[..., 0]
        l0 = 1 - lam.sum(1)
        dedans = ok & (lam >= -1e-6).all(1) & (l0 >= -1e-6)
        sel = np.where(reste)[0][dedans]
        idx[sel] = cand[reste, j][dedans]
        bary[sel] = np.column_stack([l0[dedans], lam[dedans]])
    return idx, bary


def ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def ncc_locale(a, b, masque, r=2):
    f = 2 * r + 1
    mu = lambda u: ndimage.uniform_filter(u, f)  # noqa: E731
    ma, mb = mu(a), mu(b)
    va, vb, cab = mu(a * a) - ma ** 2, mu(b * b) - mb ** 2, mu(a * b) - ma * mb
    n = cab / np.sqrt(np.clip(va * vb, 1e-12, None))
    return float(n[masque].mean())


def im_normalisee(a, b, classes=64):
    """Information mutuelle normalisée (H(A) + H(B)) / H(A, B), histogramme conjoint à répartition bilinéaire (Parzen d'ordre
    1, comme medoxide-bounti/recalage.rs) : continue en les intensités, base du terme dérivable du niveau 2."""
    def classer(x):
        lo, hi = np.percentile(x, 0.5), np.percentile(x, 99.5)
        u = np.clip((x - lo) / (hi - lo + 1e-12), 0, 1) * (classes - 1)
        i = np.minimum(np.floor(u).astype(int), classes - 2)
        return i, u - i
    ia, fa = classer(a)
    ib, fb = classer(b)
    h = np.zeros((classes, classes))
    for da, wa in ((0, 1 - fa), (1, fa)):
        for db, wb in ((0, 1 - fb), (1, fb)):
            np.add.at(h, (ia + da, ib + db), wa * wb)
    p = h / h.sum()
    ent = lambda q: -(q[q > 0] * np.log(q[q > 0])).sum()  # noqa: E731
    return float((ent(p.sum(1)) + ent(p.sum(0))) / ent(p))


def info_mutuelle(a, b, classes=64):
    h, _, _ = np.histogram2d(a, b, bins=classes)
    p = h / h.sum()
    pa, pb = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    return float((p[nz] * np.log(p[nz] / (pa @ pb)[nz])).sum())


TISSUS = {"cortex": (3, 4), "substance_blanche": (5, 6), "lcs": (1, 2)}


def dice(a, b, codes):
    ma, mb = np.isin(a, codes), np.isin(b, codes)
    s = ma.sum() + mb.sum()
    return float(2 * (ma & mb).sum() / s) if s else float("nan")


def mesures(src, cible, lab_src, lab_cible, masque):
    out = {"ncc": ncc(src[masque], cible[masque]), "ncc_locale": ncc_locale(src, cible, masque),
           "information_mutuelle": info_mutuelle(src[masque], cible[masque]),
           "im_normalisee": im_normalisee(src[masque], cible[masque])}
    if lab_src is not None:
        out["dice"] = {t: dice(lab_src[masque], lab_cible[masque], c) for t, c in TISSUS.items()}
    return out


def vers_sitk(data, affine, pixel=None):
    """Image SimpleITK dans le repère physique de nibabel (RAS -> LPS de ITK)."""
    import SimpleITK as sitk
    img = sitk.GetImageFromArray(np.ascontiguousarray(data.transpose(2, 1, 0)).astype(pixel or np.float32))
    a = np.diag([-1.0, -1.0, 1.0]) @ affine[:3, :4]
    sp = np.linalg.norm(a[:, :3], axis=0)
    img.SetSpacing(sp.tolist())
    img.SetDirection((a[:, :3] / sp).ravel().tolist())
    img.SetOrigin(a[:, 3].tolist())
    return img


def demons_paire(mo, fi, cache=None):
    """Démons difféomorphes de l'image mo (resamplée sur la grille de fi, histogramme apparié) vers fi ; transformation de
    déplacement (points de fi -> points de mo), gardée dans `cache` (.mha) si donné."""
    import SimpleITK as sitk
    if cache is not None and Path(cache).is_file():
        return sitk.DisplacementFieldTransform(sitk.ReadImage(str(cache), sitk.sitkVectorFloat64))
    m = sitk.Resample(mo, fi, sitk.Transform(), sitk.sitkLinear, 0.0)
    m = sitk.HistogramMatching(m, fi, 256, 15, True)
    reg = sitk.DiffeomorphicDemonsRegistrationFilter()
    reg.SetNumberOfIterations(100)
    reg.SetStandardDeviations(1.5)
    champ = sitk.Cast(reg.Execute(fi, m), sitk.sitkVectorFloat64)
    if cache is not None:
        sitk.WriteImage(champ, str(cache))
    return sitk.DisplacementFieldTransform(champ)


def demons_composes(chemins, cache_dir=None):
    """Transformation composée des démons entre images consécutives (chemins : source, intermédiaires, cible) : points de la
    cible -> points de la source."""
    import SimpleITK as sitk
    imgs = [nib.load(c) for c in chemins]
    si = [vers_sitk(np.squeeze(i.get_fdata()), i.affine) for i in imgs]
    comp = sitk.CompositeTransform(3)
    for k in range(len(si) - 1):
        cache = None
        if cache_dir:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            cache = Path(cache_dir) / f"{Path(chemins[k]).name.split('.')[0]}__{Path(chemins[k + 1]).name.split('.')[0]}.mha"
        comp.AddTransform(demons_paire(si[k], si[k + 1], cache))  # la dernière ajoutée s'applique en premier
    return comp, si


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maillage", required=True)
    ap.add_argument("--t2-source", required=True)
    ap.add_argument("--t2-cible", required=True)
    ap.add_argument("--labels-source")
    ap.add_argument("--labels-cible")
    ap.add_argument("--trace")
    ap.add_argument("--pas", type=int)
    ap.add_argument("--demons", action="store_true")
    ap.add_argument("--demons-composes", help="T2 des âges intermédiaires (virgules), dans l'ordre")
    ap.add_argument("--cache-demons")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    S, C = nib.load(a.t2_source), nib.load(a.t2_cible)
    src, cible = np.squeeze(S.get_fdata()), np.squeeze(C.get_fdata())
    ls = np.squeeze(np.rint(nib.load(a.labels_source).get_fdata()).astype(int)) if a.labels_source else None
    lc = np.squeeze(np.rint(nib.load(a.labels_cible).get_fdata()).astype(int)) if a.labels_cible else None
    X0, tets = lire_vtu(a.maillage)
    # voxels de la cible -> mm ; source : mm -> voxels
    ijk = np.indices(cible.shape).reshape(3, -1).T
    mm = ijk @ C.affine[:3, :3].T + C.affine[:3, 3]
    inv_s = np.linalg.inv(S.affine)
    res = {"source": a.t2_source, "cible": a.t2_cible}
    masque_cible = (lc > 0) if lc is not None else (cible > 0)
    # identité (même repère mm) : l'image source échantillonnée sur la grille de la cible
    vox = mm @ inv_s[:3, :3].T + inv_s[:3, 3]
    ident = ndimage.map_coordinates(src, vox.T, order=1).reshape(cible.shape)
    ident_l = ndimage.map_coordinates(ls, vox.T, order=0).reshape(cible.shape) if ls is not None else None
    if a.trace:
        x0n = np.load(Path(a.trace) / "step_0000000" / "x.npy")
        M = affine(x0n, X0)
        xn = np.load(Path(a.trace) / f"step_{a.pas:07d}" / "x.npy")
        xt = np.hstack([xn, np.ones((len(xn), 1))]) @ M
        # boîte du maillage déformé, puis localisation des voxels dedans
        lo, hi = xt.min(0), xt.max(0)
        dans_boite = ((mm >= lo) & (mm <= hi)).all(1)
        idx, bary = localiser(mm[dans_boite], xt, tets)
        dedans = np.zeros(len(mm), bool)
        dedans[np.where(dans_boite)[0][idx >= 0]] = True
        ref = (bary[idx >= 0, :, None] * X0[tets[idx[idx >= 0]]]).sum(1)
        warp = np.zeros(len(mm))
        warp_l = np.zeros(len(mm), int)
        v = ref @ inv_s[:3, :3].T + inv_s[:3, 3]
        warp[dedans] = ndimage.map_coordinates(src, v.T, order=1)
        if ls is not None:
            warp_l[dedans] = ndimage.map_coordinates(ls, v.T, order=0)
        masque = dedans.reshape(cible.shape)
        res["masque_voxels"] = int(masque.sum())
        # mesures de l'article de Florian (Scalvini et al.) : jacobiens négatifs, amplitude moyenne du déplacement
        e0 = X0[tets[:, 1:]] - X0[tets[:, :1]]
        et = xt[tets[:, 1:]] - xt[tets[:, :1]]
        jac = np.linalg.det(et) / np.linalg.det(e0)
        res["simulation_champ"] = {"jacobiens_negatifs_pct": float(100 * (jac <= 0).mean()),
                                   "jacobien_median": float(np.median(jac)),
                                   "deplacement_moyen_mm": float(np.linalg.norm(xt - X0, axis=1).mean())}
        res["simulation"] = mesures(warp.reshape(cible.shape), cible, warp_l.reshape(cible.shape) if ls is not None else None,
                                    lc, masque)
        res["identite"] = mesures(ident, cible, ident_l, lc, masque)
    else:
        masque = masque_cible
        res["identite"] = mesures(ident, cible, ident_l, lc, masque)
    if a.demons:
        import SimpleITK as sitk
        fi = sitk.GetImageFromArray(cible.transpose(2, 1, 0).astype(np.float32))
        mo = sitk.GetImageFromArray(ident.transpose(2, 1, 0).astype(np.float32))
        reg = sitk.DiffeomorphicDemonsRegistrationFilter()
        reg.SetNumberOfIterations(100)
        reg.SetStandardDeviations(1.5)
        champ = reg.Execute(fi, mo)
        jac = sitk.GetArrayFromImage(sitk.DisplacementFieldJacobianDeterminant(champ)).transpose(2, 1, 0)
        tr = sitk.DisplacementFieldTransform(sitk.Cast(champ, sitk.sitkVectorFloat64))
        w = sitk.GetArrayFromImage(sitk.Resample(mo, fi, tr, sitk.sitkLinear)).transpose(2, 1, 0)
        wl = None
        if ident_l is not None:
            ml = sitk.GetImageFromArray(ident_l.transpose(2, 1, 0).astype(np.int16))
            wl = sitk.GetArrayFromImage(sitk.Resample(ml, fi, tr, sitk.sitkNearestNeighbor)).transpose(2, 1, 0)
        res["demons"] = mesures(w, cible, wl, lc, masque)
        dep = np.linalg.norm(sitk.GetArrayFromImage(champ), axis=-1).transpose(2, 1, 0) * np.abs(np.diag(C.affine)[:3]).mean()
        res["demons"]["jacobien"] = {"min": float(jac[masque].min()), "p1": float(np.percentile(jac[masque], 1)),
                                     "mediane": float(np.median(jac[masque])), "negatifs": int((jac[masque] <= 0).sum()),
                                     "negatifs_pct": float(100 * (jac[masque] <= 0).mean()),
                                     "deplacement_moyen_mm": float(dep[masque].mean())}
    if a.demons_composes is not None:
        import SimpleITK as sitk
        chemins = [a.t2_source] + [c for c in a.demons_composes.split(",") if c] + [a.t2_cible]
        comp, si = demons_composes(chemins, a.cache_demons)
        fi, mo = si[-1], si[0]
        w = sitk.GetArrayFromImage(sitk.Resample(mo, fi, comp, sitk.sitkLinear, 0.0)).transpose(2, 1, 0)
        wl = None
        if ls is not None:
            ml = vers_sitk(ls, S.affine, np.int16)
            wl = sitk.GetArrayFromImage(sitk.Resample(ml, fi, comp, sitk.sitkNearestNeighbor, 0)).transpose(2, 1, 0)
        res["demons_composes"] = mesures(w, cible, wl, lc, masque)
        champ = sitk.TransformToDisplacementField(comp, sitk.sitkVectorFloat64, fi.GetSize(), fi.GetOrigin(), fi.GetSpacing(),
                                                  fi.GetDirection())
        jac = sitk.GetArrayFromImage(sitk.DisplacementFieldJacobianDeterminant(champ)).transpose(2, 1, 0)
        dep = np.linalg.norm(sitk.GetArrayFromImage(champ), axis=-1).transpose(2, 1, 0)
        res["demons_composes"]["jacobien"] = {"min": float(jac[masque].min()),
                                              "negatifs_pct": float(100 * (jac[masque] <= 0).mean()),
                                              "deplacement_moyen_mm": float(dep[masque].mean()), "paires": len(chemins) - 1}
    print(json.dumps(res, indent=1, ensure_ascii=False))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
