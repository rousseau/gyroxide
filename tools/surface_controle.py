#!/usr/bin/env python3
"""Contrôle d'une surface produite par la chaîne contre une surface de référence fournie par un atlas, dans un repère inconnu
(benchmark, E132 : surfaces mi-corticales ONPRC du macaque, dont le repère n'est pas celui des volumes livrés).

    python3 tools/surface_controle.py <surface.gii> <reference.gii> [--blanche white.gii] [--json sortie.json]

Si --blanche est donnée (même triangulation que la surface, cas de surfx : la piale est la blanche déplacée), la surface
comparée est la mi-épaisseur (blanche + piale) / 2. Recalage rigide par ICP (points les plus proches, Kabsch), départ
par les axes principaux, en essayant les 8 sens d'axes (le repère de l'atlas peut retourner un axe) ; on garde le meilleur ; --echelle :
similitude (Umeyama), pour une référence dans un repère normalisé. Écrit : distance symétrique (rms, médiane, p95, mm) après
recalage, échelle, rapport d'aire surface / référence, symétrie retenue.
"""
import argparse
import itertools
import json
import sys

import numpy as np
from scipy.spatial import cKDTree


def lire(path):
    import nibabel as nib
    g = nib.load(path)
    return g.darrays[0].data.astype(float), g.darrays[1].data.astype(int)


def aire(v, f):
    return 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum()


def kabsch(p, q, echelle=False):
    """Rotation R (fois une échelle s si `echelle`, Umeyama) et translation t minimisant |s R p + t - q| (points appariés)."""
    cp, cq = p.mean(0), q.mean(0)
    u, sv, vt = np.linalg.svd((p - cp).T @ (q - cq))
    dd = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1, 1, dd]) @ u.T
    if echelle:
        r = r * (sv * [1, 1, dd]).sum() / ((p - cp) ** 2).sum()
    return r, cq - r @ cp


def icp(src, ref, iters=60, echelle=False):
    tree = cKDTree(ref)
    x = src.copy()
    for _ in range(iters):
        _, j = tree.query(x)
        r, t = kabsch(x, ref[j], echelle)
        x2 = x @ r.T + t
        if np.abs(x2 - x).max() < 1e-6:
            x = x2
            break
        x = x2
    return x


def distances(a, b):
    da, _ = cKDTree(b).query(a)
    db, _ = cKDTree(a).query(b)
    return np.concatenate([da, db])


def controle(v, f, ref_v, ref_f, echelle=False):
    best = None
    c, cr = v.mean(0), ref_v.mean(0)
    # départ : axes principaux de la surface sur ceux de la référence, avec les 8 choix de sens des axes
    pa = np.linalg.eigh(np.cov((v - c).T))[1]
    pr = np.linalg.eigh(np.cov((ref_v - cr).T))[1]
    for s in itertools.product([1, -1], repeat=3):
        x = icp(((v - c) @ pa) * s @ pr.T + cr, ref_v, echelle=echelle)
        d = distances(x, ref_v)
        rms = float(np.sqrt((d**2).mean()))
        if best is None or rms < best["rms_mm"]:
            best = {"symetrie": list(s), "rms_mm": rms, "mediane_mm": float(np.median(d)),
                    "p95_mm": float(np.percentile(d, 95)),
                    "echelle": float(np.sqrt(((x - x.mean(0)) ** 2).sum() / ((v - c) ** 2).sum()))}
    best["rapport_aire"] = float(aire(v, f) / aire(ref_v, ref_f))
    best["sommets"], best["sommets_reference"] = len(v), len(ref_v)
    return best


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("surface")
    ap.add_argument("reference")
    ap.add_argument("--blanche", help="surface blanche de même triangulation : comparer la mi-épaisseur")
    ap.add_argument("--json", help="fichier de sortie")
    ap.add_argument("--echelle", action="store_true", help="recalage par similitude (échelle libre) au lieu de rigide")
    a = ap.parse_args(argv)
    v, f = lire(a.surface)
    if a.blanche:
        w, fw = lire(a.blanche)
        if w.shape != v.shape or not np.array_equal(fw, f):
            sys.exit("--blanche : triangulation différente de la surface")
        v = 0.5 * (v + w)
    rv, rf = lire(a.reference)
    out = controle(v, f, rv, rf, a.echelle)
    print(json.dumps(out))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(out, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
