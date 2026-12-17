#!/usr/bin/env python3
"""Diagnostic des plis manquants (benchmark, 17 décembre) : à un âge donné, les sillons de la surface piale de l'atlas qui
n'apparaissent pas dans la surface simulée au même temps normalisé.

    python3 tools/plis_manquants.py <atlas_pial.gii> <sim_pial.gii> [--seuil-mm 1.0] [--aire-min 20] [--json sortie.json]

Méthode (sans correspondance de sommets) :
1. profondeur sulcale locale de chaque sommet (mm) : écart à la surface lissée (300 passes de moyenne), le long de la normale ;
2. sillons de l'atlas = composantes connexes (par les arêtes) des sommets à plus de --seuil-mm de profondeur, d'aire au moins
   --aire-min mm² ;
3. recalage rigide de la simulation sur l'atlas (ICP, tools/surface_controle.py), puis, pour chaque sommet d'atlas, profondeur de
   la simulation au point le plus proche ;
4. un sillon est « présent » si la profondeur simulée médiane sur ses sommets dépasse la moitié de la profondeur atlas médiane,
   « faible » au-dessus du quart, « absent » sinon.
Sortie : nombre de sillons, aire de sillon retrouvée, liste des sillons (aire, profondeur atlas / simulée, centre en mm, état).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import surface_controle as sc  # noqa: E402


def profondeur(v):
    eq = ConvexHull(v).equations
    p = np.empty(len(v))
    for i in range(0, len(v), 20000):
        p[i:i + 20000] = np.min(-(v[i:i + 20000] @ eq[:, :3].T + eq[:, 3]), axis=1)
    return np.clip(p, 0.0, None)


def sulc(v, f, iterations=300):
    """Profondeur sulcale locale (mm, > 0 au fond des sillons) : déplacement de chaque sommet par rapport à la surface lissée
    (moyennes de voisins, `iterations` passes), projeté sur la normale de la surface lissée (vers l'extérieur)."""
    n = len(v)
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.vstack([e, e[:, ::-1]])
    adj = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    deg = np.asarray(adj.sum(1)).ravel()
    w = v.copy()
    for _ in range(iterations):
        w = 0.5 * w + 0.5 * (adj @ w) / deg[:, None]
    fn = np.cross(w[f[:, 1]] - w[f[:, 0]], w[f[:, 2]] - w[f[:, 0]])
    nrm = np.zeros_like(w)
    for k in range(3):
        np.add.at(nrm, f[:, k], fn)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    if np.mean(np.einsum("ij,ij->i", w - w.mean(0), nrm)) < 0:  # normales vers l'extérieur
        nrm = -nrm
    return np.einsum("ij,ij->i", w - v, nrm)


def aires_sommets(v, f):
    a = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    out = np.zeros(len(v))
    for k in range(3):
        np.add.at(out, f[:, k], a / 3.0)
    return out


def recaler(sim, ref):
    """Simulation recalée rigidement sur l'atlas : axes principaux puis ICP (meilleur des 8 sens d'axes)."""
    import itertools
    c, cr = sim.mean(0), ref.mean(0)
    pa = np.linalg.eigh(np.cov((sim - c).T))[1]
    pr = np.linalg.eigh(np.cov((ref - cr).T))[1]
    best = None
    for s in itertools.product([1, -1], repeat=3):
        x = sc.icp(((sim - c) @ pa) * s @ pr.T + cr, ref)
        d = np.sqrt((cKDTree(ref).query(x)[0] ** 2).mean())
        if best is None or d < best[0]:
            best = (d, x)
    return best[1]


def diagnostic(atlas, sim, seuil=0.5, aire_min=10.0):
    va, fa = sc.lire(atlas)
    vs, fs = sc.lire(sim)
    pa, ps = sulc(va, fa), sulc(vs, fs)
    aa = aires_sommets(va, fa)
    profond = pa > seuil
    e = np.vstack([fa[:, [0, 1]], fa[:, [1, 2]], fa[:, [2, 0]]])
    e = e[profond[e[:, 0]] & profond[e[:, 1]]]
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(va), len(va)))
    _, lab = connected_components(g, directed=False)
    x = recaler(vs, va)
    _, j = cKDTree(x).query(va)
    ps_sur_a = ps[j]
    sillons = []
    for k in np.unique(lab[profond]):
        m = profond & (lab == k)
        aire = float(aa[m].sum())
        if aire < aire_min:
            continue
        da, ds = float(np.median(pa[m])), float(np.median(ps_sur_a[m]))
        etat = "présent" if ds > 0.5 * da else ("faible" if ds > 0.25 * da else "absent")
        sillons.append({"aire_mm2": round(aire, 1), "prof_atlas_mm": round(da, 2), "prof_sim_mm": round(ds, 2),
                        "centre_mm": [round(float(t), 1) for t in (va[m] * aa[m, None]).sum(0) / aa[m].sum()],
                        "etat": etat})
    sillons.sort(key=lambda s: -s["aire_mm2"])
    tot = sum(s["aire_mm2"] for s in sillons)
    par = {e: sum(s["aire_mm2"] for s in sillons if s["etat"] == e) / tot if tot else 0.0
           for e in ("présent", "faible", "absent")}
    return {"sillons": len(sillons), "aire_sillons_mm2": round(tot, 1),
            "part_aire": {k: round(v, 3) for k, v in par.items()},
            "nombre": {e: sum(1 for s in sillons if s["etat"] == e) for e in ("présent", "faible", "absent")},
            "liste": sillons}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("atlas")
    ap.add_argument("sim")
    ap.add_argument("--seuil-mm", type=float, default=0.5)
    ap.add_argument("--aire-min", type=float, default=10.0)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    r = diagnostic(a.atlas, a.sim, a.seuil_mm, a.aire_min)
    print(json.dumps({k: v for k, v in r.items() if k != "liste"}))
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
