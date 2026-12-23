#!/usr/bin/env python3
"""Qualité d'un maillage tétraédrique de gyroxide (Netgen .mesh, ou .vtu de `gyroxide mesh` / `clean`) : volumes, angles
dièdres, rapport rayon circonscrit / arête, tétraèdres plats, éléments dans l'épaisseur du cortex.

    python3 tools/mesh_quality.py mesh.mesh [mesh.nodal_h.npy] [--json qualite.json]
    python3 tools/mesh_quality.py maillage.vtu [--epaisseur 1.3] [--json qualite.json]

Imprime : nombre de nœuds et de tétraèdres, volume minimal, tétraèdres retournés (orientation opposée à la majorité),
angle dièdre minimal (degrés) et part des tétraèdres sous 5 et 10 degrés, rapport rayon circonscrit sur arête la plus
courte (médian, 99e centile), tétraèdres plats (hauteur minimale < 5 % de l'arête la plus longue) et, avec une épaisseur
corticale, le nombre de tétraèdres traversés le long de l'épaisseur du cortex (épaisseur / arête équivalente des
tétraèdres de la couche corticale, médiane et premier décile). Couche corticale : pour un .mesh de la chaîne de l'atlas,
les tétraèdres dont le centre est à moins de l'épaisseur nodale (table, ligne 0) de la piale ; pour un .vtu, ceux dont les
quatre nœuds ont le champ nodal `gray_matter` (sinon `cortex`), avec l'épaisseur moyenne de surfx (`--epaisseur`, mm).
`--json` écrit ces grandeurs (lues par le bilan qualité du benchmark, tools/bench_qc.py).
"""
import argparse
import json
import re
import sys

import numpy as np

SEUIL_PLAT = 0.05  # hauteur minimale / arête la plus longue sous laquelle un tétraèdre est plat


def lire_mesh(path):
    """Netgen .mesh de gyroxide : nœuds, tétraèdres (indices depuis 0)."""
    with open(path) as f:
        nl = f.read().split("\n")
    n = int(nl[0])
    X = np.array([ln.split() for ln in nl[1:1 + n]], float)
    nt = int(nl[1 + n])
    T = np.array([ln.split()[1:5] for ln in nl[2 + n:2 + n + nt]], int) - 1
    return X, T, {}


def lire_vtu(path):
    """.vtu ASCII de gyroxide (UnstructuredGrid de tétraèdres, type VTK 10) : nœuds, tétraèdres, champs nodaux."""
    with open(path) as f:
        texte = f.read()
    pts = re.search(r"<Points>\s*<DataArray[^>]*>(.*?)</DataArray>", texte, re.S)
    if pts is None or 'format="ascii"' not in texte:
        raise ValueError(f"{path} : .vtu ASCII attendu (Points, connectivity)")
    X = np.array(pts.group(1).split(), float).reshape(-1, 3)
    champs = {}
    for attr, corps in re.findall(r"<DataArray([^>]*)>(.*?)</DataArray>", texte, re.S):
        nom = re.search(r'Name="([^"]+)"', attr)
        if nom:
            champs[nom.group(1)] = np.array(corps.split(), float)
    conn, types = champs.pop("connectivity").astype(int), champs.pop("types").astype(int)
    off = champs.pop("offsets").astype(int)
    if not (types == 10).all() or not (np.diff(np.r_[0, off]) == 4).all():
        raise ValueError(f"{path} : seulement des tétraèdres attendus")
    T = conn.reshape(-1, 4)
    nodaux = {k: v for k, v in champs.items() if v.size == len(X)}
    return X, T, nodaux


def lire(path):
    return lire_vtu(path) if str(path).endswith(".vtu") else lire_mesh(path)


def qualite(X, T, cortical=None, epaisseur=None):
    """Grandeurs de qualité d'un maillage (X : nœuds, T : tétraèdres). `cortical` : booléen par tétraèdre (couche
    corticale) ; `epaisseur` : épaisseur corticale (mm), scalaire ou tableau par tétraèdre."""
    P = X[T]
    a, b, c, d = (P[:, k] for k in range(4))
    vs = np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a)) / 6
    signe = 1.0 if (vs > 0).sum() >= (vs < 0).sum() else -1.0
    vol = vs * signe
    # angles dièdres : pour chaque arête (i, j), angle entre les deux faces qui la contiennent
    dih = []
    for i, j, k, l in [(0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2), (1, 2, 0, 3), (1, 3, 0, 2), (2, 3, 0, 1)]:
        e = P[:, j] - P[:, i]
        e = e / np.linalg.norm(e, axis=1, keepdims=True)
        u = P[:, k] - P[:, i]
        v = P[:, l] - P[:, i]
        u = u - np.einsum("ij,ij->i", u, e)[:, None] * e
        v = v - np.einsum("ij,ij->i", v, e)[:, None] * e
        cos = np.einsum("ij,ij->i", u, v) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
        dih.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    dih = np.array(dih)
    mn = dih.min(0)
    aretes = np.stack([np.linalg.norm(P[:, i] - P[:, j], axis=1) for i in range(4) for j in range(i + 1, 4)])
    # rayon circonscrit : ‖|u|² (v×w) + |v|² (w×u) + |w|² (u×v)‖ / (12 |V|)
    u, v, w = b - a, c - a, d - a
    num = (np.einsum("ij,ij->i", u, u)[:, None] * np.cross(v, w) + np.einsum("ij,ij->i", v, v)[:, None] * np.cross(w, u)
           + np.einsum("ij,ij->i", w, w)[:, None] * np.cross(u, v))
    with np.errstate(divide="ignore", invalid="ignore"):
        rr = np.linalg.norm(num, axis=1) / (12 * np.abs(vs)) / aretes.min(0)
    # hauteur minimale : 3 |V| / aire de la plus grande face
    aire_max = np.max([0.5 * np.linalg.norm(np.cross(P[:, j] - P[:, i], P[:, k] - P[:, i]), axis=1)
                       for i, j, k in [(1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)]], axis=0)
    hmin = 3 * np.abs(vs) / aire_max
    q = {
        "noeuds": int(len(X)), "tetraedres": int(len(T)),
        "volume_min": float(vol.min()), "volume_median": float(np.median(vol)),
        "tetraedres_retournes": int((vol <= 0).sum()),
        "diedre_min_deg": float(mn.min()), "diedre_max_deg": float(dih.max()),
        "part_diedre_sous_5": float((mn < 5).mean()), "part_diedre_sous_10": float((mn < 10).mean()),
        "rayon_arete_median": float(np.nanmedian(rr)), "rayon_arete_p99": float(np.nanpercentile(rr, 99)),
        "arete_min": float(aretes.min()), "rapport_aretes_median": float(np.median(aretes.max(0) / aretes.min(0))),
        "tetraedres_plats": int((hmin < SEUIL_PLAT * aretes.max(0)).sum()), "seuil_plat": SEUIL_PLAT,
        "couches_epaisseur_mediane": None, "couches_epaisseur_d1": None, "tetraedres_corticaux": None,
    }
    if cortical is not None and epaisseur is not None and cortical.any():
        h = np.asarray(epaisseur, float)
        h = h[cortical] if h.ndim else h
        eq = np.cbrt(6 * np.sqrt(2) * np.abs(vs[cortical]))  # arête du tétraèdre régulier de même volume
        layers = h / eq
        q.update(couches_epaisseur_mediane=float(np.median(layers)), couches_epaisseur_d1=float(np.percentile(layers, 10)),
                 tetraedres_corticaux=int(cortical.sum()))
    return q


def couche_vtu(T, champs):
    """Tétraèdres de la couche corticale d'un .vtu : les quatre nœuds dans `gray_matter` (sinon `cortex`)."""
    for nom in ("gray_matter", "cortex"):
        if nom in champs:
            return (champs[nom] > 0.5)[T].all(1)
    return None


def afficher(q):
    print(f"{q['noeuds']} nœuds, {q['tetraedres']} tétraèdres ; volume min {q['volume_min']:.2e} (médian "
          f"{q['volume_median']:.2e}) ; retournés {q['tetraedres_retournes']}")
    print(f"angle dièdre min {q['diedre_min_deg']:.2f}° ; sous 5° : {100 * q['part_diedre_sous_5']:.2f} % ; sous 10° : "
          f"{100 * q['part_diedre_sous_10']:.2f} % ; max {q['diedre_max_deg']:.1f}°")
    print(f"arête min {q['arete_min']:.2e} ; rapport arête max / min médian {q['rapport_aretes_median']:.2f} ; rayon "
          f"circonscrit / arête min : médian {q['rayon_arete_median']:.2f}, 99e centile {q['rayon_arete_p99']:.2f} ; "
          f"plats {q['tetraedres_plats']}")
    if q["couches_epaisseur_mediane"] is not None:
        print(f"tétraèdres corticaux {q['tetraedres_corticaux']} ; épaisseur / arête équivalente : médiane "
              f"{q['couches_epaisseur_mediane']:.2f}, décile bas {q['couches_epaisseur_d1']:.2f}")


def evaluer(path, epaisseur=None, table_h=None):
    """Qualité du maillage `path` (.mesh ou .vtu) ; rend le dictionnaire de `qualite`, avec le chemin."""
    X, T, champs = lire(path)
    cortical, ep = couche_vtu(T, champs), epaisseur
    if table_h:
        from scipy.spatial import cKDTree
        h = np.load(table_h)[0]
        ns = 32492  # sommets de la piale de l'atlas dHCP, en tête du maillage
        hn = h[T].mean(1)
        cortical = cKDTree(X[:ns]).query(X[T].mean(1))[0] < hn
        ep = hn
    q = qualite(X, T, cortical, ep)
    q["maillage"] = str(path)
    q["epaisseur_mm"] = epaisseur
    return q


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("maillage", help=".mesh (Netgen) ou .vtu")
    ap.add_argument("table_h", nargs="?", help=".mesh : table d'épaisseur nodale (.nodal_h.npy, ligne 0)")
    ap.add_argument("--epaisseur", type=float, help=".vtu : épaisseur corticale moyenne (mm, surfx)")
    ap.add_argument("--json", help="écrit les grandeurs dans ce fichier JSON")
    args = ap.parse_args(argv)
    q = evaluer(args.maillage, args.epaisseur, args.table_h)
    afficher(q)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(q, f, indent=1, ensure_ascii=False)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
