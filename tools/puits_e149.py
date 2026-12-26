#!/usr/bin/env python3
"""E149 : puits sulcaux (`surfx pits`, DPF* de slam, Auzias et al. 2015) de l'atlas de surfaces dHCP de la chaîne et des
surfaces simulées de chaînes d'ajustement, semaine par semaine ; part des puits de l'atlas qui ont un puits simulé à moins
de X mm (rappel) et part des puits simulés qui ont un puits de l'atlas à moins de X mm (précision).

Mesure en plus de plis_manquants (sillons), pas à sa place.

    python3 tools/puits_e149.py --prep data/full_paper_r0857/prep --surfx <surfx> --sortie <dossier> \\
        --chaine loi=out/paper_r0857/fit{w}_lbm --chaine rigide=<dossier>/w{w}.npy [--semaines 26-36] [--mm 32.98556]

- Atlas de la semaine w : `prep/w<w>/target.npy` (sommets de la surface, unités du maillage) et `prep/w<w>/faces.npy`.
- Chaîne : motif avec `{w}`, soit un dossier d'ajustement (dernier itéré `x_<k>.npy`, comme tools/chain_week.py et le
  bilan des sillons), soit un fichier .npy ; seules les `n` premières lignes (sommets de la surface) sont lues.
- Les surfaces simulées ont les sommets de l'atlas (même maillage) : un puits simulé au sommet i est placé au sommet i de
  l'atlas de la même semaine, et les distances se mesurent sur l'atlas, géodésiques (plus court chemin le long des arêtes,
  qui majore un peu la géodésique vraie) et euclidiennes. Seuls les puits du cortex (`cortex.npy` > 0,5) comptent.
- Niveau du hasard : autant de sommets tirés au hasard dans le cortex que de puits simulés (moyenne de 50 tirages).
Sorties : <sortie>/puits.tsv (une ligne par semaine et chaîne) et les puits de chaque surface (<sortie>/<chaîne>/w<w>_pits.json).
"""
import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

SEUILS = (3.0, 5.0)


def dernier_itere(d):
    """Dernier itéré `x_<k>.npy` d'un dossier d'ajustement (k numérique le plus grand)."""
    ks = [int(m[1]) for p in Path(d).glob("x_*.npy") if (m := re.fullmatch(r"x_(\d+)\.npy", p.name))]
    if not ks:
        raise FileNotFoundError(f"{d} : aucun itéré x_<k>.npy")
    return Path(d) / f"x_{max(ks)}.npy"


def surface_chaine(motif, w, n):
    p = Path(motif.format(w=w))
    return np.load(dernier_itere(p) if p.is_dir() else p)[:n]


def ecrire_gii(path, v, f):
    import nibabel as nib
    g = nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(v.astype(np.float32), intent="NIFTI_INTENT_POINTSET"),
                                      nib.gifti.GiftiDataArray(f.astype(np.int32), intent="NIFTI_INTENT_TRIANGLE")])
    nib.save(g, str(path))


def puits(surfx, v, f, prefixe):
    """Sommets des puits de `surfx pits` sur la surface (v en mm, f) ; écrit <prefixe>.surf.gii et <prefixe>_pits.json."""
    gii = prefixe.with_name(prefixe.name + ".surf.gii")
    ecrire_gii(gii, v, f)
    subprocess.run([str(surfx), "pits", str(gii), "--out", str(prefixe)], check=True, stdout=subprocess.DEVNULL)
    gii.unlink()
    return np.array([p["vertex"] for p in json.loads(prefixe.with_name(prefixe.name + "_pits.json").read_text())["pits"]],
                    dtype=int)


def graphe(v, f):
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    lg = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    return coo_matrix((lg, (e[:, 0], e[:, 1])), shape=(len(v),) * 2).tocsr()


def distances(g, v, de, vers):
    """Distance (géodésique le long des arêtes, euclidienne) de chaque sommet de `de` au plus proche sommet de `vers`."""
    if len(vers) == 0:
        return np.full(len(de), np.inf), np.full(len(de), np.inf)
    geo = dijkstra(g, directed=False, indices=np.unique(vers), min_only=True, limit=max(SEUILS) + 1e-9)[de]
    euc, _ = cKDTree(v[vers]).query(v[de])
    return geo, euc


def bilan(v, f, atlas, sim, cortex=None, g=None, tirages=50, graine=0):
    """Rappel et précision à chaque seuil (géodésique et euclidien) des puits `sim` par rapport aux puits `atlas`, sur la
    surface de l'atlas (v, f), et rappel du hasard (même nombre de sommets tirés dans le cortex)."""
    g = graphe(v, f) if g is None else g
    cortex = np.ones(len(v), bool) if cortex is None else cortex
    atlas, sim = atlas[cortex[atlas]], sim[cortex[sim]]
    r_geo, r_euc = distances(g, v, atlas, sim)
    p_geo, p_euc = distances(g, v, sim, atlas)
    out = {"n_atlas": len(atlas), "n_sim": len(sim)}
    rng = np.random.default_rng(graine)
    candidats = np.flatnonzero(cortex)
    hasard = [distances(g, v, atlas, rng.choice(candidats, len(sim), replace=False))[0] for _ in range(tirages)] \
        if len(sim) and len(atlas) else []
    for x in SEUILS:
        k = f"{x:g}mm"
        part = (lambda d: float(np.mean(d <= x)) if len(d) else float("nan"))
        out[f"rappel_geo_{k}"], out[f"rappel_euc_{k}"] = part(r_geo), part(r_euc)
        out[f"precision_geo_{k}"], out[f"precision_euc_{k}"] = part(p_geo), part(p_euc)
        out[f"hasard_geo_{k}"] = float(np.mean([np.mean(h <= x) for h in hasard])) if hasard else float("nan")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--prep", required=True, type=Path)
    ap.add_argument("--surfx", required=True)
    ap.add_argument("--sortie", required=True, type=Path)
    ap.add_argument("--chaine", action="append", default=[], help="nom=motif ({w} : semaine)")
    ap.add_argument("--semaines", default="26-36")
    ap.add_argument("--mm", type=float, default=32.98556212088066, help="mm par unité du maillage (maxd_mm)")
    a = ap.parse_args(argv)
    w0, w1 = (int(x) for x in a.semaines.split("-"))
    chaines = dict(c.split("=", 1) for c in a.chaine)
    a.sortie.mkdir(parents=True, exist_ok=True)
    lignes = []
    for w in range(w0, w1 + 1):
        p = a.prep / f"w{w}"
        v = np.load(p / "target.npy")
        f = np.load(p / "faces.npy").astype(int)
        n = int(f.max()) + 1
        v = v[:n] * a.mm
        cortex = np.load(p / "cortex.npy")[:n] > 0.5
        (a.sortie / "atlas").mkdir(exist_ok=True)
        pa = puits(a.surfx, v, f, a.sortie / "atlas" / f"w{w}")
        g = graphe(v, f)
        for nom, motif in chaines.items():
            try:
                x = surface_chaine(motif, w, n) * a.mm
            except FileNotFoundError as e:
                print(f"SG {w} {nom} : absente ({e})", file=sys.stderr)
                continue
            (a.sortie / nom).mkdir(exist_ok=True)
            ps = puits(a.surfx, x, f, a.sortie / nom / f"w{w}")
            b = bilan(v, f, pa, ps, cortex, g)
            lignes.append({"semaine": w, "chaine": nom, **b})
            print(f"SG {w} {nom} : {b['n_atlas']} puits atlas, {b['n_sim']} simulés, rappel 3/5 mm "
                  f"{b['rappel_geo_3mm']:.2f}/{b['rappel_geo_5mm']:.2f}, précision {b['precision_geo_3mm']:.2f}/"
                  f"{b['precision_geo_5mm']:.2f}, hasard {b['hasard_geo_3mm']:.2f}/{b['hasard_geo_5mm']:.2f}", flush=True)
    if lignes:
        with open(a.sortie / "puits.tsv", "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(lignes[0]), delimiter="\t")
            wr.writeheader()
            for r in lignes:
                wr.writerow({k: (f"{x:.3f}" if isinstance(x, float) else x) for k, x in r.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
