#!/usr/bin/env python3
"""Mesures de plissement uniformes (E143) : une seule fonction, appliquée à l'identique aux surfaces piales de l'atlas et
aux surfaces simulées, sans correspondance de sommets.

    python3 tools/plissement.py <surface.surf.gii> [...]     # mesures de quelques surfaces, en mm

1. Rééchantillonnage commun : longueur d'arête cible c = REL x V^(1/3) (V : volume enfermé par la surface, REL = 0,02),
   même règle pour l'atlas et la simulation. Remaillage isotrope de surfoxide (`gyroxide remesh`, surfoxide-remesh,
   Botsch-Kobbelt : coupure, fusion, bascule, relaxation tangentielle, projection sur la surface d'origine) : arête
   médiane voisine de c, plus fine ou plus grossière que l'entrée, donc des courbures H et K mesurées à la même échelle
   quelle que soit la densité de la surface fournie. Sans binaire gyroxide (ou si le remaillage échoue), repli sur la
   subdivision de Loop tant que l'arête médiane dépasse c, deux fois au plus (arête finale entre c / 2 et c ; une surface
   déjà plus fine reste telle quelle, et K en dépend alors). Colonne reechantillonnage : remesh ou loop.
   La cible doit rester au-dessus de l'arête médiane des surfaces comparées (colonne arete_entree_mm) : plus fine, le
   remaillage reproduit les facettes de l'entrée (projection sur une surface linéaire par morceaux) et K en redépend.
   CRL SG21, piale de l'atlas (arête 0,59 mm) contre piale à 0,35 mm (0,41 mm), écart-type de K : 1,46 contre 2,55 mm^-2
   avec Loop ; 1,58 contre 1,94 en remaillant à 0,29 mm (REL = 0,01) ; 0,60 contre 0,62 à 0,58 mm (REL = 0,02).
2. Mesures (`mesures`) :
   - sur la surface d'origine (grandeurs exactes, que la subdivision de Loop, lissante, réduirait : -6 % d'aire sur la piale
     du macaque à G122) : aire, volume enfermé, indice de gyrification GI = aire / aire de l'enveloppe convexe, indice
     A / V^(2/3) ;
     rapport_aire_a0 = A / A(premier âge de la même source), rempli par `completer_a0` ;
   - sur la surface rééchantillonnée :
     - profondeur sulcale DPF* de surfx (`surfx depth`, Dieudonné et al. ; même algorithme que les surfaces de l'atlas) :
       profondeur en mm = -DPF* x L (L = V_enveloppe^(1/3), positive dans les sillons) ; profondeur p95 - p5 ; part de l'aire
       en sillon (profondeur > 0) ; colonnes vides sans surfx ;
     - puissance de courbure moyenne par bandes 1-2, 2-4, 4-8, 8-16 mm (filtre de chaleur, tools/fold_standard.py) ;
     - courbures moyenne H (laplacien cotangent) et gaussienne K (défaut angulaire), à la façon de Toro : moyenne, écart-type,
       5e, 50e et 95e centiles pondérés par l'aire (mm^-1, mm^-2 ; H > 0 sur les crêtes ; sphère de rayon R : 1/R, 1/R²) ;
     - épaisseur corticale, si une surface blanche est donnée (`blanche`) : la même mesure pour l'atlas et la simulation
       (blanche simulée d'E144, interface cortex / noyau du maillage) : blanche remaillée à la cible c, puis
       `surfx check <blanche> --outer <piale>`, distance moyenne des sommets de la blanche à la piale (pair.mean_distance,
       mm ; colonne epaisseur_moy_mm, vide sans surfx) ; pour l'atlas, en plus, l'épaisseur de surfx par correspondance
       blanche -> piale (thickness.shape.gii, masque du cortex ; colonne epaisseur_surfx_mm).
3. mesures/plissement.tsv (tools/bench.py, étape measure) : une ligne par (jeu, age, t, source atlas|simulation, variante).
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

REL = 0.02  # longueur d'arête cible / V^(1/3)
BANDES = ["1_2", "2_4", "4_8", "8_16"]
QUANTILES = [5, 50, 95]
COLONNES = (["jeu", "age", "t", "source", "variante", "fichier", "arete_entree_mm", "arete_cible_mm", "arete_mediane_mm", "reechantillonnage", "sommets",
             "aire_mm2", "rapport_aire_a0", "volume_mm3", "gi", "indice_av", "prof_p95_p5_mm", "part_aire_sillon"]
            + [f"bande_{b}" for b in BANDES]
            + [f"{c}_{s}" for c in ("H", "K") for s in ["moy", "et"] + [f"p{q}" for q in QUANTILES]]
            + ["epaisseur_moy_mm", "epaisseur_surfx_mm"])


# --- géométrie --------------------------------------------------------------------------------------------------------
def lire_gii(path):
    import nibabel as nib
    g = nib.load(str(path))
    return g.darrays[0].data.astype(float), g.darrays[1].data.astype(np.int64)


def ecrire_gii(path, v, f):
    import nibabel as nib
    g = nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(v.astype(np.float32), intent="NIFTI_INTENT_POINTSET"),
                                      nib.gifti.GiftiDataArray(f.astype(np.int32), intent="NIFTI_INTENT_TRIANGLE")])
    nib.save(g, str(path))


def volume_signe(v, f):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def aires_faces(v, f):
    return 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)


def aretes(f):
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    return np.unique(e, axis=0)


def arete_mediane(v, f):
    e = aretes(f)
    return float(np.median(np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)))


def loop(v, f):
    """Une subdivision de Loop d'une surface fermée (1 face -> 4) : sommets d'arête 3/8 (a + b) + 1/8 (c + d), anciens
    sommets (1 - n β) v + β Σ voisins, β de Warren (3/16 si n = 3, sinon 3 / (8 n))."""
    n = len(v)
    he = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])      # demi-arêtes (i -> j)
    opp = np.concatenate([f[:, 2], f[:, 0], f[:, 1]])                      # sommet opposé
    cle = np.minimum(he[:, 0], he[:, 1]) * n + np.maximum(he[:, 0], he[:, 1])
    uniq, inv = np.unique(cle, return_inverse=True)
    ne = len(uniq)
    a, b = uniq // n, uniq % n
    somme_opp = np.zeros((ne, 3))
    np.add.at(somme_opp, inv, v[opp])
    cnt = np.bincount(inv, minlength=ne)
    if (cnt != 2).any():
        raise ValueError("subdivision de Loop : surface non fermée ou non variété")
    ve = 3 / 8 * (v[a] + v[b]) + 1 / 8 * somme_opp
    adj = sp.coo_matrix((np.ones(2 * ne), (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    val = np.asarray(adj.sum(1)).ravel()
    beta = np.where(val == 3, 3 / 16, 3 / (8 * np.maximum(val, 1)))
    vo = (1 - val * beta)[:, None] * v + beta[:, None] * (adj @ v)
    m = n + inv.reshape(3, -1).T                                          # sommets d'arête de (01, 12, 20)
    m01, m12, m20 = m[:, 0], m[:, 1], m[:, 2]
    f2 = np.concatenate([np.c_[f[:, 0], m01, m20], np.c_[m01, f[:, 1], m12], np.c_[m20, m12, f[:, 2]], np.c_[m01, m12, m20]])
    return np.vstack([vo, ve]), f2


def gyroxide_exe():
    """Binaire gyroxide (sous-commande remesh) : $GYROXIDE (défini mais absent : aucun), sinon target/release du dépôt,
    sinon PATH ; None s'il manque."""
    if "GYROXIDE" in os.environ:
        return os.environ["GYROXIDE"] if Path(os.environ["GYROXIDE"]).is_file() else None
    for c in (str(ROOT / "target/release/gyroxide"), shutil.which("gyroxide")):
        if c and Path(c).is_file():
            return c
    return None


def remailler(v, f, cible, exe, iterations=5):
    """Remaillage isotrope (`gyroxide remesh`) de (v, f) à l'arête `cible` ; None si exe manque ou si le remaillage échoue."""
    if exe is None:
        return None
    with tempfile.TemporaryDirectory() as t:
        src, dst = Path(t) / "in.surf.gii", Path(t) / "out.surf.gii"
        ecrire_gii(src, v, f)
        r = subprocess.run([exe, "remesh", str(src), str(dst), "--target", repr(float(cible)),
                            "--iterations", str(iterations)], capture_output=True, text=True, timeout=600)
        if r.returncode != 0 or not dst.is_file():
            print(f"plissement : remaillage impossible ({r.stderr.strip()[-200:]}), repli sur Loop", file=sys.stderr)
            return None
        return lire_gii(dst)


def reechantillonner(v, f, cible, max_niveaux=2, remesh=None):
    """Remaillage isotrope à l'arête `cible` par `remesh` (binaire gyroxide) ; sans lui, subdivisions de Loop tant que
    l'arête médiane dépasse `cible`. Rend (v, f, arête médiane, "remesh" | "loop")."""
    r = remailler(v, f, cible, remesh)
    if r is not None:
        return r[0], r[1], arete_mediane(*r), "remesh"
    med = arete_mediane(v, f)
    for _ in range(max_niveaux):
        if med <= cible:
            break
        v, f = loop(v, f)
        med = arete_mediane(v, f)
    return v, f, med, "loop"


def courbures(v, f):
    """Courbure moyenne H (laplacien cotangent, H > 0 sur les crêtes) et gaussienne K (défaut angulaire) par sommet,
    aire de Voronoï barycentrique ; rend (H, K, aires des sommets)."""
    from lobar_basis import cotan_laplacian
    lap, mass = cotan_laplacian(v, f)
    m = mass.diagonal()
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    if volume_signe(v, f) < 0:
        fn = -fn
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True)
    h = 0.5 * np.einsum("ij,ij->i", (lap @ v) / m[:, None], vn)
    ang = np.zeros(len(v))
    for k in range(3):
        u = v[f[:, (k + 1) % 3]] - v[f[:, k]]
        w = v[f[:, (k + 2) % 3]] - v[f[:, k]]
        c = np.einsum("ij,ij->i", u, w) / (np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1))
        np.add.at(ang, f[:, k], np.arccos(np.clip(c, -1, 1)))
    return h, (2 * np.pi - ang) / m, m


def stats_ponderees(x, w):
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = (np.cumsum(w) - 0.5 * w) / w.sum()
    moy = float(np.sum(w * x) / w.sum())
    et = float(np.sqrt(np.sum(w * (x - moy) ** 2) / w.sum()))
    return [moy, et] + [float(np.interp(q / 100, c, x)) for q in QUANTILES]


def surfx_exe():
    """surfx : $SURFX (défini mais absent : pas de surfx), sinon PATH, sinon le clone de la suite ; None s'il manque."""
    if "SURFX" in os.environ:
        return os.environ["SURFX"] if Path(os.environ["SURFX"]).is_file() else None
    for c in (os.environ.get("SURFX"), shutil.which("surfx"), str(Path.home() / "Exp/oxide/surfoxide/target/release/surfx")):
        if c and Path(c).is_file():
            return c
    return None


def dpf_star(v, f, exe):
    """DPF* de surfx (`surfx depth`, longueur L = enveloppe convexe) sur la surface (v, f) ; None sans surfx."""
    if exe is None:
        return None
    import nibabel as nib
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "s.surf.gii"
        ecrire_gii(p, v, f)
        r = subprocess.run([exe, "depth", str(p), "--out", str(Path(t) / "s")], capture_output=True, text=True)
        if r.returncode:
            print(f"plissement : surfx depth a échoué ({r.stderr.strip()[:200]})")
            return None
        return nib.load(str(Path(t) / "s_dpfstar.shape.gii")).darrays[0].data.astype(float)


def check_paire(blanche, piale, exe, min_epaisseur=0.02):
    """Rapport JSON de `surfx check <blanche> --outer <piale>` (contrat de la blanche, imbrication, distances : bloc
    `pair`), sur deux fichiers GIfTI ; None sans surfx ou en cas d'échec."""
    import json
    if exe is None:
        return None
    with tempfile.TemporaryDirectory() as t:
        out = Path(t) / "check.json"
        subprocess.run([exe, "check", str(blanche), "--outer", str(piale), "--min-thickness", repr(min_epaisseur),
                        "--json", str(out)], capture_output=True, text=True, timeout=1200)
        return json.loads(out.read_text()) if out.is_file() else None


def epaisseur_paire(blanche, piale, exe, remesh=None, cible=None):
    """Épaisseur moyenne (mm) d'un couple (sommets, faces) blanche / piale : blanche remaillée à `cible` (si `remesh`),
    puis distance moyenne de ses sommets à la piale (`surfx check`, pair.mean_distance) ; None sans surfx."""
    if exe is None:
        return None
    vw, fw = blanche
    if remesh is not None and cible is not None:
        r = remailler(vw, fw, cible, remesh)
        if r is not None:
            vw, fw = r
    with tempfile.TemporaryDirectory() as t:
        bw, pp = Path(t) / "white.surf.gii", Path(t) / "pial.surf.gii"
        ecrire_gii(bw, vw, fw)
        ecrire_gii(pp, *piale)
        r = check_paire(bw, pp, exe)
    d = (r or {}).get("pair", {}).get("mean_distance")
    return float(d) if d is not None else None


def mesures(v, f, *, blanche=None, epaisseur=None, surfx=None, remesh=None, rel=REL):
    """Mesures de plissement d'une surface fermée (en mm) ; rend un dictionnaire des colonnes de COLONNES (sauf jeu, age,
    t, source, variante, fichier, rapport_aire_a0). `remesh` : binaire gyroxide du remaillage isotrope (gyroxide_exe) ;
    None : subdivision de Loop. `blanche` : (sommets, faces) de la surface blanche du même hémisphère, pour l'épaisseur
    (surfx) ; `epaisseur` : épaisseur de surfx déjà connue (atlas), recopiée dans epaisseur_surfx_mm."""
    from fold_standard import Surface
    # aire, volume et GI : sur la surface d'origine (exacts ; le rééchantillonnage lisse à l'échelle de l'arête)
    vol = abs(volume_signe(v, f))
    aire = float(aires_faces(v, f).sum())
    out = {"aire_mm2": aire, "volume_mm3": vol, "gi": aire / ConvexHull(v).area, "indice_av": aire / vol ** (2 / 3)}
    cible = rel * vol ** (1 / 3)
    out["arete_entree_mm"] = arete_mediane(v, f)
    out["epaisseur_moy_mm"] = None
    if blanche is not None:
        out["epaisseur_moy_mm"] = epaisseur_paire(blanche, (v, f), surfx, remesh=remesh, cible=cible)
    v, f, med, methode = reechantillonner(v, f, cible, remesh=remesh)
    hull = ConvexHull(v)
    out.update(arete_cible_mm=cible, arete_mediane_mm=med, reechantillonnage=methode, sommets=len(v))
    h, k, m = courbures(v, f)
    for nom, x in (("H", h), ("K", k)):
        for s, val in zip(["moy", "et"] + [f"p{q}" for q in QUANTILES], stats_ponderees(x, m)):
            out[f"{nom}_{s}"] = val
    bandes = Surface(f, np.ones(len(v), bool)).metrics(v)["bands"]
    for b, val in zip(BANDES, bandes[:4]):
        out[f"bande_{b}"] = val
    dpf = dpf_star(v, f, surfx)
    if dpf is not None and len(dpf) == len(v):
        prof = -dpf * hull.volume ** (1 / 3)
        out["prof_p95_p5_mm"] = float(np.percentile(prof, 95) - np.percentile(prof, 5))
        out["part_aire_sillon"] = float(m[prof > 0].sum() / m.sum())
    else:
        out["prof_p95_p5_mm"] = out["part_aire_sillon"] = None
    out["epaisseur_surfx_mm"] = epaisseur
    return out


# --- tableau ----------------------------------------------------------------------------------------------------------
def ligne(jeu, age, t, source, variante, fichier, mes):
    d = {"jeu": jeu, "age": age, "t": t, "source": source, "variante": variante, "fichier": fichier, "rapport_aire_a0": None}
    d.update(mes)
    return d


def completer_a0(lignes):
    """rapport_aire_a0 : aire / aire du premier âge de la même (source, variante)."""
    a0 = {}
    for r in sorted(lignes, key=lambda r: float(r["t"])):
        k = (r["source"], r["variante"])
        a0.setdefault(k, float(r["aire_mm2"]))
        r["rapport_aire_a0"] = float(r["aire_mm2"]) / a0[k]
    return lignes


def fmt(x):
    if x is None or x == "":
        return ""
    if isinstance(x, float):
        return "" if not np.isfinite(x) else f"{x:.6g}"
    return str(x)


def ecrire(path, lignes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        fh.write("\t".join(COLONNES) + "\n")
        for r in lignes:
            fh.write("\t".join(fmt(r.get(c)) for c in COLONNES) + "\n")


def lire(path):
    import csv
    if not Path(path).is_file():
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__)
        return 2
    exe, gx = surfx_exe(), gyroxide_exe()
    lignes = []
    for p in argv:
        v, f = lire_gii(p)
        lignes.append(ligne("", "", 0.0, "surface", "", p, mesures(v, f, surfx=exe, remesh=gx)))
    for r in lignes:
        print("\n".join(f"{c}\t{fmt(r.get(c))}" for c in COLONNES if r.get(c) not in (None, "")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
