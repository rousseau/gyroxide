#!/usr/bin/env python3
"""Bilan qualité d'un jeu du benchmark (E142) : `qc/qc.tsv`, une ligne par contrôle, pour chaque étape de la chaîne
(segmentation, surfaces, maillage, calage, simulation), avec un verdict OK, ALERTE ou ECHEC. Appelé par
`gyroxide bench <manifeste> --etapes qc` (tools/bench.py) ; ne lit que les sorties déjà écrites dans <travail>/<jeu>, n'écrit
que sous <travail>/<jeu>/qc (et le qualite.json du maillage, à côté de lui, s'il manque).

Colonnes de qc.tsv : jeu, age (vide pour un contrôle global au jeu), etape, critere (entre crochets : variante, run ou
résolution concernés), valeur, seuil, verdict, source (fichier lu, relatif au dossier du jeu).

  segmentation  labels BOUNTI-19 attendus (d'après la table [labels] du manifeste) présents à chaque âge ; volume de chaque
                label (mL) ; volume cortex + substance blanche non décroissant avec l'âge ; contrôle de segmentation de surfx
                (`segmentation.suspect` du rapport, contact cortex / fond)
  surfaces      contrôles de surfoxide-check (rapport de surfx) sur la piale et la blanche : fermée, 2-variété, une
                composante, genre 0, sans auto-intersection ni face dégénérée ; paire (check_pair) : blanche dans la piale,
                sans intersection, épaisseur minimale ; distance moyenne à la segmentation (surfqc.tsv) ; écart à la surface
                livrée (controle.tsv) ; surfaces fournies (dHCP) : topologie recomptée ici
  maillage      qualite.json du maillage de départ (tools/mesh_quality.py) : tétraèdres retournés, dièdres < 5° et < 10°,
                rayon circonscrit / arête, tétraèdres plats, tétraèdres dans l'épaisseur du cortex
  calage        par loi (simulation, simulation-<variante>) : écart d'aire atlas / simulation à chaque âge à la dernière
                passe, cale.ok, nombre de passes
  simulation    par run (run-<simulation.label>*) : status.json « done », aucune valeur NaN ou infinie dans sequence.tsv, temps
                final, dernière sortie présente, éléments retournés et résidu (journaux du run, diagnostics de la scorecard)

    python3 tools/bench_qc.py <dossier qc/qc.tsv>     # résumé d'un qc.tsv existant
"""
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

COLONNES = ["jeu", "age", "etape", "critere", "valeur", "seuil", "verdict", "source"]
ETAPES_QC = ["segmentation", "surfaces", "maillage", "calage", "simulation"]
RANG = {"OK": 0, "ALERTE": 1, "ECHEC": 2}
CORTEX_SB = (3, 4, 5, 6)  # codes BOUNTI-19 du cortex et de la substance blanche (gauche, droite)
# seuils (docs/benchmark.md, section « Bilan qualité »)
SEUILS = {
    "baisse_cortex_sb": 0.01,      # ALERTE si le volume cortex + SB baisse de plus de 1 % d'un âge au suivant
    "dihedre5": 0.01,              # ALERTE si plus de 1 % des tétraèdres ont un dièdre < 5°
    "dihedre10": 0.05,             # ALERTE si plus de 5 % ont un dièdre < 10°
    "rayon_arete_p99": 2.0,        # ALERTE au-delà (borne de qualité habituelle de TetGen, -q 2.0)
    "plats": 0.001,                # ALERTE si plus de 0,1 % de tétraèdres plats
    "couches": 2.0,                # ALERTE sous 2 tétraèdres dans l'épaisseur du cortex (médiane)
    "ecart_aire": 0.05,            # calage : OK sous 5 %
    "ecart_aire_echec": 0.20,      # calage : ECHEC au-delà de 20 %
    "t_final": 0.999,              # simulation : temps normalisé final attendu
}


class Bilan:
    """Accumulateur des lignes de qc.tsv."""

    def __init__(self, jeu, dossier):
        self.jeu, self.dossier, self.lignes = jeu, Path(dossier), []

    def source(self, p):
        if p is None:
            return ""
        p = Path(p)
        try:
            return str(p.relative_to(self.dossier))
        except ValueError:
            return str(p)

    def ajout(self, etape, critere, valeur, seuil, verdict, source=None, age=""):
        assert verdict in RANG, verdict
        if isinstance(valeur, float):
            valeur = f"{valeur:.6g}"
        self.lignes.append({"jeu": self.jeu, "age": "" if age is None else str(age), "etape": etape, "critere": critere,
                            "valeur": "" if valeur is None else str(valeur), "seuil": seuil, "verdict": verdict,
                            "source": self.source(source)})

    def test(self, etape, critere, valeur, ok, seuil, source=None, age="", sinon="ECHEC"):
        self.ajout(etape, critere, valeur, seuil, "OK" if ok else sinon, source, age)

    def ecrire(self, chemin):
        chemin.parent.mkdir(parents=True, exist_ok=True)
        with open(chemin, "w", newline="") as f:
            w = csv.DictWriter(f, COLONNES, delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(self.lignes)


# --- lecture ---------------------------------------------------------------------------------------------------------
def lire_tsv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def codes_attendus(m):
    """Codes BOUNTI-19 que la table [labels] du manifeste peut produire (classe latéralisée : les deux côtés)."""
    import bench
    out = set()
    for classe in m.get("labels", {}).values():
        code = classe if isinstance(classe, int) else bench.CLASSES_SURFOXIDE[classe]
        out.update(code if isinstance(code, tuple) else (code,))
    out.discard(0)
    return sorted(out)


def suffixe(nom):
    return f"[{nom}]" if nom else ""


# --- étapes ----------------------------------------------------------------------------------------------------------
def segmentation(b, m, d, sub, ages):
    """Labels présents, volume par label, monotonie du volume cortex + SB, contrôle de segmentation de surfx."""
    import nibabel as nib
    import numpy as np
    attendus = codes_attendus(m)
    if not attendus:
        return {}
    prec, zooms = None, {}
    for a in ages:
        p = (d / "bids" / "derivatives" / "medx-bounti" / f"sub-{sub}" / f"ses-{a}" / "anat"
             / f"sub-{sub}_ses-{a}_desc-bounti_dseg.nii.gz")
        if not p.is_file():
            b.ajout("segmentation", "segmentation_presente", 0, "présente", "ECHEC", p, a)
            continue
        img = nib.load(str(p))
        lab = np.rint(np.asanyarray(img.dataobj)).astype(np.int32)
        vox = float(abs(np.linalg.det(img.affine[:3, :3]))) / 1000.0  # mL
        zooms[a] = float(min(img.header.get_zooms()[:3]))
        codes, n = np.unique(lab[lab > 0], return_counts=True)
        presents = dict(zip(codes.tolist(), n.tolist()))
        nb = sum(c in presents for c in attendus)
        b.test("segmentation", "labels_presents", nb, nb == len(attendus), f"= {len(attendus)}", p, a, sinon="ALERTE")
        for c in attendus:
            if c not in presents:
                b.ajout("segmentation", f"label_absent_{c}", 0, "> 0 voxel",
                        "ECHEC" if c in CORTEX_SB else "ALERTE", p, a)
        for c in sorted(set(presents) - set(attendus)):
            b.ajout("segmentation", f"label_inattendu_{c}", presents[c], "absent", "ALERTE", p, a)
        for c in attendus:
            b.ajout("segmentation", f"volume_ml_{c}", presents.get(c, 0) * vox, "", "OK", p, a)
        v = sum(presents.get(c, 0) for c in CORTEX_SB) * vox
        if prec is None:
            b.ajout("segmentation", "volume_cortex_sb_ml", v, "", "OK", p, a)
        else:
            s = SEUILS["baisse_cortex_sb"]
            b.test("segmentation", "volume_cortex_sb_ml", v, v >= prec * (1 - s), f">= âge précédent - {100 * s:g} %", p, a,
                   sinon="ALERTE")
        prec = v
    return zooms


def rapport_surfx(d, sub, a, cote, racine=None):
    anat = (racine or d / "bids") / "derivatives" / "surfx-surfaces" / f"sub-{sub}" / f"ses-{a}" / "anat"
    return anat, anat / f"sub-{sub}_ses-{a}_hemi-{cote}_report.json"


def topologie(path):
    """Topologie d'une surface GIfTI (surfaces fournies, sans rapport de surfx) : sommets, arêtes de bord, arêtes non
    variété, composantes, caractéristique d'Euler, genre, faces dégénérées."""
    import nibabel as nib
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    g = nib.load(str(path))
    v, f = g.darrays[0].data.astype(float), g.darrays[1].data.astype(np.int64)
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    nv = len(np.unique(f))
    ne = len(cnt)
    adj = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v), len(v)))
    ncomp = connected_components(adj, directed=False)[0] - (len(v) - nv)
    chi = nv - ne + len(f)
    aires = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    return {"boundary_edges": int((cnt == 1).sum()), "non_manifold_edges": int((cnt > 2).sum()), "non_manifold_vertices": 0,
            "components": int(ncomp), "euler_characteristic": int(chi), "genus": int((2 * ncomp - chi) // 2),
            "degenerate_faces": int((aires <= 1e-12 * max(aires.max(), 1e-30)).sum()), "self_intersections": None}


def controles_surface(b, s, r, src, a, suf="", etape="surfaces", sinon="ECHEC"):
    """Contrôles de surfoxide-check sur une surface (`r` : bloc pial ou white du rapport de surfx) ; `sinon` : verdict
    d'un contrôle de topologie manqué (ALERTE pour la blanche simulée, déduite du modèle)."""
    nom = {"pial": "piale", "white": "blanche"}[s]
    b.test(etape, f"{nom}_fermee{suf}", r["boundary_edges"], r["boundary_edges"] == 0, "= 0 arête de bord", src, a, sinon=sinon)
    nm = r["non_manifold_edges"] + r.get("non_manifold_vertices", 0)
    b.test(etape, f"{nom}_2variete{suf}", nm, nm == 0, "= 0 arête ou sommet non variété", src, a, sinon=sinon)
    b.test(etape, f"{nom}_composantes{suf}", r["components"], r["components"] == 1, "= 1", src, a, sinon=sinon)
    b.test(etape, f"{nom}_genre{suf}", r["genus"], r["genus"] == 0, "= 0", src, a, sinon=sinon)
    if r.get("self_intersections") is None:
        b.ajout(etape, f"{nom}_auto_intersections{suf}", "non vérifié", "= 0", "ALERTE", src, a)
    else:
        b.test(etape, f"{nom}_auto_intersections{suf}", r["self_intersections"], r["self_intersections"] == 0, "= 0",
               src, a, sinon=sinon)
    b.test(etape, f"{nom}_faces_degenerees{suf}", r["degenerate_faces"], r["degenerate_faces"] == 0, "= 0", src, a,
           sinon="ALERTE")


def surfaces(b, m, d, sub, ages, zooms):
    import bench
    surf = m.get("surfaces", {})
    cote = surf.get("cote", "L")
    if surf.get("fournies"):
        src = bench.source_locale(m, d.parent)
        for a in ages:
            for s, cle in (("pial", "piale"), ("white", "blanche")):
                if not surf.get(cle):
                    continue
                p = src / bench.motif(surf[cle], a, cote=cote)
                if not p.is_file():
                    b.ajout("surfaces", f"{cle}_presente", 0, "présente", "ECHEC", p, a)
                    continue
                controles_surface(b, s, topologie(p), p, a)
        return
    cont = {}
    if (d / "controle.tsv").is_file():
        cont = {int(float(r["age"])): r for r in lire_tsv(d / "controle.tsv")}
    for a in ages:
        anat, rap = rapport_surfx(d, sub, a, cote)
        if not rap.is_file():
            b.ajout("surfaces", "rapport_surfx", 0, "présent", "ECHEC", rap, a)
            continue
        r = json.loads(rap.read_text())
        for s in ("pial", "white"):
            if s in r:
                controles_surface(b, s, r[s], rap, a)
        p = r.get("pair") or {}
        if p:
            b.test("surfaces", "blanche_dans_piale", p.get("inner_inside_outer"), bool(p.get("inner_inside_outer")),
                   "vrai", rap, a)
            b.test("surfaces", "paire_intersections", p.get("intersections"), p.get("intersections") == 0, "= 0", rap, a)
            mn, lim = p.get("min_distance"), p.get("min_thickness", 0.0)
            b.test("surfaces", "epaisseur_min_mm", mn, mn is not None and mn >= lim, f">= {lim:g}", rap, a, sinon="ALERTE")
        if r.get("mean_thickness") is not None:
            b.ajout("surfaces", "epaisseur_moyenne_mm", float(r["mean_thickness"]), "", "OK", rap, a)
        seg = r.get("segmentation") or {}
        if seg:
            b.test("segmentation", "segqc_surfx", seg.get("cortex_background_fraction"), not seg.get("suspect"),
                   "suspect = faux", rap, a, sinon="ALERTE")
        qc = anat / f"sub-{sub}_ses-{a}_desc-surfqc.tsv"
        if qc.is_file():
            vox = zooms.get(a, 1.0)
            for row in lire_tsv(qc):
                if not row["surface"].startswith(f"hemi-{cote}_"):
                    continue
                nom = {"pial": "piale", "white": "blanche"}[row["surface"].split("_")[-1]]
                dist = float(row["mean_dist_to_seg_mm"])
                b.test("surfaces", f"{nom}_distance_segmentation_mm", dist, dist <= vox, f"<= {vox:g} (voxel)", qc, a,
                       sinon="ALERTE")
        if a in cont:
            med = float(cont[a]["mediane_mm"])
            vox = zooms.get(a, 1.0)
            b.test("surfaces", "ecart_surface_livree_mediane_mm", med, med <= vox, f"<= {vox:g} (voxel)",
                   d / "controle.tsv", a, sinon="ALERTE")
            b.ajout("surfaces", "ecart_surface_livree_rms_mm", float(cont[a]["rms_mm"]), "", "OK", d / "controle.tsv", a)


def maillages(m, d, sub):
    """(nom de la résolution, chemin du maillage de départ, racine) : maillage du BIDS du jeu, puis ceux des res-<e>."""
    import bench
    a0 = m.get("maillage", {}).get("depart", m["temps"]["ages"][0])
    cote = m.get("surfaces", {}).get("cote", "L")
    out = []
    if m.get("maillage", {}).get("nom"):
        for ext in (".mesh", ".vtu"):
            p = bench.ROOT / "data" / "meshes" / f"{m['maillage']['nom']}{ext}"
            if p.is_file():
                out.append(("", p, None))
                break
        return a0, cote, out
    racines = [("", d / "bids")] + [(r.name, r) for r in sorted(d.glob("res-*")) if r.is_dir()]
    for nom, racine in racines:
        anat = racine / "derivatives" / "gyroxide" / f"sub-{sub}" / f"ses-{a0}" / "anat"
        for desc in ("clean", "tetgen"):
            p = anat / f"sub-{sub}_ses-{a0}_hemi-{cote}_desc-{desc}_tet.vtu"
            if p.is_file():
                out.append((nom, p, racine))
                break
    return a0, cote, out


def chemin_qualite(p):
    return p.with_name(re.sub(r"(_tet)?\.(vtu|mesh)$", "", p.name) + "_qualite.json")


def ecrire_qualite(p, epaisseur=None):
    """qualite.json du maillage `p` (tools/mesh_quality.py), à côté de lui ; rend son chemin."""
    import mesh_quality
    q = mesh_quality.evaluer(p, epaisseur)
    out = chemin_qualite(p)
    out.write_text(json.dumps(q, indent=1, ensure_ascii=False) + "\n")
    return out


def maillage(b, m, d, sub):
    a0, cote, liste = maillages(m, d, sub)
    if not liste and not m.get("maillage", {}).get("nom"):
        b.ajout("maillage", "maillage_present", 0, "présent", "ECHEC", None, a0)
    for nom, p, racine in liste:
        suf = suffixe(nom)
        qj = chemin_qualite(p)
        if not qj.is_file():
            ep = None
            if racine is not None:
                rap = rapport_surfx(d, sub, a0, cote, racine)[1]
                if rap.is_file():
                    ep = json.loads(rap.read_text()).get("mean_thickness")
            qj = ecrire_qualite(p, ep)
        q = json.loads(qj.read_text())
        S = SEUILS
        b.test("maillage", f"tetraedres_retournes{suf}", q["tetraedres_retournes"], q["tetraedres_retournes"] == 0, "= 0",
               qj, a0)
        b.test("maillage", f"volume_min{suf}", q["volume_min"], q["volume_min"] > 0, "> 0", qj, a0)
        b.test("maillage", f"part_diedre_sous_5{suf}", q["part_diedre_sous_5"], q["part_diedre_sous_5"] <= S["dihedre5"],
               f"<= {S['dihedre5']:g}", qj, a0, sinon="ALERTE")
        b.test("maillage", f"part_diedre_sous_10{suf}", q["part_diedre_sous_10"],
               q["part_diedre_sous_10"] <= S["dihedre10"], f"<= {S['dihedre10']:g}", qj, a0, sinon="ALERTE")
        b.ajout("maillage", f"diedre_min_deg{suf}", q["diedre_min_deg"], "", "OK", qj, a0)
        b.test("maillage", f"rayon_arete_p99{suf}", q["rayon_arete_p99"], q["rayon_arete_p99"] <= S["rayon_arete_p99"],
               f"<= {S['rayon_arete_p99']:g}", qj, a0, sinon="ALERTE")
        part = q["tetraedres_plats"] / max(q["tetraedres"], 1)
        b.test("maillage", f"part_tetraedres_plats{suf}", part, part <= S["plats"],
               f"<= {S['plats']:g} (hauteur < {q.get('seuil_plat', 0.05):g} arête)", qj, a0, sinon="ALERTE")
        c = q.get("couches_epaisseur_mediane")
        if c is None:
            b.ajout("maillage", f"couches_epaisseur{suf}", "non mesuré", f">= {S['couches']:g}", "ALERTE", qj, a0)
        else:
            b.test("maillage", f"couches_epaisseur{suf}", c, c >= S["couches"], f">= {S['couches']:g}", qj, a0,
                   sinon="ALERTE")


def calage(b, m, d):
    """Par loi (préfixe simulation ou simulation-<variante>) : dernière passe mesurée, écart d'aire par âge, cale.ok."""
    passes = defaultdict(list)
    for p in d.glob("simulation*_p*.tsv"):
        r = re.fullmatch(r"(simulation(?:-[A-Za-z0-9-]+)?)_p(\d+)\.tsv", p.name)
        if r:
            passes[r[1]].append(int(r[2]))
    for pre in sorted(passes):
        n = max(passes[pre])
        nom = pre.removeprefix("simulation").removeprefix("-")
        suf = suffixe(nom)
        src = d / f"{pre}_p{n}.tsv"
        b.ajout("calage", f"passes{suf}", n, "", "OK", src)
        ok = d / ("cale.ok" if not nom else f"cale-{nom}.ok")
        b.test("calage", f"cale_ok{suf}", int(ok.is_file()), ok.is_file(), "cale.ok présent", ok, sinon="ALERTE")
        S = SEUILS
        for r in lire_tsv(src):
            try:
                e = abs(float(r["rapport_aire"]) - 1.0)
            except (TypeError, ValueError):
                b.ajout("calage", f"ecart_aire{suf}", r.get("rapport_aire"), f"< {S['ecart_aire']:g}", "ECHEC", src, r["age"])
                continue
            # une seule passe : loi pas encore recalée, l'écart n'est qu'une ALERTE ; ECHEC si le calage n'y arrive pas
            v = "OK" if e < S["ecart_aire"] else ("ALERTE" if e < S["ecart_aire_echec"] or n < 2 else "ECHEC")
            b.ajout("calage", f"ecart_aire{suf}", e, f"< {S['ecart_aire']:g} (ECHEC >= {S['ecart_aire_echec']:g} après 2 passes)",
                    v, src, r["age"])


def runs(m, d, sub):
    a0, cote, _ = maillages(m, d, sub)
    lab = m.get("simulation", {}).get("label")
    if not lab:
        return []
    out = []
    for racine in [d / "bids"] + sorted(r for r in d.glob("res-*") if r.is_dir()):
        anat = racine / "derivatives" / "gyroxide" / f"sub-{sub}" / f"ses-{a0}" / "anat"
        out += sorted(p for p in anat.glob(f"run-{lab}*") if p.is_dir())
    return out


def nombres_invalides(seq):
    """Valeurs NaN ou infinies dans les colonnes numériques de sequence.tsv (n/a : pas une valeur)."""
    n = 0
    for r in lire_tsv(seq):
        for k, v in r.items():
            if k == "file" or v is None:
                continue
            try:
                x = float(v)
            except ValueError:
                continue
            n += int(not math.isfinite(x))
    return n


def simulation(b, m, d, sub):
    import scorecard
    for run in runs(m, d, sub):
        suf = suffixe(run.name.removeprefix("run-"))
        st = run / "status.json"
        if not st.is_file():
            b.ajout("simulation", f"etat{suf}", "absent", "done", "ECHEC", st)
            continue
        s = json.loads(st.read_text())
        etat = s.get("state")
        b.ajout("simulation", f"etat{suf}", etat, "done",
                "OK" if etat == "done" else ("ALERTE" if etat in ("running", "queued") else "ECHEC"), st)
        seq = run / "sequence.tsv"
        if not seq.is_file():
            b.ajout("simulation", f"sequence{suf}", "absent", "présent", "ECHEC", seq)
            continue
        n = nombres_invalides(seq)
        b.test("simulation", f"valeurs_nan{suf}", n, n == 0, "= 0", seq)
        lignes = lire_tsv(seq)
        if lignes:
            t = float(lignes[-1]["time"])
            b.test("simulation", f"t_final{suf}", t, t >= SEUILS["t_final"], f">= {SEUILS['t_final']:g}", seq, sinon="ALERTE")
            der = run / lignes[-1]["file"]
            b.test("simulation", f"sortie_finale{suf}", int(der.is_file()), der.is_file(), "présente", der)
            if der.is_file():
                paire_simulee(b, der, suf)
        res = (scorecard.read_diagnostics(run, None).get("residual") or {})
        src = run / res["source"] if res.get("source") else None
        if res.get("n_inverted_logged") is None:
            # run sans run.log : journal écrit par `bench.py --etapes executer` (journaux/), sinon celui du calcul (bin/lance)
            j = journal_run(d, b.jeu, run.name.removeprefix("run-"))
            if j:
                res, src = j
        ninv = res.get("n_inverted_logged")
        if ninv is None:
            b.ajout("simulation", f"elements_retournes{suf}", "non journalisé", "= 0", "ALERTE", run)
        else:
            b.test("simulation", f"elements_retournes{suf}", ninv, int(ninv) == 0, "= 0", src)
        for cle in ("kinetic_energy", "elastic_energy", "force_residual"):
            if res.get(cle) is not None and src is not None and src.name != "sequence.tsv":
                b.ajout("simulation", f"residu_{cle}{suf}", float(res[cle]), "", "OK", src)


def paire_simulee(b, piale, suf=""):
    """Blanche simulée (E144) de la dernière sortie d'un run, contre sa piale, par `surfx check --outer` (check_pair de
    surfoxide) : contrat de la blanche (fermée, 2-variété, une composante, genre 0, auto-intersections : ALERTE, la blanche
    simulée étant une ligne de niveau du modèle, pas une surface reconstruite), blanche dans la piale et intersections du
    couple (ECHEC), épaisseur minimale (ALERTE) et moyenne. Sans blanche (run antérieur à E144) : une
    ALERTE ; sans surfx : rien de plus que sa présence."""
    import plissement as pl
    w = piale.with_name(piale.name.replace("_pial.surf.gii", "_white.surf.gii"))
    if w == piale or not w.is_file():
        b.ajout("simulation", f"blanche_finale{suf}", 0, "présente (E144)", "ALERTE", w)
        return
    b.ajout("simulation", f"blanche_finale{suf}", 1, "présente (E144)", "OK", w)
    r = pl.check_paire(w, piale, pl.surfx_exe())
    if r is None:
        return
    if r.get("surface"):
        controles_surface(b, "white", r["surface"], w, "", suf, etape="simulation", sinon="ALERTE")
    p = r.get("pair") or {}
    b.test("simulation", f"blanche_dans_piale{suf}", p.get("inner_inside_outer"), bool(p.get("inner_inside_outer")),
           "vrai", w)
    b.test("simulation", f"paire_intersections{suf}", p.get("intersections"), p.get("intersections") == 0, "= 0", w)
    mn, lim = p.get("min_distance"), p.get("min_thickness", 0.0)
    b.test("simulation", f"epaisseur_min_mm{suf}", mn, mn is not None and mn >= lim, f">= {lim:g}", w, sinon="ALERTE")
    if p.get("mean_distance") is not None:
        b.ajout("simulation", f"epaisseur_moyenne_mm{suf}", float(p["mean_distance"]), "", "OK", w)


LIGNE_TABLE = re.compile(r"^\s*\d+\s+[-\d.e+]+(\s+[-\d.e+]+){6}\s+\d+")


def derniere_ligne(lignes):
    """Dernière ligne du tableau de `gyroxide run` (step t Uk Ue area volume dx dy ninv) : diagnostics, ou None."""
    rows = [r for r in (ln.split() for ln in lignes if LIGNE_TABLE.match(ln)) if r[8].isdigit()]
    if not rows:
        return None
    r = rows[-1]
    return {"source": "journal", "kinetic_energy": float(r[2]), "elastic_energy": float(r[3]),
            "force_residual": None, "n_inverted_logged": int(r[8])}


def journal_run(d, jeu, label):
    """Diagnostics finaux d'un run (élément retournés, énergies) lus dans un journal : <jeu>/journaux/run-<label>.log
    (écrit par `--etapes executer`), sinon le journal d'un calcul de bin/lance ($OXIDE_CALCULS, défaut ~/calculs :
    */sortie/journal.log), dans la section qui suit la ligne « executer : … --label <label> … /<jeu>/ … » ; le plus
    récent. Rend (diagnostics, chemin) ou None."""
    import os
    p = d / "journaux" / f"run-{label}.log"
    if p.is_file():
        r = derniere_ligne(p.read_text(errors="replace").splitlines())
        if r:
            return r, p
    racine = Path(os.environ.get("OXIDE_CALCULS", Path.home() / "calculs"))
    journaux = sorted(racine.glob("*/sortie/journal.log"), key=lambda x: x.stat().st_mtime, reverse=True)
    for j in journaux:
        try:
            lignes = j.read_text(errors="replace").splitlines()
        except OSError:
            continue
        debuts = [i for i, ln in enumerate(lignes) if ln.startswith("executer : ") and f" --label {label} " in ln + " "
                  and f"/{jeu}/" in ln]
        if not debuts:
            continue
        i = debuts[-1]
        fin = next((k for k in range(i + 1, len(lignes)) if lignes[k].startswith("executer : ")), len(lignes))
        r = derniere_ligne(lignes[i:fin])
        if r:
            return r, j
    return None


# --- entrée ----------------------------------------------------------------------------------------------------------
def qc(m, travail, planche_png=True):
    """Écrit <travail>/<jeu>/qc/qc.tsv (et qc/planche.png) ; rend la liste des lignes."""
    import bench
    d, sub = bench.dossier_jeu(m, travail), bench.participant(m)
    ages = m["temps"]["ages"]
    b = Bilan(m["jeu"]["nom"], d)
    zooms = segmentation(b, m, d, sub, ages)
    surfaces(b, m, d, sub, ages, zooms)
    maillage(b, m, d, sub)
    calage(b, m, d)
    simulation(b, m, d, sub)
    b.ecrire(d / "qc" / "qc.tsv")
    r = resume(b.lignes)
    ecrire_resume(r, d / "qc" / "resume.tsv", b.jeu)
    print(f"qc : {len(b.lignes)} contrôles, {texte_resume(r)} ; {d / 'qc' / 'qc.tsv'}")
    if planche_png:
        try:
            planche(m, travail, b.lignes, d / "qc" / "planche.png")
        except Exception as e:  # la planche n'est qu'une aide visuelle : son échec n'arrête pas le bilan
            print(f"qc : planche non faite ({e})")
    return b.lignes


def resume(lignes):
    """{étape : Counter(verdicts)}."""
    r = {e: Counter() for e in ETAPES_QC}
    for ln in lignes:
        r.setdefault(ln["etape"], Counter())[ln["verdict"]] += 1
    return r


def texte_resume(r):
    tot = sum(r.values(), Counter())
    return f"{tot['OK']} OK, {tot['ALERTE']} ALERTE, {tot['ECHEC']} ECHEC"


def ecrire_resume(r, chemin, jeu):
    lignes = ["jeu\tetape\tOK\tALERTE\tECHEC\tverdict"]
    for e, c in r.items():
        pire = "ECHEC" if c["ECHEC"] else ("ALERTE" if c["ALERTE"] else ("OK" if c["OK"] else ""))
        lignes.append(f"{jeu}\t{e}\t{c['OK']}\t{c['ALERTE']}\t{c['ECHEC']}\t{pire}")
    chemin.write_text("\n".join(lignes) + "\n")


def pire_par_age(lignes):
    """{âge (texte) : pire verdict} ; les contrôles globaux (âge vide) comptent pour la clé ""."""
    out = {}
    for ln in lignes:
        a = ln["age"]
        if RANG[ln["verdict"]] >= RANG.get(out.get(a, "OK"), 0):
            out[a] = ln["verdict"]
    return out


# --- planche ---------------------------------------------------------------------------------------------------------
def planche(m, travail, lignes, chemin):
    """Planche visuelle du jeu : par âge, coupe coronale et axiale de la segmentation, piale vue de côté (sommets
    colorés par la profondeur sulcale de surfx) ; titre coloré par le pire verdict de l'âge."""
    import bench
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import nibabel as nib
    import numpy as np
    d, sub = bench.dossier_jeu(m, travail), bench.participant(m)
    cote = m.get("surfaces", {}).get("cote", "L")
    ages = m["temps"]["ages"]
    pire = pire_par_age(lignes)
    couleur = {"OK": "#1a7f37", "ALERTE": "#b35900", "ECHEC": "#c62828"}
    fig, axes = plt.subplots(len(ages), 3, figsize=(7.5, 2.4 * len(ages)), squeeze=False)
    for i, a in enumerate(ages):
        ax = axes[i]
        for x in ax:
            x.set_axis_off()
        seg = (d / "bids" / "derivatives" / "medx-bounti" / f"sub-{sub}" / f"ses-{a}" / "anat"
               / f"sub-{sub}_ses-{a}_desc-bounti_dseg.nii.gz")
        if seg.is_file():
            lab = np.asanyarray(nib.load(str(seg)).dataobj)
            nz = np.argwhere(lab > 0)
            if len(nz):
                c = ((nz.min(0) + nz.max(0)) // 2).astype(int)
                lab = np.ma.masked_equal(lab, 0)  # fond en blanc
                ax[0].imshow(np.rot90(lab[:, c[1], :]), cmap="tab20", vmin=0.5, vmax=20.5, interpolation="nearest")
                ax[1].imshow(np.rot90(lab[:, :, c[2]]), cmap="tab20", vmin=0.5, vmax=20.5, interpolation="nearest")
        anat = d / "bids" / "derivatives" / "surfx-surfaces" / f"sub-{sub}" / f"ses-{a}" / "anat"
        pial = anat / f"sub-{sub}_ses-{a}_hemi-{cote}_pial.surf.gii"
        if m.get("surfaces", {}).get("fournies") and m["surfaces"].get("piale"):
            pial = bench.source_locale(m, travail) / bench.motif(m["surfaces"]["piale"], a, cote=cote)
        if pial.is_file():
            v = nib.load(str(pial)).darrays[0].data
            sulc = anat / f"sub-{sub}_ses-{a}_hemi-{cote}_sulc.shape.gii"
            col = nib.load(str(sulc)).darrays[0].data if sulc.is_file() else v[:, 0]
            o = np.argsort(v[:, 0] if cote == "L" else -v[:, 0])  # vue latérale : sommets les plus externes devant
            lim = float(np.percentile(np.abs(col), 98)) or 1.0
            ax[2].scatter(v[o, 1], v[o, 2], c=col[o], s=0.3, cmap="coolwarm", vmin=-lim, vmax=lim, linewidths=0)
            ax[2].set_aspect("equal")
        verdict = pire.get(str(a), "OK")
        ax[0].set_title(f"{a} {m['temps']['unite']} : {verdict}", loc="left", fontsize=9, color=couleur[verdict])
    glob_ = pire.get("", "OK")
    fig.suptitle(f"{m['jeu']['nom']} — contrôles globaux (maillage de départ, calage, simulation) : {glob_}",
                 fontsize=10, color=couleur[glob_])
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / len(ages)))
    chemin.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chemin, dpi=80)
    plt.close(fig)
    print(f"qc : planche {chemin}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__)
        return 2
    lignes = lire_tsv(Path(argv[0]))
    r = resume(lignes)
    for e, c in r.items():
        print(f"{e:13s} {c['OK']:5d} OK {c['ALERTE']:4d} ALERTE {c['ECHEC']:4d} ECHEC")
    for ln in lignes:
        if ln["verdict"] == "ECHEC":
            print(f"ECHEC {ln['age'] or '-'} {ln['etape']} {ln['critere']} = {ln['valeur']} (seuil {ln['seuil']}) {ln['source']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
