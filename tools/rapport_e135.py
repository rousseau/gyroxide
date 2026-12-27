#!/usr/bin/env python3
"""E135 : rapport du benchmark, en un dossier (TSV et figures PNG), à partir des résultats déjà calculés ; ne simule rien.

    python3 tools/rapport_e135.py --racine <dossier> [--racine <dossier>...] [--e149 <dossier>] [--cohorte <dossier>...]
        [--gradient <dossier>] [--sortie ~/scratch/rapports/e135]

Racines : dossiers de jeux du benchmark (<racine>/<jeu>/), lus dans l'ordre (le premier fichier trouvé l'emporte) ; seules les
mesures à préfixe sont lues (simulation-<préfixe>_p<n>.tsv, témoins cale-*.ok, champ_image-<label>-composes.tsv, qc/qc.tsv),
jamais simulation.tsv. Le dossier de sortie n'est pas dans un dépôt : la cohorte E146 y figure sous des numéros (s01…), sans
identifiant de sujet.

Sorties :
  retenus.tsv            par jeu, profil retenu, au maillage par défaut et à résolution fixée : passe calée, écart, dernier âge,
                         aire, GI, profondeur p95 (rapports à l'atlas)
  convergence.tsv/.png   même variante à plusieurs résolutions
  epaisseur.tsv/.png     couche de la loi (mm au départ) -> GI et profondeur au dernier âge (CRL, dHCP volumétrique ; 0,35 mm)
  e147.tsv               Dice cortex / substance blanche au dernier âge : simulation, démons en un coup, démons composés,
                         sans déformation ; jacobiens négatifs
  e149_beta.tsv, e149_selection.tsv, e149_repetabilite.tsv, e149_puits.tsv
  gradient_semaines.tsv  contrôle du gradient de la chaîne de l'article (libre23-loss, β 3e-3) : rapport différence finie /
                         adjoint le long de -g, h = 0,5 / 1 / 2, au départ de chaque semaine (SG 23 à 27)
  gradient_sg24.tsv      même rapport à SG 24 : variantes (contact, plan médian, β, niveaux, champs) et balayage du décalage
                         σ de l'adjoint ((K + σI) λ = dL/dx, σ = shift × Rayleigh(K), 1e-3 par défaut : biais d'environ 7 %)
  retournes.tsv          éléments retournés en fin de simulation (qc), runs retenus
  e146.tsv               cohorte : rapport à chaque séance (en attente tant qu'aucun sujet n'est fini)
  LISEZMOI.md            ce que contient chaque fichier, et ce qui manque
"""
import argparse
import csv
import re
import sys
from pathlib import Path

# profil retenu par jeu (décisions du 17 et du 22 décembre 2026) : préfixe au maillage par défaut, préfixe à résolution fixée
RETENUS = {
    "crl": ("simulation-h175a10", "simulation-h175a10-r035"),
    "dhcp-volumetrique": ("simulation-h20a125", "simulation-h20a125-r035"),
    "macaque-onprc": ("simulation", "simulation-r02"),
    "macaque-rhesus": ("simulation-h125", "simulation-h125-r02"),
    "furet-ohsu": ("simulation-h15", "simulation-h15-r01"),
    "babofet-Bibi": ("simulation", "simulation-r025"),
}
# couche de la loi de base au départ (h = 0,084), en mm (E133, 22 décembre)
COUCHE_BASE_MM = {"crl": 2.5, "dhcp-volumetrique": 2.5}
EPAISSEURS = {"crl": ["h052-r035", "h088-r035", "h12-r035", "h175a10-r035"],
              "dhcp-volumetrique": ["h052-r035", "h088-r035", "h12-r035", "h20a125-r035"]}
# chaînes E149 (dossiers de bilans *.plis.txt)
BETA = {"1e-4": "libre28-b1e4-rtx", "1e-3": "libre28-rtx", "3e-3": "libre28-b3e3-rtx", "5e-3": "libre28-b5e3-rtx",
        "1e-2": "libre28-b1e2-rtx"}
SELECTION = {"écart rigide": "libre28-b3e3-rtx", "coût": "libre28-b3e3-loss-rtx"}
REPETITIONS = [("libre28-b3e3-rtx", "libre28-b3e3-rep-rtx"), ("libre23-rtx", "libre23-rep-rtx")]


class Racines:
    def __init__(self, dossiers):
        self.dossiers = [Path(d).expanduser() for d in dossiers]

    def fichier(self, jeu, nom):
        for d in self.dossiers:
            p = d / jeu / nom
            if p.is_file():
                return p
        return None

    def noms(self, jeu, motif):
        vus = set()
        for d in self.dossiers:
            if (d / jeu).is_dir():
                vus |= {p.name for p in (d / jeu).glob(motif)}
        return sorted(vus)


def lire_tsv(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def ecrire_tsv(p, lignes, colonnes=None):
    colonnes = colonnes or (list(lignes[0]) if lignes else ["vide"])
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=colonnes, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in lignes:
            w.writerow({k: ("" if r.get(k) is None else (f"{r[k]:.3f}" if isinstance(r[k], float) else r[k]))
                        for k in colonnes})


def nombre(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def temoin(pre):
    """Nom du témoin de calage d'un préfixe (comme bench.fichier_cale)."""
    return "cale.ok" if pre == "simulation" else f"cale-{pre.removeprefix('simulation-')}.ok"


def calage(rac, jeu, pre):
    """(passe calée, écart) d'après le témoin, ou (dernière passe mesurée, None) s'il n'y en a pas."""
    ok = rac.fichier(jeu, temoin(pre))
    if ok is not None:
        t = ok.read_text()
        m = re.search(r"passe (\d+)\D+([0-9.]+)", t)
        if m:
            return int(m[1]), float(m[2])
    passes = [int(m[1]) for n in rac.noms(jeu, f"{pre}_p*.tsv") if (m := re.fullmatch(re.escape(pre) + r"_p(\d+)\.tsv", n))]
    return (max(passes), None) if passes else (None, None)


def dernier_age(rac, jeu, pre, passe):
    p = rac.fichier(jeu, f"{pre}_p{passe}.tsv") if passe else None
    if p is None:
        return None
    lignes = [r for r in lire_tsv(p) if r.get("rapport_aire") not in (None, "", "nan")]
    if not lignes:
        return None
    r = lignes[-1]
    return {"age": r["age"], "aire": nombre(r.get("rapport_aire")), "gi": nombre(r.get("rapport_gi")),
            "p95": nombre(r.get("rapport_prof95"))}


def ligne_resultat(rac, jeu, pre, **extra):
    passe, ecart = calage(rac, jeu, pre)
    d = dernier_age(rac, jeu, pre, passe) or {}
    return {"jeu": jeu, "prefixe": pre, "passe": passe or "", "cale": "oui" if ecart is not None else "non",
            "ecart_aire": ecart, **d, **extra}


def resolution_de(pre):
    m = re.search(r"-r(0\d+)", pre)
    return float("0." + m[1][1:]) if m else None


def retenus(rac):
    out = []
    for jeu, (defaut, res) in RETENUS.items():
        out.append(ligne_resultat(rac, jeu, defaut, maillage="défaut"))
        out.append(ligne_resultat(rac, jeu, res, maillage=f"{resolution_de(res)} mm"))
    return out


def convergence(rac):
    out = []
    for jeu, (defaut, res) in RETENUS.items():
        base = defaut
        pres = {defaut} | {n.rsplit("_p", 1)[0] for n in rac.noms(jeu, f"{base}-r*_p*.tsv")}
        if base == "simulation":
            pres |= {n.rsplit("_p", 1)[0] for n in rac.noms(jeu, "simulation-r*_p*.tsv")}
        for pre in sorted(pres):
            if re.search(r"-(k|s|m)\d", pre.split("-r", 1)[-1]) or re.search(r"-r0\d+-", pre):
                continue  # essais k_inverted, pas, raideur : pas de la convergence
            r = ligne_resultat(rac, jeu, pre, resolution_mm=resolution_de(pre) or "défaut")
            if r.get("age"):
                out.append(r)
    return out


def epaisseur(rac):
    out = []
    for jeu, liste in EPAISSEURS.items():
        for v in liste:
            m = re.fullmatch(r"h(\d)(\d+)(?:a\d+)?-r\d+", v)
            f0 = float(f"{m[1]}.{m[2]}")
            r = ligne_resultat(rac, jeu, f"simulation-{v}", couche_mm=round(COUCHE_BASE_MM[jeu] * f0, 2))
            out.append(r)
    return out


def e147(rac):
    out = []
    cols = ["sim_dice_ctx", "sim_dice_sb", "demons_dice_ctx", "demons_dice_sb", "demc_dice_ctx", "demc_dice_sb",
            "id_dice_ctx", "id_dice_sb", "sim_jac_neg_pct", "demc_jac_neg_pct"]
    for jeu, (defaut, res) in RETENUS.items():
        for pre in (res, defaut):
            label = "complet" + pre.removeprefix("simulation").replace("-", "") + "tr"
            p = rac.fichier(jeu, f"champ_image-{label}-composes.tsv")
            if p is None:
                continue
            r = lire_tsv(p)[-1]
            out.append({"jeu": jeu, "label": label, "age": r["age"], **{c: float(r[c]) for c in cols if r.get(c)}})
            break
    return out


def plis(d):
    """Bilans *.plis.txt d'une chaîne E149 : {SG: (sillons, total, aire)}."""
    out = {}
    for p in sorted(Path(d).glob("fit*.plis.txt")):
        m = re.search(r"fit(\d+)_", p.name)
        b = re.search(r"(\d+)/(\d+) sillons, aire ([0-9.]+)", p.read_text())
        if m and b:
            out[int(m[1])] = (int(b[1]), int(b[2]), float(b[3]))
    return out


def e149(dossier):
    d = Path(dossier).expanduser()
    beta, sel, rep = [], [], []
    for b, c in BETA.items():
        for sg, (n, t, a) in sorted(plis(d / c).items()):
            beta.append({"beta": b, "sg": sg, "sillons": f"{n}/{t}", "aire": a})
    for nom, c in SELECTION.items():
        for sg, (n, t, a) in sorted(plis(d / c).items()):
            sel.append({"selection": nom, "sg": sg, "sillons": f"{n}/{t}", "aire": a})
    for c1, c2 in REPETITIONS:
        p1, p2 = plis(d / c1), plis(d / c2)
        for sg in sorted(set(p1) & set(p2)):
            rep.append({"chaine": c1, "sg": sg, "original": f"{p1[sg][0]}/{p1[sg][1]} {p1[sg][2]:.2f}",
                        "repetition": f"{p2[sg][0]}/{p2[sg][1]} {p2[sg][2]:.2f}", "identique": "oui" if p1[sg] == p2[sg] else "non"})
    puits = lire_tsv(d / "puits.tsv") if (d / "puits.tsv").is_file() else []
    return beta, sel, rep, puits


# Variantes du contrôle à SG 24 (gradcheck2/fit24-<backend>-<variante>.log) : libellé, décalage σ de l'adjoint (× Rayleigh)
VARIANTES_GRADIENT = {
    "base": ("base", "1e-3"), "cg8": ("gradient conjugué à 1e-8", "1e-3"), "sanscontact": ("sans contact", "1e-3"),
    "sansplanmedian": ("sans plan médian", "1e-3"), "beta0": ("β = 0", "1e-3"), "sansthick": ("sans --thick-mult", "1e-3"),
    "unniveau": ("un seul niveau, sans --cumulative", "1e-3"), "sanschamps": ("sans --fit-fields (a seule)", "1e-3"),
    "shift1e-2": ("σ × 10", "1e-2"), "shift1e-4": ("σ / 10", "1e-4"), "shift1e-5": ("σ / 100", "1e-5"),
}


def rapports_check(p):
    """{h: rapport différence finie / adjoint} des lignes « check h = … ratio … » d'un journal adjoint_week --check."""
    out = {}
    for m in re.finditer(r"^check h = ([0-9.]+):.*?ratio ([0-9.]+)", Path(p).read_text(), re.M):
        out[float(m[1])] = float(m[2])
    return out


def ligne_gradient(r, **tete):
    return {**tete, **{f"h{h:g}": r.get(h) for h in (0.5, 1.0, 2.0)}}


def gradient(d):
    """Contrôle du gradient (E149) : par semaine (fit<SG>.log, aeaf1ff, wgpu f32) et variantes à SG 24 (gradcheck2/)."""
    d = Path(d).expanduser()
    semaines = []
    for p in sorted(d.glob("fit*.log")):
        m = re.fullmatch(r"fit(\d+)\.log", p.name)
        r = rapports_check(p)
        if m and r:
            semaines.append(ligne_gradient(r, sg=int(m[1])))
    sg24 = []
    for p in sorted((d / "gradcheck2").glob("fit24-*.log")):
        m = re.fullmatch(r"fit24-(wgpu|ndarray)-(.+)\.log", p.name)
        if not m:
            continue
        nom, sigma = VARIANTES_GRADIENT.get(m[2], (m[2], ""))
        r = rapports_check(p)
        sg24.append(ligne_gradient(r, variante=nom, calcul="CPU f64" if m[1] == "ndarray" else "wgpu f32", shift=sigma,
                                   etat="fini" if r else "en cours"))
    ordre = list(VARIANTES_GRADIENT.values())
    sg24.sort(key=lambda x: (x["calcul"] != "wgpu f32", next((i for i, v in enumerate(ordre) if v[0] == x["variante"]), 99)))
    return semaines, sg24


def retournes(rac):
    out = []
    for jeu, pres in RETENUS.items():
        p = rac.fichier(jeu, "qc/qc.tsv")
        if p is None:
            continue
        labels = {"complet" + pre.removeprefix("simulation").replace("-", "") for pre in pres}
        for r in lire_tsv(p):
            m = re.fullmatch(r"elements_retournes\[(.+)\]", r.get("critere", ""))
            if m and re.sub(r"p\d+$", "", m[1]) in labels:
                out.append({"jeu": jeu, "run": m[1], "elements_retournes": r["valeur"], "verdict": r["verdict"]})
    return out


def e146(dossiers):
    """Cohorte E146 : simulation-r035_p1.tsv de chaque sujet (dossiers cohorte-e140-<id>/ ou <id>/), sous un numéro."""
    fichiers = []
    for d in dossiers:
        for p in sorted(Path(d).expanduser().glob("*/simulation-r035_p1.tsv")):
            fichiers.append(p)
    out, vus = [], {}
    for p in fichiers:
        sujet = p.parent.name.removeprefix("cohorte-e140-")
        if sujet in vus:
            continue
        vus[sujet] = f"s{len(vus) + 1:02d}"
        for r in lire_tsv(p):
            out.append({"sujet": vus[sujet], "age_jours": r["age"], "aire": nombre(r.get("rapport_aire")),
                        "gi": nombre(r.get("rapport_gi")), "p95": nombre(r.get("rapport_prof95"))})
    return out


def figures(sortie, conv, ep):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return ["figures non faites (matplotlib absent)"]
    notes = []
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for jeu in sorted({r["jeu"] for r in conv}):
        pts = sorted((r["resolution_mm"], r["aire"], r["gi"], r["cale"]) for r in conv
                     if r["jeu"] == jeu and r["resolution_mm"] != "défaut" and r.get("gi") is not None)
        for i, ax in ((1, axs[0]), (2, axs[1])):
            if not pts:
                break
            (ligne,) = ax.plot([x[0] for x in pts], [x[i] for x in pts], "-", label=jeu)
            for x in pts:  # point plein : calé ; creux : passe 1 non calée
                ax.plot(x[0], x[i], "o", color=ligne.get_color(), mfc=ligne.get_color() if x[3] == "oui" else "white")
    for ax, t in zip(axs, ("aire / atlas", "GI / atlas")):
        ax.set_xlabel("arête du maillage (mm)")
        ax.set_ylabel(t)
        ax.axhline(1.0, color="0.7", lw=0.8)
    axs[1].legend(fontsize=7, title="creux : non calé", title_fontsize=7)
    fig.tight_layout()
    fig.savefig(sortie / "convergence.png", dpi=120)
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for jeu in sorted({r["jeu"] for r in ep}):
        pts = sorted((r["couche_mm"], r.get("gi"), r.get("p95")) for r in ep if r["jeu"] == jeu and None not in (r.get("gi"), r.get("p95")))
        if pts:
            axs[0].plot([x[0] for x in pts], [x[1] for x in pts], "o-", label=jeu)
            axs[1].plot([x[0] for x in pts], [x[2] for x in pts], "o-", label=jeu)
    for ax, t in zip(axs, ("GI / atlas", "profondeur p95 / atlas")):
        ax.set_xlabel("couche qui croît au départ (mm)")
        ax.set_ylabel(t)
        ax.axhline(1.0, color="0.7", lw=0.8)
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(sortie / "epaisseur.png", dpi=120)
    plt.close(fig)
    return notes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--racine", action="append", required=True)
    ap.add_argument("--e149")
    ap.add_argument("--gradient", help="journaux du contrôle du gradient (défaut : <e149>/gradcheck)")
    ap.add_argument("--cohorte", action="append", default=[])
    ap.add_argument("--sortie", default="~/scratch/rapports/e135")
    a = ap.parse_args(argv)
    rac = Racines(a.racine)
    s = Path(a.sortie).expanduser()
    s.mkdir(parents=True, exist_ok=True)
    manque = []
    t = retenus(rac)
    ecrire_tsv(s / "retenus.tsv", t, ["jeu", "maillage", "prefixe", "passe", "cale", "ecart_aire", "age", "aire", "gi", "p95"])
    manque += [f"retenus : {r['jeu']} {r['prefixe']} sans mesure" for r in t if not r.get("age")]
    c = convergence(rac)
    ecrire_tsv(s / "convergence.tsv", c, ["jeu", "prefixe", "resolution_mm", "passe", "cale", "ecart_aire", "age", "aire",
                                          "gi", "p95"])
    ep = epaisseur(rac)
    ecrire_tsv(s / "epaisseur.tsv", ep, ["jeu", "prefixe", "couche_mm", "passe", "cale", "ecart_aire", "age", "aire", "gi", "p95"])
    manque += [f"épaisseur : {r['jeu']} {r['prefixe']} non calé ou sans mesure" for r in ep if r["cale"] != "oui"]
    e = e147(rac)
    ecrire_tsv(s / "e147.tsv", e)
    manque += [f"E147 : {j} sans tableau" for j in RETENUS if j not in {r["jeu"] for r in e}]
    if a.e149:
        beta, sel, rep, puits = e149(a.e149)
        ecrire_tsv(s / "e149_beta.tsv", beta)
        ecrire_tsv(s / "e149_selection.tsv", sel)
        ecrire_tsv(s / "e149_repetabilite.tsv", rep)
        ecrire_tsv(s / "e149_puits.tsv", puits)
    else:
        manque.append("E149 : --e149 non donné")
    dg = a.gradient or (Path(a.e149) / "gradcheck" if a.e149 else None)
    if dg and Path(dg).expanduser().is_dir():
        sem, sg24 = gradient(dg)
        ecrire_tsv(s / "gradient_semaines.tsv", sem, ["sg", "h0.5", "h1", "h2"])
        ecrire_tsv(s / "gradient_sg24.tsv", sg24, ["variante", "calcul", "shift", "etat", "h0.5", "h1", "h2"])
        manque += [f"gradient : {x['variante']} ({x['calcul']}) en cours" for x in sg24 if x["etat"] != "fini"]
    else:
        manque.append("gradient : pas de journaux du contrôle")
    ecrire_tsv(s / "retournes.tsv", retournes(rac), ["jeu", "run", "elements_retournes", "verdict"])
    co = e146(a.cohorte)
    ecrire_tsv(s / "e146.tsv", co, ["sujet", "age_jours", "aire", "gi", "p95"])
    if not co:
        manque.append("E146 : aucun sujet fini (place réservée)")
    manque += figures(s, c, ep)
    (s / "LISEZMOI.md").write_text(
        "# Rapport du benchmark (E135)\n\n" + __doc__.split("Sorties :")[1].split('"""')[0]
        + "\nRacines lues : " + ", ".join(str(d) for d in rac.dossiers) + "\n\n## Manques\n\n"
        + ("".join(f"- {x}\n" for x in manque) or "- aucun\n"))
    print(f"rapport : {s} ({len(t)} lignes retenues, {len(c)} convergence, {len(e)} E147, {len(co)} E146 ; "
          f"{len(manque)} manques)")
    for x in manque:
        print(f"  manque : {x}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
