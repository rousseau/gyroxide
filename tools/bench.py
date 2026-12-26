#!/usr/bin/env python3
"""Benchmark de gyroxide : une chaîne unique pour tous les jeux (atlas dHCP, CRL, macaque, furet, Babofet…), décrite par un
manifeste TOML par jeu (benchmarks/<jeu>.toml ; spécification : docs/benchmark.md). `gyroxide bench` appelle ce script.

    python3 tools/bench.py <manifeste.toml> [--etapes plan,fetch,bids,surfaces,mesh,simulate,measure,qc,report]
        [--travail <dossier>] [--machine pgx] [--envoi]
    python3 tools/bench.py --verifier benchmarks/*.toml

Étapes (dans cet ordre ; défaut : plan) :
  plan      affiche le plan du jeu (âges, temps normalisé, sources, commandes des étapes) ; ne lit ni n'écrit rien
  fetch     rapatrie la source Garage (rclone copy) dans <travail>/<jeu>/source, ou reprend la copie locale du manifeste ;
            écrit provenance.json (SHA-256 de chaque fichier, source, commits des outils, manifeste)
  bids      volumes + labels -> BIDS (<travail>/<jeu>/bids) avec la table de labels du manifeste vers les classes surfoxide
  surfaces  surfaces fournies : rien ; sinon `surfx run --bids` par âge (hémisphère du manifeste ; $SURFX, PATH ou le clone)
  mesh      `gyroxide mesh` + `gyroxide clean` à l'âge de départ (`maillage.depart`) ; rien pour un maillage existant
  simulate  commande `bin/lance` de la simulation (jamais exécutée ici : un calcul long attend le message écrit de François) ;
            `simulation.temps = "aire_atlas"` : écrit d'abord simulation.toml, loi de croissance tabulée propre au jeu
  executer  la simulation de la passe (--passe n), ici même : à lancer dans un calcul de `bin/lance` (tools/bench_calage.sh)
  measure   mesures par âge (scorecard de `gyroxide eval` ; ligne de référence « âge précédent contre âge » pour un atlas à
            correspondance de sommets ; `cible = "atlas_dhcp"` ; contrôle des surfaces contre `surfaces.controle`, ICP rigide,
            controle.tsv) ; comparées à la référence du manifeste s'il y en a une
  caler     calage de la loi après la passe n : (1 + a_k) x sqrt(A_atlas / A_sim) à chaque âge ; cale.ok sous 5 % d'écart
  qc        bilan qualité (tools/bench_qc.py) : <travail>/<jeu>/qc/qc.tsv, un verdict OK/ALERTE/ECHEC par contrôle et par
            étape (segmentation, surfaces, maillage, calage, simulation), qc/resume.tsv, qc/planche.png
  report    tableau TSV par âge (<travail>/<jeu>/rapport.tsv, colonne qc : pire verdict de l'âge) et résumé du bilan
            qualité ; --envoi copie <travail>/<jeu> (hors source) sur Garage

Temps : t = (âge - âge_0) / (âge_1 - âge_0), âge_0 et âge_1 les bornes `temps.debut`, `temps.fin` du manifeste, dans l'unité
du jeu (SG, JG jours de gestation, JPN jours postnatals) ; pour dHCP (SG 21 à 36), c'est t = (SG - 21) / 15 de la chaîne.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UNITES = {"SG": "semaines de gestation", "JG": "jours de gestation", "JPN": "jours postnatals"}
ETAPES = ["plan", "fetch", "bids", "surfaces", "mesh", "simulate", "executer", "measure", "caler", "qc", "report"]
STATUTS = {"valide", "brouillon"}
# Cible des tables de labels : la segmentation d'entrée de `surfx run --bids` (BOUNTI-19, table `bounti19` de
# surfoxide-mask), `derivatives/medx-bounti/sub-X/ses-Y/anat/sub-X_ses-Y_desc-bounti_dseg.nii.gz`. Une classe latéralisée
# donne (gauche, droite) ; le côté de chaque voxel est pris par rapport au plan médian x = centre du cerveau (repère RAS :
# gauche du côté des x plus petits), pour les atlas dont les labels ne distinguent pas les hémisphères.
CLASSES_SURFOXIDE = {
    "fond": 0, "lcs": (1, 2), "cortex": (3, 4), "substance_blanche": (5, 6), "ventricule_lateral": (7, 8),
    "cavum": 9, "tronc": 10, "cervelet": 11, "vermis": 13, "noyaux_gris": (14, 15), "thalamus": (16, 17),
    "troisieme_ventricule": 18, "quatrieme_ventricule": 19,
}


class ManifesteInvalide(ValueError):
    pass


# --- manifeste ------------------------------------------------------------------------------------------------------
def lire(path):
    with open(path, "rb") as f:
        m = tomllib.load(f)
    m["_chemin"] = str(Path(path).resolve())
    verifier(m)
    return m


def verifier(m):
    """Lève ManifesteInvalide si le manifeste est incomplet ou incohérent ; un manifeste « brouillon » peut laisser vides
    la table de labels et la référence."""
    def exiger(d, cles, ou):
        for k in cles:
            if k not in d or d[k] in ("", None):
                raise ManifesteInvalide(f"{ou} : champ « {k} » manquant")

    for s in ("jeu", "temps", "donnees"):
        if s not in m:
            raise ManifesteInvalide(f"section [{s}] manquante")
    exiger(m["jeu"], ("nom", "espece", "statut", "licence"), "[jeu]")
    if m["jeu"]["statut"] not in STATUTS:
        raise ManifesteInvalide(f"[jeu] statut « {m['jeu']['statut']} » : attendu {sorted(STATUTS)}")
    exiger(m["temps"], ("unite", "ages"), "[temps]")
    t = m["temps"]
    if t["unite"] not in UNITES:
        raise ManifesteInvalide(f"[temps] unite « {t['unite']} » : attendu {sorted(UNITES)}")
    ages = t["ages"]
    if len(ages) < 2 or list(ages) != sorted(set(ages)):
        raise ManifesteInvalide("[temps] ages : au moins deux âges, croissants et distincts")
    debut, fin = t.get("debut", ages[0]), t.get("fin", ages[-1])
    if not debut < fin or ages[0] < debut or ages[-1] > fin:
        raise ManifesteInvalide("[temps] debut < fin, et les âges entre les deux")
    exiger(m["donnees"], ("source",), "[donnees]")
    if not str(m["donnees"]["source"]).startswith("garage:"):
        raise ManifesteInvalide("[donnees] source : un chemin garage:…")
    surf = m.get("surfaces", {})
    if not surf.get("fournies") and "volumes" not in m["donnees"]:
        raise ManifesteInvalide("ni surfaces fournies ni [donnees] volumes : rien à mailler")
    labels = m.get("labels", {})
    if labels:
        inconnues = {v for v in labels.values() if not (isinstance(v, int) and 0 <= v <= 19)} - set(CLASSES_SURFOXIDE)
        if inconnues:
            raise ManifesteInvalide(f"[labels] classes inconnues de surfoxide : {sorted(inconnues)}")
    if m["jeu"]["statut"] == "valide" and "volumes" in m["donnees"] and not labels:
        raise ManifesteInvalide("jeu « valide » à volumes sans table [labels]")
    return True


def temps_normalise(m, age):
    t = m["temps"]
    debut, fin = t.get("debut", t["ages"][0]), t.get("fin", t["ages"][-1])
    return (age - debut) / (fin - debut)


def motif(gabarit, age, **kw):
    """Remplace {age} (et {cote}, {participant}, {session}…) dans un gabarit de nom de fichier."""
    return gabarit.format(age=age, **kw)


def contexte(m, age):
    """Champs de gabarit propres à un jeu à sujets (`donnees.participants`) : participant et séance de l'âge."""
    if "_participant" not in m:
        return {}
    return {"participant": m["_participant"], "session": m["_seances"][age]}


def choisir_participant(m, pid=None):
    """Jeu à sujets (Babofet) : les participants sont lus dans le participants.tsv du jeu (jamais dans ce dépôt public),
    les âges et les séances dans sub-<id>_sessions.tsv (colonnes session_id, gestational_age). Le jeu devient
    <nom>-<id> (dossiers locaux et Garage, privés). Sans `pid`, le premier participant."""
    d = m["donnees"]
    if "participants" not in d:
        return m
    loc = copie_locale(m)

    def lire_tsv(chemin):
        if loc is not None:  # source préparée sur la machine (cohorte : données sous accord jamais copiées sur Garage)
            t = (loc / chemin).read_text()
        else:
            t = subprocess.run(["rclone", "cat", f"{d['source']}/{chemin}"], capture_output=True, text=True,
                               check=True).stdout
        return list(csv.DictReader(t.splitlines(), delimiter="\t"))
    ids = [r["participant_id"].removeprefix("sub-") for r in lire_tsv(d["participants"])]
    if not ids:
        sys.exit(f"aucun participant dans {d['participants']} (source {loc or d['source']})")
    pid = pid or ids[0]
    if pid not in ids:
        sys.exit(f"participant {pid} absent de {d['participants']} ({len(ids)} participants)")
    seances = lire_tsv(d["seances"].format(participant=pid))
    m["_participant"] = pid
    m["_participant_infos"] = next(r for r in lire_tsv(d["participants"]) if r["participant_id"].removeprefix("sub-") == pid)
    col = d.get("age_colonne", "gestational_age")
    m["_seances"] = {int(round(float(r[col]))): r["session_id"].removeprefix("ses-") for r in seances}
    if len(m["_seances"]) != len(seances):
        sys.exit(f"participant {pid} : deux séances au même âge entier (colonne {col}) ; prendre une unité plus fine")
    m["temps"]["ages"] = sorted(m["_seances"])
    m["jeu"]["nom"] = f"{m['jeu']['nom']}-{pid}"
    if "inclure" in d:
        d["inclure"] = [x.format(participant=pid) for x in d["inclure"]]
    return m


def table_labels(m):
    """Table {label source (int) : classe surfoxide} ; les labels absents vont au fond."""
    return {int(k): v for k, v in m.get("labels", {}).items()}


def remapper(volume, table, affine):
    """Labels source -> BOUNTI-19 ; tout label absent de la table -> 0 (fond). Classes latéralisées : côté par le plan
    médian, x (RAS) du centre des voxels non nuls."""
    import numpy as np
    out = np.zeros(volume.shape, dtype=np.int16)
    cerveau = volume != 0
    if not cerveau.any():
        return out
    ijk = np.indices(volume.shape).reshape(3, -1)
    x = (affine[0, :3] @ ijk + affine[0, 3]).reshape(volume.shape)
    gauche = x < x[cerveau].mean()
    for src, classe in table.items():
        # un entier : code BOUNTI-19 donné tel quel (atlas déjà latéralisé) ; un nom : classe, côté par le plan médian
        code, sel = (classe if isinstance(classe, int) else CLASSES_SURFOXIDE[classe]), volume == src
        if isinstance(code, tuple):
            out[sel & gauche], out[sel & ~gauche] = code
        else:
            out[sel] = code
    return out


# --- provenance -----------------------------------------------------------------------------------------------------
def sha256(path, bloc=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(bloc):
            h.update(b)
    return h.hexdigest()


def commit(depot):
    try:
        return subprocess.run(["git", "-C", str(depot), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def provenance(m, dossier):
    fichiers = sorted(p for p in Path(dossier).rglob("*") if p.is_file())
    return {
        "jeu": m["jeu"]["nom"],
        "source": m["donnees"]["source"],
        "copie": str(dossier),
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "manifeste": {"chemin": m["_chemin"], "sha256": sha256(m["_chemin"])},
        "commits": {"gyroxide": commit(ROOT),
                    "surfoxide": next((c for c in map(commit, (ROOT.parent / "surfoxide", Path.home() / "Exp/oxide/surfoxide"))
                                       if c), None)},
        "fichiers": {str(p.relative_to(dossier)): sha256(p) for p in fichiers},
    }


# --- étapes ---------------------------------------------------------------------------------------------------------
def participant(m):
    """Label BIDS du jeu (alphanumérique : « macaque-onprc » -> « macaqueonprc »)."""
    return re.sub(r"[^A-Za-z0-9]", "", m["jeu"]["nom"])


def surfx():
    """Exécutable surfx : $SURFX, sinon PATH, sinon le clone de la suite."""
    for c in (os.environ.get("SURFX"), shutil.which("surfx"), str(Path.home() / "Exp/oxide/surfoxide/target/release/surfx")):
        if c and Path(c).is_file():
            return c
    sys.exit("surfx introuvable : définir SURFX ou compiler surfoxide (cargo build --release -p surfx)")


def dossier_jeu(m, travail):
    return Path(travail) / m["jeu"]["nom"]


def copie_locale(m):
    """Copie locale de la source (`donnees.local`, variables d'environnement développées), si elle existe ; sinon None."""
    loc = m["donnees"].get("local")
    if loc:
        p = Path(os.path.expandvars(loc)).expanduser()
        p = p if p.is_absolute() else ROOT / p
        if p.is_dir():
            return p
    return None


def source_locale(m, travail):
    return copie_locale(m) or dossier_jeu(m, travail) / "source"


def commandes(m, travail, machine):
    """Commandes des étapes surfaces, mesh et simulate (texte), par âge : ce que le benchmark exécutera, ou fera lancer."""
    d = dossier_jeu(m, travail)
    jeu, sub = m["jeu"]["nom"], participant(m)
    out = {"surfaces": [], "mesh": [], "simulate": []}
    surf = m.get("surfaces", {})
    if not surf.get("fournies"):
        for a in m["temps"]["ages"]:
            out["surfaces"].append(f"surfx run --bids {d / 'bids'} --participant {sub} --session {a} --hemi {surf.get('cote', 'L')}"
                                   + "".join(f" {x}" for x in surf.get("options_surfx", [])))
    res = m.get("maillage", {})
    a0 = res.get("depart", m["temps"]["ages"][0])
    cote = surf.get("cote", "L")
    if res.get("nom"):
        out["mesh"].append(f"# maillage existant : data/meshes/{res['nom']} (rien à construire)")
    else:
        out["mesh"].append(f"gyroxide mesh --bids {d / 'bids'} --participant {sub} --session {a0} --hemi {cote}"
                           + (f" --switches {res['switches']}" if res.get("switches") else ""))
        anat = d / "bids" / "derivatives" / "gyroxide" / f"sub-{sub}" / f"ses-{a0}" / "anat"
        pre = f"sub-{sub}_ses-{a0}_hemi-{cote}"
        out["mesh"].append(f"gyroxide clean {anat / (pre + '_desc-tetgen_tet.vtu')} {anat / (pre + '_desc-clean_tet.vtu')}")
    cmd = m.get("simulation", {}).get("commande")
    if cmd:
        # gabarit : {gyroxide} (compilé dans le worktree du calcul), {bids}, {participant}, {age0}, {cote}
        cmd = cmd.format(gyroxide="cargo run --release -p gyroxide-cli --", bids=d / "bids", participant=sub, age0=a0,
                         cote=cote, config=d / "simulation.toml")
        out["simulate"].append(f"bin/lance {machine} oxide/gyroxide -b <branche> --nom bench-{jeu} "
                               f"--vers garage:dev-oxide/bench/{jeu}/calculs -- {shlex.quote(cmd)}")
    else:
        out["simulate"].append("# simulation à définir : [simulation] commande du manifeste")
    return out


def plan(m, travail, machine):
    t = m["temps"]
    lignes = [f"jeu {m['jeu']['nom']} ({m['jeu']['espece']}, {m['jeu']['statut']}) : {m['jeu'].get('description', '')}",
              f"source {m['donnees']['source']} ; copie locale {source_locale(m, travail)}",
              f"âges ({UNITES[t['unite']]}) : " + ", ".join(f"{a} (t = {temps_normalise(m, a):.4f})" for a in t["ages"]),
              "surfaces : " + ("fournies" if m.get("surfaces", {}).get("fournies") else "surfx run --bids")]
    for etape, cmds in commandes(m, travail, machine).items():
        for c in cmds:
            lignes.append(f"[{etape}] {c}")
    return "\n".join(lignes)


def fetch(m, travail):
    src = source_locale(m, travail)
    if not src.is_dir() or not any(src.iterdir()):
        src.mkdir(parents=True, exist_ok=True)
        filtres = [x for motif_ in m["donnees"].get("inclure", []) for x in ("--include", motif_)]
        subprocess.run(["rclone", "copy", m["donnees"]["source"], str(src)] + filtres, check=True)
    d = dossier_jeu(m, travail)
    d.mkdir(parents=True, exist_ok=True)
    prov = provenance(m, src)
    (d / "provenance.json").write_text(json.dumps(prov, indent=1, ensure_ascii=False) + "\n")
    print(f"fetch : {len(prov['fichiers'])} fichiers, provenance {d / 'provenance.json'}")
    return prov


def echelle_mirtk(path):
    """Facteurs d'échelle (sx, sy, sz, sans unité) d'une transformation affine MIRTK (.dof binaire : en-tête de 12 octets,
    puis 12 paramètres float64 gros-boutiste tx, ty, tz, rx, ry, rz, sx, sy, sz (en %), cisaillements)."""
    import numpy as np
    b = open(path, "rb").read()
    v = np.frombuffer(b[12:12 + 12 * 8], dtype=">f8")
    if np.any(v[3:6]) or np.any(v[9:12]):
        raise ValueError(f"{path} : rotation ou cisaillement non nuls, non pris en charge")
    return v[6:9] / 100.0


def bids(m, travail):
    """Volumes + labels -> BIDS : sub-<jeu>/ses-<âge>/anat/sub-<jeu>_ses-<âge>_T2w.nii.gz et la segmentation BOUNTI-19
    derivatives/medx-bounti/…/sub-<jeu>_ses-<âge>_desc-bounti_dseg.nii.gz, entrée de `surfx run --bids`."""
    import nibabel as nib
    import numpy as np
    vol = m["donnees"].get("volumes")
    if not vol:
        print("bids : surfaces fournies, rien à convertir")
        return 0
    src, d = source_locale(m, travail), dossier_jeu(m, travail) / "bids"
    table, jeu = table_labels(m), participant(m)
    for a in m["temps"]["ages"]:
        anat = d / f"sub-{jeu}" / f"ses-{a}" / "anat"
        seg = d / "derivatives" / "medx-bounti" / f"sub-{jeu}" / f"ses-{a}" / "anat"
        anat.mkdir(parents=True, exist_ok=True)
        seg.mkdir(parents=True, exist_ok=True)
        ctx = contexte(m, a)
        lab = nib.load(src / motif(vol["labels"], a, **ctx))
        # T2w facultatif : `surfx run` ne lit que la segmentation (cohorte : images sous accord laissées où elles sont)
        t2 = nib.load(src / motif(vol["t2w"], a, **ctx)) if vol.get("t2w") else None
        aff_t2, aff_lab = (t2.affine if t2 is not None else None), lab.affine
        if vol.get("echelle_mirtk"):
            # atlas dans un espace commun mis à l'échelle (dHCP volumétrique) : retour à la taille native de l'âge
            inv = np.diag(list(1.0 / echelle_mirtk(src / motif(vol["echelle_mirtk"], a))) + [1.0])
            aff_t2, aff_lab = (inv @ aff_t2 if t2 is not None else None), inv @ aff_lab
        if t2 is not None:
            nib.save(nib.Nifti1Image(np.asanyarray(t2.dataobj), aff_t2), anat / f"sub-{jeu}_ses-{a}_T2w.nii.gz")
        out = remapper(np.rint(lab.get_fdata()).astype(int), table, aff_lab)
        nib.save(nib.Nifti1Image(out, aff_lab), seg / f"sub-{jeu}_ses-{a}_desc-bounti_dseg.nii.gz")
    print(f"bids : {len(m['temps']['ages'])} séances dans {d}")
    return 0


def surfaces(m, travail):
    """Surfaces blanche et piale par âge : `surfx run --bids` (hémisphère du manifeste), journal par âge ; rien si les
    surfaces sont fournies. Un échec n'arrête pas les autres âges (code de retour 1 à la fin)."""
    surf = m.get("surfaces", {})
    if surf.get("fournies"):
        print("surfaces : fournies par le jeu")
        return 0
    d, sub, cote = dossier_jeu(m, travail), participant(m), surf.get("cote", "L")
    exe, rc = surfx(), 0
    (d / "journaux").mkdir(parents=True, exist_ok=True)
    for a in m["temps"]["ages"]:
        with open(d / "journaux" / f"surfx_{a}.log", "w") as log:
            r = subprocess.run([exe, "run", "--bids", str(d / "bids"), "--participant", sub, "--session", str(a),
                                "--hemi", cote] + [str(x) for x in surf.get("options_surfx", [])],
                               stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"surfaces : âge {a} : {'ok' if r == 0 else f'échec {r}'}", flush=True)
        rc |= int(r != 0)
    return rc


def aire(v, f):
    import numpy as np
    return float(0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum())


def intrinseques(path):
    """Grandeurs intrinsèques d'une surface piale (sans correspondance de sommets) : aire (mm²), indice de gyrification
    (aire / aire de l'enveloppe convexe), volume de l'enveloppe (mm³)."""
    import nibabel as nib
    import numpy as np
    from scipy.spatial import ConvexHull
    g = nib.load(str(path))
    v, f = g.darrays[0].data.astype(float), g.darrays[1].data.astype(int)
    h = ConvexHull(v)
    a = aire(v, f)
    # profondeur de chaque sommet sous l'enveloppe convexe (distance au plan de facette le plus proche, par blocs)
    eq = h.equations
    prof = np.empty(len(v))
    for i in range(0, len(v), 20000):
        prof[i:i + 20000] = np.min(-(v[i:i + 20000] @ eq[:, :3].T + eq[:, 3]), axis=1)
    prof = np.clip(prof, 0.0, None)
    return {"aire_mm2": a, "gi": a / h.area, "enveloppe_mm3": float(h.volume),
            "profondeur_p50_mm": float(np.percentile(prof, 50)), "profondeur_p95_mm": float(np.percentile(prof, 95))}


def pial_atlas(m, travail, age):
    sub, cote = participant(m), m.get("surfaces", {}).get("cote", "L")
    return (dossier_jeu(m, travail) / "bids" / "derivatives" / "surfx-surfaces" / f"sub-{sub}" / f"ses-{age}" / "anat"
            / f"sub-{sub}_ses-{age}_hemi-{cote}_pial.surf.gii")


def loi_aire_atlas(m, travail):
    """Loi de croissance tabulée propre au jeu (`simulation.temps = "aire_atlas"`) : un nœud par âge de l'atlas, en
    t = temps normalisé du jeu (t = 1 au dernier âge), et une expansion tangentielle a(t) telle que (1 + a)² soit le rapport
    de l'aire piale de l'atlas à cet âge à celle du départ (croissance tangentielle de la couche corticale : l'aire suit le
    carré de l'étirement). Épaisseur H(t) de la couche qui croît : celle de tallinen2016 (0,084 - 0,042 t, unités
    normalisées). Rend (t, a, h)."""
    import math
    ages = m["temps"]["ages"]
    a_ref = intrinseques(pial_atlas(m, travail, ages[0]))["aire_mm2"]
    ts, ex, hs = [], [], []
    for a in ages:
        t = temps_normalise(m, a)
        ts.append(round(t, 6))
        ex.append(round(math.sqrt(intrinseques(pial_atlas(m, travail, a))["aire_mm2"] / a_ref) - 1.0, 6))
        hs.append(round(0.084 - 0.042 * t, 6))
    return ts, ex, hs


def config_simulation(m, travail, refaire=False):
    """Écrit <travail>/<jeu>/simulation.toml : tallinen2016 (`gyroxide preset`), loi [schedule] remplacée par la loi tabulée
    du jeu ; rend son chemin. Une loi déjà écrite (éventuellement recalée par `caler`) est gardée, sauf `refaire`."""
    p = dossier_jeu(m, travail) / "simulation.toml"
    if m.get("simulation", {}).get("temps") == "loi_atlas":
        return config_loi_atlas(m, travail)  # réécrite à chaque fois : elle ne dépend que de la loi calée de l'atlas
    if p.is_file() and not refaire:
        return p
    ts, ex, hs = loi_aire_atlas(m, travail)
    base = subprocess.run([gyroxide_exe(), "preset", "tallinen2016"], capture_output=True, text=True, check=True).stdout
    debut, fin = base.index("[schedule]"), base.index("\n[", base.index("[schedule]") + 1)
    loi = ("[schedule]\nlaw = \"tabulated\"\n"
           f"# loi propre au jeu {m['jeu']['nom']} (tools/bench.py, loi_aire_atlas) : âges {m['temps']['ages']} ({m['temps']['unite']})\n"
           f"t = {ts}\na = {ex}\nh = {hs}\n")
    if m["temps"]["unite"] == "SG":
        loi += f"ga_weeks = {[float(a) for a in m['temps']['ages']]}\n"
    p.write_text(base[:debut] + loi + base[fin:])
    return p


def variante_h(texte):
    """--variante h<f> ou h<f0>-<f1> -> {nom, facteur_h[, facteur_h_fin]} (nom : h175a10 pour h1.75-1.0)."""
    v = re.fullmatch(r"h([0-9]+(?:\.[0-9]+)?)(?:-([0-9]+(?:\.[0-9]+)?))?", texte)
    if not v:
        raise ManifesteInvalide(f"--variante {texte} : attendu h<f> ou h<f0>-<f1>, ex. h1.5 ou h1.5-1.0")
    out = {"nom": texte.replace(".", "").replace("-", "a"), "facteur_h": float(v[1])}
    if v[2]:
        out["facteur_h_fin"] = float(v[2])
    return out


def source_loi_atlas(m, variante=None):
    """Simulation d'un sujet avec la loi calée d'un atlas (`simulation.temps = "loi_atlas"`, cohorte E146) : manifeste de
    l'atlas du groupe du sujet (colonne `jeu` de participants.tsv), variante d'épaisseur (défaut du manifeste) et résolution.
    Rend (manifeste de l'atlas préparé, dossier de travail de l'atlas)."""
    sim = m["simulation"]
    groupe = m.get("_participant_infos", {}).get("jeu")
    if groupe not in sim.get("loi_atlas", {}):
        raise ManifesteInvalide(f"[simulation.loi_atlas] : pas d'atlas pour le groupe {groupe!r} du participant")
    src = sim["loi_atlas"][groupe]
    ma = lire(ROOT / src["manifeste"])
    ma["_variante"] = variante_h(variante or src["variante"])
    ma["_resolution"] = src.get("resolution", m.get("_resolution"))
    travail = Path(os.environ.get("OXIDE_BENCH_ATLAS")
                   or os.path.expandvars(os.path.expanduser(sim.get("travail_atlas", "~/scratch/oxide-bench-jeux"))))
    return ma, travail


def maxd_surface(p):
    """Longueur de normalisation de gyroxide (BrainGrowth « whole » : plus grand écart au centre de gravité sur un axe)
    d'une surface, en mm : celle du maillage tiré de la même segmentation, à un pour cent près."""
    import nibabel as nib
    v = nib.load(str(p)).darrays[0].data.astype(float)
    c = v.mean(axis=0)
    return float(max(abs(v.max(axis=0) - c).max(), abs(v.min(axis=0) - c).max()))


def loi_sujet(ts, ex, hs, sem_atlas, sem_sujet, echelle_h=1.0):
    """Loi d'un sujet suivi de sem_sujet[0] à sem_sujet[-1] semaines tirée de la loi (ts, ex, hs) d'un atlas dont les nœuds
    sont aux semaines sem_atlas : nœuds de l'atlas entre les deux âges, plus les deux bouts ; t renormalisé sur le sujet ;
    étirement relatif au départ du sujet, (1 + a') = (1 + a(s)) / (1 + a(s0)) ; H de l'atlas multipliée par echelle_h (rapport
    des longueurs de normalisation de l'atlas et du sujet au départ). Au-delà du dernier nœud de l'atlas : (1 + a)
    prolongé linéairement (pente de la dernière semaine), H constante, une semaine par nœud. Rend (t, a, h, semaines,
    semaines extrapolées)."""
    import numpy as np
    sa, et, hh = np.asarray(sem_atlas, float), 1.0 + np.asarray(ex, float), np.asarray(hs, float)
    s0, s1 = float(sem_sujet[0]), float(sem_sujet[-1])
    if s0 < sa[0] - 1e-9:
        raise ValueError(f"début du sujet ({s0:.2f} sem.) avant le premier âge de l'atlas ({sa[0]:g})")
    pente = (et[-1] - et[-2]) / (sa[-1] - sa[-2])

    def e(s):
        return float(np.interp(s, sa, et)) if s <= sa[-1] else float(et[-1] + pente * (s - sa[-1]))

    def h(s):
        return float(np.interp(s, sa, hh))  # constante au-delà du dernier nœud

    noeuds = [s0] + [float(x) for x in sa if s0 < x < s1]
    if s1 > sa[-1]:
        noeuds += [float(x) for x in np.arange(np.floor(sa[-1]) + 1, s1, 1.0) if x > noeuds[-1] and x < s1]
    noeuds.append(s1)
    e0 = e(s0)
    t = [round((s - s0) / (s1 - s0), 6) for s in noeuds]
    a = [round(e(s) / e0 - 1.0, 6) for s in noeuds]
    hs2 = [round(h(s) * echelle_h, 6) for s in noeuds]
    return t, a, hs2, [round(s, 4) for s in noeuds], max(0.0, s1 - sa[-1])


def config_loi_atlas(m, travail):
    """<travail>/<jeu>/simulation.toml d'un sujet (`simulation.temps = "loi_atlas"`) : la loi calée de l'atlas de son groupe
    (variante et résolution du manifeste, témoin de calage exigé), coupée à l'intervalle du sujet (loi_sujet), H mise à
    l'échelle du sujet ; le reste (matériau, dynamique) est celui de l'atlas. Âges du sujet en jours (unité JG) ou en SG."""
    ma, wa = source_loi_atlas(m, m.get("_loi_variante"))
    ok = fichier_cale(ma, wa)
    loi = dossier_jeu(ma, wa) / f"{prefixe(ma)}.toml"
    if not ok.is_file() or not loi.is_file():
        raise ManifesteInvalide(f"loi de l'atlas non calée : {loi} (témoin {ok.name} absent)")
    ts, ex, hs = lire_loi(loi)
    ta = ma["temps"]
    sem_atlas = [ta.get("debut", ta["ages"][0]) + t * (ta.get("fin", ta["ages"][-1]) - ta.get("debut", ta["ages"][0]))
                 for t in ts]
    div = 7.0 if m["temps"]["unite"] == "JG" else 1.0
    sem = [a / div for a in m["temps"]["ages"]]
    l_atlas = maxd_surface(pial_atlas(ma, wa, ta["ages"][0]))
    l_sujet = maxd_surface(pial_atlas(m, travail, m["temps"]["ages"][0]))
    t, a, h, g, extra = loi_sujet(ts, ex, hs, sem_atlas, sem, l_atlas / l_sujet)
    texte = loi.read_text()
    debut, fin = texte.index("[schedule]"), texte.find("\n[", texte.index("[schedule]") + 1)
    fin = len(texte) if fin < 0 else fin
    bloc = ("[schedule]\nlaw = \"tabulated\"\n"
            f"# loi de {loi} ({ok.name}), coupée à {sem[0]:.2f}-{sem[-1]:.2f} sem., H x {l_atlas / l_sujet:.4f} "
            f"(normalisation atlas {l_atlas:.2f} mm, sujet {l_sujet:.2f} mm)"
            + (f" ; {extra:.2f} sem. au-delà de l'atlas : (1 + a) prolongé linéairement, H constante" if extra else "")
            + f"\nt = {t}\na = {a}\nh = {h}\nga_weeks = {g}\n")
    p = dossier_jeu(m, travail) / "simulation.toml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(texte[:debut] + bloc + texte[fin:])
    return p


def label_passe(m, passe):
    """Label du run de la passe de calage `passe` (1 : le label du manifeste ; n > 1 : <label>p<n>) ; variante (`--variante`) :
    <label><nom de la variante>."""
    lab = m["simulation"]["label"]
    if m["simulation"].get("temps") == "loi_atlas" and m.get("_participant_infos"):
        lab = lab + source_loi_atlas(m, m.get("_loi_variante"))[0]["_variante"]["nom"]  # e146h175a10
    if m.get("_variante"):
        lab = lab + m["_variante"]["nom"]
    if m.get("_resolution") is not None:
        lab = lab + "r" + str(m["_resolution"]).replace(".", "")
    if m.get("_kinv") is not None:
        lab = lab + "k" + str(m["_kinv"]).replace(".", "")
    if m.get("_pas") is not None:
        lab = lab + "s" + str(m["_pas"]).replace(".", "")
    if m.get("_mu") is not None:
        lab = lab + "m" + f"{m['_mu']:g}".replace(".", "")
    if m.get("_trace"):
        lab = lab + "tr"
    return lab if passe <= 1 else f"{lab}p{passe}"


def config_variante(m, travail):
    """Variante de la loi calée (`--variante`, ex. épaisseur de la couche qui croît multipliée par f : facteur_h) :
    simulation-<nom>.toml, copie de simulation.toml (loi courante, calée) avec H(t) multipliée par facteur_h."""
    d, v = dossier_jeu(m, travail), m["_variante"]
    p = d / f"simulation-{v['nom']}.toml"
    if p.is_file():
        return p  # loi de la variante déjà écrite (éventuellement recalée par caler)
    texte = (d / "simulation.toml").read_text()
    ts, ex, hs = lire_loi(d / "simulation.toml")
    i = texte.index("\nh = ") + 1
    j = texte.index("\n", i)
    f0, f1 = v["facteur_h"], v.get("facteur_h_fin", v["facteur_h"])
    h2 = [round(x * (f0 + (f1 - f0) * t), 6) for x, t in zip(hs, ts)]
    p.write_text(texte[:i] + f"h = {h2}  # variante {v['nom']} : H x ({f0} -> {f1}) en t" + texte[j:])
    return p


def racine_resolution(m, travail):
    """Racine d'étude des sorties d'une résolution de maillage (`--resolution e`) : <travail>/<jeu>/res-<e> ; sans elle, None
    (sorties dans le BIDS du jeu)."""
    e = m.get("_resolution")
    return None if e is None else dossier_jeu(m, travail) / f"res-{e}"


def run_dir(m, travail, passe):
    sub, a0 = participant(m), m.get("maillage", {}).get("depart", m["temps"]["ages"][0])
    base = racine_resolution(m, travail) or (dossier_jeu(m, travail) / "bids")
    return base / "derivatives" / "gyroxide" / f"sub-{sub}" / f"ses-{a0}" / "anat" / f"run-{label_passe(m, passe)}"


def maillage_resolution(m, travail):
    """Sensibilité à la résolution (`--resolution e`) : surfaces surfx de l'âge de départ avec des arêtes de e mm, puis
    `gyroxide mesh` et `clean`, sous <travail>/<jeu>/res-<e> (--output-dir) : les surfaces de l'atlas servant aux mesures ne
    changent pas. Rien si le maillage existe déjà."""
    r, sub = racine_resolution(m, travail), participant(m)
    a0 = m.get("maillage", {}).get("depart", m["temps"]["ages"][0])
    cote = m.get("surfaces", {}).get("cote", "L")
    anat = r / "derivatives" / "gyroxide" / f"sub-{sub}" / f"ses-{a0}" / "anat"
    pre = f"sub-{sub}_ses-{a0}_hemi-{cote}"
    if (anat / f"{pre}_desc-clean_tet.vtu").is_file():
        return 0
    bids_ = str(dossier_jeu(m, travail) / "bids")
    for args in ([surfx(), "run", "--bids", bids_, "--participant", sub, "--session", str(a0), "--hemi", cote, "--edge",
                  str(m["_resolution"]), "--output-dir", str(r)],
                 [gyroxide_exe(), "mesh", "--bids", bids_, "--participant", sub, "--session", str(a0), "--hemi", cote,
                  "--output-dir", str(r)],
                 [gyroxide_exe(), "clean", str(anat / f"{pre}_desc-tetgen_tet.vtu"), str(anat / f"{pre}_desc-clean_tet.vtu")]):
        if subprocess.run(args).returncode:
            print("maillage_resolution : échec de " + " ".join(args))
            return 1
    return 0


def executer(m, travail, passe):
    """Simulation de la passe, ici même (dans un calcul de `bin/lance`) : la commande du manifeste avec l'exécutable gyroxide
    et le label de la passe ; rien si ce run est déjà fini (status.json « done »)."""
    st = run_dir(m, travail, passe) / "status.json"
    if st.is_file() and json.loads(st.read_text()).get("state") == "done":
        print(f"executer : passe {passe} déjà faite ({st.parent})")
        return 0
    cmd = commandes(m, travail, "")["simulate"][0]
    loi = config_loi(m, travail)
    if loi.name != "simulation.toml":
        cmd = cmd.replace(str(dossier_jeu(m, travail) / "simulation.toml"), str(loi))
    cmd = cmd[cmd.index(" -- ") + 4:].strip("'")  # la commande passée à bin/lance
    if m.get("_resolution") is not None:
        if maillage_resolution(m, travail):
            return 1
        cmd += f" --output-dir {racine_resolution(m, travail)}"
    if m.get("_trace"):
        cmd += f" --trace-every {m['_trace']}"  # positions de tous les nœuds (E147 : champ comparé à l'image)
    args = shlex.split(cmd.replace("cargo run --release -p gyroxide-cli --", shlex.quote(gyroxide_exe())))
    args = [label_passe(m, passe) if (i > 0 and args[i - 1] == "--label") else x for i, x in enumerate(args)]
    journaux = dossier_jeu(m, travail) / "journaux"
    journaux.mkdir(parents=True, exist_ok=True)
    # Verrou de la passe, tenu jusqu'à la fin de la simulation (et rendu par le système si ce processus meurt) : un
    # second `executer` de la même passe effacerait le run en cours du premier.
    with open(journaux / f"run-{label_passe(m, passe)}.verrou", "w") as verrou:
        try:
            fcntl.flock(verrou, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print(f"executer : passe {passe} déjà en cours dans un autre calcul ({st.parent}) : rien de lancé ni d'effacé",
                  file=sys.stderr)
            return 1
        if (st.parent).is_dir():
            shutil.rmtree(st.parent)  # passe interrompue : on la refait
        print("executer : " + " ".join(args), flush=True)
        # sortie de gyroxide recopiée dans journaux/run-<label>.log : diagnostics finaux (éléments retournés) pour l'étape qc
        with open(journaux / f"run-{label_passe(m, passe)}.log", "w") as log:
            proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for ln in proc.stdout:
                sys.stdout.write(ln)
                log.write(ln)
            return proc.wait()


def config_loi(m, travail):
    """Loi de la simulation : simulation.toml (jeu), simulation-<variante>.toml, et pour une résolution (`--resolution`)
    <préfixe>.toml, copie de la précédente au premier usage, que `caler` recale séparément (le calage dépend du maillage)."""
    base = config_variante(m, travail) if m.get("_variante") else config_simulation(m, travail)
    kinv, pas, mu = m.get("_kinv"), m.get("_pas"), m.get("_mu")
    if m.get("_resolution") is not None:
        mk = {k: v for k, v in m.items() if k not in ("_kinv", "_pas", "_mu")}
        p = dossier_jeu(m, travail) / f"{prefixe(mk)}.toml"
        if not p.is_file() or m.get("simulation", {}).get("temps") == "loi_atlas":
            shutil.copy(base, p)
        base = p
    if kinv is None and pas is None and mu is None:
        return base
    # essais E142 : copie de la loi courante (calée), seule la pénalité d'inversion ou le pas de temps change
    p = dossier_jeu(m, travail) / f"{prefixe(m)}.toml"
    if not p.is_file():
        texte = base.read_text()
        if mu is not None:
            g = re.search(r"(?m)^mu_gray\s*=\s*([0-9.eE+-]+)", texte)
            texte = re.sub(r"(?m)^mu_gray\s*=.*$", f"mu_gray = {float(g[1]) * mu:g}  # essai : x{mu:g}", texte)
        for cle, val, section in (("k_inverted", kinv, "[material]"), ("step_factor", pas, "[dynamics]")):
            if val is None:
                continue
            texte, n = re.subn(rf"(?m)^{cle}\s*=.*$", f"{cle} = {val}  # essai E142", texte)
            if n == 0:
                texte = texte.replace(section + "\n", f"{section}\n{cle} = {val}  # essai E142\n", 1)
        p.write_text(texte)
    return p


def fichier_cale(m, travail):
    """Témoin du calage : cale.ok (loi du jeu), cale-<préfixe sans « simulation- »>.ok (variante, résolution)."""
    pre = prefixe(m)
    return dossier_jeu(m, travail) / ("cale.ok" if pre == "simulation" else f"cale-{pre.removeprefix('simulation-')}.ok")


def lire_loi(path):
    with open(path, "rb") as f:
        sch = tomllib.load(f)["schedule"]
    return sch["t"], sch["a"], sch["h"]


def prefixe(m):
    """Préfixe des fichiers de la loi : simulation (loi du jeu) ou simulation-<variante>."""
    pre = f"simulation-{m['_variante']['nom']}" if m.get("_variante") else "simulation"
    if m.get("_resolution") is not None:
        pre += "-r" + str(m["_resolution"]).replace(".", "")
    if m.get("_kinv") is not None:
        pre += "-k" + str(m["_kinv"]).replace(".", "")
    if m.get("_pas") is not None:
        pre += "-s" + str(m["_pas"]).replace(".", "")
    if m.get("_mu") is not None:
        pre += "-m" + f"{m['_mu']:g}".replace(".", "")
    return pre


class MesureIncomplete(Exception):
    """Mesure d'une passe où il manque des âges : elle ne permet ni de caler la loi ni de la dire calée."""


def ages_a_caler(m):
    """Âges que la simulation doit atteindre : ceux du jeu à partir du maillage de départ, dans les bornes du temps."""
    a0 = m.get("maillage", {}).get("depart", m["temps"]["ages"][0])
    return [a for a in m["temps"]["ages"] if a >= a0 and -1e-9 <= temps_normalise(m, a) <= 1 + 1e-9]


def caler(m, travail, passe, tolerance=0.05):
    """Calage de la loi après la passe `passe` (décision de François du 16 décembre, « caler a(t) sur l'aire obtenue ») :
    à chaque nœud k (un âge de l'atlas), l'étirement 1 + a_k est multiplié par sqrt(A_atlas / A_sim), l'aire suivant le
    carré de l'étirement ; la loi de la passe est gardée (simulation_p<n>.toml). Écrit cale.ok et ne change rien si l'écart
    d'aire est sous `tolerance` à chaque âge. Rend l'écart maximal. Un âge sans mesure : MesureIncomplete, loi inchangée."""
    d, pre = dossier_jeu(m, travail), prefixe(m)
    tsv = d / f"{pre}_p{passe}.tsv"
    ok = fichier_cale(m, travail)
    if not tsv.is_file():  # simulation de la passe absente ou mesure interrompue
        ok.unlink(missing_ok=True)
        raise MesureIncomplete(f"passe {passe}, pas de mesure ({tsv})")
    lignes = list(csv.DictReader(open(tsv), delimiter="\t"))
    mesures = {r["age"] for r in lignes if math.isfinite(float(r["rapport_aire"]))}
    manquants = [str(a) for a in ages_a_caler(m) if str(a) not in mesures]
    if manquants:
        ok.unlink(missing_ok=True)
        raise MesureIncomplete(f"passe {passe}, pas de mesure à {len(manquants)} âge(s) : {', '.join(manquants)} ({tsv})")
    ecart = max(abs(float(r["rapport_aire"]) - 1.0) for r in lignes)
    if ecart < tolerance:
        ok.write_text(f"passe {passe} : écart d'aire maximal {ecart:.3f} < {tolerance}\n")
        print(f"caler : passe {passe}, écart d'aire maximal {ecart:.3f} : calé")
        return ecart
    ok.unlink(missing_ok=True)
    conf = config_loi(m, travail)  # créée au besoin (passe 1 déjà faite par un essai à cette résolution)
    if (d / f"{pre}_p{passe}.toml").is_file():
        # déjà recalée après cette passe (calcul relancé) : ne pas recaler deux fois
        print(f"caler : passe {passe}, loi déjà recalée ({pre}_p{passe}.toml), inchangée")
        return ecart
    ts, ex, hs = lire_loi(conf)
    shutil.copy(conf, d / f"{pre}_p{passe}.toml")
    rapport = {round(float(r["t_atlas"]), 4): float(r["rapport_aire"]) for r in lignes}
    nouveau = []
    for t, a in zip(ts, ex):
        r = rapport.get(round(t, 4))
        nouveau.append(round((1.0 + a) / r ** 0.5 - 1.0, 6) if r else a)
    texte = conf.read_text()
    i = texte.index("\na = ") + 1
    j = texte.index("\n", i)
    conf.write_text(texte[:i] + f"a = {nouveau}" + f"  # recalée après la passe {passe}" + texte[j:])
    print(f"caler : passe {passe}, écart d'aire maximal {ecart:.3f} : loi recalée, a(1) {ex[-1]:.3f} -> {nouveau[-1]:.3f}")
    return ecart


def gyroxide_exe():
    """Exécutable gyroxide : $GYROXIDE, sinon celui de ce dépôt (target/release), sinon PATH."""
    for c in (os.environ.get("GYROXIDE"), str(ROOT / "target/release/gyroxide"), shutil.which("gyroxide")):
        if c and Path(c).is_file():
            return c
    sys.exit("gyroxide introuvable : définir GYROXIDE ou compiler (cargo build --release -p gyroxide-cli)")


def mesh(m, travail):
    """Maillage de départ : `gyroxide mesh` puis `gyroxide clean` (commandes de `commandes`), rien pour un maillage existant."""
    cmds = commandes(m, travail, "")["mesh"]
    if cmds[0].startswith("#"):
        print(f"mesh : {cmds[0][2:]}")
        return 0
    exe = gyroxide_exe()
    for c in cmds:
        r = subprocess.run([exe] + shlex.split(c)[1:]).returncode
        if r:
            print(f"mesh : échec {r} : {c}")
            return 1
    # qualité du maillage de départ (lue par l'étape qc) : <maillage>_qualite.json, à côté du .vtu nettoyé
    sys.path.insert(0, str(ROOT / "tools"))
    import bench_qc
    vtu = Path(shlex.split(cmds[-1])[-1])
    a0, cote = m.get("maillage", {}).get("depart", m["temps"]["ages"][0]), m.get("surfaces", {}).get("cote", "L")
    rap = bench_qc.rapport_surfx(dossier_jeu(m, travail), participant(m), a0, cote)[1]
    ep = json.loads(rap.read_text()).get("mean_thickness") if rap.is_file() else None
    print(f"mesh : qualité {bench_qc.ecrire_qualite(vtu, ep)}")
    return 0


def measure(m, travail, passe=1):
    """Mesures par âge. Atlas à correspondance de sommets au format dHCP : ligne de référence de `gyroxide eval
    --persistence` (âge précédent contre âge), comparée à la référence du manifeste (`mesure.reference`)."""
    sys.path.insert(0, str(ROOT / "tools"))
    import scorecard
    mes = m.get("mesure", {})
    d = dossier_jeu(m, travail) / "mesures"
    d.mkdir(parents=True, exist_ok=True)
    rc = controle_surfaces(m, travail) if m.get("surfaces", {}).get("controle") else 0
    if m.get("simulation", {}).get("label"):
        rc |= mesure_simulation(m, travail, passe)
    rc |= mesure_plissement(m, travail, passe)
    if mes.get("cible") == "atlas_dhcp":
        return rc | mesure_contre_dhcp(m, travail, d, scorecard)
    if mes.get("ligne_reference") != "persistence":
        print("measure : pas de ligne de référence pour ce jeu (mesure des simulations : après simulate)")
        return rc
    ages = m["temps"]["ages"]
    rc_ligne = scorecard.main(["--persistence", "--atlas-dir", str(source_locale(m, travail)), "--weeks",
                               f"{ages[1]}-{ages[-1]}", "--out", str(d)])
    if rc_ligne or not mes.get("reference"):
        return rc | rc_ligne
    ref = ROOT / mes["reference"]
    echecs = 0
    for a in ages[1:]:
        nom = motif(mes.get("fichier", "persistence_sg{age}.json"), a)
        echecs += scorecard.main(["--compare", str(ref / nom), str(d / nom), "--tol", str(mes.get("tolerance", 1e-6))])
    print(f"measure : {len(ages) - 1} âges, {echecs} différents de la référence {ref}")
    return rc | (1 if echecs else 0)  # sans oublier un échec des mesures précédentes (contrôle, simulation, plissement)


def mesure_simulation(m, travail, passe=1):
    """Simulation (run-<simulation.label>) contre l'atlas à chaque âge : sortie de la simulation au temps normalisé le plus
    proche de celui de l'âge, grandeurs intrinsèques des deux surfaces (la triangulation n'est pas commune) :
    <travail>/<jeu>/simulation.tsv, et <préfixe>_p<passe>.tsv lu par `caler`. Sans simulation : 1, et la mesure d'une
    simulation précédente de cette passe est retirée (elle ne doit pas servir au calage)."""
    d, sub = dossier_jeu(m, travail), participant(m)
    cote = m.get("surfaces", {}).get("cote", "L")
    a0 = m.get("maillage", {}).get("depart", m["temps"]["ages"][0])
    run = run_dir(m, travail, passe)
    seq = run / "sequence.tsv"
    (d / f"{prefixe(m)}_p{passe}.tsv").unlink(missing_ok=True)
    if not seq.is_file():
        print(f"measure : simulation absente ({seq})", file=sys.stderr)
        return 1
    sorties = [(float(r["time"]), r["file"]) for r in csv.DictReader(open(seq), delimiter="\t")]
    lignes = ["age\tt_atlas\tt_simulation\taire_atlas_mm2\taire_sim_mm2\trapport_aire\tgi_atlas\tgi_sim\trapport_gi"
              "\tprof95_atlas_mm\tprof95_sim_mm\trapport_prof95"]
    for a in m["temps"]["ages"]:
        t = temps_normalise(m, a)
        ts, f = min(sorties, key=lambda x: abs(x[0] - t))
        if abs(ts - t) > 0.02:
            continue
        at, sm = intrinseques(pial_atlas(m, travail, a)), intrinseques(run / f)
        lignes.append(f"{a}\t{t:.4f}\t{ts:.4f}\t{at['aire_mm2']:.1f}\t{sm['aire_mm2']:.1f}\t{sm['aire_mm2'] / at['aire_mm2']:.3f}\t"
                      f"{at['gi']:.3f}\t{sm['gi']:.3f}\t{sm['gi'] / at['gi']:.3f}\t"
                      f"{at['profondeur_p95_mm']:.3f}\t{sm['profondeur_p95_mm']:.3f}\t"
                      f"{sm['profondeur_p95_mm'] / at['profondeur_p95_mm']:.3f}")
    # fichiers propres au run (préfixe de la loi : variante, résolution, k_inverted, pas, mu) : simulation.tsv n'est écrit que
    # pour la loi du jeu, jamais par une variante (deux calculs du même jeu le réécrivaient l'un après l'autre)
    tsv = d / f"{prefixe(m)}_p{passe}.tsv"
    tsv.write_text("\n".join(lignes) + "\n")
    (d / f"{prefixe(m)}.tsv").write_text("\n".join(lignes) + "\n")  # dernière passe
    print(f"measure : simulation run-{label_passe(m, passe)} contre l'atlas, {len(lignes) - 1} âges, {tsv}")
    return 0


def piale_mesuree(m, travail, age):
    """Surface piale de l'atlas à `age` pour les mesures de plissement : celle de surfx, ou la surface fournie."""
    surf = m.get("surfaces", {})
    if surf.get("fournies") and surf.get("piale"):
        return source_locale(m, travail) / motif(surf["piale"], age, cote=surf.get("cote", "L"))
    return pial_atlas(m, travail, age)


def epaisseur_atlas(m, travail, age):
    """Épaisseur moyenne de surfx à `age` (thickness.shape.gii, masque du cortex s'il existe), ou None."""
    import nibabel as nib
    import numpy as np
    p = pial_atlas(m, travail, age)
    th = p.with_name(p.name.replace("_pial.surf.gii", "_thickness.shape.gii"))
    if not th.is_file():
        return None
    x = nib.load(str(th)).darrays[0].data.astype(float)
    cx = p.with_name(p.name.replace("_pial.surf.gii", "_cortex.shape.gii"))
    if cx.is_file():
        c = nib.load(str(cx)).darrays[0].data > 0.5
        if c.shape == x.shape and c.any():
            x = x[c]
    return float(x.mean())


def blanche_de(piale, pl):
    """Surface blanche (sommets, faces) à côté d'une piale (même nom, `_white` au lieu de `_pial` : surfx pour l'atlas,
    blanche simulée d'E144 pour la simulation), ou None."""
    w = Path(piale).with_name(Path(piale).name.replace("_pial.surf.gii", "_white.surf.gii"))
    return pl.lire_gii(w) if w != Path(piale) and w.is_file() else None


def mesure_plissement(m, travail, passe=1):
    """Mesures de plissement uniformes (tools/plissement.py, E143) des surfaces piales de l'atlas à chaque âge et, s'il y en
    a une, de la simulation de la passe (sortie au temps normalisé le plus proche de chaque âge) : mesures/plissement.tsv,
    une ligne par (âge, source atlas|simulation, variante = label du run). Les lignes de l'atlas déjà mesurées (même
    fichier, même rééchantillonnage : remesh si le binaire gyroxide est là, sinon loop) sont reprises ; celles de la variante
    courante remplacées."""
    sys.path.insert(0, str(ROOT / "tools"))
    import plissement as pl
    d = dossier_jeu(m, travail)
    out = d / "mesures" / "plissement.tsv"
    anciennes = pl.lire(out)
    exe, gx, jeu = pl.surfx_exe(), pl.gyroxide_exe(), m["jeu"]["nom"]
    methode = "remesh" if gx else "loop"
    lignes = []
    for a in m["temps"]["ages"]:
        p = piale_mesuree(m, travail, a)
        fichier = str(p.relative_to(d)) if p.is_relative_to(d) else str(p)
        deja = [r for r in anciennes if r["source"] == "atlas" and r["fichier"] == fichier
                and r.get("reechantillonnage") == methode and "epaisseur_surfx_mm" in r]
        if deja:
            lignes.append(deja[0])
        elif p.is_file():
            v, f = pl.lire_gii(p)
            lignes.append(pl.ligne(jeu, a, round(temps_normalise(m, a), 4), "atlas", "", fichier,
                                   pl.mesures(v, f, blanche=blanche_de(p, pl), epaisseur=epaisseur_atlas(m, travail, a),
                                              surfx=exe, remesh=gx)))
    variante = ""
    seq = run_dir(m, travail, passe) / "sequence.tsv" if m.get("simulation", {}).get("label") else None
    if seq is not None and seq.is_file():
        variante = label_passe(m, passe)
        with open(seq) as fh:
            sorties = [(float(r["time"]), r["file"]) for r in csv.DictReader(fh, delimiter="\t")]
        for a in m["temps"]["ages"]:
            t = temps_normalise(m, a)
            ts, f_ = min(sorties, key=lambda x: abs(x[0] - t))
            p = seq.parent / f_
            if abs(ts - t) > 0.02 or not p.is_file():
                continue
            v, f = pl.lire_gii(p)
            lignes.append(pl.ligne(jeu, a, round(t, 4), "simulation", variante, str(p.relative_to(d)),
                                   pl.mesures(v, f, blanche=blanche_de(p, pl), surfx=exe, remesh=gx)))
    # relu sous verrou juste avant l'écriture : un autre calcul du même jeu a pu y ajouter ses lignes entre-temps
    import fcntl
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_name(out.name + ".lock"), "w") as verrou:
        fcntl.flock(verrou, fcntl.LOCK_EX)
        gardees = [r for r in pl.lire(out) if r["source"] == "simulation" and r["variante"] != variante]
        tout = pl.completer_a0([r for r in lignes if r["source"] == "atlas"]) + pl.completer_a0(gardees)
        tout += pl.completer_a0([r for r in lignes if r["source"] == "simulation"])
        pl.ecrire(out, tout)
    print(f"measure : plissement, {len(tout)} lignes ({len(lignes)} de ce passage), {out}")
    return 0


def controle_surfaces(m, travail):
    """Mi-épaisseur surfx contre la surface de contrôle de l'atlas (`surfaces.controle`), par âge, recalage rigide par ICP
    (tools/surface_controle.py) : <travail>/<jeu>/controle.tsv."""
    import surface_controle as sc
    surf, sub = m["surfaces"], participant(m)
    cote = surf.get("cote", "L")
    d = dossier_jeu(m, travail)
    anat = d / "bids" / "derivatives" / "surfx-surfaces" / f"sub-{sub}"
    lignes, rc = ["age\tt\trms_mm\tmediane_mm\tp95_mm\trapport_aire\tsommets\tsommets_reference\tsymetrie"], 0
    for a in m["temps"]["ages"]:
        pre = anat / f"ses-{a}" / "anat" / f"sub-{sub}_ses-{a}_hemi-{cote}"
        ref = source_locale(m, travail) / motif(surf["controle"], a, cote=cote, **contexte(m, a))
        pial, white = Path(f"{pre}_pial.surf.gii"), Path(f"{pre}_white.surf.gii")
        if not ref.is_file():
            # copie sans source/ (calcul sur une autre machine, données rapatriées de Garage) : contrôle sauté
            print(f"measure : contrôle, âge {a} : surface de référence absente ({ref}), contrôle sauté")
            continue
        if not (pial.is_file() and white.is_file()):
            print(f"measure : contrôle, âge {a} : surface absente")
            rc = 1
            continue
        v, f = sc.lire(pial)
        w, _ = sc.lire(white)
        rv, rf = sc.lire(ref)
        c = sc.controle(0.5 * (v + w), f, rv, rf)
        lignes.append(f"{a}\t{temps_normalise(m, a):.4f}\t{c['rms_mm']:.3f}\t{c['mediane_mm']:.3f}\t{c['p95_mm']:.3f}\t"
                      f"{c['rapport_aire']:.3f}\t{c['sommets']}\t{c['sommets_reference']}\t{c['symetrie']}")
        print(f"measure : contrôle, âge {a} : rms {c['rms_mm']:.2f} mm, médiane {c['mediane_mm']:.2f} mm, "
              f"aire x{c['rapport_aire']:.2f}", flush=True)
    (d / "controle.tsv").write_text("\n".join(lignes) + "\n")
    return rc


def mesure_contre_dhcp(m, travail, d, scorecard):
    """Surfaces piales produites par surfx (jeu humain en SG, sans correspondance de sommets avec dHCP) contre l'atlas dHCP de
    la même semaine : grandeurs intrinsèques seulement (aire, IG, profondeur, indice de plissement, bandes de courbure),
    `gyroxide eval <pial> --week SG --units mm`, masque du cortex de surfx."""
    if m["temps"]["unite"] != "SG":
        print("measure : cible atlas_dhcp réservée aux jeux en SG")
        return 1
    sub, cote = participant(m), m.get("surfaces", {}).get("cote", "L")
    anat = dossier_jeu(m, travail) / "bids" / "derivatives" / "surfx-surfaces" / f"sub-{sub}"
    print("measure : surfaces surfx de l'atlas du jeu contre l'atlas dHCP (pas la simulation : mêmes valeurs à chaque passe)")
    rc = 0
    for a in [a for a in m["temps"]["ages"] if a in scorecard.WEEKS]:
        p = anat / f"ses-{a}" / "anat" / f"sub-{sub}_ses-{a}_hemi-{cote}_pial.surf.gii"
        cx = p.with_name(f"sub-{sub}_ses-{a}_hemi-{cote}_cortex.shape.gii")
        if not p.is_file():
            print(f"measure : âge {a} : {p} absent (étape surfaces)")
            rc = 1
            continue
        rc |= scorecard.main([str(p), "--week", str(a), "--units", "mm", "--cortex-mask", str(cx), "--label",
                              m["jeu"]["nom"], "--out", str(d / f"{m['jeu']['nom']}_sg{a}.json")])
    return rc


COLONNES = [("dev_rigid_mm", "s50", "rms"), ("dev_rigid_mm", "vertex", "rms"), ("curvature_corr",),
            ("fold_depth_mm", "ratio"), ("area_mm2", "ratio"), ("gi", "ratio"), ("folding_index", "ratio"),
            ("thickness_mm", "ratio"), ("diagnostics", "n_inverted")]


def valeur(metrics, chemin):
    v = metrics
    for k in chemin:
        if not isinstance(v, dict) or k not in v:
            return None
        v = v[k]
    return v


def report(m, travail, envoi=False):
    """rapport.tsv par âge (scorecards de mesures/), avec la colonne qc : pire verdict du bilan qualité à cet âge, ou des
    contrôles globaux du jeu (maillage, calage, simulation) s'il est pire ; puis le résumé du bilan qualité, ECHEC listés."""
    sys.path.insert(0, str(ROOT / "tools"))
    import bench_qc
    d = dossier_jeu(m, travail)
    qc_tsv = d / "qc" / "qc.tsv"
    qcl = bench_qc.lire_tsv(qc_tsv) if qc_tsv.is_file() else []
    pire = bench_qc.pire_par_age(qcl)

    def verdict_age(age):
        if not qcl:
            return ""
        v = [pire.get(str(age), "OK"), pire.get("", "OK")]
        return max(v, key=bench_qc.RANG.get)

    cartes = sorted((d / "mesures").glob("*.json")) if (d / "mesures").is_dir() else []
    lignes = ["jeu\tunite\tage\tt\tlabel\t" + "\t".join(".".join(c) for c in COLONNES) + "\tqc"]
    for f in cartes:
        c = json.loads(f.read_text())
        age = c.get("week", c.get("age"))
        vals = ["" if (x := valeur(c["metrics"], col)) is None else f"{x:.6g}" for col in COLONNES]
        lignes.append(f"{m['jeu']['nom']}\t{m['temps']['unite']}\t{age}\t{temps_normalise(m, age):.4f}\t{c.get('label', '')}\t"
                      + "\t".join(vals) + f"\t{verdict_age(age)}")
    (d / "rapport.tsv").write_text("\n".join(lignes) + "\n")
    print(f"report : {len(cartes)} lignes, {d / 'rapport.tsv'}")
    rapport_plissement(m, d)
    if qcl:
        r = bench_qc.resume(qcl)
        bench_qc.ecrire_resume(r, d / "qc" / "resume.tsv", m["jeu"]["nom"])
        print(f"report : bilan qualité {bench_qc.texte_resume(r)} ("
              + ", ".join(f"{e} {'ECHEC' if c['ECHEC'] else 'ALERTE' if c['ALERTE'] else 'OK' if c['OK'] else '-'}"
                          for e, c in r.items()) + ")")
        for ln in qcl:
            if ln["verdict"] == "ECHEC":
                print(f"report : ECHEC {ln['etape']} {ln['critere']} âge {ln['age'] or '-'} : {ln['valeur']} "
                      f"(seuil {ln['seuil']}) {ln['source']}")
    else:
        print("report : pas de bilan qualité (étape qc)")
    if envoi:
        dest = f"garage:dev-oxide/bench/{m['jeu']['nom']}"
        subprocess.run(["rclone", "copy", str(d), dest] + [x for motif in HORS_ENVOI for x in ("--exclude", motif)],
                       check=True)
        print(f"report : envoyé dans {dest} (sans {', '.join(HORS_ENVOI)})")
    return 0


# Ce que `report --envoi` ne copie pas dans le bucket de travail : la source rapatriée et les images (T2w), qui restent
# dans le bucket du jeu. Aucune étape ne relit le T2w après `bids`. La segmentation BOUNTI-19 part encore : `qc` et
# `--resolution` la relisent sur la machine qui reprend le jeu depuis Garage (tools/bench_calage.sh).
HORS_ENVOI = ["source/**", "*_T2w.nii.gz", "*_T2w.nii"]


PLISSEMENT = ["aire_mm2", "rapport_aire_a0", "gi", "indice_av", "prof_p95_p5_mm", "part_aire_sillon", "bande_1_2",
              "bande_2_4", "bande_4_8", "bande_8_16", "H_et", "K_et", "epaisseur_moy_mm"]


def rapport_plissement(m, d):
    """rapport_plissement.tsv : à chaque âge et pour chaque variante simulée, rapport simulation / atlas des mesures de
    plissement uniformes (mesures/plissement.tsv) ; rien sans ce fichier."""
    sys.path.insert(0, str(ROOT / "tools"))
    import plissement as pl
    lignes = pl.lire(d / "mesures" / "plissement.tsv")
    if not lignes:
        return
    atlas = {r["age"]: r for r in lignes if r["source"] == "atlas"}
    out = ["jeu\tage\tt\tvariante\t" + "\t".join(PLISSEMENT)]
    for r in lignes:
        a = atlas.get(r["age"])
        if r["source"] != "simulation" or a is None:
            continue
        vals = []
        for c in PLISSEMENT:
            try:
                vals.append(f"{float(r[c]) / float(a[c]):.4g}")
            except (ValueError, ZeroDivisionError, TypeError):
                vals.append("")
        out.append(f"{m['jeu']['nom']}\t{r['age']}\t{r['t']}\t{r['variante']}\t" + "\t".join(vals))
    (d / "rapport_plissement.tsv").write_text("\n".join(out) + "\n")
    print(f"report : plissement, {len(atlas)} âges de l'atlas, {len(out) - 1} lignes simulation / atlas, "
          f"{d / 'rapport_plissement.tsv'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 prog="gyroxide bench")
    ap.add_argument("manifestes", nargs="+", help="manifeste(s) TOML (benchmarks/<jeu>.toml)")
    ap.add_argument("--etapes", default="plan", help=f"étapes, séparées par des virgules, parmi {','.join(ETAPES)}")
    ap.add_argument("--travail", default=os.environ.get("OXIDE_BENCH", str(Path.home() / "scratch/oxide-bench-jeux")),
                    help="dossier de travail local (défaut : $OXIDE_BENCH ou ~/scratch/oxide-bench-jeux)")
    ap.add_argument("--machine", default=os.environ.get("OXIDE_MACHINE", "pgx"), help="machine de la simulation (bin/lance)")
    ap.add_argument("--envoi", action="store_true", help="report : copie les sorties sur garage:dev-oxide/bench/<jeu> (sans la source ni les T2w)")
    ap.add_argument("--verifier", action="store_true", help="vérifie les manifestes et s'arrête")
    ap.add_argument("--participant", help="jeu à sujets : identifiant (sans sub-), défaut le premier de participants.tsv")
    ap.add_argument("--variante", help="variante de la loi courante, ex. h1.5 (épaisseur H de la couche qui croît x 1,5), "
                    "ou h1.5-1.0 (facteur variable, linéaire en t de 1,5 à 1,0, nom h15a10) : "
                    "run <label>h15[p<n>], simulation-h15.toml et _p<n>.tsv ; calage possible (cale-h15.ok)")
    ap.add_argument("--trace-every", type=int, help="écrit les positions de tous les nœuds tous les n pas (run <label>tr) : "
                    "champ de déformation comparé à l'image (tools/champ_image.py, E147)")
    ap.add_argument("--kinv", type=float, help="essai de la pénalité d'inversion k_inverted (E142, 21 décembre) : loi courante "
                    "(de la résolution ou de la variante) avec [material] k_inverted remplacé ; fichiers <préfixe>-k<k>, run <label>k<k>")
    ap.add_argument("--pas", type=float, help="essai du pas de temps (E142, 22 décembre) : [dynamics] step_factor remplacé dans la loi "
                    "courante ; fichiers <préfixe>-s<f>, run <label>s<f>")
    ap.add_argument("--resolution", type=float, help="sensibilité au maillage : arêtes surfx de l'âge de départ en mm "
                    "(sorties sous <jeu>/res-<e>, run <label>r<e>) ; loi courante (ou de la variante)")
    ap.add_argument("--passe", type=int, default=1, help="passe de calage (executer, measure, caler ; run-<label>p<n>)")
    ap.add_argument("--mu", type=float, help="essai du rapport de raideur cortex / cœur (23 décembre) : [material] mu_gray "
                    "multiplié par ce facteur dans la loi courante ; fichiers <préfixe>-m<f>, run <label>m<f>")
    ap.add_argument("--loi-variante", help="simulation.temps = loi_atlas (E146) : variante d'épaisseur de la loi calée de l'atlas "
                    "(défaut : celle du manifeste, par groupe)")
    ap.add_argument("--temoin", action="store_true", help="affiche le témoin de calage (cale…ok) de chaque manifeste et s'arrête")
    ap.add_argument("--sans-planche", action="store_true", help="qc : sans la planche visuelle (qc/planche.png)")
    ap.add_argument("--nom", action="store_true", help="affiche le nom du jeu de chaque manifeste et s'arrête")
    args = ap.parse_args(argv)
    try:
        ms = [lire(p) for p in args.manifestes]
        if not args.verifier:  # vérifier un manifeste ne lit pas ses données (participants d'un jeu à sujets)
            ms = [choisir_participant(m, args.participant) for m in ms]
        for m in ms:
            if args.resolution is not None:
                m["_resolution"] = args.resolution
            if args.kinv is not None:
                m["_kinv"] = args.kinv
            if args.pas is not None:
                m["_pas"] = args.pas
            if args.mu is not None:
                m["_mu"] = args.mu
            if args.trace_every:
                m["_trace"] = args.trace_every
        if args.variante:
            for m in ms:
                m["_variante"] = variante_h(args.variante)
        if args.loi_variante:
            variante_h(args.loi_variante)  # vérifiée ici
            for m in ms:
                m["_loi_variante"] = args.loi_variante
    except ManifesteInvalide as e:
        print(f"manifeste invalide : {e}", file=sys.stderr)
        return 2
    if args.nom:
        for m in ms:
            print(m["jeu"]["nom"])
        return 0
    if args.temoin:
        for m in ms:
            print(fichier_cale(m, args.travail).name)
        return 0
    if args.verifier:
        for m in ms:
            print(f"{m['_chemin']} : valide ({m['jeu']['statut']})")
        return 0
    etapes = args.etapes.split(",")
    inconnues = set(etapes) - set(ETAPES)
    if inconnues:
        ap.error(f"étapes inconnues : {sorted(inconnues)}")
    rc = 0
    for m in ms:
        for e in [x for x in ETAPES if x in etapes]:
            if e == "plan":
                print(plan(m, args.travail, args.machine))
            elif e == "fetch":
                fetch(m, args.travail)
            elif e == "bids":
                rc |= bids(m, args.travail)
            elif e == "surfaces":
                rc |= surfaces(m, args.travail)
            elif e == "mesh":
                rc |= mesh(m, args.travail)
            elif e == "simulate":
                if m.get("simulation", {}).get("temps") == "aire_atlas":
                    print(f"[simulate] loi de croissance : {config_simulation(m, args.travail)}")
                for c in commandes(m, args.travail, args.machine)[e]:
                    print(f"[{e}] {c}")
            elif e == "executer":
                rc |= executer(m, args.travail, args.passe)
            elif e == "measure":
                rc |= measure(m, args.travail, args.passe)
            elif e == "caler":
                try:
                    caler(m, args.travail, args.passe)
                except MesureIncomplete as exc:  # le bilan et le rapport de la passe sont écrits quand même
                    print(f"caler : {exc} : loi inchangée, non calée", file=sys.stderr)
                    rc |= 1
            elif e == "qc":
                sys.path.insert(0, str(ROOT / "tools"))
                import bench_qc
                try:
                    bench_qc.qc(m, args.travail, planche_png=not args.sans_planche)
                except Exception as exc:  # le bilan ne doit pas arrêter une chaîne de calage (tools/bench_calage.sh)
                    print(f"qc : bilan interrompu ({type(exc).__name__}: {exc})")
            elif e == "report":
                rc |= report(m, args.travail, args.envoi)
    return rc


if __name__ == "__main__":
    sys.exit(main())
