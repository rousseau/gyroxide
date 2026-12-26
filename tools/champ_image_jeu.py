#!/usr/bin/env python3
"""E147, niveau 1, sur un jeu du benchmark : pour chaque âge de l'atlas, l'image de l'âge de départ tirée par la simulation (run
tracé, --trace-every) jusqu'au temps de cet âge, contre l'image de l'atlas à cet âge ; et le recalage de référence (démons).
    python3 tools/champ_image_jeu.py benchmarks/<jeu>.toml [options de bench.py : --variante, --passe] --trace-every N [--composes]
Écrit <travail>/<jeu>/champ_image-<label>.tsv (NCC, NCC locale, IM, IMN, Dice cortex / substance blanche / LCS pour la simulation,
l'identité et les démons ; jacobiens et déplacement de la simulation et des démons). --composes (18 décembre) : en plus, les démons
composés âge par âge (référence juste aux grands écarts d'âge ; champs de chaque paire gardés dans <jeu>/demons-paires) ;
écrit alors champ_image-<label>-composes.tsv.
"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

ROOT = Path(__file__).resolve().parent


def main():
    args = sys.argv[1:]
    m = bench.lire(args[0])
    m = bench.choisir_participant(m) if "participants" in m["donnees"] else m
    i = args.index("--trace-every")
    m["_trace"] = int(args[i + 1])
    if "--variante" in args:
        v = args[args.index("--variante") + 1]
        f = v[1:].split("-")
        m["_variante"] = {"nom": v.replace(".", "").replace("-", "a"), "facteur_h": float(f[0])}
        if len(f) > 1:
            m["_variante"]["facteur_h_fin"] = float(f[1])
    if "--mu" in args:
        m["_mu"] = float(args[args.index("--mu") + 1])  # essai du rapport de raideur (run <label>m<f>)
    if "--pas" in args:
        m["_pas"] = float(args[args.index("--pas") + 1])  # essai du pas de temps (run <label>s<f>)
    if "--kinv" in args:
        m["_kinv"] = float(args[args.index("--kinv") + 1])  # essai de k_inverted (run <label>k<k>)
    if "--resolution" in args:
        m["_resolution"] = float(args[args.index("--resolution") + 1])  # run et maillage de cette résolution (res-<e>)
    passe = int(args[args.index("--passe") + 1]) if "--passe" in args else 1
    W = Path(bench.os.environ.get("OXIDE_BENCH", Path.home() / "scratch/oxide-bench-jeux"))
    d, sub = bench.dossier_jeu(m, W), bench.participant(m)
    a0 = m.get("maillage", {}).get("depart", m["temps"]["ages"][0])
    run = bench.run_dir(m, W, passe)
    meta = json.loads((run / "trace" / "meta.json").read_text())
    pas = sorted(int(p.name.split("_")[1]) for p in (run / "trace").glob("step_*"))
    b = d / "bids"
    img = lambda a: b / f"sub-{sub}/ses-{a}/anat/sub-{sub}_ses-{a}_T2w.nii.gz"  # noqa: E731
    lab = lambda a: b / f"derivatives/medx-bounti/sub-{sub}/ses-{a}/anat/sub-{sub}_ses-{a}_desc-bounti_dseg.nii.gz"  # noqa: E731
    racine = bench.racine_resolution(m, W) or b  # maillage de la résolution (res-<e>), images et labels dans bids
    mail = racine / f"derivatives/gyroxide/sub-{sub}/ses-{a0}/anat/sub-{sub}_ses-{a0}_hemi-L_desc-clean_tet.vtu"
    lignes = ["age\tt\tpas\tvoxels\t" + "\t".join(f"{k}_{x}" for k in ("sim", "id", "demons")
                                                    for x in ("ncc", "nccloc", "im", "imn", "dice_ctx", "dice_sb", "dice_lcs"))
              + "\tsim_jac_neg_pct\tsim_dep_mm\tdemons_jac_min\tdemons_jac_neg_pct\tdemons_dep_mm"]
    composes = "--composes" in args
    if composes:
        lignes[0] += "\t" + "\t".join(f"demc_{x}" for x in ("ncc", "nccloc", "im", "imn", "dice_ctx", "dice_sb", "dice_lcs")) \
            + "\tdemc_jac_min\tdemc_jac_neg_pct\tdemc_dep_mm"
    for a in m["temps"]["ages"][1:]:
        t = bench.temps_normalise(m, a)
        n = min(pas, key=lambda p: abs(p * meta["dt"] - t))
        out = d / f"champ_{bench.label_passe(m, passe)}_{a}.json"
        subprocess.run([sys.executable, str(ROOT / "champ_image.py"), "--maillage", str(mail), "--t2-source", str(img(a0)),
                        "--t2-cible", str(img(a)), "--labels-source", str(lab(a0)), "--labels-cible", str(lab(a)),
                        "--trace", str(run / "trace"), "--pas", str(n), "--demons", "--json", str(out)]
                       + (["--demons-composes", ",".join(str(img(x)) for x in m["temps"]["ages"] if a0 < x < a),
                           "--cache-demons", str(d / "demons-paires")] if composes else []),
                       stdout=subprocess.DEVNULL, check=True)
        r = json.loads(out.read_text())
        val = []
        for k in ("simulation", "identite", "demons"):
            x = r[k]
            val += [x["ncc"], x["ncc_locale"], x["information_mutuelle"], x["im_normalisee"], x["dice"]["cortex"],
                    x["dice"]["substance_blanche"], x["dice"]["lcs"]]
        sc, dj = r["simulation_champ"], r["demons"]["jacobien"]
        lignes.append(f"{a}\t{t:.4f}\t{n}\t{r['masque_voxels']}\t" + "\t".join(f"{v:.4f}" for v in val)
                      + f"\t{sc['jacobiens_negatifs_pct']:.3f}\t{sc['deplacement_moyen_mm']:.3f}\t{dj['min']:.3f}"
                      + f"\t{dj['negatifs_pct']:.3f}\t{dj['deplacement_moyen_mm']:.3f}")
        if composes:
            x, cj = r["demons_composes"], r["demons_composes"]["jacobien"]
            lignes[-1] += "\t" + "\t".join(f"{v:.4f}" for v in (x["ncc"], x["ncc_locale"], x["information_mutuelle"],
                                                                   x["im_normalisee"], x["dice"]["cortex"],
                                                                   x["dice"]["substance_blanche"], x["dice"]["lcs"])) \
                + f"\t{cj['min']:.3f}\t{cj['negatifs_pct']:.3f}\t{cj['deplacement_moyen_mm']:.3f}"
        print(lignes[-1], flush=True)
    suffixe = "-composes" if composes else ""
    (d / f"champ_image-{bench.label_passe(m, passe)}{suffixe}.tsv").write_text("\n".join(lignes) + "\n")


if __name__ == "__main__":
    main()
