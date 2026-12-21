"""Tests du bilan qualité du benchmark (tools/bench_qc.py, E142) et de tools/mesh_quality.py, sur un petit jeu synthétique
écrit dans un dossier temporaire : chaque étape (segmentation, surfaces, maillage, calage, simulation) doit donner OK sur une
sortie saine et ALERTE ou ECHEC sur une sortie abîmée ; un ECHEC doit apparaître dans le rapport. Aucune donnée, rien sur
Garage.

    python3 -m unittest discover -s tools/tests -v
"""
import contextlib
import csv
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import bench  # noqa: E402
import bench_qc  # noqa: E402
import mesh_quality  # noqa: E402
import plissement  # noqa: E402

sys.path.insert(0, str(ROOT / "tools" / "tests"))
from test_plissement import icosphere  # noqa: E402

TET_REGULIER = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float)


def cube_tets(n=3, h=1.0):
    """Grille n x n x n de cubes coupés chacun en 6 tétraèdres (Kuhn), orientés positivement."""
    idx = np.arange((n + 1) ** 3).reshape(n + 1, n + 1, n + 1)
    X = np.stack(np.meshgrid(*[np.arange(n + 1) * h] * 3, indexing="ij"), -1).reshape(-1, 3)
    T = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                c = [idx[i + a, j + b, k + e] for a in (0, 1) for b in (0, 1) for e in (0, 1)]
                v0, v7 = c[0], c[7]
                for p, q in [(1, 3), (3, 2), (2, 6), (6, 4), (4, 5), (5, 1)]:
                    T.append([v0, c[p], c[q], v7])
    T = np.array(T)
    P = X[T]
    s = np.einsum("ij,ij->i", P[:, 1] - P[:, 0], np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 0]))
    T[s < 0] = T[s < 0][:, [0, 2, 1, 3]]
    return X, T


def ecrire_vtu(path, X, T, champs):
    pd = "".join(f'<DataArray type="Float64" Name="{k}" format="ascii">\n' + "\n".join(map(str, v)) + "\n</DataArray>\n"
                 for k, v in champs.items())
    path.write_text(
        '<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian">\n<UnstructuredGrid>\n'
        f'<Piece NumberOfPoints="{len(X)}" NumberOfCells="{len(T)}">\n<PointData>\n{pd}</PointData>\n<Points>\n'
        '<DataArray type="Float64" NumberOfComponents="3" format="ascii">\n'
        + "\n".join(" ".join(map(str, x)) for x in X) + "\n</DataArray>\n</Points>\n<Cells>\n"
        '<DataArray type="Int64" Name="connectivity" format="ascii">\n' + " ".join(map(str, T.ravel())) + "\n</DataArray>\n"
        '<DataArray type="Int64" Name="offsets" format="ascii">\n' + " ".join(str(4 * (i + 1)) for i in range(len(T)))
        + "\n</DataArray>\n"
        '<DataArray type="UInt8" Name="types" format="ascii">\n' + " ".join(["10"] * len(T)) + "\n</DataArray>\n"
        "</Cells>\n</Piece>\n</UnstructuredGrid>\n</VTKFile>\n")


def ecrire_tetra_gii(path, decale=0.0):
    import nibabel as nib
    v = (TET_REGULIER + decale).astype(np.float32)
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], np.int32)
    g = nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(v, intent="NIFTI_INTENT_POINTSET"),
                                      nib.gifti.GiftiDataArray(f, intent="NIFTI_INTENT_TRIANGLE")])
    nib.save(g, str(path))


def surf_ok(n=100):
    return {"boundary_edges": 0, "components": 1, "degenerate_faces": 0, "euler_characteristic": 2, "genus": 0,
            "non_manifold_edges": 0, "non_manifold_vertices": 0, "self_intersections": 0, "n_vertices": n, "valid": True}


class MeshQuality(unittest.TestCase):
    def test_tetraedre_regulier(self):
        q = mesh_quality.qualite(TET_REGULIER, np.array([[0, 1, 2, 3]]))
        self.assertAlmostEqual(q["diedre_min_deg"], np.degrees(np.arccos(1 / 3)), places=6)
        self.assertAlmostEqual(q["rayon_arete_median"], np.sqrt(6) / 4, places=6)
        self.assertEqual(q["tetraedres_plats"], 0)
        self.assertEqual(q["tetraedres_retournes"], 0)

    def test_plat_et_retourne(self):
        X, T = cube_tets(2)
        T = np.vstack([T, T[:1][:, [0, 2, 1, 3]]])  # un tétraèdre retourné
        X = np.vstack([X, [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.3, 0.3, 0.001]]])
        T = np.vstack([T, [[len(X) - 4, len(X) - 3, len(X) - 2, len(X) - 1]]])  # un tétraèdre plat
        q = mesh_quality.qualite(X, T)
        self.assertEqual(q["tetraedres_retournes"], 1)
        self.assertGreaterEqual(q["tetraedres_plats"], 1)

    def test_vtu_et_couches(self):
        X, T = cube_tets(3, h=0.5)
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "m_tet.vtu"
            ecrire_vtu(p, X, T, {"gray_matter": np.ones(len(X)), "cortex": np.zeros(len(X))})
            q = mesh_quality.evaluer(p, epaisseur=1.5)
        self.assertEqual((q["noeuds"], q["tetraedres"]), (64, 162))
        self.assertEqual(q["tetraedres_corticaux"], 162)
        self.assertGreater(q["couches_epaisseur_mediane"], 2.0)


class JeuSynthetique(unittest.TestCase):
    """Un jeu du benchmark de deux âges, écrit dans un dossier temporaire : `abime` choisit les défauts."""

    def preparer(self, t, abime=False):
        import nibabel as nib
        m = bench.lire(ROOT / "benchmarks/macaque-onprc.toml")
        m["temps"]["ages"] = [85, 97]
        m["surfaces"].pop("controle")
        d = bench.dossier_jeu(m, t)
        sub = bench.participant(m)
        attendus = bench_qc.codes_attendus(m)
        for i, a in enumerate((85, 97)):
            lab = np.zeros((30, 20, 20), np.int16)
            for k, c in enumerate(attendus):
                lab[k, :, :] = c
            # volume cortex + SB : croissant, ou décroissant si abîmé
            n = (8 + 4 * i) if not abime else (12 - 6 * i)
            lab[-n:, :, :] = 3
            if abime and a == 97:
                lab[lab == 17] = 0  # thalamus gauche absent : ALERTE
            anat = d / "bids" / "derivatives" / "medx-bounti" / f"sub-{sub}" / f"ses-{a}" / "anat"
            anat.mkdir(parents=True)
            nib.save(nib.Nifti1Image(lab, np.diag([0.5, 0.5, 0.5, 1])), anat / f"sub-{sub}_ses-{a}_desc-bounti_dseg.nii.gz")
            s = d / "bids" / "derivatives" / "surfx-surfaces" / f"sub-{sub}" / f"ses-{a}" / "anat"
            s.mkdir(parents=True)
            pial = surf_ok()
            if abime and a == 97:
                pial.update(genus=1, self_intersections=3)
            rap = {"pial": pial, "white": surf_ok(), "mean_thickness": 1.4,
                   "pair": {"inner_inside_outer": True, "intersections": 0, "min_distance": 0.05, "min_thickness": 0.02},
                   "segmentation": {"suspect": abime, "cortex_background_fraction": 0.001}}
            (s / f"sub-{sub}_ses-{a}_hemi-L_report.json").write_text(json.dumps(rap))
            (s / f"sub-{sub}_ses-{a}_desc-surfqc.tsv").write_text(
                "surface\tn_vertices\tn_faces\teuler\tself_intersections\tarea_mm2\tgi\tmean_dist_to_seg_mm\n"
                f"hemi-L_white\t100\t196\t2\t0\t10\t1\t0.1\nhemi-L_pial\t100\t196\t2\t0\t12\t1\t{0.9 if abime else 0.2}\n")
        anat = d / "bids" / "derivatives" / "gyroxide" / f"sub-{sub}" / "ses-85" / "anat"
        anat.mkdir(parents=True)
        X, T = cube_tets(3, h=0.4)
        if abime:
            T[0] = T[0][[0, 2, 1, 3]]
        ecrire_vtu(anat / f"sub-{sub}_ses-85_hemi-L_desc-clean_tet.vtu", X, T, {"gray_matter": np.ones(len(X))})
        tete = "age\tt_atlas\tt_simulation\taire_atlas_mm2\taire_sim_mm2\trapport_aire\n"
        for p, r in ((1, 0.6), (2, 0.7 if abime else 0.98)):
            (d / f"simulation_p{p}.tsv").write_text(tete + f"85\t0\t0\t10\t{10 * r}\t{r}\n97\t1\t1\t20\t{20 * r}\t{r}\n")
        if not abime:
            (d / "cale.ok").write_text("passe 2\n")
        run = anat / "run-complet"
        run.mkdir()
        (run / "status.json").write_text(json.dumps({"state": "done"}))
        fin = f"sub-{sub}_ses-85_hemi-L_desc-sim_step-0000009_pial.surf.gii"
        (run / "sequence.tsv").write_text(
            "step\ttime\tga_weeks\tfile\tgi\tenergy\tn_contacts\n0\t0\tn/a\tf0.gii\t1.0\t0.1\t0\n"
            f"9\t1.0\tn/a\t{fin}\t{'nan' if abime else '1.5'}\t0.2\t3\n")
        # piale et blanche simulées (E144) : sphères concentriques de rayons 10 et 8 mm ; pas de blanche si abîmé
        v, f = icosphere(3)
        plissement.ecrire_gii(run / fin, 10 * v, f)
        if not abime:
            plissement.ecrire_gii(run / fin.replace("_pial.", "_white."), 8 * v, f)
        (d / "journaux").mkdir()
        (d / "journaux" / "run-complet.log").write_text(
            "     step         t          Uk          Ue      area    volume       dx       dy   ninv\n"
            f"        9    1.0000   1.0e-4   2.0e0    6.3    0.8   0.8   1.8      {3 if abime else 0}   1.1s\n")
        return m, d

    def bilan(self, abime):
        with tempfile.TemporaryDirectory() as t, tempfile.TemporaryDirectory() as calc:
            os.environ["OXIDE_CALCULS"] = calc
            m, d = self.preparer(t, abime)
            with contextlib.redirect_stdout(io.StringIO()):
                lignes = bench_qc.qc(m, t, planche_png=True)
            self.assertTrue((d / "qc" / "qc.tsv").is_file())
            self.assertTrue((d / "qc" / "planche.png").is_file())
            relu = bench_qc.lire_tsv(d / "qc" / "qc.tsv")
            self.assertEqual(len(relu), len(lignes))
            self.assertEqual(list(relu[0]), bench_qc.COLONNES)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                bench.report(m, t)
            rapport = (d / "rapport.tsv").read_text()
            return {(ln["etape"], ln["critere"], ln["age"]): ln["verdict"] for ln in lignes}, out.getvalue(), rapport

    def test_sain(self):
        v, out, rapport = self.bilan(False)
        self.assertEqual({x for x in v.values()}, {"OK"}, {k: x for k, x in v.items() if x != "OK"})
        for e in bench_qc.ETAPES_QC:
            self.assertTrue(any(k[0] == e for k in v), e)
        self.assertIn("0 ECHEC", out)
        self.assertTrue(rapport.splitlines()[0].endswith("\tqc"))
        self.assertEqual(v[("simulation", "blanche_finale[complet]", "")], "OK")
        if plissement.surfx_exe():
            for c in ("blanche_dans_piale", "paire_intersections", "epaisseur_min_mm", "blanche_genre",
                      "blanche_fermee", "epaisseur_moyenne_mm"):
                self.assertEqual(v[("simulation", f"{c}[complet]", "")], "OK", c)

    def test_abime(self):
        v, out, _ = self.bilan(True)
        attendu = {
            ("segmentation", "volume_cortex_sb_ml", "97"): "ALERTE",
            ("segmentation", "label_absent_17", "97"): "ALERTE",
            ("segmentation", "segqc_surfx", "85"): "ALERTE",
            ("surfaces", "piale_genre", "97"): "ECHEC",
            ("surfaces", "piale_auto_intersections", "97"): "ECHEC",
            ("surfaces", "piale_distance_segmentation_mm", "85"): "ALERTE",
            ("maillage", "tetraedres_retournes", "85"): "ECHEC",
            ("calage", "cale_ok", ""): "ALERTE",
            ("calage", "ecart_aire", "97"): "ECHEC",
            ("simulation", "valeurs_nan[complet]", ""): "ECHEC",
            ("simulation", "elements_retournes[complet]", ""): "ECHEC",
            ("simulation", "blanche_finale[complet]", ""): "ALERTE",
        }
        for k, x in attendu.items():
            self.assertEqual(v.get(k), x, k)
        self.assertIn("ECHEC surfaces piale_genre", out)
        self.assertIn("ECHEC simulation elements_retournes[complet]", out)

    def test_topologie_surface_fournie(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "s.surf.gii"
            ecrire_tetra_gii(p)
            r = bench_qc.topologie(p)
        self.assertEqual((r["genus"], r["components"], r["boundary_edges"], r["non_manifold_edges"]), (0, 1, 0, 0))

    def test_journal_de_calcul(self):
        with tempfile.TemporaryDirectory() as t, tempfile.TemporaryDirectory() as calc:
            os.environ["OXIDE_CALCULS"] = calc
            j = Path(calc) / "1220-000000-gyroxide-x" / "sortie"
            j.mkdir(parents=True)
            (j / "journal.log").write_text(
                "executer : gyroxide run --bids /s/jeu-a/bids --label complet --hemi L\n"
                "        9    1.0000   1.0e-4   2.0e0    6.3    0.8   0.8   1.8      7   1.1s\n"
                "executer : gyroxide run --bids /s/jeu-a/bids --label completp2 --hemi L\n"
                "        9    1.0000   1.0e-4   2.0e0    6.3    0.8   0.8   1.8      0   1.1s\n")
            r, src = bench_qc.journal_run(Path(t), "jeu-a", "complet")
            self.assertEqual(r["n_inverted_logged"], 7)
            r, _ = bench_qc.journal_run(Path(t), "jeu-a", "completp2")
            self.assertEqual(r["n_inverted_logged"], 0)
            self.assertIsNone(bench_qc.journal_run(Path(t), "jeu-b", "complet"))


if __name__ == "__main__":
    unittest.main()
