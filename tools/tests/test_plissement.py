"""Tests des mesures de plissement uniformes (tools/plissement.py, E143) sur des surfaces aux valeurs connues : sphère
(GI = 1, H = 1/R, K = 1/R², A / V^(2/3) = (36 π)^(1/3)), ellipsoïde, surface plissée synthétique ; subdivision de Loop ;
remaillage isotrope (si le binaire gyroxide est compilé) ; fichier mesures/plissement.tsv et son rapport. Sans surfx, les colonnes de profondeur restent vides.

    python3 -m unittest discover -s tools/tests -v
"""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import bench  # noqa: E402
import plissement as pl  # noqa: E402


def icosphere(niveaux, r=1.0):
    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    f = ConvexHull(v).simplices
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    f[np.einsum("ij,ij->i", n, v[f].mean(1)) < 0] = f[np.einsum("ij,ij->i", n, v[f].mean(1)) < 0][:, [0, 2, 1]]
    for _ in range(niveaux):
        v, f = pl.loop(v, f)
        v = v / np.linalg.norm(v, axis=1, keepdims=True)
    return r * v, f


def plissee(v, amp=0.08, freq=8):
    """Sphère unité plissée radialement : r = 1 + amp cos(freq θ) cos(freq φ)."""
    u = v / np.linalg.norm(v, axis=1, keepdims=True)
    th, ph = np.arccos(np.clip(u[:, 2], -1, 1)), np.arctan2(u[:, 1], u[:, 0])
    return u * (1 + amp * np.cos(freq * th) * np.cos(freq * ph))[:, None]


class Geometrie(unittest.TestCase):
    def test_loop(self):
        v, f = icosphere(2)
        v2, f2 = pl.loop(v, f)
        self.assertEqual(len(f2), 4 * len(f))
        self.assertEqual(len(v2) - len(pl.aretes(f2)) + len(f2), 2)  # Euler : sphère
        self.assertLess(pl.arete_mediane(v2, f2), 0.6 * pl.arete_mediane(v, f))

    def test_reechantillonnage(self):
        v, f = icosphere(2, 10.0)
        med = pl.arete_mediane(v, f)
        _, _, m1, meth = pl.reechantillonner(v, f, med / 3)
        self.assertEqual(meth, "loop")
        self.assertLessEqual(m1, med / 3)
        _, f2, _, _ = pl.reechantillonner(v, f, med * 2)
        self.assertEqual(len(f2), len(f))  # déjà assez fine : inchangée

    @unittest.skipUnless(pl.gyroxide_exe(), "binaire gyroxide absent (cargo build --release)")
    def test_remaillage_independant_densite(self):
        """Remaillage isotrope (gyroxide remesh) : arête médiane voisine de la cible, plus fine ou plus grossière que
        l'entrée ; sur une sphère plissée donnée à deux densités, H et K (écart-type) ne dépendent plus de la densité."""
        gx = pl.gyroxide_exe()
        for niv in (3, 5):
            v, f = icosphere(niv, 10.0)
            v2, f2, med, meth = pl.reechantillonner(v, f, 0.4, remesh=gx)
            self.assertEqual(meth, "remesh")
            self.assertLess(abs(med / 0.4 - 1), 0.25)
            self.assertEqual(len(v2) - len(pl.aretes(f2)) + len(f2), 2)
        # sphère plissée de rayon 10 donnée à 0,4 et 0,2 mm, remaillée à 1 mm (au-dessus des deux) : mêmes écarts-types
        # de H et de K à 10 % près ; avec Loop (densité laissée à l'entrée), K varie du simple au double
        res, loop = {}, {}
        for niv in (5, 6):
            v, f = icosphere(niv)
            res[niv] = pl.mesures(10 * plissee(v), f, remesh=gx, rel=0.06)
            loop[niv] = pl.mesures(10 * plissee(v), f, rel=0.06)
            self.assertEqual(res[niv]["reechantillonnage"], "remesh")
            self.assertLess(res[niv]["arete_entree_mm"], res[niv]["arete_cible_mm"])
        for c in ("H_et", "K_et"):
            self.assertLess(abs(res[6][c] / res[5][c] - 1), 0.1, c)
        self.assertGreater(loop[6]["K_et"] / loop[5]["K_et"], 2)

    def test_sphere(self):
        r = 10.0
        v, f = icosphere(4, r)
        mes = pl.mesures(v, f, surfx=None, rel=1.0)  # pas de subdivision : icosphère déjà fine
        self.assertAlmostEqual(mes["gi"], 1.0, places=6)
        self.assertAlmostEqual(mes["indice_av"], (36 * np.pi) ** (1 / 3), delta=0.01)
        self.assertAlmostEqual(mes["H_moy"], 1 / r, delta=0.002)
        self.assertAlmostEqual(mes["H_p50"], 1 / r, delta=0.002)
        self.assertLess(mes["H_et"], 0.005)
        self.assertAlmostEqual(mes["K_moy"], 1 / r ** 2, delta=1e-4)
        for b in pl.BANDES:
            self.assertLess(mes[f"bande_{b}"], 1e-6)
        self.assertIsNone(mes["prof_p95_p5_mm"])
        self.assertIsNone(mes["epaisseur_moy_mm"])

    def test_echelle(self):
        v, f = icosphere(4)
        a, b = pl.mesures(v, f, rel=1.0), pl.mesures(5 * v, f, rel=1.0)
        self.assertAlmostEqual(b["aire_mm2"] / a["aire_mm2"], 25, places=6)
        self.assertAlmostEqual(b["indice_av"], a["indice_av"], places=6)
        self.assertAlmostEqual(b["H_moy"] * 5, a["H_moy"], places=6)
        self.assertAlmostEqual(b["K_moy"] * 25, a["K_moy"], places=6)

    def test_ellipsoide(self):
        v, f = icosphere(4)
        e = v * np.array([20.0, 15.0, 10.0])
        mes = pl.mesures(e, f, rel=1.0)
        self.assertAlmostEqual(mes["gi"], 1.0, places=6)  # convexe
        self.assertGreater(mes["H_p95"], mes["H_p5"])       # courbure non constante
        self.assertGreater(mes["K_p5"], 0)
        # Gauss-Bonnet : ∫ K dA = 4 π
        h, k, m = pl.courbures(e, f)
        self.assertAlmostEqual(float((k * m).sum()), 4 * np.pi, places=6)

    def test_plissee(self):
        v, f = icosphere(4)
        lisse = pl.mesures(10 * v, f, rel=1.0)
        pli = pl.mesures(10 * plissee(v), f, rel=1.0)
        self.assertGreater(pli["gi"], 1.02)
        self.assertGreater(pli["indice_av"], lisse["indice_av"])
        self.assertGreater(pli["H_et"], 5 * lisse["H_et"])
        self.assertLess(pli["K_p5"], 0)                     # selles entre les plis
        self.assertGreater(sum(pli[f"bande_{b}"] for b in pl.BANDES), 100 * sum(lisse[f"bande_{b}"] for b in pl.BANDES))


class Epaisseur(unittest.TestCase):
    @unittest.skipUnless(pl.surfx_exe(), "surfx absent")
    def test_spheres_concentriques(self):
        """Blanche de rayon 8 dans une piale de rayon 10 : épaisseur 2 mm (distance moyenne de surfx check), la même par
        `mesures` (blanche remaillée à la cible si le binaire gyroxide est là) ; sans surfx, vide."""
        v, f = icosphere(4)
        e = pl.epaisseur_paire((8 * v, f), (10 * v, f), pl.surfx_exe())
        self.assertAlmostEqual(e, 2.0, delta=0.05)
        mes = pl.mesures(10 * v, f, blanche=(8 * v, f), surfx=pl.surfx_exe(), remesh=pl.gyroxide_exe())
        self.assertAlmostEqual(mes["epaisseur_moy_mm"], 2.0, delta=0.05)
        self.assertIsNone(mes["epaisseur_surfx_mm"])
        self.assertIsNone(pl.epaisseur_paire((8 * v, f), (10 * v, f), None))


class Tableau(unittest.TestCase):
    def test_bench(self):
        """mesure_plissement sur un petit jeu : atlas à deux âges, simulation à deux sorties ; rapport simulation / atlas."""
        m = bench.lire(ROOT / "benchmarks/macaque-onprc.toml")
        m["temps"]["ages"] = [85, 155]
        old, old_gx = os.environ.get("SURFX"), os.environ.get("GYROXIDE")
        os.environ["SURFX"] = os.environ["GYROXIDE"] = "/nonexistent"  # Loop, rapide et sans binaire
        try:
            with tempfile.TemporaryDirectory() as t:
                d = bench.dossier_jeu(m, t)
                v, f = icosphere(4)
                for a, r in ((85, 10.0), (155, 14.0)):
                    p = bench.pial_atlas(m, t, a)
                    p.parent.mkdir(parents=True)
                    pl.ecrire_gii(p, r * plissee(v, 0.05 if a == 85 else 0.1), f)
                run = bench.run_dir(m, t, 1)
                run.mkdir(parents=True)
                (run / "sequence.tsv").write_text("step\ttime\tga_weeks\tfile\n0\t0.0\tn/a\ts0.surf.gii\n9\t1.0\tn/a\ts9.surf.gii\n")
                pl.ecrire_gii(run / "s0.surf.gii", 10 * plissee(v, 0.05), f)
                pl.ecrire_gii(run / "s9.surf.gii", 13 * plissee(v, 0.08), f)
                with contextlib.redirect_stdout(io.StringIO()):
                    bench.mesure_plissement(m, t, 1)
                    lignes = pl.lire(d / "mesures" / "plissement.tsv")
                    self.assertEqual(list(lignes[0]), pl.COLONNES)
                    self.assertEqual(sorted((r["source"], r["age"]) for r in lignes),
                                     [("atlas", "155"), ("atlas", "85"), ("simulation", "155"), ("simulation", "85")])
                    sim = {r["age"]: r for r in lignes if r["source"] == "simulation"}
                    self.assertEqual(sim["155"]["variante"], "complet")
                    self.assertAlmostEqual(float(sim["85"]["rapport_aire_a0"]), 1.0)
                    self.assertGreater(float(sim["155"]["rapport_aire_a0"]), 1.69)  # 13² / 10², plus les plis plus amples
                    self.assertEqual(sim["155"]["prof_p95_p5_mm"], "")  # sans surfx
                    # second passage : lignes de l'atlas reprises, variante remplacée (pas de doublon)
                    bench.mesure_plissement(m, t, 1)
                    self.assertEqual(len(pl.lire(d / "mesures" / "plissement.tsv")), 4)
                    bench.rapport_plissement(m, d)
                rap = (d / "rapport_plissement.tsv").read_text().splitlines()
                self.assertEqual(len(rap), 3)
                self.assertTrue(rap[1].split("\t")[4].startswith("1"))  # aire simulation / atlas à 85 : 1
        finally:
            for k, x in (("SURFX", old), ("GYROXIDE", old_gx)):
                if x is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = x


if __name__ == "__main__":
    unittest.main()
