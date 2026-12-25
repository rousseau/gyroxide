"""Tests de tools/puits_e149.py : dernier itéré d'un ajustement, rappel et précision des puits à 3 et 5 mm (géodésique
le long des arêtes et euclidien) sur une grille plane, cortex, niveau du hasard. Sans surfx ni données.

    python3 -m unittest tools/tests/test_puits_e149.py
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import puits_e149 as pe  # noqa: E402


def grille(n=41, pas=1.0):
    """Grille plane n × n, pas en mm, deux triangles par carré."""
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    v = np.stack([i.ravel() * pas, j.ravel() * pas, np.zeros(n * n)], axis=1)
    k = lambda a, b: a * n + b  # noqa: E731
    f = [[k(a, b), k(a + 1, b), k(a + 1, b + 1)] for a in range(n - 1) for b in range(n - 1)]
    f += [[k(a, b), k(a + 1, b + 1), k(a, b + 1)] for a in range(n - 1) for b in range(n - 1)]
    return v, np.array(f), k


class Puits(unittest.TestCase):
    def test_dernier_itere(self):
        with tempfile.TemporaryDirectory() as d:
            for k in (0, 3, 12):
                np.save(Path(d) / f"x_{k}.npy", np.full((2, 3), k))
            np.save(Path(d) / "x_final.npy", np.zeros((2, 3)))
            self.assertEqual(pe.dernier_itere(d).name, "x_12.npy")
            self.assertEqual(pe.surface_chaine(d, 30, 1)[0, 0], 12)
            np.save(Path(d) / "w30.npy", np.ones((5, 3)))
            self.assertEqual(pe.surface_chaine(str(Path(d) / "w{w}.npy"), 30, 2).shape, (2, 3))

    def test_rappel_precision(self):
        v, f, k = grille()
        atlas = np.array([k(10, 10), k(30, 10), k(10, 30), k(30, 30)])
        # un puits à 2 mm (le long d'un axe), un à 4 mm, un à 8 mm, aucun près du 4e ; plus un puits simulé isolé
        sim = np.array([k(12, 10), k(30, 14), k(18, 30), k(20, 20)])
        b = pe.bilan(v, f, atlas, sim, tirages=5)
        self.assertEqual((b["n_atlas"], b["n_sim"]), (4, 4))
        self.assertAlmostEqual(b["rappel_geo_3mm"], 0.25)
        self.assertAlmostEqual(b["rappel_geo_5mm"], 0.5)
        self.assertAlmostEqual(b["precision_geo_5mm"], 0.5)
        self.assertAlmostEqual(b["rappel_euc_5mm"], 0.5)
        self.assertTrue(0.0 <= b["hasard_geo_5mm"] <= 1.0)

    def test_diagonale_geodesique_et_euclidienne(self):
        """Le long des arêtes, la diagonale d'une grille à triangles orientés dans le même sens est exacte dans un sens."""
        v, f, k = grille()
        b = pe.bilan(v, f, np.array([k(10, 10)]), np.array([k(12, 12)]), tirages=1)
        self.assertEqual(b["rappel_euc_3mm"], 1.0)  # 2,83 mm
        self.assertEqual(b["rappel_geo_3mm"], 1.0)  # diagonale (10,10)-(11,11)-(12,12) : arêtes des triangles

    def test_cortex(self):
        v, f, k = grille()
        cortex = np.ones(len(v), bool)
        cortex[k(30, 30)] = False
        b = pe.bilan(v, f, np.array([k(10, 10), k(30, 30)]), np.array([k(10, 11)]), cortex, tirages=1)
        self.assertEqual(b["n_atlas"], 1)
        self.assertEqual(b["rappel_geo_3mm"], 1.0)

    def test_sans_puits_simule(self):
        v, f, k = grille(11)
        b = pe.bilan(v, f, np.array([k(5, 5)]), np.array([], dtype=int), tirages=1)
        self.assertEqual(b["rappel_geo_5mm"], 0.0)
        self.assertTrue(np.isnan(b["precision_geo_5mm"]))


if __name__ == "__main__":
    unittest.main()
