"""Tests de tools/surface_controle.py : une surface tournée, retournée et translatée est retrouvée par l'ICP (distance nulle,
rapport d'aire 1), un écart connu est mesuré. Aucune donnée."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import surface_controle as sc  # noqa: E402


def ellipsoide(n=40):
    u, v = np.meshgrid(np.linspace(0.1, np.pi - 0.1, n), np.linspace(0, 2 * np.pi, n, endpoint=False))
    p = np.stack([3 * np.sin(u) * np.cos(v), 2 * np.sin(u) * np.sin(v), 1.5 * np.cos(u)], -1).reshape(-1, 3)
    p[:, 0] += 0.3 * np.sin(3 * p[:, 1])  # pas de symétrie exacte
    f = []
    for i in range(n - 1):
        for j in range(n):
            a, b, c, d = j * n + i, ((j + 1) % n) * n + i, j * n + i + 1, ((j + 1) % n) * n + i + 1
            f += [[a, b, c], [b, d, c]]
    return p, np.array(f)


class Controle(unittest.TestCase):
    def test_retrouve_un_deplacement_rigide(self):
        v, f = ellipsoide()
        a = 0.3
        r = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        ref = (v * [-1, 1, 1]) @ r.T + [10, -4, 2]
        c = sc.controle(v, f, ref, f)
        self.assertLess(c["rms_mm"], 1e-3)
        self.assertAlmostEqual(c["rapport_aire"], 1.0, places=9)

    def test_mesure_un_ecart(self):
        v, f = ellipsoide()
        n = v / np.linalg.norm(v, axis=1, keepdims=True)
        c = sc.controle(v + 0.2 * n, f, v, f)
        self.assertGreater(c["mediane_mm"], 0.1)
        self.assertLess(c["mediane_mm"], 0.3)
        self.assertGreater(c["rapport_aire"], 1.0)


if __name__ == "__main__":
    unittest.main()
