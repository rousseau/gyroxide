"""Tests de tools/trajectory_fit.py (mode trajectoire de P07, E125) : dérivées des courbes contre différences finies,
correspondance des étages, gradient du coût joint (évaluateur quadratique factice) et de la régularisation contre
différences finies. Aucune donnée, rien sur disque.

    python3 -m unittest discover -s tools/tests -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import trajectory_fit as tf  # noqa: E402


class Courbes(unittest.TestCase):
    def test_extremites(self):
        for kind in ("sigmoide", "gompertz"):
            A, t0, r = np.array([0.7]), np.array([0.4]), np.array([0.15])
            self.assertAlmostEqual(tf.curve(kind, A, t0, r, 0.0)[0][0], 0.0, places=12)
            self.assertAlmostEqual(tf.curve(kind, A, t0, r, 1.0)[0][0], 0.7, places=12)

    def test_derivees(self):
        rng = np.random.default_rng(1)
        A, t0, r = rng.uniform(0.3, 1.0, 5), rng.uniform(0.1, 0.9, 5), rng.uniform(0.08, 0.4, 5)
        for kind in ("sigmoide", "gompertz"):
            for t in (0.07, 0.33, 0.6):
                a, dA, dt0, dr = tf.curve(kind, A, t0, r, t)
                h = 1e-6
                for d, (aa, tt, rr) in ((dA, (A + h, t0, r)), (dt0, (A, t0 + h, r)), (dr, (A, t0, r + h))):
                    m = tf.curve(kind, *(x - (y - x) for x, y in zip((A, t0, r), (aa, tt, rr))), t)[0]
                    fd = (tf.curve(kind, aa, tt, rr, t)[0] - m) / (2 * h)
                    np.testing.assert_allclose(d, fd, rtol=1e-5, atol=1e-9)


class Etages(unittest.TestCase):
    def test_aller_retour(self):
        n = 6
        z = np.arange(3 * n, dtype=float).reshape(3, n)
        for name, size in (("A", n), ("At0", 2 * n + 1), ("full", 3 * n)):
            st = tf.Stage(name, n, zref=z)
            v = st.pack(z)
            self.assertEqual(v.size, size)
            self.assertEqual(st.size(), size)
            np.testing.assert_allclose(st.pack(st.unpack(v)), v)

    def test_etage_A_fixe_t0_r(self):
        n = 5
        z = np.stack([np.linspace(0.5, 1.0, n), np.full(n, 0.8), np.full(n, -0.7)])
        st = tf.Stage("A", n, zref=z)
        v = st.pack(z) + 0.3
        zz = st.unpack(v)
        np.testing.assert_allclose(zz[0], z[0] + 0.3)
        np.testing.assert_allclose(zz[1:], z[1:])  # t0 et r restent ceux du départ
        self.assertEqual(st.pack_grad(np.ones((3, n))).size, n)

    def test_commune_moyenne(self):
        # composante commune : variable N · z, gradient = moyenne des gradients par sommet
        n = 4
        st = tf.Stage("At0", n)
        gz = np.arange(3 * n, dtype=float).reshape(3, n)
        self.assertAlmostEqual(st.pack_grad(gz)[-1], gz[2].mean())
        z = np.zeros((3, n))
        z[2] = 0.25
        self.assertAlmostEqual(st.pack(z)[-1], 0.25 * n)

    def test_bornes(self):
        n = 3
        for name in ("A", "At0", "full"):
            st = tf.Stage(name, n, zref=np.zeros((3, n)))
            b = st.bounds()
            self.assertEqual(len(b), st.size())
        # domaine en unités physiques
        z = tf.Stage("full", n).clip(tf.to_z(np.array([0.0, 0.5, 2.0]), np.array([1.06, 0.4, 0.0]), np.array([0.03, 0.1, 1.0])))
        A, t0, r = tf.from_z(z)
        np.testing.assert_allclose(A, [0.05, 0.5, 2.0])
        np.testing.assert_allclose(t0, [0.8, 0.4, 0.2])
        np.testing.assert_allclose(r, [0.05, 0.1, 0.3])
        # l'essai qui a fait échouer E125 (t0 ≈ 1,06, r ≈ 0,03) est hors des bornes de L-BFGS-B
        st = tf.Stage("full", 1)
        v = st.pack(tf.to_z(np.array([0.5]), np.array([1.06]), np.array([0.03])))
        self.assertTrue(any(hi is not None and x > hi or lo is not None and x < lo for x, (lo, hi) in zip(v, st.bounds())))


def fake_evaluator(targets):
    """L_n(a) = |a - y_n|² / 2 + somme des cubes / 10 (non quadratique), gradient exact."""
    def ev(a_by_week):
        return [(0.5 * ((a - y) ** 2).sum() + 0.1 * (a**3).sum(), (a - y) + 0.3 * a**2) for a, y in zip(a_by_week, targets)]
    return ev


class CoutJoint(unittest.TestCase):
    def test_gradient(self):
        rng = np.random.default_rng(2)
        n = 8
        ts = (np.arange(22, 31) - 21) / 15.0
        z_ref = tf.to_z(rng.uniform(0.4, 1.0, n), rng.uniform(0.2, 0.8, n), rng.uniform(0.1, 0.3, n))
        targets = [rng.normal(0.3, 0.1, n) for _ in ts]
        edges = np.array([[i, i + 1] for i in range(n - 1)])
        w = rng.uniform(0.5, 2.0, len(ts))
        for kind in ("sigmoide", "gompertz"):
            for name in ("A", "At0", "full"):
                st = tf.Stage(name, n)
                v = st.pack(z_ref) + 0.05 * rng.standard_normal(st.size())

                def J(v):
                    j, gz, _, _ = tf.joint(kind, st.unpack(v), z_ref, ts, fake_evaluator(targets), w, edges, 0.3, 0.05)
                    return j, st.pack_grad(gz)

                _, g = J(v)
                d = rng.standard_normal(v.size)
                h = 1e-6
                fd = (J(v + h * d)[0] - J(v - h * d)[0]) / (2 * h)
                self.assertAlmostEqual(fd / (g @ d), 1.0, places=6, msg=f"{kind} {name}")

    def test_regularisation(self):
        rng = np.random.default_rng(3)
        n = 7
        z0, z = rng.standard_normal((3, n)), rng.standard_normal((3, n))
        edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [0, 6], [2, 5]])
        r, g = tf.regularisation(z, z0, edges, 0.7, 0.2)
        d = rng.standard_normal((3, n))
        h = 1e-6
        fd = (tf.regularisation(z + h * d, z0, edges, 0.7, 0.2)[0] - tf.regularisation(z - h * d, z0, edges, 0.7, 0.2)[0]) / (2 * h)
        self.assertAlmostEqual(fd, (g * d).sum(), places=6)
        self.assertGreaterEqual(r, 0.0)


class PerteInfinie(unittest.TestCase):
    def test_joint_infini(self):
        n = 4
        ts = (np.arange(22, 25) - 21) / 15.0
        z = tf.to_z(np.full(n, 0.6), np.full(n, 0.4), np.full(n, 0.1))

        def ev(a_by_week):
            return [(np.inf, np.zeros(n)) if i == 1 else (1.0, np.zeros(n)) for i, _ in enumerate(a_by_week)]

        J, gz, L, _ = tf.joint("sigmoide", z, z, ts, ev, np.ones(len(ts)), np.array([[0, 1]]), 0.0, 0.0)
        self.assertEqual(J, np.inf)
        self.assertTrue(np.isfinite(gz).all())

    def test_code_3_donne_infini(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            w = tf.Weeks.__new__(tf.Weeks)
            w.out, w.root, w.calls = Path(d), Path(d), 0
            w.theta = {27: np.zeros(tf.NS + 2)}
            w.args = lambda n, th, dd: [sys.executable, "-c", f"import sys; sys.exit({tf.EQUILIBRE_RATE})"]
            L, g = w.one(27, np.zeros(tf.NS))
            self.assertEqual(L, np.inf)
            self.assertEqual(g.shape, (tf.NS,))
            w.args = lambda n, th, dd: [sys.executable, "-c", "import sys; sys.exit(101)"]
            with self.assertRaises(RuntimeError):
                w.one(27, np.zeros(tf.NS))


class Depart(unittest.TestCase):
    def test_retrouve_une_sigmoide(self):
        ts = (np.arange(22, 31) - 21) / 15.0
        A = np.array([0.5, 0.9, 0.7])
        Y = np.stack([tf.curve("sigmoide", A, np.full(3, 0.5), np.full(3, 0.2), t)[0] for t in ts])
        z = tf.start("sigmoide", ts, Y, tf.Stage("A", 3))
        a = np.stack([tf.curve("sigmoide", *tf.from_z(z), t)[0] for t in ts])
        self.assertLess(np.abs(a - Y).max(), 0.05)


if __name__ == "__main__":
    unittest.main()
