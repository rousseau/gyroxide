"""Tests de tools/bench.py (benchmark de gyroxide, E130) : manifestes du dépôt valides, refus des manifestes incohérents,
temps normalisé (dHCP : t = (SG - 21) / 15 de la chaîne), table de labels vers BOUNTI-19 avec partage par le plan médian,
provenance (SHA-256), rapport TSV, commandes (la simulation passe par bin/lance). Aucune donnée, rien sur Garage.

    python3 -m unittest discover -s tools/tests -v
"""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import bench  # noqa: E402

MANIFESTES = sorted((ROOT / "benchmarks").glob("*.toml"))


class Manifestes(unittest.TestCase):
    def test_depot_valides(self):
        self.assertGreaterEqual(len(MANIFESTES), 5)
        for p in MANIFESTES:
            m = bench.lire(p)
            self.assertIn(m["jeu"]["statut"], bench.STATUTS, p)

    def test_refus(self):
        m = bench.lire(ROOT / "benchmarks/dhcp.toml")
        cas = [
            lambda d: d["temps"].update(unite="mois"),
            lambda d: d["temps"].update(ages=[25, 22]),
            lambda d: d["temps"].update(ages=[22]),
            lambda d: d["temps"].update(debut=30),
            lambda d: d["donnees"].update(source="/home/x"),
            lambda d: d["jeu"].pop("licence"),
            lambda d: d.pop("temps"),
            lambda d: d.update(labels={"1": "matiere_grise"}),
            lambda d: d.update(surfaces={"fournies": False}),
        ]
        for i, f in enumerate(cas):
            d = copy.deepcopy(m)
            f(d)
            with self.assertRaises(bench.ManifesteInvalide, msg=f"cas {i}"):
                bench.verifier(d)

    def test_valide_a_volumes_exige_labels(self):
        m = bench.lire(ROOT / "benchmarks/crl.toml")
        m.pop("labels")
        with self.assertRaises(bench.ManifesteInvalide):
            bench.verifier(m)


class Temps(unittest.TestCase):
    def test_dhcp_comme_la_chaine(self):
        m = bench.lire(ROOT / "benchmarks/dhcp.toml")
        for sg in m["temps"]["ages"]:
            self.assertAlmostEqual(bench.temps_normalise(m, sg), (sg - 21) / 15.0)

    def test_bornes_par_defaut(self):
        m = bench.lire(ROOT / "benchmarks/macaque-onprc.toml")
        ages = m["temps"]["ages"]
        self.assertEqual(bench.temps_normalise(m, ages[0]), 0.0)
        self.assertEqual(bench.temps_normalise(m, ages[-1]), 1.0)
        self.assertAlmostEqual(bench.temps_normalise(m, 120), (120 - 85) / 70)


class Labels(unittest.TestCase):
    def test_remapper_plan_median(self):
        # 4 voxels en x (repère RAS, 1 mm) : cortex à gauche (x petits) et à droite, cervelet au milieu, label 7 inconnu
        vol = np.array([1, 4, 1, 7]).reshape(4, 1, 1)
        table = {1: "cortex", 4: "cervelet"}
        out = bench.remapper(vol, table, np.eye(4))
        np.testing.assert_array_equal(out.ravel(), [3, 11, 4, 0])  # cortex gauche 3, droit 4 (BOUNTI-19)

    def test_classes_bounti19(self):
        codes = [c for v in bench.CLASSES_SURFOXIDE.values() for c in (v if isinstance(v, tuple) else (v,))]
        self.assertEqual(len(codes), len(set(codes)))
        self.assertTrue(set(codes) <= set(range(20)))

    def test_table_furet(self):
        t = bench.table_labels(bench.lire(ROOT / "benchmarks/furet-ohsu.toml"))
        self.assertEqual(t[1], "cortex")


class Crl(unittest.TestCase):
    def test_codes_directs_et_participant(self):
        m = bench.lire(ROOT / "benchmarks/crl.toml")
        t = bench.table_labels(m)
        self.assertEqual((t[112], t[113], t[124]), (3, 4, "lcs"))
        vol = np.array([112, 124, 113, 124]).reshape(4, 1, 1)
        np.testing.assert_array_equal(bench.remapper(vol, t, np.eye(4)).ravel(), [3, 1, 4, 2])
        self.assertEqual(bench.participant({"jeu": {"nom": "macaque-onprc"}}), "macaqueonprc")

    def test_simulation_gabarit(self):
        m = bench.lire(ROOT / "benchmarks/crl.toml")
        c = bench.commandes(m, "/tmp/t", "pgx")
        self.assertIn("cargo run --release -p gyroxide-cli -- run --bids /tmp/t/crl/bids --participant crl --session 21",
                      c["simulate"][0])
        self.assertTrue(c["mesh"][1].startswith("gyroxide clean /tmp/t/crl/bids/derivatives/gyroxide/sub-crl/ses-21"))


class LoiAire(unittest.TestCase):
    def test_loi_suit_l_aire(self):
        m = bench.lire(ROOT / "benchmarks/macaque-onprc.toml")
        aires = {a: 1000.0 * (1 + i) for i, a in enumerate(m["temps"]["ages"])}
        orig = bench.intrinseques
        bench.intrinseques = lambda p: {"aire_mm2": aires[int(str(p).split("ses-")[1].split("/")[0])]}
        try:
            ts, ex, hs = bench.loi_aire_atlas(m, "/tmp/t")
        finally:
            bench.intrinseques = orig
        self.assertEqual((ts[0], ts[-1]), (0.0, 1.0))
        for (a, x) in zip(m["temps"]["ages"], ex):
            self.assertAlmostEqual((1 + x) ** 2, aires[a] / aires[85], places=4)
        self.assertAlmostEqual(hs[-1], 0.042)

    def test_intrinseques_sphere(self):
        import nibabel as nib
        import tempfile
        u, v = np.meshgrid(np.linspace(0.05, np.pi - 0.05, 60), np.linspace(0, 2 * np.pi, 120, endpoint=False))
        p = np.stack([np.sin(u) * np.cos(v), np.sin(u) * np.sin(v), np.cos(u)], -1).reshape(-1, 3) * 10
        from scipy.spatial import ConvexHull
        f = ConvexHull(p).simplices.astype(np.int32)
        g = nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(p.astype(np.float32), intent="NIFTI_INTENT_POINTSET"),
                                          nib.gifti.GiftiDataArray(f, intent="NIFTI_INTENT_TRIANGLE")])
        with tempfile.TemporaryDirectory() as d:
            nib.save(g, f"{d}/s.surf.gii")
            r = bench.intrinseques(f"{d}/s.surf.gii")
        self.assertAlmostEqual(r["gi"], 1.0, places=6)
        self.assertAlmostEqual(r["aire_mm2"] / (4 * np.pi * 100), 1.0, delta=0.02)
        self.assertLess(r["profondeur_p95_mm"], 0.1)  # sphère : tous les sommets sur l'enveloppe


class Mirtk(unittest.TestCase):
    def test_echelle_mirtk(self):
        import struct
        import tempfile
        par = [0, 0, 0, 0, 0, 0, 158.8, 163.6, 170.9, 0, 0, 0]
        with tempfile.NamedTemporaryFile(suffix=".dof") as f:
            f.write(b"\x00\x0co\x9f\x00\x00\x00\x03\x00\x00\x00\x0c" + struct.pack(">12d", *par))
            f.flush()
            np.testing.assert_allclose(bench.echelle_mirtk(f.name), [1.588, 1.636, 1.709])


class Calage(unittest.TestCase):
    def _jeu(self, d, rapports):
        import shutil
        m = bench.lire(ROOT / "benchmarks/furet-ohsu.toml")
        j = Path(d) / "furet-ohsu"
        j.mkdir()
        ts = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        (j / "simulation.toml").write_text(f"[dynamics]\nt_end = 1.0\n\n[schedule]\nlaw = \"tabulated\"\nt = {ts}\n"
                                           "a = [0.0, 0.3, 0.6, 0.9, 1.2, 1.5]\nh = [0.084, 0.0756, 0.0672, 0.0588, 0.0504, 0.042]\n")
        (j / "simulation_p1.tsv").write_text("age\tt_atlas\trapport_aire\n" + "".join(
            f"{a}\t{t:.4f}\t{r}\n" for a, t, r in zip(m["temps"]["ages"], ts, rapports)))
        return m, j

    def test_recale_l_etirement(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            m, j = self._jeu(d, [1.0, 0.81, 0.64, 0.64, 0.5, 0.25])
            e = bench.caler(m, d, 1)
            self.assertAlmostEqual(e, 0.75)
            _, a, h = bench.lire_loi(j / "simulation.toml")
            np.testing.assert_allclose(a, [0.0, 1.3 / 0.9 - 1, 1.6 / 0.8 - 1, 1.9 / 0.8 - 1, 2.2 / 0.5 ** 0.5 - 1, 2.5 / 0.5 - 1],
                                       atol=1e-6)
            self.assertTrue((j / "simulation_p1.toml").is_file())
            self.assertFalse((j / "cale.ok").exists())

    def test_pas_de_double_calage(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            m, j = self._jeu(d, [1.0, 0.81, 0.64, 0.64, 0.5, 0.25])
            bench.caler(m, d, 1)
            a1 = bench.lire_loi(j / "simulation.toml")[1]
            bench.caler(m, d, 1)
            self.assertEqual(bench.lire_loi(j / "simulation.toml")[1], a1)

    def test_cale_sous_5_pourcent(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            m, j = self._jeu(d, [1.0, 0.98, 1.03, 0.97, 1.04, 0.96])
            bench.caler(m, d, 1)
            self.assertTrue((j / "cale.ok").is_file())
            self.assertEqual(bench.lire_loi(j / "simulation.toml")[1], [0.0, 0.3, 0.6, 0.9, 1.2, 1.5])

    def test_variante_h(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            m, j = self._jeu(d, [1.0] * 6)
            m["_variante"] = {"nom": "h15", "facteur_h": 1.5}
            p = bench.config_variante(m, d)
            _, a, h = bench.lire_loi(p)
            self.assertEqual(a, [0.0, 0.3, 0.6, 0.9, 1.2, 1.5])
            np.testing.assert_allclose(h, [0.126, 0.1134, 0.1008, 0.0882, 0.0756, 0.063])
            self.assertEqual((bench.label_passe(m, 1), bench.label_passe(m, 3)), ("completh15", "completh15p3"))

    def test_resolution_commande(self):
        import tempfile
        from unittest import mock
        m = bench.lire(ROOT / "benchmarks/crl.toml")
        m["_resolution"] = 0.25
        with tempfile.TemporaryDirectory() as d, mock.patch.object(bench, "maillage_resolution", return_value=0), \
                mock.patch.object(bench, "config_loi", return_value=Path(d) / "crl/simulation-r025.toml"), \
                mock.patch.object(bench, "gyroxide_exe", return_value="/bin/g"), \
                mock.patch.object(bench.subprocess, "run") as run:
            run.return_value.returncode = 0
            self.assertEqual(bench.executer(m, d, 1), 0)
            args = run.call_args[0][0]
        self.assertEqual(args[0], "/bin/g")
        self.assertEqual(args[args.index("--config") + 1], str(Path(d) / "crl/simulation-r025.toml"))
        self.assertEqual(args[args.index("--label") + 1], "completr025")
        self.assertTrue(args[args.index("--output-dir") + 1].endswith("crl/res-0.25"))

    def test_atlas_dhcp_cascade(self):
        """Atlas dHCP : $OXIDE_DHCP_ATLAS, puis data/atlas_dhcp du dépôt s'il n'est pas vide, puis le clone d'oxide (worktree
        jetable de bin/lance, sans data/)."""
        import os
        import tempfile
        from unittest import mock
        import scorecard
        with tempfile.TemporaryDirectory() as d, mock.patch.object(scorecard, "ROOT", Path(d)), \
                mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OXIDE_DHCP_ATLAS", None)
            (Path(d) / "data/atlas_dhcp").mkdir(parents=True)
            self.assertEqual(scorecard.atlas_dir(), Path.home() / "Exp/oxide/gyroxide/data/atlas_dhcp")
            (Path(d) / "data/atlas_dhcp/x.gii").write_text("")
            self.assertEqual(scorecard.atlas_dir(), Path(d) / "data/atlas_dhcp")
            os.environ["OXIDE_DHCP_ATLAS"] = "/ailleurs"
            self.assertEqual(scorecard.atlas_dir(), Path("/ailleurs"))

    def test_calage_resolution(self):
        """Calage à une résolution (E133, 18 décembre) : loi propre (copie de la loi du jeu ou de la variante), témoin propre."""
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            m, j = self._jeu(d, [1.0] * 6)
            m["_resolution"] = 0.35
            p = bench.config_loi(m, d)
            self.assertEqual(p.name, "simulation-r035.toml")
            self.assertEqual(p.read_text(), (j / "simulation.toml").read_text())
            self.assertEqual(bench.fichier_cale(m, d).name, "cale-r035.ok")
            m["_variante"] = {"nom": "h175a10", "facteur_h": 1.75, "facteur_h_fin": 1.0}
            self.assertEqual(bench.config_loi(m, d).name, "simulation-h175a10-r035.toml")
            self.assertEqual(bench.fichier_cale(m, d).name, "cale-h175a10-r035.ok")
            del m["_resolution"]
            self.assertEqual(bench.fichier_cale(m, d).name, "cale-h175a10.ok")

    def test_kinv(self):
        """Essai de k_inverted (E142) : copie de la loi de la résolution, seule la pénalité change ; fichiers et run propres."""
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            m, j = self._jeu(d, [1.0] * 6)
            (j / "simulation.toml").write_text("[material]\nk_inverted = 0.0\n\n" + (j / "simulation.toml").read_text())
            m["_resolution"] = 0.35
            m["_kinv"] = 0.5
            p = bench.config_loi(m, d)
            self.assertEqual(p.name, "simulation-r035-k05.toml")
            self.assertIn("k_inverted = 0.5", p.read_text())
            self.assertIn("k_inverted = 0.0", (j / "simulation-r035.toml").read_text())
            self.assertEqual(bench.lire_loi(p), bench.lire_loi(j / "simulation-r035.toml"))
            self.assertTrue(bench.label_passe(m, 1).endswith("r035k05"))
            del m["_kinv"]
            m["_pas"] = 0.0125
            (j / "simulation-r035.toml").write_text("[dynamics]\nstep_factor = 0.025\n\n" + (j / "simulation-r035.toml").read_text())
            p = bench.config_loi(m, d)
            self.assertEqual(p.name, "simulation-r035-s00125.toml")
            self.assertIn("step_factor = 0.0125", p.read_text())
            del m["_pas"]
            m["_mu"] = 3.0
            (j / "simulation-r035.toml").write_text("[material]\nmu_gray = 1.0\n\n" + (j / "simulation-r035.toml").read_text())
            p = bench.config_loi(m, d)
            self.assertEqual(p.name, "simulation-r035-m3.toml")
            self.assertIn("mu_gray = 3  # essai", p.read_text())
            self.assertEqual(bench.fichier_cale(m, d).name, "cale-r035-m3.ok")

    def test_variante_h_variable(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            m, j = self._jeu(d, [1.0] * 6)
            m["_variante"] = {"nom": "h15a10", "facteur_h": 1.5, "facteur_h_fin": 1.0}
            _, _, h = bench.lire_loi(bench.config_variante(m, d))
            np.testing.assert_allclose(h, [0.126, 0.0756 * 1.4, 0.0672 * 1.3, 0.0588 * 1.2, 0.0504 * 1.1, 0.042], rtol=1e-5)

    def test_label_passe(self):
        m = bench.lire(ROOT / "benchmarks/crl.toml")
        self.assertEqual((bench.label_passe(m, 1), bench.label_passe(m, 3)), ("complet", "completp3"))


class Sorties(unittest.TestCase):
    def test_provenance_et_rapport(self):
        m = bench.lire(ROOT / "benchmarks/dhcp.toml")
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "src"
            src.mkdir()
            (src / "a.txt").write_text("abc")
            p = bench.provenance(m, src)
            self.assertEqual(p["fichiers"]["a.txt"], "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
            mes = Path(d) / "dhcp" / "mesures"
            mes.mkdir(parents=True)
            card = {"label": "persistence", "week": 30,
                    "metrics": {"dev_rigid_mm": {"s50": {"rms": 0.92}}, "curvature_corr": 0.96, "gi": {"ratio": 0.965}}}
            (mes / "persistence_sg30.json").write_text(json.dumps(card))
            bench.report(m, d)
            lignes = (Path(d) / "dhcp" / "rapport.tsv").read_text().splitlines()
            self.assertEqual(len(lignes), 2)
            champs = dict(zip(lignes[0].split("\t"), lignes[1].split("\t")))
            self.assertEqual(champs["t"], "0.6000")
            self.assertEqual(champs["gi.ratio"], "0.965")
            self.assertEqual(champs["fold_depth_mm.ratio"], "")

    def test_simulation_par_lance(self):
        m = bench.lire(ROOT / "benchmarks/dhcp.toml")
        m["simulation"] = {"commande": "gyroxide run x.toml"}
        c = bench.commandes(m, "/tmp/t", "pgx")
        self.assertTrue(c["simulate"][0].startswith("bin/lance pgx oxide/gyroxide"))
        self.assertTrue(c["mesh"][0].startswith("# maillage existant"))
        f = bench.commandes(bench.lire(ROOT / "benchmarks/furet-ohsu.toml"), "/tmp/t", "rtx")
        self.assertEqual(len(f["surfaces"]), 6)


if __name__ == "__main__":
    unittest.main()
