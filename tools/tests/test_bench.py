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
