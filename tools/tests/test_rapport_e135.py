"""Tests de tools/rapport_e135.py sur un faux benchmark : passe et écart lus dans le témoin, dernier âge des mesures à préfixe
(jamais simulation.tsv), racines dans l'ordre, couche de la loi, bilans E149, cohorte anonymisée, dossier complet.

    python3 -m unittest tools/tests/test_rapport_e135.py
"""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rapport_e135 as r  # noqa: E402

ENTETE = "age\tt_atlas\tt_simulation\taire_atlas_mm2\taire_sim_mm2\trapport_aire\tgi_atlas\tgi_sim\trapport_gi\t" \
         "prof95_atlas_mm\tprof95_sim_mm\trapport_prof95\n"


def mesure(p, aire, gi, p95, ages=(21, 37)):
    p.parent.mkdir(parents=True, exist_ok=True)
    lignes = [f"{a}\t0\t0\t1\t1\t{aire}\t1\t1\t{gi}\t1\t1\t{p95}\n" for a in ages]
    p.write_text(ENTETE + "".join(lignes))


def lire(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


class Rapport(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.d = Path(self.t.name)
        self.a, self.b = self.d / "a", self.d / "b"
        crl = self.a / "crl"
        mesure(crl / "simulation-h175a10_p1.tsv", 0.7, 0.8, 1.5)
        mesure(crl / "simulation-h175a10_p2.tsv", 0.97, 0.94, 1.37)
        (crl / "cale-h175a10.ok").write_text("passe 2 : écart d'aire maximal 0.040 < 0.05\n")
        mesure(crl / "simulation.tsv", 9, 9, 9)  # générique : jamais lu
        # résolution fixée : seulement dans la seconde racine, sans témoin (non calé)
        mesure(self.b / "crl" / "simulation-h175a10-r035_p1.tsv", 1.1, 1.2, 1.3)
        mesure(crl / "simulation-h052-r035_p1.tsv", 1.03, 2.0, 0.98)
        (crl / "cale-h052-r035.ok").write_text("passe 1 : écart d'aire maximal 0.036 < 0.05\n")
        e = self.d / "e149"
        for c, n in (("libre28-b3e3-rtx", 12), ("libre28-b3e3-rep-rtx", 12)):
            (e / c).mkdir(parents=True)
            (e / c / "fit30_libr.plis.txt").write_text(f"out/x/fit30_libr : {n}/15 sillons, aire 0.96, corrélation\n")
        g = e / "gradcheck"
        (g / "gradcheck2").mkdir(parents=True)
        ligne = "check h = {h}: finite difference -1.1e-1, adjoint -1.0e-1, ratio {r}; |F| 1e-4 -> 1e-5\n"
        (g / "fit24.log").write_text("setup\n" + "".join(ligne.format(h=h, r=1.068) for h in (0.5, 1, 2)))
        (g / "gradcheck2" / "fit24-wgpu-shift1e-2.log").write_text(ligne.format(h=0.5, r=1.371))
        (g / "gradcheck2" / "fit24-wgpu-base.log").write_text(ligne.format(h=0.5, r=1.067))
        (g / "gradcheck2" / "fit24-ndarray-base.log").write_text("setup 52.5s\n")
        self.co = self.d / "cohorte"
        mesure(self.co / "cohorte-e140-sujetfictif" / "simulation-r035_p1.tsv", 1.0, 1.1, 1.2, ages=(250, 260))

    def tearDown(self):
        self.t.cleanup()

    def test_calage_et_dernier_age(self):
        rac = r.Racines([self.a, self.b])
        self.assertEqual(r.calage(rac, "crl", "simulation-h175a10"), (2, 0.040))
        self.assertEqual(r.calage(rac, "crl", "simulation-h175a10-r035"), (1, None))
        self.assertEqual(r.dernier_age(rac, "crl", "simulation-h175a10", 2),
                         {"age": "37", "aire": 0.97, "gi": 0.94, "p95": 1.37})
        self.assertEqual(r.temoin("simulation"), "cale.ok")

    def test_dossier_complet(self):
        s = self.d / "sortie"
        r.main(["--racine", str(self.a), "--racine", str(self.b), "--e149", str(self.d / "e149"),
                "--cohorte", str(self.co), "--sortie", str(s)])
        for f in ("retenus.tsv", "convergence.tsv", "epaisseur.tsv", "e147.tsv", "e149_beta.tsv",
                  "e149_repetabilite.tsv", "retournes.tsv", "e146.tsv", "LISEZMOI.md"):
            self.assertTrue((s / f).is_file(), f)
        crl = [x for x in lire(s / "retenus.tsv") if x["jeu"] == "crl"]
        self.assertEqual([(x["passe"], x["cale"], x["gi"]) for x in crl], [("2", "oui", "0.940"), ("1", "non", "1.200")])
        self.assertNotIn("9.000", (s / "retenus.tsv").read_text())
        ep = {x["prefixe"]: x for x in lire(s / "epaisseur.tsv") if x["jeu"] == "crl"}
        self.assertEqual(ep["simulation-h052-r035"]["couche_mm"], "1.300")
        self.assertEqual(ep["simulation-h052-r035"]["gi"], "2.000")
        rep = lire(s / "e149_repetabilite.tsv")
        self.assertEqual((rep[0]["sg"], rep[0]["identique"]), ("30", "oui"))
        co = lire(s / "e146.tsv")
        self.assertEqual({x["sujet"] for x in co}, {"s01"})
        self.assertNotIn("sujetfictif", (s / "e146.tsv").read_text() + (s / "LISEZMOI.md").read_text())
        sem = lire(s / "gradient_semaines.tsv")
        self.assertEqual((sem[0]["sg"], sem[0]["h0.5"], sem[0]["h2"]), ("24", "1.068", "1.068"))
        g24 = lire(s / "gradient_sg24.tsv")
        self.assertEqual([(x["variante"], x["calcul"], x["shift"], x["etat"]) for x in g24],
                         [("base", "wgpu f32", "1e-3", "fini"), ("σ × 10", "wgpu f32", "1e-2", "fini"),
                          ("base", "CPU f64", "1e-3", "en cours")])
        self.assertIn("en cours", (s / "LISEZMOI.md").read_text())
        self.assertIn("babofet-Bibi", (s / "LISEZMOI.md").read_text())  # manques listés


if __name__ == "__main__":
    unittest.main()
