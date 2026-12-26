#!/bin/bash
# E146 : simulation d'un sujet de la cohorte E140 de sa première à sa dernière séance, avec la loi calée de l'atlas de son
# groupe (CRL ou dHCP volumétrique, à 0,35 mm ; pas de calage par sujet : benchmarks/cohorte-e140.toml, [simulation]),
# remaillage à 0,35 mm au premier passage, mesure contre chaque séance du sujet, bilan qualité et rapport.
#   bin/lance <machine> oxide/gyroxide -b e134-bench-babofet --vram 3 --nom e146-<sujet> -- bash tools/e146_sim.sh <sujet> [variante]
# <sujet> : identifiant de participants.tsv sans « sub- » ; [variante] : variante d'épaisseur de la loi de l'atlas (défaut :
# celle du manifeste pour le groupe du sujet, profil du benchmark). E146_A_SEC=1 : prépare tout (loi, maillage, commande)
# sans simuler.
# Source : $COHORTE_E140 (défaut ~/scratch/cohorte-e140) ; travail : $COHORTE_TRAVAIL (défaut ~/scratch/cohorte-e140-bench) ;
# lois des atlas : $OXIDE_BENCH_ATLAS (défaut ~/scratch/oxide-bench-jeux). Sujet CRL absent de la machine : dossier de travail
# rapatrié de garage:dev-oxide/cohorte-e140/<sujet>. Envoi : les seuls tableaux dans garage:bench-gyroxide/cohorte-e140/<sujet>/
# (jamais d'image, de segmentation ni de surface dHCP sur Garage) ; CRL : en plus le dossier de travail dans
# garage:dev-oxide/cohorte-e140/<sujet>/.
set -u
S=${1:?sujet}
V=${2:-}
M=benchmarks/cohorte-e140.toml
export COHORTE_E140=${COHORTE_E140:-$HOME/scratch/cohorte-e140}
T=${COHORTE_TRAVAIL:-$HOME/scratch/cohorte-e140-bench}
A=(--participant "$S" --travail "$T" --resolution 0.35)
[ -n "$V" ] && A+=(--loi-variante "$V")
GROUPE=$(awk -F'\t' -v s="sub-$S" '$1 == s {print $2}' "$COHORTE_E140/participants.tsv")
[ -n "$GROUPE" ] || { echo "sujet $S absent de $COHORTE_E140/participants.tsv"; exit 2; }
J=$(python3 tools/bench.py "$M" --participant "$S" --nom) || exit 2
if [ ! -d "$T/$J/bids" ]; then
    [ "$GROUPE" = crl2025 ] || { echo "$T/$J absent (sujet dHCP : jamais par Garage)"; exit 3; }
    rclone copy "garage:dev-oxide/cohorte-e140/$S" "$T/$J" || exit 3
fi
cargo build --release -p gyroxide-cli || exit 2
export GYROXIDE=${CARGO_TARGET_DIR:-$PWD/target}/release/gyroxide
export OXIDE_DHCP_ATLAS=${OXIDE_DHCP_ATLAS:-$HOME/Exp/oxide/gyroxide/data/atlas_dhcp}
echo "== $(date -u +%FT%TZ) $J ($GROUPE) e146 ${V:-profil du benchmark}"
if [ -n "${E146_A_SEC:-}" ]; then
    python3 - "$M" "${A[@]}" <<'PY' || exit 4
import sys
sys.path.insert(0, "tools")
import bench
a = sys.argv[1:]
m = bench.choisir_participant(bench.lire(a[0]), a[a.index("--participant") + 1])
m["_resolution"] = float(a[a.index("--resolution") + 1])
if "--loi-variante" in a:
    m["_loi_variante"] = a[a.index("--loi-variante") + 1]
t = a[a.index("--travail") + 1]
print("loi :", bench.config_loi(m, t))
print("maillage :", "fait" if bench.maillage_resolution(m, t) == 0 else "ÉCHEC")
print("run :", bench.run_dir(m, t, 1))
print("ages :", m["temps"]["ages"], "label :", bench.label_passe(m, 1))
PY
    echo "== $(date -u +%FT%TZ) à sec : rien de simulé"
    exit 0
fi
python3 tools/bench.py "$M" "${A[@]}" --etapes executer || exit 4
rc=0
python3 tools/bench.py "$M" "${A[@]}" --etapes measure,qc,report || rc=5
rclone copy "$T/$J" "garage:bench-gyroxide/cohorte-e140/$S" --include "qc/*.tsv" --include "mesures/*.tsv" \
    --include "simulation*.tsv" --include "controle.tsv" --include "rapport*.tsv" || rc=6
if [ "$GROUPE" = crl2025 ]; then
    rclone copy "$T/$J" "garage:dev-oxide/cohorte-e140/$S" --exclude "source/**" || rc=6
fi
echo "== $(date -u +%FT%TZ) $J fini, code $rc"
exit $rc
