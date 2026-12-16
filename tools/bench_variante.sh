#!/bin/bash
# Variantes de la loi calée d'un jeu (ex. épaisseur H de la couche qui croît x 1,5 ou x 2, pour corriger le sur-plissement
# du furet calé) : pour chaque variante, simulation complète, mesure contre l'atlas (simulation-<variante>.tsv), envoi sur Garage.
#   bin/lance <machine> oxide/gyroxide -b <branche> --nom variantes-<jeu> -- 'bash tools/bench_variante.sh benchmarks/<jeu>.toml h1.5 h2'
set -u
M=$1
shift
W=${OXIDE_BENCH:-$HOME/scratch/oxide-bench-jeux}
J=$(python3 tools/bench.py "$M" --nom) || exit 2
cargo build --release -p gyroxide-cli || exit 2
export GYROXIDE=${CARGO_TARGET_DIR:-$PWD/target}/release/gyroxide
# atlas dHCP de surfaces (mesure contre dHCP) : le worktree jetable de bin/lance n'a pas data/
export OXIDE_DHCP_ATLAS=${OXIDE_DHCP_ATLAS:-$HOME/Exp/oxide/gyroxide/data/atlas_dhcp}
if [ ! -d "$W/$J/bids" ]; then
    rclone copy "garage:dev-oxide/bench/$J" "$W/$J" --exclude 'calculs/**' || exit 3
fi
[ -f "$W/$J/cale.ok" ] || echo "== attention : $J n'est pas calé (cale.ok absent) ; variantes de la loi courante"
for v in "$@"; do
    echo "== $(date -u +%FT%TZ) $J variante $v"
    python3 tools/bench.py "$M" --variante "$v" --etapes executer || exit 4
    python3 tools/bench.py "$M" --variante "$v" --etapes measure,report --envoi || exit 5
done
