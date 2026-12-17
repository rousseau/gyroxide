#!/bin/bash
# Une simulation complète d'un jeu avec des options de tools/bench.py (ex. --resolution 0.25, --variante h1.0 pour une
# répétition de la loi calée), puis sa mesure contre l'atlas et l'envoi sur Garage.
#   bin/lance <machine> oxide/gyroxide -b <branche> --nom essai-<jeu> -- 'bash tools/bench_essai.sh benchmarks/<jeu>.toml --resolution 0.25'
set -u
M=$1
shift
W=${OXIDE_BENCH:-$HOME/scratch/oxide-bench-jeux}
J=$(python3 tools/bench.py "$M" --nom) || exit 2
cargo build --release -p gyroxide-cli || exit 2
export GYROXIDE=${CARGO_TARGET_DIR:-$PWD/target}/release/gyroxide
export OXIDE_DHCP_ATLAS=${OXIDE_DHCP_ATLAS:-$HOME/Exp/oxide/gyroxide/data/atlas_dhcp}
if [ ! -d "$W/$J/bids" ]; then
    rclone copy "garage:dev-oxide/bench/$J" "$W/$J" --exclude 'calculs/**' || exit 3
fi
echo "== $(date -u +%FT%TZ) $J essai $*"
python3 tools/bench.py "$M" "$@" --etapes executer || exit 4
python3 tools/bench.py "$M" "$@" --etapes measure,report --envoi || exit 5
