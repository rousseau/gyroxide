#!/bin/bash
# Calage de la loi de croissance d'un jeu du benchmark (décision de François du 16 décembre) : passes enchaînées
# « simulation complète -> mesure contre l'atlas -> loi recalée », jusqu'à un écart d'aire < 5 % à chaque âge ou N passes.
# La passe n + 1 part de la loi recalée par la passe n (simulation.toml) ; une passe déjà faite n'est pas refaite.
# À lancer par bin/lance (worktree du calcul, cible cargo partagée) :
#   bin/lance <machine> oxide/gyroxide -b <branche> --nom calage-<jeu> -- 'bash tools/bench_calage.sh benchmarks/<jeu>.toml 3'
# Données : $OXIDE_BENCH/<jeu> (défaut ~/scratch/oxide-bench-jeux), rapatriées de garage:dev-oxide/bench/<jeu> si absentes ;
# sorties renvoyées sur Garage après chaque passe.
set -u
M=$1
N=${2:-3}
W=${OXIDE_BENCH:-$HOME/scratch/oxide-bench-jeux}
J=$(python3 tools/bench.py "$M" --nom) || exit 2
cargo build --release -p gyroxide-cli || exit 2
export GYROXIDE=${CARGO_TARGET_DIR:-$PWD/target}/release/gyroxide
# atlas dHCP de surfaces (mesure contre dHCP) : le worktree jetable de bin/lance n'a pas data/
export OXIDE_DHCP_ATLAS=${OXIDE_DHCP_ATLAS:-$HOME/Exp/oxide/gyroxide/data/atlas_dhcp}
if [ ! -d "$W/$J/bids" ]; then
    rclone copy "garage:dev-oxide/bench/$J" "$W/$J" --exclude 'calculs/**' || exit 3
fi
for p in $(seq 1 "$N"); do
    echo "== $(date -u +%FT%TZ) $J passe $p"
    python3 tools/bench.py "$M" --passe "$p" --etapes executer || exit 4
    python3 tools/bench.py "$M" --passe "$p" --etapes measure,caler,report --envoi || exit 5
    if [ -f "$W/$J/cale.ok" ]; then
        echo "== $(date -u +%FT%TZ) $J calé : $(cat "$W/$J/cale.ok")"
        exit 0
    fi
done
echo "== $(date -u +%FT%TZ) $J : $N passes sans atteindre 5 % (voir $W/$J/simulation_p$N.tsv)"
exit 0
