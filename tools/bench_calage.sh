#!/bin/bash
# Calage de la loi de croissance d'un jeu du benchmark (décision de François du 16 décembre) : passes enchaînées
# « simulation complète -> mesure contre l'atlas -> loi recalée », jusqu'à un écart d'aire < 5 % à chaque âge ou N passes.
# La passe n + 1 part de la loi recalée par la passe n (simulation.toml) ; une passe déjà faite n'est pas refaite.
# 3e argument facultatif : une variante (ex. h1.5, épaisseur H x 1,5), calée sur sa propre loi (simulation-h15.toml, cale-h15.ok).
# RESOLUTION=<arête mm> (et MU=<f>) : calage à cette résolution de maillage (--resolution ; loi simulation[-<variante>]-r<e>.toml, cale-…-r<e>.ok),
# le calage dépendant du maillage (E133, 18 décembre) ; la passe 1 d'un essai à la même résolution est reprise si elle est finie.
# À lancer par bin/lance (worktree du calcul, cible cargo partagée) :
#   bin/lance <machine> oxide/gyroxide -b <branche> --nom calage-<jeu> -- 'bash tools/bench_calage.sh benchmarks/<jeu>.toml 3'
# Code de sortie : 0 seulement si la loi est calée ; 5 si une étape échoue, dont le calage quand un âge n'a pas de mesure ;
# 6 après N passes sans atteindre 5 %.
# Données : $OXIDE_BENCH/<jeu> (défaut ~/scratch/oxide-bench-jeux), rapatriées de garage:dev-oxide/bench/<jeu> si absentes ;
# sorties renvoyées sur Garage après chaque passe.
set -u
M=$1
N=${2:-3}
V=${3:-}
VA=()
OK=cale.ok
if [ -n "$V" ]; then VA=(--variante "$V"); N_V=${V//./}; OK="cale-${N_V//-/a}.ok"; fi
[ -n "${RESOLUTION:-}" ] && VA+=(--resolution "$RESOLUTION")
[ -n "${MU:-}" ] && VA+=(--mu "$MU")   # MU=<f> : rapport de raideur cortex / cœur x f (mu_gray), 23 décembre
OK=$(python3 tools/bench.py "$M" "${VA[@]}" --temoin) || exit 2   # nom du témoin donné par bench.py (fichier_cale)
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
    echo "== $(date -u +%FT%TZ) $J ${V:-loi du jeu} passe $p"
    python3 tools/bench.py "$M" "${VA[@]}" --passe "$p" --etapes executer || exit 4
    python3 tools/bench.py "$M" "${VA[@]}" --passe "$p" --etapes measure,caler,qc,report --envoi || exit 5
    if [ -f "$W/$J/$OK" ]; then
        echo "== $(date -u +%FT%TZ) $J ${V:-} calé : $(cat "$W/$J/$OK")"
        exit 0
    fi
done
echo "== $(date -u +%FT%TZ) $J : $N passes sans atteindre 5 % (voir $W/$J/simulation*_p$N.tsv)"
exit 6  # non calé : les calculs qui en dépendent (bin/lance --apres) ne partent pas
