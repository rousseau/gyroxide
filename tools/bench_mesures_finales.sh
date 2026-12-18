#!/bin/bash
# Mesures finales du rapport du benchmark (E135) : chaque jeu calé, à l'épaisseur retenue (décisions du 17 décembre), contre
# son atlas à chaque âge (aire, indice de gyrification, profondeur p95 des sillons) ; sans simulation (calcul CPU court).
# Argument : jeux à mesurer (défaut : tous ceux présents dans $OXIDE_BENCH).
#   bin/lance <machine> oxide/gyroxide -b <branche> --cpu --nom mesures-finales -- 'bash tools/bench_mesures_finales.sh'
set -u
W=${OXIDE_BENCH:-$HOME/scratch/oxide-bench-jeux}
export OXIDE_DHCP_ATLAS=${OXIDE_DHCP_ATLAS:-$HOME/Exp/oxide/gyroxide/data/atlas_dhcp}
declare -A RETENU=([crl]="--variante h1.25" [macaque-onprc]="--passe 3" [macaque-rhesus]="--variante h1.25"
                   [furet-ohsu]="--variante h1.5 --passe 2" [babofet]="--passe 3" [dhcp-volumetrique]="--passe 3")
rc=0
for j in ${*:-${!RETENU[@]}}; do
    d=$j; [ "$j" = babofet ] && d=$(python3 tools/bench.py benchmarks/babofet.toml --nom)
    [ -d "$W/$d/bids" ] || { echo "== $j : absent de $W, sauté"; continue; }
    echo "== $(date -u +%FT%TZ) $j ${RETENU[$j]}"
    python3 tools/bench.py "benchmarks/$j.toml" ${RETENU[$j]} --etapes measure,report --envoi || rc=1
done
exit $rc
