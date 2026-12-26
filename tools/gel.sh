#!/usr/bin/env bash
# E145 : gel du benchmark. Copie dans garage:bench-gyroxide/gels/<date>/ ce qui permet de refaire le rapport sans recalculer :
# manifestes, lois retenues (profil retenu de chaque jeu, toutes passes), tables de mesures à préfixe, qc, tableaux E147,
# sorties de tools/rapport_e135.py, et une provenance (commit de gyroxide, SHA-256 du binaire et de chaque fichier gelé).
# Aucune donnée individuelle dHCP : ni images, ni surfaces, ni dossiers de la cohorte ; seulement les tables anonymisées du
# rapport. Un fichier dont le chemin porte un identifiant de sujet fait échouer le gel.
#
#   tools/gel.sh [--a-sec] [--date 2027-01-16] [--racine <dossier>]... [--rapport <dossier>] [--binaire <gyroxide>]
#
# --a-sec : liste ce qui serait copié (source -> destination) et n'écrit rien, ni en local ni sur Garage.
# Racines par défaut : ~/scratch/e135-entrees puis ~/scratch/oxide-bench-jeux (le premier fichier trouvé l'emporte).
set -euo pipefail
depot=$(cd "$(dirname "$0")/.." && pwd)
date_gel=2027-01-16
a_sec=0
racines=()
rapport=~/scratch/rapports/e135
binaire=$depot/target/release/gyroxide
while [ $# -gt 0 ]; do
    case $1 in
        --a-sec) a_sec=1 ;;
        --date) date_gel=$2; shift ;;
        --racine) racines+=("$2"); shift ;;
        --rapport) rapport=$2; shift ;;
        --binaire) binaire=$2; shift ;;
        *) echo "argument inconnu : $1" >&2; exit 2 ;;
    esac
    shift
done
[ ${#racines[@]} -gt 0 ] || racines=(~/scratch/e135-entrees ~/scratch/oxide-bench-jeux)
dest=garage:bench-gyroxide/gels/$date_gel

liste=$(mktemp)
trap 'rm -f "$liste"' EXIT
# liste « source<TAB>chemin dans le gel », choisie par rapport_e135 (mêmes profils retenus, mêmes racines)
python3 - "$depot" "$rapport" "${racines[@]}" >"$liste" <<'EOF'
import re, sys
from pathlib import Path
depot, rapport, racines = Path(sys.argv[1]), Path(sys.argv[2]).expanduser(), sys.argv[3:]
sys.path.insert(0, str(depot / "tools"))
import rapport_e135 as r
rac = r.Racines(racines)
vus = {}
def ajoute(src, cible):
    if src is not None and cible not in vus:
        vus[cible] = src
for m in sorted((depot / "benchmarks").glob("*.toml")):
    ajoute(m, f"manifestes/{m.name}")
for jeu, pres in r.RETENUS.items():
    pres = list(pres) + [f"simulation-{v}" for v in r.EPAISSEURS.get(jeu, [])]
    for pre in pres:
        for motif in (f"{pre}.toml", f"{pre}_p*.toml", f"{pre}_p*.tsv"):
            for n in rac.noms(jeu, motif):
                if re.fullmatch(re.escape(pre) + r"(_p\d+)?\.(toml|tsv)", n):
                    ajoute(rac.fichier(jeu, n), f"jeux/{jeu}/{n}")
        ajoute(rac.fichier(jeu, r.temoin(pre)), f"jeux/{jeu}/{r.temoin(pre)}")
    for n in rac.noms(jeu, "champ_image-*-composes.tsv"):
        ajoute(rac.fichier(jeu, n), f"jeux/{jeu}/{n}")
    for n in ("qc/qc.tsv", "provenance.json"):
        ajoute(rac.fichier(jeu, n), f"jeux/{jeu}/{n}")
if rapport.is_dir():
    for p in sorted(rapport.iterdir()):
        if p.is_file():
            ajoute(p, f"rapport-e135/{p.name}")
for cible, src in vus.items():
    print(f"{src}\t{cible}")
EOF

# garde-fou : aucun identifiant de sujet dans les chemins gelés (dHCP CCxxxxx, sub-<code> de cohorte), ni dans le rapport
if cut -f2 "$liste" | grep -Eq 'CC[0-9]{5}|cohorte-e140-|sub-[0-9A-Za-z]{4,}'; then
    echo "gel refusé : identifiant de sujet dans un chemin" >&2
    exit 1
fi
if cut -f1 "$liste" | grep '/rapport' | xargs -r grep -lE 'CC[0-9]{5}' 2>/dev/null | grep -q .; then
    echo "gel refusé : identifiant dHCP dans le rapport" >&2
    exit 1
fi

commit=$(git -C "$depot" rev-parse HEAD)
sale=$(git -C "$depot" status --porcelain --untracked-files=no | wc -l)
n=$(wc -l <"$liste")
if [ $a_sec = 1 ]; then
    echo "# essai à sec : $n fichiers vers $dest (rien n'est copié)"
    echo "# provenance.txt : gyroxide $commit$( [ "$sale" = 0 ] || echo " (+ $sale fichiers modifiés)"), binaire $binaire"
    awk -F'\t' '{print $2 "\t<- " $1}' "$liste"
    cut -f2 "$liste" | cut -d/ -f1-2 | sort | uniq -c | sed 's/^/# /'
    exit 0
fi

[ "$sale" = 0 ] || { echo "gel refusé : $depot a des modifications non committées" >&2; exit 1; }
[ -x "$binaire" ] || { echo "binaire absent : $binaire (cargo build --release)" >&2; exit 1; }
travail=$(mktemp -d)
trap 'rm -f "$liste"; rm -rf "$travail"' EXIT
while IFS=$'\t' read -r src cible; do
    mkdir -p "$travail/$(dirname "$cible")"
    cp -p "$src" "$travail/$cible"
done <"$liste"
{
    echo "gel $date_gel, fait le $(date -u +%FT%TZ) sur $(hostname)"
    echo "gyroxide $commit ($(git -C "$depot" rev-parse --abbrev-ref HEAD))"
    echo "binaire $(sha256sum "$binaire" | cut -d' ' -f1)  $(basename "$binaire") ($("$binaire" --version 2>/dev/null || echo 'version inconnue'))"
    echo "racines : ${racines[*]}"
    echo
    (cd "$travail" && find . -type f ! -name provenance.txt | sort | xargs sha256sum)
} >"$travail/provenance.txt"
rclone copy "$travail" "$dest"
echo "gel : $n fichiers et provenance.txt dans $dest"
