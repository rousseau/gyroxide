# Benchmark de gyroxide sur plusieurs jeux (E130)

Demande de François (15 décembre 2026) : un benchmark rigoureux sur les atlas dHCP, CRL, macaque, furet et les données
Babofet, avec un cadre de traitement uniformisé. Décision (carte du 15 décembre) : **le cadre d'abord, validé sur dHCP**,
puis les jeux un par un (E131 CRL, E132 macaque, E133 furet, E134 Babofet), puis le rapport (E135).

## Principe

Un **manifeste TOML par jeu** (`benchmarks/<jeu>.toml`) décrit tout ce qui change d'un jeu à l'autre ; **une seule chaîne**,
`gyroxide bench <manifeste>` (script `tools/bench.py`), fait le reste, à l'identique pour tous :

```
fetch -> bids -> surfaces -> mesh -> simulate -> measure -> report
```

| étape | ce qu'elle fait | état (E130) |
|---|---|---|
| `plan` | affiche âges, temps normalisé, sources et commandes ; ne lit ni n'écrit rien | fait |
| `fetch` | `rclone copy` de la source Garage dans `<travail>/<jeu>/source` (ou copie locale du manifeste) ; `provenance.json` | fait |
| `bids` | volumes + labels -> BIDS ; labels du jeu -> BOUNTI-19 (`derivatives/medx-bounti/…_desc-bounti_dseg.nii.gz`) | fait (testé sans données) |
| `surfaces` | surfaces fournies : rien ; sinon `surfx run --bids` par âge (journal par âge) | fait (E131) |
| `mesh` | `gyroxide mesh` + `clean` à l'âge de départ (`maillage.depart`) | fait (E131) |
| `simulate` | commande `bin/lance` de la simulation (jamais exécutée par le benchmark) | commande affichée |
| `measure` | scorecard de `gyroxide eval` par âge ; ligne de référence ; comparaison à une référence ; `cible = "atlas_dhcp"` : surfaces du jeu contre l'atlas dHCP de la même semaine (grandeurs intrinsèques) | fait (dHCP, CRL) |
| `report` | `rapport.tsv` par jeu et âge ; `--envoi` : copie sur `garage:dev-oxide/bench/<jeu>/` | fait |

`surfaces` et `mesh` s'exécutent depuis E131 (surfx : `$SURFX`, PATH ou le clone de la suite ; gyroxide : `$GYROXIDE` ou
`target/release`). `simulate` ne fait qu'afficher sa commande. Une simulation est
un calcul long : elle passe par la file (`bin/lance`) et attend le message écrit de François.

```
gyroxide bench benchmarks/dhcp.toml                               # plan
gyroxide bench benchmarks/dhcp.toml --etapes fetch,measure,report # validation sur dHCP
gyroxide bench --verifier benchmarks/*.toml                       # manifestes cohérents
```

Dossier de travail : `--travail`, ou `$OXIDE_BENCH`, défaut `~/scratch/oxide-bench-jeux` (données hors Git, rapatriées
puis nettoyées, comme ailleurs dans oxide).

## Manifeste

```toml
[jeu]
nom = "macaque-onprc"       # identifiant (dossiers, Garage)
espece = "macaque rhésus"
description = "…"
statut = "brouillon"        # « valide » : complet et vérifié ; « brouillon » : labels ou référence à établir
licence = "…"

[temps]
unite = "JG"                # SG (semaines de gestation), JG (jours de gestation), JPN (jours postnatals)
ages = [85, 97, 110, 122, 135, 147, 155]
debut = 85                  # facultatifs : bornes du temps normalisé (défaut : premier et dernier âge)
fin = 155

[donnees]
source = "garage:atlas/animal/onprc-fetal-macaque-2.0"
local = "…"                 # facultatif : copie locale déjà présente (relative au dépôt, ou absolue)

[donnees.volumes]           # jeux à volumes ; {age} (et {participant}, {session}) remplacés
t2w = "Volumes/ONPRC_G{age}_Norm.nii.gz"
labels = "Segmentations/ONPRC_G{age}_NFseg.nii.gz"

[surfaces]
fournies = false            # true : surfaces de l'atlas utilisées telles quelles (dHCP)
correspondance = "sommets"  # même triangulation entre âges (mesures sommet à sommet)
cote = "L"
controle = "Surfaces/NF_G{age}.midctx.{cote}.surf.gii"  # surfaces de l'atlas pour contrôler celles de surfx

[labels]                    # label du jeu -> classe surfoxide (BOUNTI-19)
1 = "cortex"
2 = "substance_blanche"

[maillage]
nom = "w21_left_610k_s"     # maillage existant (data/meshes) ; sinon gyroxide mesh (+ switches TetGen)

[simulation]
commande = "…"              # commande de la simulation, lancée par bin/lance

[mesure]
ligne_reference = "persistence"   # âge précédent contre âge (atlas à correspondance de sommets)
reference = "reference/scorecard" # mesures attendues (dépôt), comparées à tolerance près
fichier = "persistence_sg{age}.json"
tolerance = 1e-6
```

**Temps.** t = (âge − début) / (fin − début), dans l'unité du jeu : aucune semaine humaine en dur. Pour dHCP (SG 21 à 36),
c'est t = (SG − 21) / 15, la normalisation de la chaîne et du mode trajectoire (vérifié par `tools/tests/test_bench.py`).

**Labels.** La cible est la segmentation d'entrée de `surfx run --bids`, BOUNTI-19 (table `bounti19` de surfoxide-mask). Les
classes : `fond`, `lcs`, `cortex`, `substance_blanche`, `ventricule_lateral`, `cavum`, `tronc`, `cervelet`, `vermis`,
`noyaux_gris`, `thalamus`, `troisieme_ventricule`, `quatrieme_ventricule`. Une classe latéralisée (LCS, cortex, substance
blanche, ventricule latéral, noyaux gris, thalamus) prend le côté de chaque voxel par rapport au plan médian (x RAS du centre
des voxels étiquetés), pour les atlas dont les labels ne distinguent pas les hémisphères. Une valeur entière (0 à 19) est un code
BOUNTI-19 donné tel quel, pour un atlas déjà latéralisé (CRL). Un label absent de la table va au fond.

**Provenance.** `provenance.json` : source, copie, date UTC, SHA-256 du manifeste et de chaque fichier d'entrée, commits de
gyroxide et de surfoxide. Envoyée sur Garage avec les mesures et le rapport.

**Codes de sujet.** Jamais dans ce dépôt : un jeu à sujets (Babofet) lit ses participants dans le `participants.tsv` du jeu.

## Jeux

| manifeste | jeu | unité, âges | source | statut |
|---|---|---|---|---|
| `dhcp.toml` | atlas de surfaces dHCP (242 sujets) | SG 21–36 | `garage:atlas/fetal/dhcp-fetal-surface/atlas` | valide |
| `crl.toml` | atlas CRL2025 v2.1, T2w + labels | SG 21–37 | `garage:fetal-crl2025/derivatives/crl2025-t2w-atlas` | valide (E131) |
| `macaque-onprc.toml` | macaque rhésus ONPRC 2.0 | JG 85–155 (7 âges) | `garage:atlas/animal/onprc-fetal-macaque-2.0` | brouillon (E132) |
| `furet-ohsu.toml` | furet OHSU | JPN 8–38 (6 âges) | `garage:atlas/animal/ohsu-ferret` | brouillon (E133) |
| `babofet.toml` | Babofet, babouin fœtal longitudinal | JG 92–155 (premier sujet) | `garage:animal-baboon-fetal` | brouillon (E134) |

## Validation sur dHCP (15 décembre 2026, PGX)

`gyroxide bench benchmarks/dhcp.toml --etapes fetch,measure,report` : 352 fichiers d'entrée hachés ; ligne de référence
« atlas SG w − 1 contre SG w » pour SG 22 à 36, **identique à `reference/scorecard/persistence_sg<w>.json`** (37 grandeurs par
semaine, écart relatif maximal 0) ; `rapport.tsv` de 15 lignes. Durée : 1 min 43 s.

## CRL (E131, 15 décembre 2026, PGX)

`gyroxide bench benchmarks/crl.toml --etapes fetch,bids,surfaces,mesh,measure,report` : 67 fichiers (32 Mo) ; segmentation des
tissus (latéralisée, 0,8 mm) -> BOUNTI-19, codes donnés tels quels ; `surfx run` hémisphère gauche sur les 17 semaines : **toutes
de genre 0, contrat respecté** (4 s à SG 21, 133 s à SG 37 ; épaisseur moyenne 1,6 à 1,8 mm) ; maillage de départ SG 21 : 29 679
nœuds, 126 457 tétraèdres, dièdres 2,2–169°, aucun tétraèdre plat (`clean` sans effet).

Surfaces piales CRL contre l'atlas dHCP de la même semaine (rapports CRL / dHCP, grandeurs intrinsèques) :

| SG | 21 | 24 | 27 | 30 | 33 | 36 |
|---|---|---|---|---|---|---|
| aire | 0,94 | 1,23 | 1,30 | 1,32 | 1,53 | 1,89 |
| indice de gyrification | 1,11 | 1,12 | 1,16 | 1,20 | 1,32 | 1,55 |
| profondeur des plis | 1,67 | 1,42 | 1,14 | 0,85 | 0,71 | 0,71 |

L'écart croît avec l'âge : la surface CRL est plus grande et plus plissée que l'atlas dHCP au-delà de SG 24, avec des plis moins
profonds après SG 29. Deux atlas de populations, de reconstructions et de moyennages différents (l'atlas de surfaces dHCP est une
moyenne de surfaces, qui lisse les plis fins ; le CRL est une moyenne d'images segmentée). Ce n'est donc pas une erreur de la
chaîne, mais une limite de toute comparaison entre atlas : le benchmark mesurera chaque simulation contre **son** atlas.

Simulation (non lancée, calcul long) : `[simulation] commande` du manifeste, par `bin/lance` (voir `--etapes simulate`).

## Reste à faire

- Mesures Toro (courbure moyenne H, gaussienne K, seconde direction principale ; E126/E127, autre fil) : à brancher dans
  `measure` quand elles seront dans `gyroxide eval`.
- Mesure d'une simulation (et non plus de la seule ligne de référence) à chaque âge du jeu : la scorecard sait déjà évaluer un run
  contre l'atlas dHCP ; à généraliser à une cible quelconque (surfaces du jeu, en mm, avec ou sans correspondance de sommets).
- Triangulation commune entre âges pour les jeux sans correspondance (macaque : sphères ico5/ico6 et aMSM d'ONPRC).
