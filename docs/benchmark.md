# Benchmark de gyroxide sur plusieurs jeux (E130)

Demande de François (15 décembre 2026) : un benchmark rigoureux sur les atlas dHCP, CRL, macaque, furet et les données
Babofet, avec un cadre de traitement uniformisé. Décision (carte du 15 décembre) : **le cadre d'abord, validé sur dHCP**,
puis les jeux un par un (E131 CRL, E132 macaque, E133 furet, E134 Babofet), puis le rapport (E135).

## Principe

Un **manifeste TOML par jeu** (`benchmarks/<jeu>.toml`) décrit tout ce qui change d'un jeu à l'autre ; **une seule chaîne**,
`gyroxide bench <manifeste>` (script `tools/bench.py`), fait le reste, à l'identique pour tous :

```
fetch -> bids -> surfaces -> mesh -> simulate -> measure -> qc -> report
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
| `qc` | bilan qualité : `qc/qc.tsv` (un verdict OK, ALERTE ou ECHEC par contrôle), `qc/resume.tsv`, `qc/planche.png` | fait (E142) |
| `report` | `rapport.tsv` par jeu et âge (colonne `qc`), résumé du bilan qualité ; `--envoi` : copie sur `garage:dev-oxide/bench/<jeu>/`, sans la source ni les images T2w (elles restent dans le bucket du jeu ; la segmentation part, `qc` la relit) | fait |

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
| `macaque-onprc.toml` | macaque rhésus ONPRC 2.0 | JG 85–155 (7 âges) | `garage:atlas/animal/onprc-fetal-macaque-2.0` | valide (E132) |
| `macaque-rhesus.toml` | macaque rhésus fœtal (rhesus-fetal), T2w + labels 2019 | JG 85, 110, 135 | `garage:atlas/animal/rhesus-fetal` | valide (E132) |
| `furet-ohsu.toml` | furet OHSU | JPN 8–38 (6 âges) | `garage:atlas/animal/ohsu-ferret` | valide (E133) |
| `babofet.toml` | Babofet, babouin fœtal longitudinal | JG 92–155 (premier sujet) | `garage:animal-baboon-fetal` | valide (E134) |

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

## Macaque ONPRC 2.0 (E132, 15 décembre 2026, PGX)

- **Labels.** Les segmentations `ONPRC_G*_NFseg` sont livrées sans table. Elles ont exactement les codes de l'atlas
  `rhesus-fetal` du même groupe (tables ITK-SNAP `Template_G85_T2W_Labels.txt`, `Template_G135_T2W_Label.txt`) : 1 LCS,
  2 plaque corticale, 3 sous-plaque / substance blanche, 4 ventricule, 5 matrice germinale, 6 thalamus, 7 cervelet, 8 tronc,
  9 corps calleux, 10 striatum jusqu'à G97, puis 101 à 107 (putamen, caudé, hippocampe, pallidum, ?, amygdale, hypothalamus) ;
  le 105, absent des deux tables, est traité comme un noyau profond. Labels non latéralisés : côté par le plan médian. Table
  reprise par hypothèse, appuyée par la cohérence des codes entre âges, des intensités T2 (le 1 est le plus clair) et par le
  contrôle ci-dessous ; à confirmer avec la publication ou les données de Florian (`labels_metadata.json`).
- **Résolution relative.** Voxels de 0,5 mm (0,8 mm pour CRL) : arêtes de 0,35 mm (`options_surfx = ["--edge", "0.35"]`) ; aux
  0,5 mm par défaut, la piale de G85 ne pouvait pas être décalée sans intersection (59 sommets).
- **Surfaces.** 7 âges, hémisphère gauche : toutes de genre 0, contrat respecté ; épaisseur moyenne 1,3 à 1,5 mm ; blanche de
  10 415 sommets (G85) à 74 004 (G155). Maillage de départ G85 : 16 931 nœuds, 72 178 tétraèdres.
- **Contrôle contre les surfaces mi-corticales ONPRC** (`tools/surface_controle.py` : mi-épaisseur surfx, recalage rigide par
  ICP initialisé par les axes principaux, en essayant les 8 sens d'axes, car le repère des surfaces livrées n'est pas celui des
  volumes ; `controle.tsv`) :

| JG | 85 | 97 | 110 | 122 | 135 | 147 | 155 |
|---|---|---|---|---|---|---|---|
| distance médiane (mm) | 0,32 | 0,28 | 0,32 | 0,29 | 0,31 | 0,33 | 0,32 |
| distance rms (mm) | 0,70 | 0,55 | 0,69 | 0,36 | 0,75 | 0,81 | 0,82 |
| aire surfx / ONPRC | 1,15 | 1,17 | 1,19 | 1,20 | 1,24 | 1,30 | 1,28 |

  Écart médian d'environ 0,3 mm (moins d'un voxel de 0,5 mm) à tous les âges : les surfaces surfx sont bien celles de l'atlas,
  ce qui appuie aussi la table de labels reprise de rhesus-fetal. L'aire surfx est plus grande de 15 à 30 % : surfaces moins
  lissées et maillage plus fin (arêtes de 0,35 mm, 1,5 fois plus de sommets) que celles d'ONPRC. Un premier ICP, départ centré
  sans axes principaux, restait dans des minima locaux (médianes de 0,9 à 1,7 mm) : d'où l'initialisation par les axes.
- Simulation : `1215-111252-gyroxide-bench-macaque` dans la file de la PGX (15 décembre).
- **rhesus-fetal** (`macaque-rhesus.toml`, mêmes codes et tables fournies, voxels de 0,5 mm, mêmes réglages) : G85, G110, G135 de
  genre 0, contrat respecté ; aire de la surface blanche 1 165, 2 985 et 6 499 mm², contre 1 151, 3 106 et 6 640 mm² pour ONPRC
  aux mêmes âges (écarts de 1 à 4 %) : deux atlas du même groupe, cohérents. Maillage G85 : 17 185 nœuds.

## Furet OHSU (E133, 15 décembre 2026, PGX)

- **Labels.** Table `Template_Labels.txt` (ITK-SNAP, 19 codes, 15 présents) : 1 plaque corticale -> cortex ; 2 « subplate », qui
  couvre toute la substance blanche sous la plaque -> substance blanche ; ventricules, cervelet, tronc, thalamus ; noyaux (caudé,
  putamen, claustrum, pallidum, hypothalamus, VP/Acb, noyau sous-thalamique) -> noyaux gris ; hippocampe, amygdale, septum,
  matrice germinale (P8) -> substance blanche. Pas de label de LCS ; labels non latéralisés (plan médian).
- **Résolution relative.** Voxels de 0,25 mm : arêtes surfx de 0,18 mm (environ 0,7 voxel, comme 0,35 mm à 0,5 mm pour le macaque).
- **Surfaces.** 6 âges, hémisphère gauche : toutes de genre 0, contrat respecté. Maillage de départ P8 : 12 265 nœuds,
  53 536 tétraèdres.

| JPN | 8 | 14 | 20 | 26 | 32 | 38 |
|---|---|---|---|---|---|---|
| aire piale (mm²) | 356 | 657 | 1 155 | 1 724 | 2 086 | 2 221 |
| indice de gyrification (aire / enveloppe convexe) | 1,24 | 1,46 | 1,73 | 1,94 | 2,01 | 2,06 |
| épaisseur moyenne (mm) | 0,62 | 0,68 | 0,80 | 1,01 | 1,21 | 1,14 |

  Le plissement du furet se fait entre P8 et P26 (indice de 1,24 à 1,94), puis ralentit : c'est le calendrier connu de l'espèce.

## Simulations complètes (15 décembre 2026)

Les benchs du 15 décembre (`bench-crl`, `bench-macaque`, 20 000 pas comme `bench/chaine.sh`) n'atteignaient que t = 0,05 à 0,065 :
ils mesurent le coût, pas le développement. Pour l'article, chaque jeu simule jusqu'à t = 1, le dernier âge de son atlas :

- **Temps.** t = (âge − début) / (fin − début) dans l'unité du jeu, comme partout dans le benchmark.
- **Loi de croissance propre au jeu** (`simulation.temps = "aire_atlas"`, `loi_aire_atlas` de `tools/bench.py`) : loi tabulée
  de gyroxide, un nœud par âge de l'atlas ; l'expansion tangentielle a(t) vérifie (1 + a)² = A(âge) / A(âge₀), A l'aire piale de
  l'atlas (surfx, même hémisphère) : la croissance tangentielle de la couche corticale étire chaque direction du plan de 1 + a,
  l'aire de (1 + a)². Épaisseur H(t) de la couche qui croît : celle de tallinen2016 (0,084 − 0,042 t, unités normalisées) ; le
  reste de tallinen2016 est inchangé (matériau, dynamique, contact). Le fichier `simulation.toml` est écrit par l'étape
  `simulate` ; dHCP garde tallinen2016 et la chaîne adjointe.
  - CRL (SG 21 → 37) : a(1) = 1,65 ; macaque ONPRC (G85 → G155) : a(1) = 1,61 ; furet (P8 → P38) : a(1) = 1,50 (tallinen2016 :
    1,85).
- **Mesure** (`simulation.label`, `mesure_simulation`) : à chaque âge de l'atlas, la sortie de la simulation au temps le plus
  proche, contre la surface piale de l'atlas, en grandeurs intrinsèques (aire, indice de gyrification, volume de l'enveloppe) :
  `simulation.tsv`. La triangulation n'étant pas commune, pas de mesure sommet à sommet.
- **Coût** (essais de 2 000 pas, PGX, en parallèle d'E125) : CRL 51 ms/pas et 392 000 pas jusqu'à t = 1 (≈ 5,6 h) ; macaque
  41 ms/pas et 308 000 pas (≈ 3,5 h) ; furet 39 ms/pas et 238 000 pas (≈ 2,6 h). Le contact coûtera plus une fois plissé.

## dHCP volumétrique et rhesus-fetal (16 décembre 2026)

- `dhcp-volumetrique.toml` : l'atlas volumétrique dHCP (T2w, tissus dhcp-19 = codes BOUNTI-19) passe par la même chaîne que les
  autres jeux, référence humaine du benchmark. **Piège** : les 16 semaines sont dans un espace commun mis à l'échelle (environ
  300 mL chacune) ; `donnees.volumes.echelle_mirtk` lit l'échelle de chaque semaine dans les affines MIRTK fournies
  (`transformations/affine-<w>.dof`, sx, sy, sz en %) et ramène les volumes à leur taille native (68 mL à SG 21, 364 mL à SG 36).
  Arêtes surfx de 0,3 mm ; 16 semaines ; maillage SG 21 : 84 331 nœuds ; loi a(1) = 1,58 ; 12,4 ms/pas, environ 645 000 pas.
- `macaque-rhesus.toml` : simulation complète ajoutée (loi a(1) = 1,31 entre G85 et G135).

## Calage de la loi de croissance (décision de François du 16 décembre)

Les simulations complètes du 15 décembre suivaient l'indice de gyrification de l'atlas à 5–15 % près, mais leur aire n'atteignait
que la moitié de celle de l'atlas au dernier âge : la croissance est limitée à la couche corticale et le cœur la retient, si bien
que (1 + a)² = A(âge) / A(âge₀) sous-estime l'étirement nécessaire. Choix : **caler a(t) sur l'aire obtenue**, le modèle restant
celui de Tallinen.

- `--etapes caler --passe n` : à chaque nœud k (un âge), 1 + a_k ← (1 + a_k) · sqrt(A_atlas / A_sim), A_sim mesurée à la passe n
  (`simulation_p<n>.tsv`) ; la loi de la passe est gardée (`simulation_p<n>.toml`) ; sous 5 % d'écart d'aire à chaque âge, la loi
  n'est plus changée et `cale.ok` est écrit. Il faut une mesure à chaque âge du jeu (à partir du maillage de départ) : s'il en
  manque une, la loi reste inchangée, `cale.ok` est retiré et l'étape échoue.
- `--etapes executer --passe n` : la simulation de la passe ici même (run `<label>` à la passe 1, `<label>p<n>` ensuite).
- `tools/bench_calage.sh <manifeste> [N]` enchaîne les passes (simulation, mesure, calage, envoi sur Garage) jusqu'au calage ou à
  N passes, et ne rend 0 que si la loi est calée (6 après N passes sans atteindre 5 %) ; une passe déjà faite n'est pas refaite (la passe 1 du CRL, du macaque et du furet est celle du 15 décembre).
- L'indice de gyrification reste dans `simulation_p<n>.tsv` pour voir l'effet du calage sur le plissement.

## Babofet (E134, 16 décembre 2026)

Jeu à sujets : `donnees.participants` (participants.tsv du jeu) et `donnees.seances` (sub-<id>_sessions.tsv : âges et séances) ;
`--participant <id>` (défaut : le premier) ; le jeu devient `babofet-<id>` (dossiers locaux et Garage, privés). Aucun code de
sujet dans ce dépôt. Segmentations longiseg (1 LCS, 2 substance blanche, 3 substance grise, 4 ventricule ; non latéralisées) et
volumes NiftyMIC, même grille de 0,5 mm ; arêtes surfx de 0,35 mm. Premier sujet : 9 séances (JG 92 à 155), toutes de genre 0,
contrat respecté ; maillage JG 92 : 31 263 nœuds ; loi a(1) = 1,27. Limite : les volumes sont dans la grille de l'atlas
rhesus-fetal (168 × 206 × 128) ; s'ils y ont été mis à l'échelle, les aires ne sont pas natives (à vérifier avec l'auteur des
dérivées).

## Sur-plissement après calage, variantes de l'épaisseur (16 décembre)

Furet calé en 3 passes (aire à moins de 3 % de l'atlas à chaque âge) : l'indice de gyrification dépasse celui de l'atlas de 10 à
27 % à partir de P20. Une même loi a(t) ne suit pas à la fois l'aire et le plissement. Essai : `--variante h<f>` (et
`tools/bench_variante.sh`) multiplie l'épaisseur H(t) de la couche qui croît de la loi calée par f (couche plus épaisse, longueur
d'onde des plis plus grande, moins de plis) ; run `<label>h<f>`, mesure dans `simulation-h<f>.tsv`.

### Résultats (nuit du 16 au 17 décembre)

Rapports simulation / atlas à l'âge intermédiaire et au dernier âge ; « calé » : loi calée sur l'aire (3 passes, écart < 3 %) ;
« H ×f » : la même loi, épaisseur de la couche qui croît multipliée par f (non recalée : l'aire dépasse de 3 à 17 %).

| jeu | loi | aire (mi / fin) | indice de gyrification (mi / fin) | écart max de l'indice |
|---|---|---|---|---|
| CRL (SG 29 / 37) | calé | 0,99 / 0,98 | 1,20 / 1,09 | 20 % |
| | H ×1,5 | 1,04 / 1,08 | 1,08 / 0,82 | 18 % |
| | H ×2 | 1,07 / 1,12 | 1,01 / 0,73 | 27 % |
| macaque ONPRC (G122 / G155) | calé | 0,99 / 0,99 | 1,02 / 0,99 | 9 % |
| | H ×1,25 | 1,03 / 1,04 | 0,96 / 0,88 | 14 % |
| | H ×1,5 | 1,07 / 1,09 | 0,92 / 0,81 | 20 % |
| rhesus-fetal (G110 / G135) | calé | 0,99 / 0,98 | 1,10 / 1,16 | 16 % |
| | H ×1,25 | 1,03 / 1,03 | 1,05 / 1,02 | **5 %** |
| | H ×1,5 | 1,06 / 1,08 | 1,01 / 0,95 | 5 % |
| furet (P26 / P38) | calé | 0,97 / 0,97 | 1,17 / 1,27 | 27 % |
| | H ×1,25 | 1,01 / 1,03 | 1,05 / 1,14 | 14 % |
| | H ×1,5 | 1,02 / 1,05 | 0,96 / 1,01 | **4 %** |
| | H ×2 | 1,04 / 1,08 | 0,86 / 0,84 | 16 % |
| Babofet (JG 120 / 155) | calé | 0,99 / 0,98 | 1,02 / 0,98 | **3 %** |
| | H ×1,25 | 1,03 / 1,05 | 0,99 / 0,92 | 9 % |

Meilleure épaisseur : ×1 pour le macaque ONPRC et Babofet (ils suivent déjà l'atlas une fois l'aire calée), ×1,25 pour rhesus-fetal,
×1,5 pour le furet ; pour le CRL, entre ×1 et ×1,5 (×1,25 à essayer). Une couche plus épaisse augmente aussi l'aire finale :
l'épaisseur retenue doit être recalée (`tools/bench_calage.sh <manifeste> 3 h<f>`, calage de la loi de la variante).

## Bilan qualité (E142)

`gyroxide bench <manifeste> --etapes qc` (`tools/bench_qc.py`) relit les sorties déjà écrites du jeu, sans rien recalculer de
long, et écrit `<travail>/<jeu>/qc/qc.tsv`, une ligne par contrôle :

| colonne | contenu |
|---|---|
| `jeu`, `age` | âge vide : contrôle global au jeu (maillage de départ, calage, simulation) |
| `etape` | `segmentation`, `surfaces`, `maillage`, `calage`, `simulation` |
| `critere` | nom du contrôle ; entre crochets, la variante, la résolution ou le run concernés (`ecart_aire[r02]`, `etat[completp2]`) |
| `valeur`, `seuil` | la grandeur lue et ce qui est attendu |
| `verdict` | `OK`, `ALERTE` (à regarder) ou `ECHEC` (sortie invalide) |
| `source` | fichier lu, relatif au dossier du jeu (ou chemin absolu d'un journal de calcul) |

Contrôles et seuils :

| étape | contrôle | ALERTE | ECHEC |
|---|---|---|---|
| segmentation | labels BOUNTI-19 attendus d'après la table `[labels]` du manifeste, présents à chaque âge | label absent ou inattendu | cortex ou substance blanche absents |
| | volume de chaque label (mL) ; volume cortex + substance blanche | baisse de plus de 1 % d'un âge au suivant | |
| | contrôle de segmentation de surfx (`segmentation.suspect` du rapport ; valeur : part du contact cortex / fond) | suspect | |
| surfaces | surfoxide-check (rapport de surfx) sur la piale et la blanche : fermée, 2-variété, une composante, genre 0, sans auto-intersection | face dégénérée | l'un des autres |
| | paire (check_pair) : blanche dans la piale, sans intersection, distance minimale ≥ épaisseur minimale de surfx | distance minimale | blanche hors de la piale, intersection |
| | distance moyenne à la segmentation (`desc-surfqc.tsv`) ; écart médian à la surface livrée (`controle.tsv`) | au-delà d'un voxel | |
| | surfaces fournies (dHCP) : topologie recomptée (auto-intersections non vérifiées : ALERTE) | | |
| maillage | `<maillage>_qualite.json` du maillage de départ (et de chaque `res-<e>`), écrit par `--etapes mesh` ou à défaut par le QC (`tools/mesh_quality.py --json`) : tétraèdres retournés, volume minimal | | retourné, volume ≤ 0 |
| | part des dièdres < 5° et < 10°, rayon circonscrit / arête la plus courte (99e centile), tétraèdres plats (hauteur < 5 % de la plus longue arête), tétraèdres dans l'épaisseur du cortex (épaisseur moyenne de surfx / arête équivalente, médiane) | > 1 %, > 5 %, > 2, > 0,1 %, < 2 | |
| calage | par loi (`simulation`, `simulation-<variante>`) : écart d'aire atlas / simulation à chaque âge, dernière passe ; `cale.ok` ; nombre de passes | écart ≥ 5 % ; pas de `cale.ok` | écart ≥ 20 % après au moins 2 passes |
| simulation | par run `run-<simulation.label>*` : `status.json` « done », valeurs NaN ou infinies dans `sequence.tsv`, temps final, dernière sortie présente | en cours ; t final < 0,999 ; diagnostics non journalisés | autre état ; NaN ; sortie absente |
| | éléments retournés et énergies à la dernière ligne du tableau de `gyroxide run` (`run.log` du run, sinon `journaux/run-<label>.log`, écrit désormais par `--etapes executer`, sinon le journal du calcul de `bin/lance`, `$OXIDE_CALCULS`, défaut `~/calculs`) | | éléments retournés > 0 |

`qc/resume.tsv` compte les verdicts par étape ; `qc/planche.png` montre, par âge, une coupe coronale et axiale de la
segmentation et la piale vue de côté (couleur : profondeur sulcale de surfx), titre coloré par le pire verdict de l'âge
(`--sans-planche` pour s'en passer). `report` ajoute à `rapport.tsv` la colonne `qc` (pire verdict de l'âge, ou des contrôles
globaux s'ils sont pires), imprime le résumé et chaque ECHEC. `tools/bench_calage.sh` enchaîne `measure,caler,qc,report` à
chaque passe ; une erreur du bilan n'arrête pas la chaîne. Résumé d'un qc.tsv existant : `python3 tools/bench_qc.py <qc.tsv>`.

Essai en lecture (21 décembre 2026, PGX, copies dans /tmp des sorties de `~/scratch/oxide-bench-jeux`) :

| jeu | contrôles | OK | ALERTE | ECHEC | ce que montrent les ECHEC et ALERTE |
|---|---|---|---|---|---|
| macaque ONPRC | 352 | 334 | 16 | 2 | éléments retournés en fin de run : 122 (`completr02tr`, arêtes de 0,2 mm), 4 (`completr03`) ; calage non atteint pour r025 et r03 (une passe) ; tétraèdres plats (res-0.2), 2,0 tétraèdres dans l'épaisseur (res-0.45) ; diagnostics du run `complet` du 15 décembre non retrouvés |
| CRL | 889 | 875 | 1 | 13 | segmentation, surfaces, maillage et calage OK ; 20 à 145 éléments retournés à t ≈ 1 dans tous les runs dont le journal est retrouvé (dont 145 pour `completh175a10r035p2`, la loi calée à 0,35 mm) |

## Mesures de plissement uniformes (E143)

Une seule fonction de mesure (`tools/plissement.py`, `mesures`) pour les surfaces piales de l'atlas et pour les surfaces
simulées, sans correspondance de sommets : l'étape `measure` écrit `mesures/plissement.tsv`, une ligne par (jeu, âge, t,
source `atlas` | `simulation`, variante = label du run) ; les lignes de l'atlas déjà mesurées sont reprises, celles de la
variante courante remplacées. `report` en tire `rapport_plissement.tsv` (simulation / atlas à chaque âge). `tools/fold_metrics.py`
(runs de l'atlas dHCP à correspondance de sommets : placement des plis, épaisseur sommet à sommet) reste tel quel ; le
benchmark n'utilise que `plissement.py`.

**Rééchantillonnage commun.** Arête cible c = 0,02 · V^(1/3) (V : volume enfermé par la surface), la même règle des deux côtés :
remaillage isotrope de surfoxide (`gyroxide remesh`, qui appelle `surfoxide-remesh::remesh` : coupure, fusion, bascule,
relaxation tangentielle, projection sur la surface d'origine ; surfoxide épinglé sur main à 171722e, correctif de sa boucle sans fin,
rousseau/surfoxide#13). L'arête médiane finale est voisine de c (colonne `arete_mediane_mm`), que la surface fournie soit plus
fine ou plus grossière ; colonne `reechantillonnage` = `remesh`. Sans binaire gyroxide compilé, repli sur la subdivision de
Loop (`loop` : affine seulement, par pas de 2, et K dépend alors de la densité d'entrée).

La cible doit rester au-dessus de l'arête des surfaces comparées (colonne `arete_entree_mm`) : plus fine, le remaillage
reproduit les facettes de l'entrée (projection sur une surface linéaire par morceaux) et l'écart-type de K en redépend. D'où
0,02 plutôt que 0,01 : les piales de l'atlas ont des arêtes de 0,59 mm, et c vaut 0,56 mm à SG 21 (CRL), 1,04 mm à SG 37.
Contrôle sur CRL SG 21, piale de l'atlas (0,59 mm) contre piale à 0,35 mm (0,41 mm), presque identiques :

| rééchantillonnage | écart-type de K (atlas / 0,35 mm, mm⁻²) | écart-type de H (mm⁻¹) |
|---|---|---|
| Loop, c = 0,01 · V^(1/3) (E143 initial) | 1,46 / 2,55 (+75 %) | 0,65 / 0,90 |
| remesh, c = 0,29 mm (0,01 · V^(1/3)) | 1,58 / 1,94 (+23 %) | 0,83 / 0,88 |
| remesh, c = 0,58 mm (0,02 · V^(1/3)) | 0,60 / 0,62 (+3 %) | 0,53 / 0,55 |

| colonne | mesure |
|---|---|
| `aire_mm2`, `volume_mm3`, `gi`, `indice_av` | aire, volume enfermé, GI = aire / aire de l'enveloppe convexe, A / V^(2/3) : sur la surface d'origine (exacts ; le rééchantillonnage lisse à l'échelle de l'arête) |
| `rapport_aire_a0` | A / A du premier âge de la même source et variante |
| `prof_p95_p5_mm`, `part_aire_sillon` | profondeur DPF* de `surfx depth` (même algorithme pour l'atlas et la simulation), en mm : −DPF* · L, L = V_enveloppe^(1/3), positive dans les sillons ; p95 − p5 ; part de l'aire en sillon (profondeur > 0). Vides sans surfx |
| `bande_1_2` … `bande_8_16` | puissance de la courbure moyenne par bandes de 1–2, 2–4, 4–8, 8–16 mm (filtre de chaleur, `fold_standard.py`) |
| `arete_entree_mm`, `arete_cible_mm`, `arete_mediane_mm`, `reechantillonnage`, `sommets` | arête médiane de la surface fournie, cible c, arête médiane et nombre de sommets après rééchantillonnage, méthode (`remesh` ou `loop`) |
| `H_*`, `K_*` | courbures moyenne (laplacien cotangent, > 0 sur les crêtes) et gaussienne (défaut angulaire), à la façon de Toro : moyenne, écart-type, 5e, 50e, 95e centiles pondérés par l'aire (mm⁻¹, mm⁻²) |
| `epaisseur_moy_mm`, `epaisseur_surfx_mm` | épaisseur corticale, la même mesure pour l'atlas et la simulation (E144, ci-dessous) ; pour l'atlas, en plus, l'épaisseur de surfx par correspondance blanche → piale (masque du cortex) |

Tests (`tools/tests/test_plissement.py`) : sphère (GI = 1, A / V^(2/3) = (36π)^(1/3), H = 1/R, K = 1/R², bandes nulles),
changement d'échelle, ellipsoïde (Gauss-Bonnet : ∫K dA = 4π), sphère plissée (GI, écart-type de H, selles K < 0, bandes),
subdivision de Loop (Euler), remaillage (arête voisine de la cible, Euler ; sphère plissée donnée à 0,4 et 0,2 mm : écarts-types
de H et de K à 10 % près, contre un facteur 2 avec Loop ; sauté sans binaire gyroxide), tableau et rapport sur un petit jeu.
Coût : quelques secondes par surface (remaillage 1 à 10 s, filtre de chaleur sur 20 000 à 50 000 sommets).

Essai en lecture sur une copie d'ONPRC (run `complet`, première passe, loi non calée : l'aire finale n'est que la moitié de
celle de l'atlas), rapports simulation / atlas (remaillage, c = 0,02 · V^(1/3)) :

| JG | 85 | 97 | 110 | 122 | 135 | 147 | 155 |
|---|---|---|---|---|---|---|---|
| aire | 1 | 0,77 | 0,66 | 0,60 | 0,56 | 0,52 | 0,51 |
| GI | 1 | 0,97 | 0,95 | 0,88 | 0,85 | 0,82 | 0,85 |
| A / V^(2/3) | 1 | 0,97 | 0,96 | 0,94 | 0,94 | 0,92 | 0,96 |
| profondeur p95 − p5 (DPF*) | 1 | 0,83 | 0,79 | 0,79 | 0,76 | 0,79 | 0,79 |
| bande 1–2 mm | 0,93 | 0,99 | 1,47 | 1,82 | 2,07 | 2,29 | 2,70 |
| bande 8–16 mm | 1,07 | 0,74 | 0,42 | 0,81 | 0,45 | 0,26 | 0,27 |
| écart-type de H | 0,99 | 1,11 | 1,28 | 1,30 | 1,33 | 1,25 | 1,36 |
| écart-type de K | 0,95 | 1,15 | 1,60 | 1,52 | 1,59 | 1,45 | 1,57 |

Le cerveau simulé est trop petit et trop peu plissé aux grandes échelles, mais trop riche en plis fins (bande 1–2 mm jusqu'à
2,7 fois celle de l'atlas, courbures plus dispersées) : ce que l'aire et le GI seuls ne montrent pas. À JG 85, simulation et
atlas sont la même surface (état initial) : l'écart à 1 (5 à 7 % sur K et les bandes extrêmes) est le bruit du remaillage, qui
dépend de l'ordre des sommets ; il borne la précision des rapports de H, K et des bandes.

CRL, loi calée (`completh175a10r035p2` : H ×1,75 → 1,0, arêtes de 0,35 mm, passe 2), cinq âges, simulation / atlas :

| SG | 21 | 25 | 29 | 33 | 37 |
|---|---|---|---|---|---|
| aire | 1,03 | 1,02 | 1,01 | 1,02 | 1,03 |
| GI | 1,02 | 1,11 | 1,15 | 1,13 | 1,12 |
| A / V^(2/3) | 1,02 | 1,16 | 1,29 | 1,42 | 1,47 |
| profondeur p95 − p5 (DPF*) | 1,02 | 1,24 | 1,09 | 1,06 | 0,95 |
| part de l'aire en sillon | 1,01 | 1,06 | 1,21 | 1,24 | 1,20 |
| bande 1–2 mm | 1,07 | 1,85 | 2,03 | 1,63 | 1,33 |
| bande 4–8 mm | 1,02 | 1,29 | 1,46 | 1,25 | 0,98 |
| écart-type de H | 1,05 | 1,27 | 1,38 | 1,25 | 1,09 |
| écart-type de K | 1,02 | 1,48 | 1,72 | 1,40 | 1,16 |

L'aire est calée (à 3 % près), mais le volume enfermé de la simulation croît moins que celui de l'atlas (A / V^(2/3) 1,47 à
SG 37) : les plis sont plus nombreux, plus serrés (bande 1–2 mm, écart-type de K jusqu'à 1,7 à SG 29) et pas plus profonds.
Avec la subdivision de Loop (premier état d'E143), l'écart-type de K valait 1,75 à SG 21 puis tombait à 0,27 à SG 37 : un
artefact de densité (152 000 contre 291 000 sommets à SG 21, 609 000 contre 291 000 ensuite), que le remaillage supprime
(1,02 à SG 21, où les deux surfaces sont presque identiques). Les surfaces simulées s'étirent avec la croissance : à SG 37
leur arête (1,08 mm) dépasse un peu la cible (1,04 mm).

## Surface blanche simulée et épaisseur (E144)

`gyroxide run` écrit, à côté de chaque piale simulée, la surface blanche simulée :
`…_desc-sim_step-<pas>_white.surf.gii` dans un run BIDS, `white_<pas>.surf.gii` et `white_final.surf.gii` sinon ; mêmes
conventions que la piale (RAS mm, faces vers l'extérieur, `GrayWhite`). Le modèle n'a pas de blanche à lui : sa couche
corticale est l'ensemble des points dont la distance d à la surface initiale (configuration de référence) est sous
l'épaisseur H, l'indicateur g_m = gr / (1 + exp(10 (d/H − 1))) basculant en d = H. La blanche est la ligne de niveau
d/H − 1 = 0 du champ linéaire par tétraèdre (marching tetrahedra), avec H par nœud (H(t) de la loi, ou les valeurs par nœud
d'une loi nodale, au premier nœud avec épaississement) ; ses sommets sont sur des arêtes du maillage, à poids fixe, et suivent
la déformation. Seule la plus grande composante connexe est gardée (poches de noyau dans les parties minces). Contrat dans
`guioxide/docs/donnees.md`, sortie `white_surfaces` (facultative) de `gyroxide run --describe`.

**Épaisseur, même mesure des deux côtés** (`tools/plissement.py`, colonne `epaisseur_moy_mm`) : blanche remaillée à la cible
c (E143), puis `surfx check <blanche> --outer <piale>` : distance moyenne des sommets de la blanche à la piale
(`pair.mean_distance`). Pour l'atlas, la blanche est celle de surfx ; l'épaisseur de surfx par correspondance (masque du
cortex) reste dans `epaisseur_surfx_mm`, et vaut environ 1,2 fois la première (CRL SG 21 : 1,62 contre 1,32 mm).

**Bilan qualité** (`bench_qc.py`, étape simulation) : sur la dernière sortie de chaque run, `surfx check --outer` (check_pair
de surfoxide) : `blanche_dans_piale` et `paire_intersections` (ECHEC), `epaisseur_min_mm` (ALERTE sous 0,02 mm),
`epaisseur_moyenne_mm` ; contrat de la blanche (fermée, 2-variété, une composante, genre 0, auto-intersections) en ALERTE
seulement, la blanche simulée étant une ligne de niveau du modèle et non une surface reconstruite ; `blanche_finale` en
ALERTE pour les runs antérieurs à E144.

Essai (21 décembre 2026, PGX, CPU, dans /tmp) : maillage CRL SG 21 à 0,35 mm (62 797 nœuds, 270 149 tétraèdres), loi calée
`completh175a10r035p2`, 10 pas (9 s) :

| | simulation, pas 10 | atlas SG 21 |
|---|---|---|
| sommets de la blanche | 2 171 | 18 192 (surfx) |
| épaisseur moyenne (`epaisseur_moy_mm`) | 4,51 mm | 1,32 mm |
| distance minimale blanche → piale | 4,08 mm | 0,10 mm |
| genre de la blanche | 2 (ALERTE) | 0 |
| blanche dans la piale, intersections | oui, 0 | oui, 0 |

La couche corticale du modèle est 3,4 fois plus épaisse que le cortex de l'atlas : H = 0,147 en unités normalisées
(tallinen2016 × 1,75) vaut 4,4 mm sur ce cerveau, contre 1,3 à 1,6 mm mesurés. À cette profondeur la ligne de niveau traverse
la partie grossière du maillage (peu de sommets) et les régions minces (deux anses). Sur une boule (`--ball 24`), la blanche
est une sphère de genre 0 et l'épaisseur mesurée vaut H (0,0837 pour H = 0,084).

## Cohorte longitudinale E140 (E146)

`benchmarks/cohorte-e140.toml` : jeu à sujets humains (CRL2025 en fœtal ; dHCP du fœtal au néonatal), un sujet par passage
(`--participant`), comme Babofet. Aucune donnée ni aucun identifiant dans ce dépôt : la source est une copie locale préparée
sur la machine (`donnees.local = "$COHORTE_E140"` : participants.tsv, sub-<id>_sessions.tsv, liens vers les segmentations),
écrite par un script privé ; les données sous accord dHCP ne passent jamais par Garage, seulement les tableaux de mesures et
de bilan qualité (`garage:bench-gyroxide/cohorte-e140/`). Ce qu'il a fallu ajouter à `bench.py` :

- source locale pour les participants et les séances (`choisir_participant` lit la copie locale si elle existe ; sans elle,
  Garage comme avant) ; `--verifier` ne lit plus les participants ;
- colonne d'âge au choix (`donnees.age_colonne`, défaut `gestational_age`) et refus de deux séances au même âge entier :
  la cohorte compte en jours (SG ou PMA × 7), deux séances néonatales pouvant tomber la même semaine ; t va de la première
  à la dernière séance du sujet ;
- T2w facultatif (`[donnees.volumes] t2w`) : `surfx run` ne lit que la segmentation ;
- surface de contrôle propre à la séance (`surfaces.controle` reçoit `{participant}` et `{session}`) : mi-épaisseur livrée
  par le pipeline dHCP, contrôle seulement (controle.tsv et `ecart_surface_livree_*` du bilan qualité).

Segmentations BOUNTI-19 de medoxide (`medx bounti`, jamais DrawEM), table [labels] identité. Pas de simulation dans le
manifeste : elle attend la décision sur l'épaisseur H (E144 : couche du modèle 3,4 fois trop épaisse) et sur les éléments
retournés. Essai en lecture (21 décembre, /tmp, un sujet dHCP à trois séances, surfaces déjà calculées) : measure, qc et
report en 4 min 20 (contrôle : écart médian 0,35 à 0,53 mm à la mi-épaisseur livrée, rapport d'aire 0,92 à 1,08).

## Reste à faire

- Mesures Toro : H et K sont dans `plissement.tsv` (E143) ; la seconde direction principale et les mesures multi-échelles
  d'E126/E127 (autre fil) restent à brancher.
- Triangulation commune entre âges pour les jeux sans correspondance (macaque : sphères ico5/ico6 et aMSM d'ONPRC).
