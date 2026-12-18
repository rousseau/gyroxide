# Ajustement adjoint sur une région (sillon central)

Sous-maillage autour du sillon central (`tools/make_slab.py`, `data/slab_cs/` :
13 792 nœuds dont 2 497 fixés, 3 364 sommets de perte), atlas dHCP ramené à la
taille du modèle par une similitude. Évaluation : `tools/slab_eval.py` (écart en
mm, angle des normales, corrélation de la courbure moyenne H, profondeur des
plis = p95 − p5 le long des normales de la surface lissée). Figures :
`tools/slab_figure.py`, `tools/slab_fields.py`.

Perte composite commune : `--w-vertex 1 --w-normal 1 --w-lap 1 --w-area 0.5`,
multi-échelle `10:30,0:30`, croissance bornée à ±50 % de la mesure
(`--growth-band 0.5`).

## SG 27 (atlas : profondeur 0,64 mm)

| run | champs | mm | normales | corr H | profondeur |
|---|---|---|---|---|---|
| départ (croissance mesurée) | — | 1,258 | 19,6° | 0,43 | 0,36 |
| fit27_combo | a | 0,847 | 11,5° | 0,82 | 0,53 |
| fit27_band_c | a, c | 0,844 | 10,7° | 0,79 | 0,47 |
| fit27_band_k | a, k | 0,662 | 9,0° | 0,87 | 0,52 |
| fit27_band_ck | a, c, k (±0,3) | **0,485** | **5,3°** | **0,87** | 0,62 |
| fit27_band_ck_b3 | idem, β = 1e-3 | 0,497 | 5,5° | 0,86 | 0,63 |
| fit27_band_ck015 | a, c, k (±0,15) | 0,661 | 8,7° | 0,85 | 0,52 |

## SG 28, enchaîné depuis SG 27 (atlas : profondeur 0,91 mm)

Table de a reportée (`configs/mu_test/mu2_slab_cs_carry_*.toml`), état de départ
= x_fit27 + (complet28 − complet27), `--relax0 3000`, champs c, k initialisés par
`--fields-init` depuis SG 27.

| run | champs | mm | normales | corr H | profondeur |
|---|---|---|---|---|---|
| départ (croissance mesurée) | — | 1,419 | 20,4° | 0,58 | 0,63 |
| fit28_combo | a | 1,293 | 17,1° | 0,73 | 0,76 |
| fit28_combo_band | a (bande) | 1,463 | 20,8° | 0,69 | 0,56 |
| fit28_band_ck_r | a, c, k | **0,625** | **6,7°** | **0,79** | **0,87** |

## Lecture

- La croissance tangentielle seule (même à ±50 %) ne creuse pas le sillon :
  les plis de l'atlas ne sont pas des équilibres du modèle avec une croissance
  lisse. Il faut une variation locale de l'épaississement (c) et de la
  croissance du cœur (k). k fait l'essentiel (0,66 mm seul), c seul apporte
  peu, mais les deux ensemble descendent à 0,49 mm.
- Motif des champs, stable entre SG 27 et 28 et avec un lissage dix fois plus
  fort : k < 0 sous le fond du sillon et k > 0 dans une bande sous la paroi
  voisine ; c du même signe ; a plus élevé sur les crêtes. Les champs restent
  sous la borne (|k| = 0,3 sur 4 à 16 % des sommets).
- Resserrer la borne à ±0,15 dégrade (0,66 mm, profondeur 0,52) : l'amplitude
  nécessaire est de l'ordre de 0,2 à 0,3.
- Perte : la composante point-plan et les normales tolèrent un pli décalé, le
  laplacien le pénalise fortement (`tools/loss_probe.py`) ; l'erreur restante
  sur la région est surtout lisse, hors de portée avec des bords fixés.

## Deuxième région : sillon calcarin (SG 27, atlas : profondeur 1,44 mm)

Fond du sillon repéré par la profondeur locale de l'atlas à SG 28, région de
10 mm autour (`data/slab_calc/` : 11 915 nœuds dont 2 059 fixés, 2 263 sommets
de perte), `configs/mu_test/mu2_slab_calc.toml`, mêmes options qu'au sillon
central.

| run | champs | mm | normales | corr H | profondeur |
|---|---|---|---|---|---|
| départ (croissance mesurée) | — | 0,920 | 14,9° | 0,55 | 1,22 |
| fit27_combo_band | a (bande) | 0,760 | 12,3° | 0,65 | 1,29 |
| fit27_band_ck | a, c, k | **0,306** | **3,6°** | **0,92** | **1,41** |

Même motif qu'au sillon central : k < 0 sous les fonds (calcarin et branche
pariéto-occipitale, que la croissance mesurée ne forme pas), k > 0 en anneau sous
les crêtes ; c de même signe. Corrélation avec la profondeur locale de l'atlas
d (`(y − S³⁰y)·n`, lissée) : k r = +0,73, c r = +0,68 (sillon central : +0,62,
+0,65). Les pentes diffèrent (k ≈ 0,17 d contre 0,45 d par mm) mais pas
l'amplitude : pente × écart-type de d ≈ 0,07 dans les deux régions.

## Loi à un paramètre par champ (sillon central, SG 27)

c = 0,35 d, k = 0,45 d (régression sur fit27_band_ck_b3), champs gelés
(`--fields-init` + `--freeze-fields`), a ajusté dans la bande ±50 %,
`--relax0 3000` pour l'équilibre de départ.

| run | champs | mm | normales | corr H | profondeur |
|---|---|---|---|---|---|
| fit27_combo_band | a (bande) | 1,091 | 16,7° | 0,67 | 0,37 |
| fit27_law_d26 | a + loi, d de l'atlas SG 26 | 0,945 | 13,8° | 0,72 | 0,50 |
| fit27_law_s1 | a + loi c, k | 0,898 | 11,9° | 0,85 | 0,51 |
| fit27_law_s15 | a + loi × 1,5 | 0,861 | 10,7° | 0,88 | 0,58 |
| fit27_band_ck | a, c, k libres | 0,485 | 5,3° | 0,87 | 0,62 |

Transfert au calcarin de la loi du sillon central, normalisée par l'écart-type
de d (c = 0,060 d/σ_d, k = 0,077 d/σ_d) : 0,656 mm, 9,9°, corr H 0,78,
profondeur 1,41 (a seul 0,760 ; champs libres 0,306).

La loi récupère un tiers environ de l'écart entre a seul et les champs libres
(×1,5 : 40 %), avec une corrélation de courbure proche de celle des champs
libres : elle place les plis au bon endroit, l'écart restant est surtout
d'amplitude et de forme fine. Calculée sur la profondeur de la semaine
précédente (SG 26, donc sans voir la cible), elle garde l'essentiel du gain
(0,945 mm) : la position future des plis est déjà inscrite dans la géométrie
antérieure.
Doubler la loi (s = 2) imposée d'emblée fait diverger l'équilibre de départ
(NaN) : les champs libres atteignent ces amplitudes progressivement, avec a.

## Loi ajustée par l'adjoint (`--field-law`)

Les champs sont des combinaisons de cartes de base par sommet : c = Σ α_c,j f_j,
k = Σ α_k,j f_j ; theta contient a et les coefficients, le gradient des champs
est ramené aux coefficients (vérifié par différences finies : rapport 1,03).
Bases : d30 (profondeur locale `(y − S³⁰y)·n`, lissée, centrée réduite sur les
sommets de perte), d_fin (`(y − S³y)·n` orthogonalisée à d30, réduite), 1.
Les cartes sont divisées par 10 : sans cela le gradient des coefficients (somme
sur tous les sommets) prend tout le pas `--max-step` et a ne bouge pas.
`--field-band 5` borne alors les coefficients, pas les champs.

Coefficients ajustés (cartes non divisées) :

| région | c : d30 | c : d_fin | c : 1 | k : d30 | k : d_fin | k : 1 |
|---|---|---|---|---|---|---|
| sillon central | 0,233 | 0,053 | −0,044 | 0,087 | −0,043 | 0,084 |
| calcarin | 0,271 | 0,116 | −0,055 | 0,041 | −0,023 | 0,045 |
| loi commune (moyenne) | 0,252 | 0,084 | −0,050 | 0,064 | −0,033 | 0,064 |

Le terme dominant est un épaississement proportionnel à la profondeur : cortex
plus épais sur les crêtes, plus mince aux fonds (c jusqu'à ±0,9), au-delà de
l'épaisseur mesurée sur l'atlas, déjà dans le modèle.

La loi commune imposée d'emblée fait diverger l'équilibre de départ ; elle est
introduite par paliers (`tools/law_ramp.sh` : ×0,25, ×0,5, ×0,75). Le saut à
×1 diverge encore : la loi entière n'a d'équilibre qu'avec un a ajusté en même
temps. Loi commune ×0,75, gelée, a ajusté :

| SG 27 | a seul | loi commune ×0,75 | loi ajustée sur la région | champs libres |
|---|---|---|---|---|
| sillon central, mm | 1,091 | 0,821 | 0,758 | 0,485 |
| profondeur (atlas 0,64) | 0,37 | 0,61 | 0,72 | 0,62 |
| calcarin, mm | 0,760 | 0,550 | 0,522 | 0,306 |
| profondeur (atlas 1,44) | 1,29 | 1,46 | 1,50 | 1,41 |

Une seule loi à six coefficients, commune aux deux régions, donne la profondeur
des sillons de l'atlas et récupère 45 à 50 % de l'écart entre a seul et les
champs libres ; l'écart restant tient à la forme fine, pas à la profondeur.

## Contrôles et enchaînement SG 27 → 28 de la loi

Loi ajustée (6 coefficients + a) depuis des coefficients nuls, sur les cartes de
profondeur ou sur des cartes aléatoires lisses de même longueur de corrélation
(orthogonalisées à d30, même constante) :

| SG 27 | a seul | loi, cartes aléatoires | loi, profondeur (départ nul) | champs libres |
|---|---|---|---|---|
| sillon central, mm | 1,091 | 1,059 | 0,778 | 0,485 |
| calcarin, mm | 0,760 | 0,717 | 0,525 | 0,306 |

Le gain vient de la profondeur de l'atlas, pas des degrés de liberté ; les
coefficients retrouvés depuis zéro sont ceux de l'initialisation par régression
(c ≈ 0,19–0,26 d30, k ≈ 0,04–0,09 d30).

Enchaînement à SG 28 (`tools/chain_week.py` : a reporté, départ = x_fit27 +
(complet28 − complet27)), loi commune ×0,75 gelée sur les cartes de SG 27
(prédictive), a ajusté :

| SG 28 | a seul | loi commune prédictive |
|---|---|---|
| sillon central, mm | 1,463 (bande) / 1,293 | 1,222 |
| calcarin, mm | 0,920 | 0,704 |

Le gain se maintient au calcarin, pas au sillon central, où la profondeur de
SG 27 renseigne mal le sillon de SG 28 (atlas : 0,64 → 0,91 mm).

## Hémisphère entier (phase A, SG 27)

Modèle complet (115 778 nœuds, 610 828 tétraèdres), entrées `tools/make_full.py`
(`data/full/`, cibles ramenées par similitude, cartes de profondeur sur tout
l'atlas), `configs/mu_test/mu2_full.toml`. Une itération L-BFGS (équilibres de
la recherche linéaire + gradient) prend ~35 s sur la RTX 2080 Ti ; une semaine
de 60 itérations, ~40 min.

Les faces de `data/adjoint_prep_s` sont orientées vers l'intérieur : les cartes
de profondeur de l'hémisphère sont calculées avec des normales sortantes
(d < 0 aux fonds, comme sur les régions). Le `sulc` de l'atlas dHCP suit la
convention HCP (positif sur les crêtes).

Loi imposée seule (a mesuré), palier ×0,25 de la loi commune sans constantes :
0,81 mm contre 0,85 ; ×0,5 : 0,90 (trop forte sans ajustement de a). Les
constantes de la loi régionale (c ≈ −0,05) amincissent le cortex partout et
déplacent toute la surface de −0,23 mm le long des normales : sur une région,
les bords fixes et a les compensaient.

Loi ajustée par l'adjoint sur l'hémisphère (6 coefficients + a, cartes / 100 :
avec / 10 le gradient des coefficients, somme sur 32 000 sommets, prend le pas
et a ne bouge pas), 60 itérations, `tools/full_eval.py` :

| SG 27 | région | mm | normales | corr H | profondeur (atlas) |
|---|---|---|---|---|---|
| a seul | cortex | 0,749 | 10,3° | 0,79 | 0,70 (0,88) |
| loi | cortex | 0,744 | 9,3° | 0,84 | 0,74 |
| a seul | sillon central | 1,100 | 16,2° | 0,81 | 0,43 (0,71) |
| loi | sillon central | 0,995 | 14,2° | 0,87 | 0,49 |
| a seul | calcarin | 0,781 | 12,0° | 0,85 | 1,36 (1,49) |
| loi | calcarin | 0,896 | 10,5° | 0,89 | 1,44 |
| a seul | ailleurs | 0,621 | 8,5° | 0,77 | 0,67 (0,84) |
| loi | ailleurs | 0,634 | 7,9° | 0,81 | 0,71 |

Coefficients : c = 0,092 d30 + 0,021 d_fin, k = 0,015 d30 + 0,002 d_fin,
constantes ≈ 0 : mêmes signes que sur les régions, amplitude ~2,7 fois plus
faible (encore en croissance à la fin). La loi améliore la forme des plis
partout (normales, courbure, profondeur) ; l'écart en mm, dominé par la forme
lisse, ne bouge pas.

## Hémisphère entier, chaîne SG 27 → 30 (phase B)

`tools/full_chain.sh` : chaque semaine part de l'état ajusté précédent déplacé
comme la chaîne de référence, la correction de a est reportée ; avec `LAW=1` la
loi aussi, sur les cartes de profondeur de l'atlas de la semaine précédente
(prédictive), coefficients réajustés (« loi ») ou gelés à ceux de SG 27
(« loi figée », `--freeze-fields`). Écart après alignement rigide, cortex :

| | SG 27 | SG 28 | SG 29 | SG 30 |
|---|---|---|---|---|
| référence (croissance mesurée) | 0,84 | 1,18 | 1,52 | 1,87 |
| a seul | 0,75 | 1,03 | 1,29 | 1,58 |
| loi réajustée | 0,74 | 1,00 | 1,20 | 1,40 |
| loi figée | 0,74 | 1,00 | 1,22 | 1,46 |

`tools/full_eval.py`, cortex (profondeur de l'atlas : 1,03 / 1,19 / 1,41 mm) :

| | SG 28 normales / corr H / prof. | SG 29 | SG 30 |
|---|---|---|---|
| a seul | 12,6° / 0,79 / 0,78 | 14,6° / 0,79 / 0,90 | 17,1° / 0,79 / 1,04 |
| loi réajustée | 11,2° / 0,83 / 0,84 | 13,2° / 0,82 / 0,96 | 15,5° / 0,83 / 1,09 |
| loi figée | 10,9° / 0,84 / 0,85 | 12,8° / 0,83 / 0,97 | 15,0° / 0,84 / 1,11 |

Sillon central (profondeur de l'atlas 1,27 mm à SG 29, 1,58 à SG 30) : a seul
1,69 / 1,96 mm, loi 1,52 / 1,72, loi figée 1,51 / 1,73 ; profondeur 0,85 / 1,09
(a seul) contre 0,93 / 1,15 (loi figée). Aucun élément retourné.

Les coefficients réajustés croissent chaque semaine (c sur d30 : 0,108 → 0,135
→ 0,164 → 0,193 ; k : 0,016 → 0,014 → 0,016 → 0,019), avec des constantes qui
grandissent aussi. La loi figée, prédictive, garde l'essentiel du gain sur les
normales, la courbure et la profondeur ; la loi réajustée gagne en plus sur
l'écart en mm. L'écart à l'atlas croît quand même de semaine en semaine dans
toutes les chaînes : la profondeur reste en deçà de l'atlas (1,1 contre 1,4 mm
à SG 30).

## Correction du cœur à l'échelle des lobes (étape 1)

Sur l'hémisphère, environ 54 % du carré de l'écart vient de l'échelle des lobes (S²⁰⁰), à SG 27
comme à SG 30. k reçoit, en plus des cartes de la loi, 40 cartes lisses (`--field-law-k`) : les
premières fonctions propres de Laplace–Beltrami de la surface de référence (SG 21), mode constant
exclu, réduites sur le cortex, / 100 (`tools/lobar_basis.py`, data/full/law/lb40). Les 40 premiers
modes portent 92 à 93 % de l'écart lobaire de SG 27 et de SG 30.

SG 27 : départ de l'ajustement de la loi en plateau (`fit27_lawfit100b`, 0,737 mm après 160
itérations), coefficients lobaires nuls, 60 itérations (`fit27_lb40`). SG 28 → 30 :
`LAW=1 tools/full_chain.sh lb out/full/fit27_lb40 27 30 --field-law-k <cartes>`, même protocole que
la « loi réajustée ».

| écart rigide, cortex (mm) | SG 27 | SG 28 | SG 29 | SG 30 |
|---|---|---|---|---|
| loi réajustée | 0,736 | 0,996 | 1,201 | 1,396 |
| loi + cœur lobaire | **0,671** | **0,741** | **0,883** | **1,116** |
| gain | −9 % | −26 % | −26 % | −20 % |
| lobes (S²⁰⁰), loi → + lobaire | 0,54 → 0,50 | 0,75 → 0,52 | 0,90 → 0,61 | 1,03 → 0,78 |
| profondeur des plis, + lobaire (atlas) | 0,77 (0,88) | 0,91 (1,03) | 1,04 (1,19) | 1,18 (1,41) |
| bande 4–8 mm, loi → + lobaire | 0,80 → 0,83 | 0,73 → 0,83 | 0,67 → 0,77 | 0,62 → 0,71 |
| k lobaire, écart-type | 0,019 | 0,051 | 0,063 | 0,069 |

Le gain porte sur toutes les échelles et toutes les régions (SG 30 : sillon central 1,72 → 1,41,
calcarin 1,54 → 1,16, ailleurs 1,27 → 1,02 mm) ; aucun élément retourné. La liberté lobaire débloque
aussi la loi, en plateau sans elle : ses coefficients repartent (c sur d30 : 10,8 → 11,7 à SG 27,
18,6 à SG 30 ; k sur d30 : 1,6 → 7,1). La constante de k atteint +4,8 % à SG 30 : déficit global de
croissance du cœur par rapport aux tenseurs mesurés. L'écart croît toujours (0,07, 0,14, 0,23 mm
par semaine) et les corrections aussi (k lobaire ±11 % au 95e centile à SG 30) : la loi n'est pas
stationnaire.

## Contrôles de la loi (étape 2)

Loi à 6 coefficients + a ajustée depuis des coefficients nuls, comme `fit27_lawzero`, en ne
changeant que les cartes de profondeur (`tools/law_controls.py`, `tools/law_controls.sh`) :
profondeur de l'atlas d'une semaine antérieure (calculée sur l'hémisphère, restreinte à la région),
carte de SG 27 tournée sur la sphère de l'atlas (*spin test*, deux rotations, |r| < 0,2 avec la
carte d'origine), profondeur de la surface du modèle lui-même (état de départ de SG 27, aucune
information de l'atlas). r : corrélation de la carte d30 avec celle de l'atlas à SG 27 ; part du
gain : (a seul − run) / (a seul − loi SG 27).

| SG 27 | a seul | aléatoire | rotation 1 | rotation 2 | modèle | atlas SG 24 | atlas SG 26 | atlas SG 27 |
|---|---|---|---|---|---|---|---|---|
| sillon central, mm | 1,091 | 1,059 | 1,068 | 1,029 | 1,038 | 1,043 | 0,890 | 0,778 |
| r | | | 0,00 | 0,03 | 0,61 | 0,56 | 0,91 | 1 |
| part du gain | | 10 % | 7 % | 20 % | 17 % | 15 % | 64 % | 100 % |
| calcarin, mm | 0,760 | 0,717 | 0,742 | 0,760 | 0,627 | 0,640 | 0,605 | 0,525 |
| r | | | −0,08 | 0,04 | 0,91 | 0,92 | 0,98 | 1 |
| part du gain | | 18 % | 8 % | 0 % | 57 % | 51 % | 66 % | 100 % |

- La position compte : une carte tournée, qui garde la distribution et la longueur de corrélation de
  la profondeur, ne fait pas mieux que des cartes aléatoires.
- Le gain suit la ressemblance de la carte avec la profondeur de SG 27 : la carte de SG 26
  (r = 0,91 et 0,98) en garde les deux tiers, celle de SG 24 seulement là où le sillon existe déjà
  (calcarin, r = 0,92). La « prédiction » d'une semaine tient donc à ce que l'atlas change peu en
  une semaine : c'est un a priori de position, pas encore une prédiction mécanique.
- La profondeur du modèle lui-même remplace celle de l'atlas là où le modèle a déjà le sillon au bon
  endroit (calcarin : 57 % du gain), pas là où il ne l'a pas (sillon central : 17 %). Une rétroaction
  géométrique peut approfondir un pli existant, pas créer celui qui manque.

Identifiabilité (`tools/law_identifiability.py`, sur `fit27_lawzero`) : jacobienne de l'équilibre
par rapport aux 6 coefficients par différences centrées (h = 0,2, a fixé), sur les sommets de perte.

| | valeurs singulières (mm par unité) | conditionnement | cos(c:d30, k:d30) | cos(c:1, k:1) |
|---|---|---|---|---|
| sillon central | 0,88 0,47 0,30 0,10 0,09 0,04 | 22 | +0,80 | +0,94 |
| calcarin | 1,01 0,59 0,41 0,08 0,04 0,04 | 29 | +0,74 | +0,86 |

Trois combinaisons sont bien déterminées, trois mal : à la même carte, épaississement et croissance
du cœur déplacent la surface presque de la même façon. Les données contraignent la combinaison
« épaississement + cœur » le long de la profondeur, pas chacun des deux séparément ; k déplace la
surface 3 à 6 fois plus que c par unité de coefficient.

Contrainte du cœur : à l'état de départ de SG 27, la dilatation élastique du cœur (ln det(F U⁻¹)) et
son étirement radial, ramenés aux sommets, sont peu corrélés au champ k ajusté librement (sillon
central +0,10 et +0,05, calcarin +0,37 et +0,22) : une croissance du cœur proportionnelle à la
contrainte locale n'est pas soutenue par ces cartes.

Remodelage partiel du cœur (`tools/remodel_chain.py --alpha 0.3`, out/remodel_a03) : de SG 22 à 26,
légèrement moins bon que le cœur élastique (0,544 contre 0,532 mm à SG 26) ; à SG 27, Newton cale
avec 7 éléments retournés et la relaxation amortie de secours diverge. Un relâchement uniforme du
cœur, même partiel, ne creuse pas les plis.

## Métriques standard et choix de la perte (étape 3)

`tools/fold_standard.py` : indice de gyrification A / A(enveloppe convexe), puissance de la courbure
moyenne par bandes d'échelle dyadiques (différence de deux diffusions de la chaleur, analogue des
bandes SpAnGy), similarité des distributions d'indice de forme (intersection d'histogrammes),
rapportés à l'atlas (out/fold_standard.json).

| SG 30, rapport à l'atlas | IG | 1–2 mm | 2–4 mm | 4–8 mm | 8–16 mm | 16–32 mm | indice de forme |
|---|---|---|---|---|---|---|---|
| croissance mesurée | 0,884 | 0,18 | 0,26 | 0,42 | 0,66 | 0,66 | 0,938 |
| a seul | 0,911 | 0,54 | 0,56 | 0,60 | 0,74 | 0,74 | 0,953 |
| loi réajustée | 0,921 | 0,65 | 0,60 | 0,62 | 0,75 | 0,76 | 0,942 |
| loi figée | 0,924 | 0,71 | 0,64 | 0,65 | 0,77 | 0,78 | 0,947 |

Le modèle manque de courbure à toutes les échelles, et de plus en plus avec les semaines (bande
4–8 mm de la loi : 0,80 à SG 27, 0,62 à SG 30). La similarité des indices de forme (0,94 à 0,96
partout) ne discrimine pas les modèles : le critère « > 0,8 » de la littérature est trop lâche.

`tools/loss_synthetic.py` : pli z = h sin(2πx/λ), λ = 5, 10, 15 mm, h = 1, 2, 3 mm ; une perte passe
si L(en phase) < L(décalé de λ/2) < L(plat) et L(en phase) < L(demi-amplitude) < L(plat).

| perte | passe | décalé de λ/2, rapporté au plat |
|---|---|---|
| sommets (L2), point-plan | 0/9 | 4,00 |
| varifold non orienté, σ = λ/4 | 1/9 | 1,9 à 3,5 |
| varifold non orienté, σ = λ/2 | 6/9 | 0,4 à 2,6 |
| varifold non orienté, σ = λ | 9/9 | 0,01 à 0,13 |
| puissance par bandes (log) | 3/9 | 0 (aveugle à la phase) |

Seul le varifold à σ ≈ λ (≈ 10 mm à ces âges) ordonne correctement tous les cas ; il est presque
aveugle à la position (décalé ≈ en phase) : c'est un terme d'amplitude, à combiner avec la
correspondance (positions) ou un σ plus fin une fois les plis amorcés.

Terme varifold dans l'adjoint (`--w-varifold w --varifold-sigma 10`, dans `Geo`) : tenseurs
d'orientation a n nᵀ des faces répartis par poids trilinéaires sur une grille de pas σ/2,
L = Σ_pq exp(−|B_p − B_q|²/σ²) ⟨D_p, D_q⟩, normalisé par sa valeur de départ ; gradient vérifié par
différences finies (`--diag`, rapport 1,0001).

| | sans varifold | avec varifold (w = 1, σ = 10 mm) |
|---|---|---|
| sillon central SG 27 (loi depuis zéro), mm / profondeur | 0,778 / 0,68 | 0,783 / 0,68 |
| calcarin SG 27, mm / profondeur | 0,525 / 1,49 | 0,525 / 1,49 |
| hémisphère SG 30 (chaîne lobaire), mm / profondeur (atlas 1,41) | 1,116 / 1,18 | 1,135 / 1,20 |
| hémisphère SG 30, IG / bande 4–8 mm | 0,941 / 0,71 | 0,945 / 0,73 |

Un terme qui récompense l'amplitude des plis indépendamment de leur phase ne fait presque pas
creuser le modèle : le manque de profondeur après SG 28 n'est pas un défaut de la perte. La perte
composite actuelle est retenue jusqu'à SG 30 ; le varifold reste disponible pour des plis mal placés
(sujets individuels, au-delà de SG 30).

## Rétroaction géométrique sur l'hémisphère (étape 4, premier test)

Chaîne lobaire SG 28 → 30 refaite avec la loi calculée chaque semaine sur la profondeur de la surface
du modèle lui-même (état de départ de la semaine, `MAPS=self tools/full_chain.sh`,
`tools/self_maps.py`) au lieu de l'atlas de la semaine précédente : aucune information de position
de l'atlas dans c et k.

| | SG 28 | SG 29 | SG 30 |
|---|---|---|---|
| r(profondeur du modèle, profondeur de l'atlas) | 0,89 | 0,85 | 0,84 |
| cartes de l'atlas : mm / normales / corr. H / profondeur | 0,741 / 9,3° / 0,86 / 0,91 | 0,883 / 11,0° / 0,85 / 1,04 | 1,116 / 13,4° / 0,85 / 1,18 |
| cartes du modèle | 0,750 / 10,6° / 0,81 / 0,91 | 0,931 / 12,9° / 0,80 / 1,02 | (1,242, non ajusté) |
| bande 1–2 mm, atlas → modèle | 0,64 → 0,58 | 0,75 → 0,61 | |

La profondeur propre du modèle rend l'amplitude (même profondeur des plis, même écart en mm à SG 28)
mais place moins bien les plis (normales, courbure), et l'écart se creuse avec les semaines. À
SG 30, l'ajustement est bloqué : tout pas, même 1/8 du pas initial, augmente la perte (3,3373 à
3,3414 contre 3,3367 au départ) alors que la référence est reproductible (dérive 7·10⁻⁸) :
l'équilibre saute de branche dès que θ bouge (claquage ou contact), aucun élément retourné. Les
rejets de la recherche linéaire sont maintenant imprimés avec leur cause (éléments retournés,
valeurs non finies, perte).

Bilan de l'étape 4 à ce stade : ni une croissance du cœur proportionnelle à la contrainte locale,
ni un relâchement uniforme du cœur (α = 0,3), ni une rétroaction sur la profondeur propre du modèle
ne remplacent la loi ajustée sur l'atlas. La rétroaction géométrique approfondit les plis existants
(calcarin, hémisphère à SG 28) ; la position des plis qui manquent (sillon central) vient de l'atlas.

## Remesure des tenseurs du cœur (étape 4a)

La correction lobaire ajustée (étape 1) et sa constante (+4,8 % à SG 30) compensent-elles un défaut
de mesure des tenseurs U ? `tools/atlas_core_tensors.py --smooth k --out` à k = 200 (reproduit la
table en service à 2·10⁻⁵ près, médiane), 100, 50, 10 ; variantes « v » mises à l'échelle chaque
semaine pour que det U atteigne le volume blanc de l'atlas (det U = 2,20 contre 2,40 à SG 30 pour
S²⁰⁰, 2,28 pour S¹⁰). Chaînes d'équilibres à croissance mesurée, sans ajustement
(`tools/remodel_chain.py --alpha 0 --core`), écart après alignement rigide sans changement d'échelle
sur l'atlas (lobes S²⁰⁰ / plis primaires S⁵⁰ / sommets, mm) :

| | SG 24 | SG 25 | SG 26 | SG 27 |
|---|---|---|---|---|
| référence (S²⁰⁰) | 0,131 / 0,169 / 0,213 | 0,208 / 0,276 / 0,350 | 0,325 / 0,427 / 0,532 | 0,521 / 0,682 / 0,841 |
| S²⁰⁰ + volume | 0,123 / 0,163 / 0,208 | 0,213 / 0,280 / 0,354 | 0,358 / 0,453 / 0,554 | 0,596 / 0,743 / 0,893 |
| S¹⁰⁰ + volume | 0,105 / 0,139 / 0,182 | 0,184 / 0,241 / 0,311 | 0,306 / 0,392 / 0,488 | 0,523 / 0,655 / 0,797 |
| S⁵⁰ + volume | sommets 0,164 | échec (2 éléments retournés, puis NaN) | | |

S¹⁰⁰ + volume, suite : SG 28 0,741 / 0,922 / 1,112, SG 29 0,967 / 1,189 / 1,428, SG 30 1,237 /
1,496 / 1,789 (référence 0,742 / 0,962 / 1,176, 0,978 / 1,248 / 1,517, 1,202 / 1,526 / 1,865) :
lobes inchangés, −4 à −6 % sur les plis primaires et au sommet.

Corriger le volume du cœur dégrade l'écart lobaire : le volume de l'hémisphère n'est pas
déficitaire, seul det U du cœur l'est, compensé par le cortex. Une mesure plus fine (S¹⁰⁰) améliore
les lobes tôt (−20 % à SG 24) mais plus à SG 27 (0,523 contre 0,521), et S⁵⁰ retourne des éléments.
La correction lobaire ajustée (−26 % à SG 28) n'est donc pas un artefact de la mesure de U : elle
compense un écart mécanique, le corps ne suivant pas la croissance prescrite au cœur.

## Prépatron et rétroaction (étape 4b)

Chaînes lobaires SG 28 → 30 (`tools/full_chain.sh`, même départ `fit27_lb40`) qui ne diffèrent que
par les cartes de la loi : atlas de la semaine précédente (`lb`, référence), atlas de SG 26 figé
(`MAPS=prep PREP=26`, prépatron de 2 à 4 semaines), profondeur du modèle (`MAPS=self`), les deux
(`MAPS=both`, cinq cartes par champ).

| écart rigide, cortex (mm) | SG 28 | SG 29 | SG 30 |
|---|---|---|---|
| atlas, semaine précédente | 0,741 | 0,883 | 1,116 |
| atlas SG 26 figé | 0,764 | 0,943 | 1,218 |
| profondeur du modèle | 0,750 | 0,931 | (1,242, bloqué) |
| atlas SG 26 + modèle | 0,773 | 0,947 | 1,252 |

SG 30, normales / corrélation de courbure / profondeur (atlas 1,41) : semaine précédente 13,4° /
0,85 / 1,18 ; SG 26 figé 16,2° / 0,80 / 1,14 ; SG 26 + modèle 16,9° / 0,79 / 1,12.

Le prépatron se dégrade avec l'horizon : les sillons qui émergent entre SG 26 et 30 n'y sont pas.
Avec les deux jeux de cartes, l'ajustement donne des coefficients négatifs à la profondeur du modèle
(c : −0,3 et −1,1 ; k : −0,9 et −2,6 à SG 28) : il s'en sert pour atténuer les plis déjà profonds,
pas pour les creuser. Ni un prépatron précoce, ni une rétroaction géométrique, ni leur combinaison ne
remplacent l'information de position récente de l'atlas ; la correction lobaire du cœur, elle, garde
son gain dans toutes les variantes (1,22 mm à SG 30 avec le prépatron de SG 26, contre 1,40 pour la
loi sans correction lobaire).

## Vers SG 36 (étape 5)

Chaîne de référence (croissance mesurée, sans ajustement, `tools/remodel_chain.py --alpha 0
--resume 31 --w1 36`) : 2,149 / 2,356 / 2,542 / 2,661 / 2,741 / 2,806 mm de SG 31 à 36, aucun
élément retourné (Newton cale presque chaque semaine, la relaxation amortie de secours suffit).
Entrées de l'hémisphère pour SG 31–36 : `tools/make_full.py --weeks 31 ... 36`.

Qualité des tétraèdres (rapport moyen 12 (3V)^{2/3} / Σ l², 1 = régulier) : 1er centile 0,43 à SG 21,
0,41 sur la chaîne de référence à SG 30, 0,37 sur l'ajustement lobaire à SG 30 ; une centaine de
tétraèdres sous 0,1 sur 610 828, aucun sous 0,02. Le maillage n'impose pas de remaillage à SG 30.

La chaîne lobaire échoue à SG 31 : l'équilibre de départ (état ajusté de SG 30 déplacé comme la
référence) diverge en NaN par relaxation amortie, même à pas de temps divisé par deux, et Newton seul
ne réduit pas la force (0,43, ou 0,09 pour un quart de semaine par continuation en temps,
`tools/time_ramp.sh`). Cause : la correction d'épaississement de la loi (jusqu'à −1,12) s'ajoute à
l'amincissement mesuré du cortex (−0,40 à SG 30, −0,48 à SG 31) et rend la croissance normale
1 + c négative sur 5 nœuds à SG 30, 15 à SG 31 (moins de 0,2 sur plus de 100) : tenseur de
croissance inversé. Les sauts de branche de la chaîne sur la profondeur propre à SG 30 en relèvent
probablement aussi.

Remède : correction multiplicative (`--thick-mult`), 1 + c = (1 + c_mesuré) exp(δ) > 0 par
construction, ≈ additive pour δ petit (facteur 1 + c_mesuré) ; dc/dδ = 1 + c dans le gradient
(vérifié par différences finies : rapport 1,000 à h = 0,5, 1, 2). `adjoint_week` accepte aussi un
temps de point de reprise entre deux nœuds (nœud suivant, a interpolé), pour la continuation en
temps.

Chaîne lobaire avec correction multiplicative (`LAW=1 tools/full_chain.sh lbm out/full/fit27_lb40 27
36 --field-law-k <cartes> --thick-mult`) : SG 28–30 identiques à la chaîne additive (0,751 / 0,894 /
1,121 contre 0,741 / 0,883 / 1,116 mm), puis la chaîne passe SG 31 et va jusqu'à SG 36 sans NaN ni
élément retourné. Mais les ajustements de SG 32, 33 et 34 se sont arrêtés après 10, 10 et 15
itérations, et SG 35 n'a fait aucun pas (état de départ non ajusté) ; SG 28–31 et 36 ont fait leurs
60 itérations. Les valeurs de SG 32–35 sont donc celles d'ajustements incomplets.

| | SG 30 | SG 31 | SG 32 | SG 33 | SG 34 | SG 35 | SG 36 |
|---|---|---|---|---|---|---|---|
| référence (croissance mesurée), mm | 1,865 | 2,146 | 2,349 | 2,532 | 2,648 | 2,724 | 2,785 |
| loi + cœur lobaire, mm | **1,121** | **1,377** | **1,616** | **1,837** | **1,994** | **2,091** | **2,159** |
| normales, référence → lobaire | 25,7° → 13,7° | 29,8° → 15,7° | 32,7° → 18,2° | 35,4° → 21,1° | 37,6° → 22,9° | 39,2° → 23,8° | 40,2° → 22,7° |
| corr. H, référence → lobaire | 0,46 → 0,86 | 0,41 → 0,86 | 0,37 → 0,84 | 0,33 → 0,81 | 0,30 → 0,79 | 0,28 → 0,79 | 0,28 → 0,82 |

Profondeur des plis (cortex ; atlas 1,41 / 2,02 / 2,36 mm à SG 30 / 33 / 36) : référence 0,83 / 0,99 /
1,08, lobaire 1,17 / 1,45 / 1,64. Rapport à l'atlas (`tools/fold_standard.py`) à SG 30 / 33 / 36 :
IG 0,884 / 0,810 / 0,774 (référence) contre 0,938 / 0,879 / 0,848 ; bande 4–8 mm 0,42 / 0,34 / 0,32
contre 0,71 / 0,60 / 0,56. Corrections : k lobaire, écart-type 0,070 / 0,073 / 0,074 ; coefficient
de c sur d30 18,9 / 21,9 / 24,8 ; δc entre −0,46 et +0,83 (1er et 99e centiles) à SG 36.

L'ajustement garde la position des plis jusqu'à SG 36 (corrélation de courbure 0,79 à 0,86, contre
0,28 pour la référence) et réduit l'écart d'un quart à un tiers, mais la profondeur et la puissance
de courbure restent en deçà de l'atlas (70 % de la profondeur, 56 % de la bande 4–8 mm à SG 36) :
les plis secondaires de SG 31–36 manquent au modèle.

Arrêts prématurés de SG 32–35 : à SG 35, tout pas de la recherche linéaire est refusé, la perte
augmentant d'autant plus que le pas est petit (3,2879 au pas 1, 3,2942 au pas 1/4, contre 3,2809) :
depuis l'équilibre de départ, Newton seul bascule dans un autre bassin au moindre changement de θ.
Avec 300 pas de relaxation amortie avant chaque Newton (`--relax 300`), les pas sont acceptés mais la
référence recalculée au même θ dérive de +2·10⁻³ à +8·10⁻³ d'une itération à l'autre et l'écart
reste à 2,09 mm : aux semaines tardives, l'état qui colle à l'atlas n'est pas un équilibre stable du
modèle, et l'ajustement bute sur un plancher de bruit de la perte de l'ordre de 10⁻².

## Plis secondaires (SG 33)

Régions où l'atlas creuse un sillon entre SG 30 et 33 que la chaîne lobaire ne forme pas : score
= déficit de profondeur du modèle × approfondissement de l'atlas entre SG 30 et 33, lissé ; pics hors
des régions déjà étudiées : frontale supérieure (sommet 5707) et inférieure centrale (26574, région
sylvienne). Sous-maillages de 10 mm de rayon (`tools/make_slab.py --full out/full/lbm_x/w{w}.npy`,
data/slab_front, data/slab_tinf), table de a reportée et champs c, k initialisés par sommet à l'état
ajusté de la chaîne lobaire à SG 33 ; puis a, c, k libres par sommet (`--field-band 1.5
--thick-mult`).

| SG 33 | départ (chaîne lobaire) | champs libres | atlas |
|---|---|---|---|
| frontale : mm / normales / corr. H / profondeur | 1,861 / 27,0° / 0,63 / 1,61 | 0,821 / 8,2° / 0,88 / 2,25 | 2,56 |
| inférieure : mm / normales / corr. H / profondeur | 2,207 / 42,7° / 0,33 / 1,45 | 1,760 / 35,1° / 0,51 / 1,43 | 2,34 |
| inférieure + varifold σ = 5 mm | | 1,842 / 34,6° / 0,38 / 1,54 | |

Frontale : plis au bon endroit mais trop peu profonds ; des champs libres les creusent (88 % de la
profondeur de l'atlas). Les corrections sont surtout fines (80 % de la variance sous S²⁰) et ne
suivent pas la profondeur de l'atlas (|r| ≤ 0,14 à toutes les échelles) : pas de loi de profondeur
pour ces plis. Inférieure : plis mal placés dès le départ ; l'ajustement bute sur un palier, avec ou
sans varifold.

Hémisphère entier, c et k libres par sommet depuis la chaîne lobaire (`out/full/fit33_free`, 52
itérations) : 1,837 → 1,553 mm (lobes 1,27 → 1,19) ; normales 21,1° → 11,9° ; corrélation de
courbure 0,81 → 0,93 ; profondeur 1,45 → 1,63 mm (atlas 2,02) ; puissance de courbure 1–2 / 2–4 /
4–8 / 8–16 mm : 0,70 / 0,65 / 0,60 / 0,71 → 0,97 / 0,83 / 0,70 / 0,75 ; corrections d'écart-type
0,07 à 0,09. Région sylvienne : corrélation 0,39 → 0,65, normales 39° → 29°.

Lecture : avec une croissance hétérogène quelconque, le modèle retrouve la forme fine des plis
secondaires là où ils sont amorcés ; leur amplitude s'arrête à 81 % de la profondeur (88 % sur la
région frontale) et 70 % de la bande 4–8 mm, l'ajustement s'arrêtant sur un palier (limite du
modèle ou de l'optimisation, non tranché) ; la région sylvienne, mal placée depuis les semaines antérieures, ne se rattrape pas
localement ; l'écart en mm reste dominé par la forme lobaire (1,19 sur 1,55 mm).

Profondeur des plis secondaires, région frontale (SG 33, a, c, k libres) :

| variante | itérations | mm | corr. H | profondeur (atlas 2,56) | arrêt |
|---|---|---|---|---|---|
| μ_g/μ_w = 2, β = 10⁻⁴ | 36 | 0,821 | 0,88 | 2,25 | éléments retournés |
| μ_g/μ_w = 3 | 35 | 0,795 | 0,90 | 2,27 | éléments retournés |
| μ_g/μ_w = 5 | 26 | 0,875 | 0,91 | 2,26 | perte plate |
| 20 éléments retournés tolérés (`--max-inverted 20`) | 37 | 0,821 | 0,88 | 2,25 | gradient faux (perte ∝ pas) |
| β = 10⁻³ | 55 | 0,816 | 0,89 | 2,25 | perte plate |
| β = 10⁻² | 45 | 0,851 | 0,88 | 2,19 | perte plate |

Ni la raideur relative, ni le lissage des champs, ni la tolérance aux éléments retournés ne changent
la profondeur ; avec un lissage plus fort l'ajustement converge (perte plate) au même état : ce
n'est pas un arrêt de l'optimiseur. Les bornes ne sont pas atteintes (1 % des sommets à la borne de
a, aucun à celle de c, k). À cet optimum, des tétraèdres du cœur, à 2–3,5 mm sous la surface, sous
les fonds qui se creusent, sont écrasés (qualité 0,006 à 0,02, contre 0,6–0,9 au départ) : avec les
trois modes de croissance disponibles (tangentielle, épaississement normal, cœur isotrope), la
meilleure forme atteint 88 % de la profondeur de l'atlas dans cette région. Piste suivante : élargir
ces modes (croissance du cœur anisotrope, radiale et tangentielle séparées).

Croissance du cœur anisotrope (`--fit-fields c,k,r`) : r ajoute r n nᵀ au tenseur du cœur (n :
normale de croissance du tétraèdre), soit une croissance tangentielle k et radiale k + r
(`Simulation::set_core_delta_radial`, gradient par autodifférentiation ; neutre à r = 0 : même
équilibre de départ ; contrôle par différences finies, rapport 1,000 à h = 0,5 et 1).

| SG 33, champs libres | mm | normales | corr. H | profondeur | arrêt |
|---|---|---|---|---|---|
| frontale, isotrope (β = 10⁻³) | 0,816 | 8,3° | 0,89 | 2,25 (atlas 2,56) | perte plate, it. 55 |
| frontale, anisotrope | 0,925 | 9,4° | 0,89 | 2,18 | élément retourné, it. 30 |
| frontale, anisotrope, β = 10⁻³ | 0,934 | 9,5° | 0,89 | 2,17 | élément retourné, it. 28 |
| sylvienne, isotrope | 1,760 | 35,1° | 0,51 | 1,43 (atlas 2,34) | perte plate |
| sylvienne, anisotrope | 1,687 | 32,4° | 0,59 | 1,56 | perte plate |

La composante radiale aide un peu dans la région sylvienne ; dans la région frontale, elle accélère
la déformation sous les fonds et l'ajustement bute plus tôt sur un tétraèdre du cœur retourné.
Le verrou commun est la dégénérescence d'éléments du cœur, 2 à 3,5 mm sous les fonds qui se
creusent, dans un maillage construit à SG 21 : prochaine étape, raffiner localement le cœur sous ces
fonds (scission d'arêtes intérieures seulement, surface et correspondance avec l'atlas inchangées).

Raffinement local et profondeur du découpage. Raffiner le cœur sous les fonds (`tools/refine_slab.py`,
bissection de la plus longue arête intérieure des tétraèdres dégradés et de leurs voisins, une
passe : 2 915 arêtes, 11 791 → 26 628 tétraèdres) n'aide pas : 2,21 mm de profondeur, arrêt à
l'itération 23 sur un gradient faux (la bissection crée des éléments effilés). Le vrai verrou était
le découpage : la région de 5 mm de profondeur a son fond fixé, et le cœur se trouve écrasé entre ce
fond et le sillon qui se creuse (tétraèdres écrasés à 2–3,5 mm sous la surface). Même région découpée
sur 10 mm (`make_slab.py --depth 10`, data/slab_front10, β = 10⁻³) :

| frontale, SG 33 | 5 mm de profondeur | 10 mm de profondeur | atlas |
|---|---|---|---|
| mm / rigide | 0,816 / 0,59 | **0,531 / 0,477** | |
| normales / corr. H | 8,3° / 0,89 | **6,1° / 0,89** | |
| profondeur des plis | 2,25 (88 %) | **2,45 (96 %)** | 2,56 |
| arrêt | perte plate, it. 55 | aucun (90 itérations, encore en baisse) | |
| tétraèdres de qualité < 0,05 | 14 | 4 | |

Avec une croissance libre, le modèle atteint 96 % de la profondeur de ce pli secondaire : le
« plafond » des essais précédents (raideur, lissage, cœur anisotrope, raffinement) venait du fond
fixé à 5 mm, pas du modèle. Les régions de 5 mm restent valables pour les sillons peu profonds
(SG 26–28) ; au-delà, découper sur 10 mm au moins.

## Une loi pour les plis secondaires (région frontale, 10 mm, SG 33)

Corrélations des corrections libres (écarts à l'état de la chaîne lobaire) avec des cartes candidates :
Δc ne suit rien (|r| ≤ 0,12) ; Δk est anticorrélé à la profondeur de l'atlas (r = −0,24 à −0,32
selon l'échelle) et à celle du modèle (−0,37) : le cœur pousse davantage sous les fonds secondaires,
à l'inverse des sillons primaires. Loi à 7 cartes par champ (c et k de la chaîne lobaire comme cartes,
profondeur de l'atlas à S³⁰, S¹⁰, S³, approfondissement entre deux semaines, constante), a libre,
coefficients partis de l'état de la chaîne lobaire (`out/slab_front10/law`) :

| SG 33, région frontale 10 mm | mm | normales | corr. H | profondeur (atlas 2,56) |
|---|---|---|---|---|
| a seul (c, k figés) | 1,563 | 20,2° | 0,80 | 1,95 |
| loi, cartes de SG 32 (prédictive) | 0,931 | 12,2° | 0,77 | 2,18 |
| loi, cartes de SG 33 | 0,778 | 11,7° | 0,80 | 2,28 |
| champs libres | 0,531 | 6,1° | 0,89 | 2,45 |

La loi récupère 76 % du gain des champs libres en mm (61 % en prédictif, cartes de SG 32 corrélées à
0,95 avec celles de SG 33). Coefficients de même signe dans les deux versions : épaississement
augmenté avec l'approfondissement de l'atlas (cortex aminci sous les sillons qui se creusent),
croissance du cœur plus forte sous les fonds (S³⁰ et S¹⁰) ; constantes c ≈ +0,2 et k ≈ −0,3,
probablement une correction régionale (bords fixés).

Hémisphère entier, SG 33. Ajuster la loi enrichie des cartes prédictives de SG 32 (profondeur S¹⁰,
S³, approfondissement de SG 29 à 32), coefficients partis de zéro depuis la chaîne lobaire : aucun
gain (1,837 → 1,841 mm, arrêt à l'itération 9), ni avec `--force-tol 5e-5` (1,829) ni avec
`--max-step 0.2` (1,835) : chaque pas sur un coefficient modifie tout l'hémisphère et l'équilibre
change de branche (pertes d'essai non monotones en fonction du pas), alors que l'ajustement libre,
aux pas locaux, progresse (1,553 mm). Régression des corrections libres de l'hémisphère sur ces
cartes : R² = 0,22 pour Δc (approfondissement r = +0,45), 0,13 pour Δk (signe de la relation à la
profondeur opposé à celui de la région frontale) ; la loi régressée, imposée, donne 1,822 mm
(équilibre relaxé). Les plis secondaires sont atteignables avec une croissance libre, mais aucune loi
simple sur la profondeur de l'atlas ne décrit cette croissance à l'échelle de l'hémisphère ; sur la
région frontale seule, une loi en capture 61 à 76 %.

## Ajustabilité aux semaines tardives

Diagnostic à SG 33 (hémisphère, `adjoint_week --probe s1,s2,...` : perte le long de la première
direction de descente, résidu de Newton, paires de contact) :

1. Les pas de Newton résolvaient K δ = F par un gradient conjugué plafonné à 100 itérations : à
   SG 33, des équilibres d'essai légèrement faux (la perte s'écarte de la prédiction linéaire dès le
   pas 1/4). Avec `--newton-cg 600`, elle la suit exactement jusqu'au pas 1/4.
2. Le contact n'y est pour rien : sans contact, mêmes pertes aux pas 1/2 et 1 (3,526082, 3,529201).
3. Défaut de code : la boucle de Newton testait la convergence après le pas ; tout équilibre faisait
   au moins un pas, même depuis un état convergé, et ce pas sur un résidu d'arrondi déplaçait les
   modes mous (0,004 mm, +1·10⁻³ sur la perte à chaque référence). Corrigé : convergence testée
   avant chaque pas (dérive des références 10⁻⁸ au lieu de 10⁻³).
4. Reste un plancher : au-delà d'une dizaine d'itérations, l'état ajusté devient métastable et tout
   essai résolu par Newton seul bascule vers un équilibre voisin plus haut d'environ 0,01. Une
   relaxation amortie avant Newton à chaque essai (`--relax 300`), une tolérance de force au-dessus
   du bruit d'arrondi (`--force-tol 5e-5`) et une recherche linéaire tolérante (`--ls-tol 3e-3`,
   nouvelle option) laissent l'ajustement aller au bout.

SG 35 de la chaîne lobaire (0 itération auparavant) : 60 itérations, 2,091 → 2,061 mm (2,053 au mieux).
Réglages pour les semaines tardives : `--newton-cg 600 --relax 300 --force-tol 5e-5 --ls-tol 3e-3`.

## Chaîne lobaire SG 32–36 reprise (26 octobre)

Reprise de la chaîne lbm (loi + cœur lobaire, épaississement multiplicatif) avec les corrections des
semaines tardives : équilibres à `--relax 300 --newton-cg 600 --force-tol 5e-5`, recherche linéaire
tolérante au bruit (`--ls-tol 3e-3`), tangente et VJP masquées sur les éléments retournés,
élément retourné de l'état de départ toléré, bornes de `--growth-band` ordonnées (croissance
reportée légèrement négative sur 6 sommets à SG 34), et `--keep-best` (l'ajustement rend l'itéré
de plus faible écart rigide, l'état de départ compris). Chaîne `out/full/fit3{2..6}_lbmf`.

| SG | lbmf (mm) | lbm, 1re chaîne | croissance mesurée | profondeur lbmf / atlas | corr. H |
|---|---|---|---|---|---|
| 32 | 1,563 | 1,616 | 2,32 | 1,44 / 1,85 | 0,86 |
| 33 | 1,757 | 1,837 | 2,53 | 1,51 / 2,02 | 0,83 |
| 34 | 1,908 | 1,994 | 2,65 | 1,56 / 2,16 | 0,80 |
| 35 | 2,014 | 2,091 | 2,72 | 1,60 / 2,27 | 0,80 |
| 36 | 2,096 | 2,159 | 2,79 | 1,68 / 2,36 | 0,82 |

De SG 33 à 36, aucun itéré ne bat l'état de départ (loi de la semaine précédente reportée) :
la décroissance attendue au premier pas (2 à 9·10⁻³ sur la perte) est du même ordre que le bruit
de reproductibilité des équilibres (~10⁻²), et les pas acceptés par la tolérance dérivent vers le
haut (SG 33 : 1,757 → 1,79 mm). Le gain sur la première chaîne vient donc des équilibres plus
précis, pas d'un réajustement. Au total −25 % sur la croissance mesurée à SG 36, 71 % de la
profondeur des plis de l'atlas.

## Matériau réaliste : μ_w = μ_g, K = 50 μ_g (27 octobre)

Le matériau de la chaîne (μ_g/μ_w = 2, K = 5 μ_g, ν ≈ 0,41) laisse le cortex perdre 5 à 9 % de
volume (J élastique médian 0,95 à SG 30, 0,91 à SG 36 ; 7 % des tétraèdres corticaux sous 0,7 aux
fonds à SG 36). Test : les modèles ajustés de l'étape 5 rééquilibrés, sans réajustement, avec
μ_w = μ_g (le code de Tallinen a μ_w = 1,167 μ_g) et K jusqu'à 50 μ_g (ν ≈ 0,49).

Équilibres : en partant directement de l'état ajusté, Newton échoue au-delà de K ≈ 20 (la recherche
linéaire à trois pas, α ≥ 0,25, ne trouve aucun pas ; le CG rencontre une courbure négative après
20 à 30 itérations). La tangente est cohérente avec les forces (test `TANGENT_CHECK`, erreur 4·10⁻³
à ε = 10⁻² hors du plancher f32) : c'est un problème de globalisation. Remède : recherche linéaire
jusqu'à α = 1/32, repli de Levenberg–Marquardt (`--lm` : décalage de la tangente × 10 quand aucun pas
n'est accepté, ÷ 3 après chaque pas accepté), et continuation en K (5, 10, 14, 20, 28, 40, 50, chaque
équilibre partant du précédent ; `tools/material_chain.sh`). Résidu final 1 à 5·10⁻⁵ (SG 32–34 :
3–4·10⁻⁴). L'équilibre dépend du chemin : à μ_w = 0,5, K = 20 donne 1,132 mm en partant de l'état
ajusté et 1,169 mm par continuation.

SG 30, croissance ajustée inchangée, écart rigide (mm) :

| | K = 5 | K = 10 | K = 20 | K = 50 |
|---|---|---|---|---|
| μ_g/μ_w = 2 | 1,121 | 1,134 | 1,169 | 1,194 |
| μ_g/μ_w = 1 | 1,057 | 1,035 | 1,032 | 1,035 |

Le gain vient des raideurs égales ; à μ_g/μ_w = 2, l'incompressibilité seule dégrade l'écart
(plis un peu plus profonds, 1,17 → 1,21 mm). Réajustement à SG 30 avec μ_w = μ_g, K = 50
(`tools/material_fit.sh`, même protocole, `--keep-best`) : 1,035 → 1,030 mm (itéré 9), puis dérive
vers le haut ; champ a modifié de 0,9 % en rms (corrélation 0,9998), coefficients de la loi de 2 %.
La croissance inférée ne dépend pas du matériau.

Chaîne complète rééquilibrée (μ_w = μ_g, K = 50 μ_g), `tools/material_eval.py` :

| SG | 2 / K 5 (mm) | 1 / K 50 (mm) | profondeur, avant / après / atlas | corr. H | J cortex p50 | J < 0,7 |
|---|---|---|---|---|---|---|
| 28 | 0,751 | 0,689 | 0,90 / 0,89 / 1,03 | 0,901 → 0,904 | 0,995 | 0,0 % |
| 29 | 0,894 | 0,824 | 1,03 / 1,01 / 1,19 | 0,899 → 0,902 | 0,994 | 0,1 % |
| 30 | 1,121 | 1,035 | 1,17 / 1,15 / 1,41 | 0,901 → 0,905 | 0,992 | 0,2 % |
| 31 | 1,377 | 1,268 | 1,31 / 1,28 / 1,65 | 0,906 → 0,911 | 0,990 | 0,3 % |
| 32 | 1,563 | 1,522 | 1,44 / 1,43 / 1,85 | 0,908 → 0,912 | 0,989 | 0,5 % |
| 33 | 1,757 | 1,719 | 1,51 / 1,49 / 2,02 | 0,876 → 0,883 | 0,988 | 0,6 % |
| 34 | 1,908 | 1,875 | 1,56 / 1,54 / 2,16 | 0,857 → 0,864 | 0,987 | 0,7 % |
| 35 | 2,014 | 1,966 | 1,60 / 1,57 / 2,27 | 0,857 → 0,865 | 0,986 | 0,8 % |
| 36 | 2,096 | 2,041 | 1,68 / 1,66 / 2,36 | 0,874 → 0,882 | 0,985 | 0,9 % |

Contraintes (× μ_g, médianes, SG 30 / SG 36) : cortex aux crêtes −0,19 / −0,41, aux fonds
−1,38 / −2,24 ; cœur (< 3 mm) sous les fonds +0,59 / +0,92, sous les crêtes −0,05 / −0,10. Mêmes
signes qu'avec K = 5, compressions plus fortes : le cortex ne peut plus perdre de volume
(`out/gallery/stress_sg30_real.png`, `stress_sg36_real.png`).

Réajustement de chaque semaine avec μ_w = μ_g, K = 50 (`tools/material_fit.sh`, depuis l'état
rééquilibré, `--keep-best`, `out/material/fit<SG>_1_50`), écart rigide de départ → final :
SG 28 0,689 → 0,664 ; 29 0,824 → 0,816 ; 30 1,035 → 1,030 ; 31 1,269 → 1,268 ; 32 1,522 → 1,522 ;
33 1,719 → 1,718 ; 34 1,876 → 1,875 ; 35 1,977 → 1,977 ; 36 2,043 → 2,039 (départ recalculé : 1,966 par la
continuation, 0,01 mm d'écart de chemin). La croissance inférée ne dépend pas du matériau.

Chaîne refaite intégralement avec ce matériau (`tools/real_chain.sh`, 28–29 octobre) :

- Référence (croissance mesurée) enchaînée semaine après semaine (`tools/remodel_chain.py
  --extra "--lm ..."`, out/real/ref_direct) : SG 22, 23 convergent, SG 24 cale (|F| 0,14 → 4,7·10⁻³,
  un élément retourné ; la relaxation amortie de secours diverge en NaN). Défaut corrigé au passage :
  `--lm` comptait les hausses du décalage sur toute la résolution, pas à la suite (arrêt après 21
  itérations de Newton). Référence obtenue à la place par continuation en matériau de chaque
  équilibre de out/remodel_a0 (`tools/material_ref.sh`, out/real/ref) : 0,203 / 0,528 / 0,845 /
  1,182 / 1,852 / 2,757 mm à SG 24 / 26 / 27 / 28 / 30 / 36 (contre 0,213 / 0,532 / 0,842 / 1,176 /
  1,866 / 2,806) : la référence est presque insensible au matériau.
- SG 27 : départ de l'état de référence avec la croissance ajustée non convergé (93 éléments
  retournés) ; depuis l'état ajusté de fit27_lb40 continué en K : 0,671 → 0,639 mm, puis réajusté
  0,568 mm (60 itérations de plus qu'avant).
- SG 28–36 (`tools/full_chain.sh`, DATA=data/full_real) : SG 28 0,699 mm, mais à partir de SG 29
  l'équilibre de départ de la semaine ne converge plus (SG 30 : |F| 0,29 → 0,058 ; SG 33 : 0,40 →
  0,21) ; l'adjoint sur ces états hors équilibre échoue (CG résidu 1) et θ ne bouge pas. Chaîne
  arrêtée. Le saut d'une semaine de croissance dans un tissu quasi incompressible demande une
  continuation en temps (`tools/time_ramp.sh`), non tentée.

## Version de référence (P02, branche `l1-isbi`, 9 novembre 2026)

Point de départ de l'article ISBI 2027 et des lots suivants. Première tranche (tâches 1 et 2) ; les tâches 3 à 5
restent à faire (fin de la section).

### Table 1 depuis zéro : un script (tâche 1)

`tools/table1_repro.sh [étape ...]` enchaîne les étapes `build`, `tab` (loi d'origine), `remodel` (croissance
mesurée), `paper` (croissance estimée, `tools/paper_chain.sh`), `eval` (tableau de bord de `gyroxide eval`) et `check`
(`tools/table1_check.py` contre `table_metrics.json`). Le commit, le binaire et les configurations sont notés dans
`out/table1_repro/provenance.txt`, la durée de chaque étape dans `duree.tsv`, celle de chaque semaine de la chaîne
estimée dans `duree_semaines.tsv`. Il n'y a pas de graine aléatoire à figer, mais la chaîne n'est **pas déterministe** d'un
lancement à l'autre (voir plus bas). Vérifié le 9 novembre sur la PGX : `eval` puis `check` sur les runs régénérés du 8 novembre (133 s ;
mêmes 60 cellules, même écart maximal 11,06 % que dans `validation.md`). Les étapes `build`, `tab`, `remodel` et
`paper` n'ont pas été relancées de bout en bout (plus d'une journée de calcul) : leurs commandes sont celles qui
ont produit `out/regen`, reconstituées du journal (`out/regen/*.log`) et de `docs/validation.md`.

**Temps de calcul par semaine** (chaîne estimée, `out/paper/fit<SG>_lbm`, premier au dernier fichier du dossier ;
PGX, 20 cœurs partagés avec d'autres sessions, 7 au 8 novembre) :

| SG | 22 | 23 | 24 | 25 | 26 | 27 | 28 | 29 | 30 | 31 | 32 | 33 | 34 | 35 | 36 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| minutes | 98 | 7 | 10 | 10 | 22 | 21 | 25 | 24 | 39 | 4 | 177 | 337 | 311 | 330 | 241 |

Au total 1 655 min, environ 27,6 h. `docs/validation.md` dit « environ 15 min par semaine » : vrai de SG 23 à 30
(7 à 39 min), faux à partir de SG 32 (3 à 5,6 h par semaine : équilibre de départ plus long, gradient adjoint à
300 à 380 itérations de CG, recherche linéaire qui rejette des pas). SG 22 compte l'équilibre de départ de la chaîne.
Croissance mesurée (`remodel_a0`, SG 22 à 36) et loi d'origine (`atlas_w21_tab`, 43 845 pas) : 2 571 s pour la
seconde sur le GPU (58,6 ms par pas).

**Variation d'un run à l'autre.** Le départ de l'ajustement de SG 33 (même état, mêmes options) rejoué le 9 novembre
(`out/determinisme/fit33_lbm`) redonne le départ à quatre chiffres (écart rigide 1,833 mm, perte de départ),
l'itération 1 à sept chiffres de perte (3,220106) mais pas la suite : perte de l'itération 2 de 3,215237 contre
3,215431, de l'itération 6 de 3,196870 contre 3,189107 (0,24 %), nombre d'itérations de CG de l'itération 1 de 302
contre 362, itération rejetée à 7 dans un cas et à 8 dans l'autre ; l'écart rigide de l'itération 7 est de
1,838 contre 1,836 mm. Le calcul n'est donc pas reproductible bit à bit d'un lancement à l'autre (somme parallèle
sur les cœurs et opérations GPU dans l'ordre des fils ; non départagées) ; l'écart est faible à chaque semaine, mais
il s'ajoute d'une semaine à l'autre, puisque chaque semaine part de l'état rendu par la précédente.

### SG 33 estimé et SG 36 estimé : ce que sont ces lignes

`--keep-best` rend **l'itéré 0, l'état de départ de la semaine, à SG 31, 33 et 36** (`keep-best: iterate 0
restored` dans `fit31_lbm.log`, `fit33_lbm.log` et `fit36_lbm.log`) : à ces semaines, l'ajustement n'abaisse pas
l'écart rigide, qui monte au fil des itérations (SG 33 : 1,833 au départ, 1,838 à l'itération 8). La ligne
« croissance estimée » de SG 33 et de SG 36 est donc l'état de la semaine précédente déplacé par la chaîne de
référence avec les corrections de croissance de la semaine d'avant, pas un ajustement de la semaine. À SG 34 et 35, l'itéré
rendu est le 4e, pour 1,980 et 2,074 mm contre un départ de 1,981 et 2,075 : un gain de 0,001 mm. De SG 33 à 36,
l'ajustement n'améliore donc pas l'écart ; SG 32 est la dernière semaine ajustée (1,653 → 1,638 mm).

- **SG 33, écart avec l'article** (corrélation 0,845 contre 0,859, profondeur 1,407 contre 1,434, RMS 0,30 %) : la
  cause n'est pas isolée. Ce qui est établi : le départ de la semaine se reproduit à quatre chiffres (ci-dessus), donc
  l'écart ne vient pas du calcul de la semaine mais de l'état hérité de SG 32 ; or les itérations d'une même
  semaine divergent d'un run à l'autre dans les mêmes proportions (0,24 % de perte, 0,002 mm d'écart rigide en
  7 itérations). Hypothèse la plus économique : la variation d'un run à l'autre, accumulée de SG 22 à 32. Pour la
  trancher, il faudrait rejouer SG 31 à 33 deux fois (environ 8 h) et comparer les états rendus ; non fait.
- **SG 36, deux valeurs à garder côte à côte** (écart rigide RMS, p95 en mm, corrélation de courbure, profondeur de
  sillon en mm, indice de plissement relatif) :

  | SG 36 estimé | RMS | p95 | corr. | prof. | IG |
  |---|---|---|---|---|---|
  | article (`out/full/fit36_lbmf`, chaîne lobaire antérieure ; absente de la PGX, valeurs de `table_metrics.json`) | 2,096 | 3,459 | 0,874 | 1,677 | 0,847 |
  | chaîne `paper_chain` régénérée (`out/paper/fit36_lbm`) | 2,152 | 3,517 | 0,827 | 1,535 | 0,821 |

  La ligne publiée n'est pas régénérable par le dépôt (`out/full` n'existe ni sur la PGX ni dans `garage:dev-gyroxide/out`) ; la chaîne
  régénérée l'est (script ci-dessus) mais est un peu moins bonne. **À garder dans l'article : la chaîne régénérée.**
  C'est celle que le script reproduit, d'un seul protocole de SG 22 à 36 (`paper_chain.sh`), et la seule dont les
  cinq semaines de la Table 1 se lisent dans les mêmes dossiers. Le coût : SG 36 passe de 2,096 à 2,152 mm
  (corrélation de 0,874 à 0,827), et la phrase de l'article sur SG 36 est à relire ; le texte de l'article n'a pas
  été modifié. La décision reste à François.
- **Persistance SG 26 de l'article** : 0,907 mm publié contre 1,008 mm pour la définition cohérente (atlas SG 25 et
  SG 26 tous deux à l'échelle), p95 1,448 contre 1,591 ; la cellule publiée est à corriger (mélange d'un atlas SG 25
  brut et d'un atlas SG 26 à l'échelle, qui redonne 0,917 mm).

### Sélection de l'itéré (tâche 2)

`adjoint_week --keep-best` garde l'itéré de plus faible écart rigide au niveau le plus fin, qui est aussi la mesure
d'évaluation : on choisit sur ce qu'on mesure. Nouvelle option `--select-by rigid|loss|last` (avec `--keep-best` ;
défaut `rigid`, le comportement d'avant, résultats publiés inchangés) : `loss` garde l'itéré de coût L minimal
(perte de forme + régularisation) parmi ceux du dernier niveau, départ du niveau compris, sans regarder la mesure
d'évaluation ; `last` garde le dernier. Le coût d'un niveau n'est comparable qu'à l'intérieur du niveau (les niveaux
s'ajoutent à la perte), d'où la restriction. Vérifiée en fonctionnement sur SG 22 (4 + 4 itérations, coût décroissant,
`loss` = dernier itéré, écart rigide 0,020 mm ; chemin « un itéré antérieur est restauré » non exercé : aucun cas
du genre dans ce court test ; il l'est par le test de `tools/select_iterate.py`, qui reproduit la règle sur journal).

**Refaire la Table 1 avec `loss` : fait après coup, sans rejouer la chaîne.** Comme tous les itérés sont dans les
journaux et sur disque, `tools/select_iterate.py out/paper/fit{22..36}_lbm.log` donne l'itéré que chaque règle aurait
rendu et son écart rigide ; `gyroxide eval out/paper/fit<SG>_lbm/x_<k>.npy` donne la ligne complète de la Table 1.
Pas de rejeu de chaîne : en chaîne, la semaine suivante partirait de l'itéré choisi (27,6 h de calcul, hors de portée
d'un lancement) ; l'effet de la règle sur une semaine donnée, à départ égal, est borné ci-dessous.

| SG | 26 | 28 | 30 | 31 | 32 | 33 | 34 | 35 | 36 |
|---|---|---|---|---|---|---|---|---|---|
| écart rigide, `rigid` (mm) | 0,343 | 0,687 | 1,137 | 1,427 | 1,638 | 1,833 | 1,980 | 2,074 | 2,152 |
| écart rigide, `loss` (mm) | 0,343 | 0,687 | 1,137 | 1,427 | 1,638 | 1,838 | 1,986 | 2,081 | 2,155 |
| écart rigide, `last` (mm) | 0,343 | 0,687 | 1,137 | 1,427 | 1,639 | 1,838 | 1,988 | 2,081 | 2,155 |

Les deux règles coïncident de SG 22 à 32 (même itéré, ou à 0,001 mm). À SG 33–36, `loss` rend un itéré ajusté au
lieu de l'état de départ, 0,3 % plus loin de l'atlas (0,003 à 0,007 mm). Lignes complètes de la Table 1 (écart
rigide RMS et p95 en mm, corrélation, profondeur en mm, indice de plissement) :

| SG | règle | RMS | p95 | corr. | prof. | IG |
|---|---|---|---|---|---|---|
| 33 | `rigid` (départ, itéré 0) | 1,833 | 3,030 | 0,845 | 1,407 | 0,872 |
| 33 | `loss` (itéré 8) | 1,838 | 3,032 | 0,849 | 1,413 | 0,874 |
| 36 | `rigid` (départ, itéré 0) | 2,152 | 3,517 | 0,827 | 1,535 | 0,821 |
| 36 | `loss` (itéré 60) | 2,155 | 3,491 | 0,854 | 1,584 | 0,834 |

SG 26, 28 et 30 : identiques à trois décimales. **Conclusion** : la sélection sur la mesure d'évaluation ne
gonfle pas la Table 1 de façon sensible (au plus 0,3 % sur l'écart, à départ égal) ; sélectionner sur le coût L est
même un peu meilleur sur la corrélation et la profondeur à SG 36 (0,854 contre 0,827 ; 1,584 contre 1,535 mm), parce
que l'itéré 0 n'est alors pas l'itéré rendu. Recommandation : `loss` pour la version de référence (c'est le critère
qui est minimisé et il ne regarde pas l'atlas de la semaine évaluée). Une chaîne refaite avec `loss` reste à
produire pour confirmer l'effet cumulé.

### Variabilité d'une exécution à l'autre : SG 32 → 33 (E33, tranche 1)

Trois répétitions du même ajustement (mêmes entrées que `paper_chain.sh` : état de départ `ckpt_w33_from_lbm33`, loi de
SG 32, options identiques, `--select-by loss`), lancées ensemble le 9 novembre : `tools/variabilite_sg33.sh <n>`,
sorties `out/variabilite/rep<n>/fit33_lbm` ; la chaîne d'origine (`out/paper/fit33_lbm`, sélection `rigid`) en regard.
Itérations (perte de forme + régularisation, écart rigide en mm) :

| itération | origine | rép. 1 | rép. 2 | rép. 3 |
|---|---|---|---|---|
| 1 | 3,238936 / 1,834 | 3,238936 / 1,834 | 3,238936 / 1,834 | 3,238936 / 1,834 |
| 5 | 3,213938 / 1,834 | 3,213938 / 1,834 | 3,213935 / 1,834 | 3,213938 / 1,834 |
| 6 | 3,216410 / 1,837 | 3,216410 / 1,837 | 3,216514 / 1,837 | 3,216516 / 1,837 |
| 7 | 3,218859 / 1,838 | 3,218858 / 1,838 | 3,219406 / 1,838 | 3,219409 / 1,838 |
| 8 | 3,219653 / 1,838 | 3,219654 / 1,838 | 3,225379 / 1,839 | 3,225380 / 1,839 |

**Les quatre exécutions sont identiques à six chiffres jusqu'à l'itération 5, puis la trajectoire bifurque à l'itération
6 à 8** (écart de perte de 3e-5, puis de 0,18 % à l'itération 8) : la répétition 1 suit l'origine (le premier niveau, à
lissage 10, s'arrête après 9 itérations et le second niveau commence à 4,2269), les répétitions 2 et 3 prennent un autre
pas dans la recherche linéaire à l'itération 7 et poursuivent le premier niveau jusqu'à ses 30 itérations (perte de
3,13 à l'itération 29). L'écart rigide, lui, ne bouge pas : il ne diffère que de 0,001 mm entre exécutions à une même
itération (1,838 contre 1,839 à l'itération 8, 1,836 à l'itération 15 et 20 pour les répétitions 2 et 3). **Le
non-déterminisme change donc le chemin (nombre d'itérations, niveau atteint) bien plus que l'écart rigide à une
itération donnée.** Les trois répétitions ont fini (10 novembre) : la sélection `loss` rend l'itéré 8 (répétition 1, 1er niveau arrêté à
9 itérations, 11 au total), l'itéré 33 (répétition 2) et l'itéré 44 (répétition 3) ; `gyroxide eval` de chacun
(`out/variabilite/eval/rep<n>_estimated_33.json`) donne les états finaux :

| SG 33 | RMS (mm) | p95 (mm) | corr. | prof. (mm) | IG |
|---|---|---|---|---|---|
| origine (`rigid`, départ) | 1,8329 | 3,0300 | 0,8447 | 1,4072 | 0,8721 |
| rép. 1 (itéré 8) | 1,8377 | 3,0320 | 0,8492 | 1,4135 | 0,8742 |
| rép. 2 (itéré 33) | 1,8388 | 3,0192 | 0,8617 | 1,4311 | 0,8787 |
| rép. 3 (itéré 44) | 1,8376 | 3,0178 | 0,8617 | 1,4315 | 0,8789 |
| **étendue des 3 répétitions** | **0,0012 (0,07 %)** | **0,0142 (0,5 %)** | **0,0125 (1,5 %)** | **0,0181 (1,3 %)** | **0,0047 (0,5 %)** |

Les répétitions 2 et 3 finissent à 0,002 (corrélation) et 0,0004 (profondeur) l'une de l'autre : la bifurcation ne
sépare en pratique que deux chemins (arrêt du premier niveau à 9 itérations, ou poursuite jusqu'à 30). **Seuil de gain
pour les lots suivants (SG 33, un seul départ, trois répétitions, donc un minimum) : écart rigide RMS 0,002 mm
(0,1 %), p95 0,015 mm (0,5 %), corrélation de courbure 0,013 (1,5 %), profondeur de sillon 0,02 mm (1,3 %), indice de
plissement 0,005 (0,5 %).** Un écart plus petit n'est pas un gain. Avec trois répétitions l'étendue sous-estime sans
doute l'étendue vraie ; elle ne dit rien de l'accumulation sur la chaîne (SG 22 → 36), où l'écart de départ de chaque
semaine se propage : les écarts de chaîne se jugent contre ce seuil sans le garantir. Ce seuil vaut en attendant que le
non-déterminisme du contact soit traité (étape à part, après P03).

**D'où vient le non-déterminisme** (non corrigé) :
- `adjoint_week` ne contient aucun parallélisme sur CPU (ni `rayon` ni fils : sommes en f64 séquentielles) ; tout le
  calcul physique tourne sur le GPU (wgpu, f32).
- Deux processus lancés sur le même état de départ donnent **les mêmes chiffres à tous les chiffres imprimés** pour le
  départ, le gradient (CG de 302 itérations), l'adjoint, la symétrie de K et le test du gradient (`--diag`, 9 novembre,
  `out/variabilite/diag`) ; un produit K·v répété dans le même processus est identique au bit (écart 0). Le gradient
  analytique de la perte coïncide avec les différences finies à 1e-6 (rapport 0,999999).
- Avec le contact désactivé (`enabled = false`, `configs/mu_test/mu2_full_paper_carry_lbm33_nocontact.toml`), deux
  processus donnent **les mêmes quatre premières itérations à tous les chiffres imprimés** (3,220106 ; 3,215240 ;
  3,208265 ; 3,201372, mêmes nombres d'itérations de CG). Avec le contact, les itérations 2 et suivantes diffèrent d'un
  processus à l'autre (3,215237 contre 3,215431 à l'itération 2 dans le premier rejeu).
- Piste la plus probable, **non démontrée** : le contact (liste de candidats et accumulation des forces de contact par
  `scatter` sur le GPU, dont l'ordre d'addition en f32 n'est pas fixé) ; le départ n'est pas touché, parce que le contact
  n'y est pas actif. Pour trancher : rejouer plus de quatre itérations sans contact (il n'y a que quatre), ou rendre
  l'accumulation du contact déterministe et refaire la comparaison.

### Sensibilité au rapport μ_g/μ_w, croissance mesurée (E33, tranche 1)

Le rapport de la référence est μ_g/μ_w = 2 (`mu_gray = 1`, `mu_white = 0,5`). Étude sur le seul bras mesuré
(`tools/remodel_chain.py --alpha 0`, SG 22 à 36, configurations `configs/mu_test/mu_r<tag>_s.toml`, sorties
`out/remodel_r<tag>`) à μ_g/μ_w = 0,5 (`mu_white = 2`), 0,857 (`mu_white = 1,167`, la loi d'origine) et 1
(`mu_white = 1`). Les étiquettes `r0500`, `r0857`, `r1000` des dossiers sont ces rapports μ_g/μ_w × 1000. Les trois
chaînes arrivent à SG 36 sans élément retourné ni arrêt (écart rigide de la chaîne à SG 36 : 2,806 mm pour la référence,
2,683 / 2,665 / 2,613 mm pour 1 / 0,857 / 0,5). Table 1 (croissance mesurée, `gyroxide eval`, mêmes cibles) face à la
référence ; chaque cellule est la valeur puis son écart relatif à la référence :

```
 SG bras            RMS              p95             corr             prof               IG        
 26 ref           0.520   +0.0%    1.049   +0.0%    0.837   +0.0%    0.644   +0.0%    0.975   +0.0%
 26 mug_mw_0.5    0.511   -1.7%    1.036   -1.3%    0.835   -0.2%    0.631   -2.1%    0.971   -0.4%
 26 mug_mw_0.857    0.513   -1.2%    1.041   -0.8%    0.836   -0.1%    0.635   -1.4%    0.972   -0.3%
 26 mug_mw_1      0.514   -1.1%    1.042   -0.6%    0.836   -0.1%    0.637   -1.1%    0.973   -0.2%
 28 ref           1.193   +0.0%    2.348   +0.0%    0.657   +0.0%    0.743   +0.0%    0.933   +0.0%
 28 mug_mw_0.5    1.133   -5.1%    2.307   -1.7%    0.650   -0.9%    0.708   -4.7%    0.922   -1.1%
 28 mug_mw_0.857    1.148   -3.8%    2.322   -1.1%    0.653   -0.6%    0.719   -3.1%    0.925   -0.8%
 28 mug_mw_1      1.154   -3.3%    2.326   -0.9%    0.653   -0.5%    0.723   -2.7%    0.926   -0.7%
 30 ref           1.866   +0.0%    3.418   +0.0%    0.493   +0.0%    0.829   +0.0%    0.874   +0.0%
 30 mug_mw_0.5    1.753   -6.0%    3.344   -2.2%    0.479   -2.8%    0.763   -8.0%    0.855   -2.2%
 30 mug_mw_0.857    1.800   -3.5%    3.389   -0.8%    0.484   -1.8%    0.782   -5.7%    0.860   -1.6%
 30 mug_mw_1      1.811   -2.9%    3.397   -0.6%    0.485   -1.5%    0.789   -4.9%    0.862   -1.4%
 33 ref           2.532   +0.0%    4.397   +0.0%    0.369   +0.0%    0.990   +0.0%    0.798   +0.0%
 33 mug_mw_0.5    2.368   -6.5%    4.281   -2.6%    0.348   -5.7%    0.830  -16.2%    0.765   -4.1%
 33 mug_mw_0.857    2.407   -4.9%    4.310   -2.0%    0.354   -3.9%    0.874  -11.7%    0.774   -3.0%
 33 mug_mw_1      2.418   -4.5%    4.318   -1.8%    0.357   -3.2%    0.892   -9.9%    0.777   -2.6%
 36 ref           2.785   +0.0%    4.829   +0.0%    0.323   +0.0%    1.076   +0.0%    0.755   +0.0%
 36 mug_mw_0.5    2.617   -6.0%    4.688   -2.9%    0.298   -7.9%    0.867  -19.4%    0.717   -5.1%
 36 mug_mw_0.857    2.660   -4.5%    4.718   -2.3%    0.307   -5.1%    0.922  -14.4%    0.727   -3.8%
 36 mug_mw_1      2.674   -4.0%    4.719   -2.3%    0.310   -4.2%    0.942  -12.4%    0.731   -3.3%
```

**Lecture** : plus la substance blanche est raide devant la grise (μ_g/μ_w décroît de 2 à 0,5), plus le modèle plisse
moins : la profondeur de sillon baisse de 12 % (rapport 1) à 19 % (0,5) à SG 36, la corrélation de courbure de 4 à 8 %,
l'écart rigide de 3 à 6 % (le modèle moins plissé est un peu plus près de l'atlas en écart RMS, plus loin en profondeur et
en corrélation). Les écarts de profondeur de SG 33 et 36 (10 à 19 %) et de corrélation (3 à 8 %) dépassent de loin
l'écart rigide entre exécutions (0,001 mm, soit moins de 0,1 %) ; l'écart rigide RMS (3 à 6 %) aussi. **Une valeur
unique de μ_g/μ_w dans les trois bras de la Table 1 déplace donc les lignes de plus que le bruit d'exécution à SG 30 et
après**, surtout en profondeur de sillon ; à SG 26 les écarts (≤ 2 %) sont de l'ordre de la variation de la chaîne.
Ce qui n'est pas fait : la loi d'origine à μ_g/μ_w = 2.

### Sensibilité au rapport μ_g/μ_w, chaîne estimée à 0,857 (E33)

Chaîne estimée complète (SG 22 à 36) à μ_g/μ_w = 0,857 : `TAG=_r0857 REMODEL=out/remodel_r0857
CFG_BASE=configs/mu_test/mu2_full_r0857.toml SELECT=loss tools/paper_chain.sh` (sorties `out/paper_r0857`, journal
`out/sensibilite/paper_r0857.log`), terminée sans élément retourné. Table 1 estimée (`gyroxide eval`, mêmes cibles,
`tools/sensibilite_table.py --label estimated`) face à la référence (`ref` : chaîne publiée `out/paper`, sélection
`rigid` ; `ref_loss` : le même départ avec l'itéré de la sélection `loss`, pour que la comparaison avec la chaîne à
0,857, en `loss`, ne mélange pas deux règles de sélection) ; chaque cellule : valeur puis écart à `ref` :

```
 SG bras            RMS              p95             corr             prof               IG
 26 ref           0.343   +0.0%    0.621   +0.0%    0.935   +0.0%    0.694   +0.0%    0.996   +0.0%
 26 ref_loss      0.343   +0.0%    0.621   +0.0%    0.935   +0.0%    0.694   +0.0%    0.996   +0.0%
 26 mug_mw_0.857  0.331   -3.7%    0.605   -2.7%    0.931   -0.4%    0.691   -0.4%    0.993   -0.3%
 28 ref           0.687   +0.0%    1.239   +0.0%    0.910   +0.0%    0.909   +0.0%    0.977   +0.0%
 28 ref_loss      0.687   +0.0%    1.239   +0.0%    0.910   +0.0%    0.909   +0.0%    0.977   +0.0%
 28 mug_mw_0.857  0.654   -4.7%    1.205   -2.7%    0.901   -1.0%    0.885   -2.5%    0.970   -0.8%
 30 ref           1.136   +0.0%    1.965   +0.0%    0.895   +0.0%    1.155   +0.0%    0.943   +0.0%
 30 ref_loss      1.136   +0.0%    1.965   +0.0%    0.895   +0.0%    1.155   +0.0%    0.943   +0.0%
 30 mug_mw_0.857  1.118   -1.6%    1.980   +0.8%    0.849   -5.1%    1.052   -8.9%    0.915   -3.0%
 33 ref           1.833   +0.0%    3.030   +0.0%    0.845   +0.0%    1.407   +0.0%    0.872   +0.0%
 33 ref_loss      1.838   +0.3%    3.032   +0.1%    0.849   +0.5%    1.413   +0.5%    0.874   +0.2%
 33 mug_mw_0.857  1.735   -5.3%    2.934   -3.2%    0.845   -0.0%    1.312   -6.8%    0.847   -2.9%
 36 ref           2.152   +0.0%    3.517   +0.0%    0.827   +0.0%    1.535   +0.0%    0.821   +0.0%
 36 ref_loss      2.155   +0.1%    3.491   -0.7%    0.854   +3.3%    1.584   +3.2%    0.834   +1.5%
 36 mug_mw_0.857  1.942   -9.8%    3.187   -9.4%    0.882   +6.6%    1.578   +2.8%    0.821   -0.1%
```

**Lecture.** Face au seuil de gain de la variabilité (RMS 0,1 %, p95 0,5 %, corrélation 1,5 %, profondeur 1,3 %, IG
0,5 %), presque toutes les cellules de SG 28 à 36 sortent du bruit. À SG 36, la chaîne estimée à 0,857 est plus près de
l'atlas (écart rigide RMS −9,8 %, p95 −9,4 %, soit 0,21 mm sur 2,15), mieux corrélée en courbure (+6,6 %, +3,2 % face à
`ref_loss`), et sa profondeur de sillon est à +2,8 % de `ref` (−0,4 % face à `ref_loss`, dans le seuil) ; à SG 30 et 33,
elle est en revanche **moins profonde** (−8,9 % puis −6,8 %) et moins plissée (IG −3,0 % puis −2,9 %). Le signe de
l'effet change donc d'une semaine à l'autre, contrairement au bras mesuré où la profondeur baissait de façon régulière
(−14 % à SG 36) : dans la chaîne estimée, la loi ajustée compense en partie le changement de matériau (hypothèse non testée : les
coefficients se réajustent à chaque semaine pour coller à l'atlas), ce qui ne dit pas que le rapport est sans effet. Réserves : une seule chaîne par rapport (pas de répétition de la chaîne entière, dont l'étendue n'est pas
mesurée) ; la sélection `loss` des deux côtés n'est comparée qu'à `ref_loss`, dont le départ est celui de la chaîne
publiée et non le résultat d'une chaîne refaite ; la loi d'origine à μ_g/μ_w = 2 n'est pas faite.

**Conséquence pour la Table 1 de l'article** (décision de François attendue) : les trois bras (mesuré, estimé,
persistance) partagent aujourd'hui μ_g/μ_w = 2. Passer à 0,857 pour tous déplacerait la ligne estimée à SG 36 de −10 %
sur l'écart rigide et de +3 à +7 % sur la corrélation, et celle du bras mesuré de −14 % sur la profondeur et de −4,5 %
sur l'écart rigide (tableau précédent) ; l'effet sur la conclusion de l'article (estimation contre persistance) n'est pas mesuré
ici : la persistance n'a pas été refaite à 0,857.

### Table 1 à μ_g/μ_w = 0,857 : valeur de référence (E33, décision de François du 10 novembre)

Décision : **μ_g/μ_w = 0,857 (loi d'origine) dans les trois bras**, les chiffres à 2 restent comme étude de sensibilité.
Le bras « persistance » de la Table 1 (`gyroxide eval --persistence` : atlas w−1 aligné rigidement contre l'atlas w) ne
fait intervenir aucun matériau : **il ne dépend pas de μ_g/μ_w et il n'y a rien à refaire pour lui** ; l'étape demandait
de le refaire par `tools/full_chain.sh`, ce qui est le bras « persistance équitable » (modèle réinitialisé sur l'atlas
w−1, E35, en attente d'une décision) et non cette ligne. Les deux autres bras à 0,857 existaient déjà (mesuré :
`out/remodel_r0857`, estimé : `out/paper_r0857`, sélection `loss`) ; tableau complet dans
`out/scorecard/t1_r0857/table.md` (et `.csv`, `.png`) sur la PGX. Écart rigide RMS aux sommets (mm), corrélation de
courbure, profondeur de sillon du modèle (mm) ; la profondeur de l'atlas de la semaine est de 0,75 / 1,03 / 1,41 / 2,02 / 2,36 mm à
SG 26 / 28 / 30 / 33 / 36 (`out/scorecard/t1/estimated_<SG>.json`) :

| SG | persistance | estimée, 0,857 | estimée, 2 | mesurée, 0,857 | mesurée, 2 |
|---|---|---|---|---|---|
| 26 | 1,01 / 0,976 / 0,67 | 0,33 / 0,931 / 0,69 | 0,34 / 0,935 / 0,69 | 0,51 / 0,836 / 0,64 | 0,52 / 0,837 / 0,64 |
| 28 | 1,00 / 0,962 / 0,88 | 0,65 / 0,901 / 0,89 | 0,69 / 0,910 / 0,91 | 1,15 / 0,653 / 0,72 | 1,19 / 0,657 / 0,74 |
| 30 | 1,06 / 0,961 / 1,19 | 1,12 / 0,849 / 1,05 | 1,14 / 0,895 / 1,15 | 1,80 / 0,484 / 0,78 | 1,87 / 0,493 / 0,83 |
| 33 | 0,82 / 0,964 / 1,85 | 1,74 / 0,845 / 1,31 | 1,83 / 0,845 / 1,41 | 2,41 / 0,354 / 0,87 | 2,53 / 0,369 / 0,99 |
| 36 | 0,42 / 0,986 / 2,27 | 1,94 / 0,882 / 1,58 | 2,15 / 0,827 / 1,53 | 2,66 / 0,307 / 0,92 | 2,78 / 0,323 / 1,08 |

Les « estimée, 2 » sont la référence du 9 novembre (chaîne publiée, sélection `rigid`) ; l'écart des deux sélections à SG 36
est donné plus haut. **Conclusion estimation contre persistance à 0,857** : elle ne change pas par rapport à 2. Sur
l'écart rigide, l'estimation bat la persistance à SG 26 et 28 (0,33 contre 1,01 ; 0,65 contre 1,00), est à égalité
à SG 30 (1,12 contre 1,06, 1,14 à 2) et la persistance gagne à SG 33 et 36 (0,82 et 0,42 contre 1,74 et 1,94) ; sur la
corrélation de courbure la persistance gagne à toutes les semaines (0,96 à 0,99 contre 0,85 à 0,93). Le changement de
rapport déplace l'estimation de moins de 10 % (écart rigide) et ne change le classement à aucune semaine. La persistance
simple prédit une semaine, l'estimation est une chaîne depuis SG 21 : la comparaison à égalité d'information est celle de
la persistance équitable (E35). Seuil de variabilité d'E33 (écart rigide 0,1 %, corrélation 1,5 %, profondeur 1,3 %) :
presque tous les écarts entre 0,857 et 2 le dépassent, surtout à SG 36 (−9,8 % sur l'écart rigide).

### Persistance équitable : état de référence sans contrainte (E35, porte, 10 novembre)

**Ce qu'on veut.** Le bras « modèle réinitialisé sur l'atlas w−1 » : la géométrie de l'atlas à la semaine w−1 est l'état
de référence sans contrainte (le modèle ne sait pas d'où elle vient), on lui applique une semaine de croissance
(mesurée de w−1 à w, puis estimée) et on compare à l'atlas w ; il se lit face à la persistance simple (atlas w−1 comme
prédiction de l'atlas w), à égalité d'information. Il faut pour cela un maillage tétraédrique dont la surface est celle
de l'atlas w−1 (pial et substance blanche, mêmes 32 492 sommets que SG 21, correspondance sommet à sommet : les
fichiers `fetal.week<w>.left.{pial,wm}.surf.vtk`), des tables nodales (a, H, cœur) pour la semaine w, et un état qui
n'est pas contraint (sans contrainte = les contraintes élastiques sont nulles dans cet état).

**Ce qui est commun aux deux options.** Pour chaque w−1 de 25 à 35 : surface pial = atlas w−1 ; surface blanche =
`wm` de w−1 ; tables de la semaine : a(w) = croissance mesurée de la surface de w−1 à w (aire locale), H(w) = distance
pial–blanc de l'atlas w, comme `tools/atlas_nodal_tables.py` mais relatives à w−1 et non à SG 21 ; la chaîne s'arrête
après une semaine (un seul pas de croissance, pas de report de correction) ; mesure par `gyroxide eval` (écart rigide,
corrélation, profondeur), SG 26 à 36, face à la persistance du même protocole.

**Option A : maillage de SG 21 déplacé.** Les sommets de surface du maillage de référence (115 778 nœuds,
610 828 tétraèdres) prennent les positions de l'atlas w−1 ; les nœuds intérieurs suivent par extension harmonique du
déplacement (outil d'`atlas_core_tensors.py`, déjà employé). Cœur : le tenseur de la semaine w−1 → w mesuré sur les
surfaces blanches, étendu de même. + Pas de remaillage, noeuds et tétraèdres identiques d'une semaine à l'autre,
tables transportées sans interpolation, quelques minutes de préparation par semaine. − Les tétraèdres sont ceux de
SG 21 déformés jusqu'à SG 35 : l'extension harmonique ne garantit aucun tétraèdre non retourné, et les tétraèdres
fortement déformés portent des contraintes élastiques initiales (déformation non mesurée ici) ; il faudrait compter les éléments retournés
et relâcher l'état (`--relax0`) avant de mesurer, ce qui revient à imposer une contrainte (le « sans contrainte » n'est
alors vrai qu'au sens du maillage).

**Option B : remaillage par semaine.** Un maillage TetGen (`gyroxide mesh`) par semaine w−1, depuis les surfaces pial et
blanche de l'atlas, de même résolution cible (environ 610 000 tétraèdres) ; tables a, H et cœur interpolées sur ce
maillage depuis les sommets de surface (même correspondance), nœuds intérieurs par plus proche sommet de surface comme
`adjoint_prep.py`. + L'état de référence est exactement sans contrainte (X0 est le maillage) ; les tétraèdres sont
sains. − Onze maillages à produire et à valider (TetGen, environ 20 à 40 min chacun, non mesuré ici), des tables
interpolées plutôt que transportées, un maillage différent d'une semaine à l'autre : le bras ne se compare plus
nœud à nœud au reste de la chaîne (la comparaison à l'atlas, elle, est sur les mêmes sommets de surface).

**Recommandation : B**, parce que « sans contrainte » est la définition de l'étape et que A la contredit au premier
élément retourné ; A reste utilisable comme vérification rapide sur une ou deux semaines (SG 26 et 30) pour mesurer
l'écart entre les deux constructions. Cœur dans les deux cas : le tenseur mesuré de la semaine (cohérent avec la chaîne
mesurée) ; un cœur neutre (U = I) est une troisième variante possible mais ôte au modèle l'information de la poussée
du cœur, que la persistance simple n'a pas non plus : à trancher si François veut le bras le plus « pauvre ».
Coût attendu après décision : B, environ une demi-journée de maillage et de préparation (non mesurée), puis une
semaine de croissance par w (de 7 min à 5 h selon la semaine, comme les semaines de la chaîne estimée), la chaîne
estimée à un seul pas, à refaire par rapport au seuil de gain d'E33 (RMS 0,1 %, p95 0,5 %, corrélation 1,5 %, profondeur
1,3 %).

**Question pour François** (dans le fichier de l'étape E35) : option A, B (recommandée), ou A puis B ; cœur mesuré
(recommandé) ou neutre.

#### Décision du 10 novembre et résultat du bras mesuré (E35)

**Décision de François : option B** (remaillage TetGen par semaine, état exactement sans contrainte), **cœur = tenseur
mesuré** de la semaine, μ_g/μ_w = 0,857 (`mu_white` = 1,167).

**Construction** (`tools/week_reset.py`, `tools/mesh_quality.py`, `tools/reset_arm.sh`). Maillage TetGen en ligne de
commande (`/usr/bin/tetgen`, `-pq1.5/10Y`, volume maximal 3e-6 en repère normalisé) des surfaces pial et blanche de
l'atlas w−1 ; tables a (croissance mesurée de w−1 à w), H (épaisseur de l'atlas w) et cœur (tenseur mesuré) interpolées
depuis les sommets de surface. Une semaine de croissance : équilibre par Newton-Krylov à pas de Levenberg-Marquardt
(`adjoint_week --rigid --cumulative --theta0-table --relax0 0 --newton 120 --lm --newton-cg 800 --iters 0`, sans
ajustement), puis `gyroxide eval` contre l'atlas w ; la persistance simple est évaluée dans le même repère (atlas w−1 brut
contre atlas w brut). Semaines de départ 25, 27, 29, 32, 35 (lignes SG 26, 28, 30, 33, 36).

**Maillages** : 139 620 à 271 534 nœuds (784 000 à 1 631 000 tétraèdres) ; volume minimal 5e-9 à 1,5e-8 ; aucun élément
retourné à l'équilibre. Qualité (maillage de SG 21 par la même commande) : angle dièdre minimal sous 5° pour 0,00 % des tétraèdres (0,09 % pour le
maillage de référence), 2,3 couches de tétraèdres dans l'épaisseur corticale (médiane, comme la référence) ; pour la
semaine de départ 35, 0,01 % sous 5° (minimum 0,37°) ; détail par semaine dans `out/reset_r0857/w<p>/qualite.txt`.

**Résultat (bras mesuré)** : écart rigide RMS aux sommets (mm) / corrélation de courbure / profondeur de sillon du
modèle (mm), `out/reset_r0857/scorecard/{measured,persistence}_<SG>.json` ; la chaîne mesurée depuis SG 21 est celle de la
Table 1 à 0,857 (`out/scorecard/t1_r0857/measured_<SG>.json`) :

| SG | persistance (même repère) | réinitialisée, mesurée | chaîne mesurée depuis SG 21 | gain réinit. / persistance (écart rigide) |
|---|---|---|---|---|
| 26 | 1,02 / 0,976 / 0,68 | 0,20 / 0,984 / 0,71 | 0,51 / 0,836 / 0,64 | -80 % |
| 28 | 0,98 / 0,962 / 0,89 | pas d'équilibre (table de l'atlas 27 → 28, E69) | 1,15 / 0,653 / 0,72 | — |
| 30 | 0,99 / 0,961 / 1,20 | 0,36 / 0,973 / 1,27 | 1,80 / 0,484 / 0,78 | -64 % |
| 33 | 0,77 / 0,964 / 1,84 | 0,32 / 0,972 / 1,89 | 2,41 / 0,354 / 0,87 | -58 % |
| 36 | 0,39 / 0,986 / 2,25 | 0,20 / 0,989 / 2,27 | 2,66 / 0,307 / 0,92 | -48 % |

La profondeur de sillon de l'atlas est de 0,76 / 1,41 / 2,00 / 2,33 mm à SG 26 / 30 / 33 / 36. Le bras réinitialisé bat la
persistance simple à toutes les semaines mesurées, de 48 % (SG 36) à 80 % (SG 26) sur l'écart rigide, très au-delà du
seuil de variabilité d'E33 (écart rigide 0,1 %, p95 0,5 %, corrélation 1,5 %, profondeur 1,3 %), et sa corrélation de
courbure (0,97 à 0,99) est au niveau de celle de la persistance. Il est aussi plus près de l'atlas que la chaîne mesurée
depuis SG 21, dont l'écart rigide grandit de 0,51 à 2,66 mm : l'erreur de la chaîne est celle de l'accumulation, non
d'une semaine. **Réserve** : la croissance « mesurée » est ajustée sur l'atlas w lui-même (table a), ce bras
mesure donc ce que le modèle sait faire d'une semaine de croissance parfaitement connue, pas une prédiction ; la
comparaison à égalité d'information avec la persistance, qui ignore la croissance, est celle du bras **estimé**
(non fait, voir plus bas). La profondeur de sillon du modèle est inférieure de 3 à 10 % à celle de l'atlas (×0,974 à ×0,900).

**SG 28 (semaine de départ 27) : pas d'équilibre, pas de résultat (E35, E69).** Avec le protocole des autres semaines
(`--relax0 0`, Newton-LM), le Newton ne bouge pas (|F| 3,027e-2 → 3,027e-2, même résultat sur un maillage voisin). E69
(3 décembre) en a établi la cause :

- **un défaut numérique, corrigé** (`adjoint_week`, branche `e69-equilibre-sg28`) : `set_state` ne reconstruit pas les
  paires de contact ; sans pas amorti, |F| de départ et le premier Newton utilisaient des paires périmées, la recherche
  linéaire des paires rafraîchies (limite de la recherche quand α → 0 : 4,4e-2 contre 3,027e-2 de référence ; aucun pas
  ne pouvait être accepté). Corrigé, un pas passe (4,448e-2 → 4,278e-2), puis le Newton bloque de nouveau ;
- **la cause de fond, dans la table de croissance de l'atlas** : un foyer de 64 sommets d'un seul tenant (environ
  3 × 4 × 5 mm) où l'atlas contracte la surface de SG 27 à 28 : a jusqu'à −0,166 (√(aire 28 / aire 27) − 1 brut : −0,24
  en moyenne, −0,32 au minimum, le minimum de toute la surface ; 64 sommets sous −0,1 contre 0, 8 et 5 pour 26 → 27,
  28 → 29 et 31 → 32, dont les minimums sont −0,075, −0,107 et −0,108). Aux mêmes sommets, a vaut +0,10 à SG 29 et +0,13
  à SG 32 : contraction transitoire, très probablement un défaut de correspondance des sommets de l'atlas entre SG 27
  et 28, pas une croissance ;
- **le mécanisme** : cette compression rend l'état instable ; le CG rencontre une courbure négative, et le pas de Newton
  (|δ| = 1,43 en unités normalisées) se concentre à 85 % (|δ|²) à moins de 3 mm du foyer, où |F| monte à 7e3 pour α = 1.
  La force de départ, elle, est diffuse (2 % près du foyer). Autocontacts du maillage de départ, connexité et NaN des
  tables : écartés.

Décision de François (3 décembre) : relaxation amortie avant Newton (`--relax0 3000`), table inchangée ; sinon ligne vide.
La relaxation diverge (état NaN après les 3000 pas amortis, `out/E69/sg28/run.log`) : **la ligne SG 28 reste vide** ; la
table 27 → 28 de l'atlas n'est pas utilisable telle quelle pour ce bras (la corriger changerait la croissance mesurée,
donc la définition). Diagnostic : `out/E69/diag{,2,3}/` (`NEWTON_DEBUG`, `NEWTON_DUMP`).

#### Bras estimé réinitialisé : conception (E70, porte, 3 décembre)

**Ce qu'on veut.** Le bras mesuré (E35) bat la persistance de 48 à 80 % mais lit sa croissance sur l'atlas visé : les
tables a (aire de w−1 à w), H (épaisseur de l'atlas w) et le cœur (tenseur w−1 → w) contiennent la cible. Le bras
**estimé** doit prédire l'atlas w **sans rien en lire** : tout ce qui entre dans la semaine w−1 → w vient des atlas
≤ w−1. C'est la seule comparaison à égalité d'information avec la persistance simple (atlas w−1 pris pour l'atlas w).

**Ce qui ne change pas.** Option B (maillage TetGen de l'atlas w−1, état sans contrainte, `tools/week_reset.py`), cœur
mesuré (sur la semaine connue), μ_g/μ_w = 0,857, même équilibre que le bras mesuré (`adjoint_week --rigid --cumulative
--theta0-table --relax0 0 --newton 120 --lm --newton-cg 800 --iters 0`, avec le correctif des paires de contact d'E69),
même évaluation (`gyroxide eval` contre l'atlas w, sur les 32 492 sommets, mêmes cibles que
`out/reset_r0857/scorecard/persistence_<SG>.json`), même seuil de gain d'E33 (écart rigide 0,1 %, p95 0,5 %,
corrélation 1,5 %, profondeur 1,3 %). Semaines : **SG 26, 30, 33, 36** ; SG 28 n'a pas d'équilibre même avec la
croissance mesurée (E69 : table de l'atlas 27 → 28), sa ligne reste vide dans les trois bras.

**Construction proposée (variante 1).** Pour chaque w (semaines de départ w−1 = 25, 29, 32, 35) :

1. *Ajustement sur la semaine connue w−2 → w−1* : maillage de l'atlas w−2 (`week_reset.py w−2` ; nouveaux maillages
   SG 24, 28, 31, 34), cible l'atlas w−1. Ajustement d'une semaine avec les options de `tools/paper_chain.sh` (semaine
   SG 22 : `--absolute --multiscale 10:30,0:30 --cumulative --theta0-table --relax 300 --relax0 3000 --newton 40
   --min-growth 0 --max-step 0.05 --cg 600 --w-vertex 1 --w-normal 1 --w-lap 1 --w-area 0.5 --growth-band 0.5`, loi de
   champs `--fit-fields c,k --field-band 50 --field-law d30,d3o,un` avec les cartes de profondeur de l'atlas w−2,
   `--field-law-k` lobaire 40 modes, `--thick-mult --keep-best --select-by loss`, solveur `--newton-cg 600
   --force-tol 5e-5 --ls-tol 3e-3`, comme l'ajustement SG 22 de la chaîne). Départ de a : la table mesurée w−2 → w−1, comme
   `--theta0-table` dans la chaîne.
2. *Prédiction de w−1 → w* : maillage de l'atlas w−1 (ceux d'E35, `out/reset_r0857/w<w−1>/`), tables **reportées** :
   a(w) = a ajusté de w−2 → w−1, transporté sommet à sommet (les 32 492 sommets de surface se correspondent ; nœuds
   intérieurs par plus proche sommet, comme `adjoint_prep.py`) ; H(w) = H(w−1) × H(w−1)/H(w−2) (rapport d'épaisseur de la
   semaine précédente) ; cœur : tenseur mesuré w−2 → w−1 ; champs c, k : coefficients de la loi ajustés en 1, cartes de
   profondeur de l'atlas w−1 (comme `tools/full_chain.sh` avec `LAW=1` : coefficients reportés, cartes d'une semaine plus
   tôt). Un équilibre, sans ajustement, puis évaluation contre l'atlas w.
3. *Témoin sans ajustement (variante 2, presque gratuit)* : même prédiction avec la table **mesurée** w−2 → w−1 au lieu
   de la table ajustée (persistance de la croissance mesurée) : dit ce qu'apporte l'ajustement par rapport à un report
   brut.

Tableau visé : écart rigide RMS / corrélation / profondeur pour persistance, bras mesuré, bras estimé (et témoin), même
repère, gain face à la persistance et seuil d'E33. Réserve à écrire : la croissance d'une semaine est supposée persister
à la suivante (hypothèse de la prédiction, la même que la chaîne estimée avec `LAW=1`) ; une semaine atypique de
l'atlas (SG 27 → 28) se reporte sur la suivante.

**Coût estimé (PGX chargée : GPU partagé avec medoxide et E56).** Mesuré ailleurs : un ajustement d'une semaine de la
chaîne `paper_r0857` (115 778 nœuds) dure 33 à 76 min (SG 25 à 36 ; SG 22, premier ajustement depuis le repos, 4 h) ;
les maillages réinitialisés ont 1,5 à 2,3 fois plus de nœuds (170 000 à 272 000) ; un équilibre du bras mesuré a pris
environ 12 min par semaine au repos. Estimation : maillage et tables w−2, 10 à 20 min ; ajustement 1,5 à 4 h (taille ×2,
GPU partagé ; départ depuis le repos comme SG 22 : borne haute) ; prédiction et témoin, 2 × 15 à 45 min. **Par semaine :
2 à 5 h ; quatre semaines : 8 à 20 h**, à lancer semaine par semaine en tmux (`calc-E70`), SG 26 d'abord pour valider la
chaîne d'outils.

**Variantes** (question dans l'étape E70) :

1. **Ajustement sur w−2 → w−1, prédiction de w−1 → w avec tables reportées, témoin mesuré reporté** (ci-dessus).
   Égalité d'information exacte avec la persistance, options de `paper_chain.sh` reprises. 8 à 20 h ; code : un outil
   de report des tables (a ajusté, H, cœur, coefficients de la loi) d'un maillage réinitialisé à l'autre, petit.
2. **Témoin seul : croissance mesurée de la semaine précédente reportée, sans ajustement.** Égalité d'information, mais
   ne dit rien de l'ajustement (ni de la loi de champs) : c'est « le modèle + persistance de la croissance ». 2 à 4 h
   pour les quatre semaines (maillages w−2 et un équilibre par semaine).
3. **Ajustement sur la semaine visée (w−1 → w) depuis l'atlas w−1**, options de `paper_chain.sh` : l'analogue estimé du
   bras mesuré, sans report ; mesure ce que la loi ajustée reproduit d'une semaine, **pas** une prédiction (la cible est
   lue, comme dans le bras mesuré). 4 à 14 h. Ne répond pas au critère d'égalité d'information.

Recommandation : **1** (c'est le critère d'E35 et d'E70 ; le témoin 2 y est inclus pour un surcoût d'environ 10 %).

#### Bras estimé réinitialisé : SG 26 (E70, 3 décembre, RTX 2080 Ti)

Décision de François (3 décembre) : variante 1, SG 26 d'abord. Calcul sur la RTX (`~/scratch/v3/e70sg26_rtx.sh`, entrées
et sorties par `garage:dev-oxide/E70/`, rapatriées dans `out/E70/` de la PGX) : maillages de l'atlas 24 (129 521 nœuds,
718 600 tétraèdres) et 25 (139 620 nœuds, 783 646 tétraèdres) par `week_reset.py` ; ajustement 24 → 25 (cible atlas 25,
options de `paper_chain.sh`, équilibre de départ `--relax0 0 --lm` : |F| 2,0e-2 → 4,8e-5 ; 60 itérations, écart rigide
RMS aux sommets 0,169 → 0,154 mm sur l'atlas 25, aucun élément retourné) ; prédiction 25 → 26 par le témoin (croissance
mesurée 24 → 25 reportée, |F| 2,4e-2 → 2,2e-5) et par l'estimé (a ajusté reporté : médiane 0,041 contre 0,040 mesurée,
intervalle [−0,022 ; 0,224] ; coefficients de la loi, cartes de l'atlas 25 ; |F| 3,0e-2 → 2,5e-5), aucun élément retourné.

| SG 26 | écart rigide RMS aux sommets (mm) | p95 | corrélation de courbure | profondeur (mm ; atlas 0,76) | face à la persistance |
|---|---|---|---|---|---|
| persistance (atlas 25) | 1,015 | 1,60 | 0,976 | 0,68 | — |
| bras mesuré (E35, lit l'atlas 26) | 0,201 | 0,40 | 0,984 | 0,71 | −80 % |
| témoin : croissance mesurée 24 → 25 reportée | 0,369 | 0,67 | 0,980 | 0,70 | −64 % |
| **estimé : ajustement 24 → 25 reporté** | **0,324** | **0,60** | **0,982** | **0,73** | **−68 %** |

À égalité d'information avec la persistance (rien n'est lu sur l'atlas 26), le modèle réinitialisé prédit SG 26 avec
un écart rigide de 0,32 mm contre 1,02 mm (−68 %, très au-delà du seuil d'E33 de 0,1 %) ; l'ajustement gagne 12 % sur
le report brut de la croissance mesurée (0,369 → 0,324 mm), et la profondeur de sillon est la plus proche de l'atlas
(×0,96). Le bras mesuré, qui lit la cible, reste devant (0,20 mm) : c'est la part de l'écart due à l'hypothèse de
persistance de la croissance d'une semaine sur l'autre. Persistance identique dans les deux constructions (même cible,
même repère). Une semaine seulement : SG 30, 33, 36 à décider.

**Coût mesuré** (RTX 2080 Ti seule, GPU libre) : compilation 8 min ; maillages 10 min (CPU) ; ajustement 2 h 10
(60 itérations de 120 à 160 s) ; témoin 18 min ; estimé 28 min ; **environ 3 h de calcul par semaine** (sans la
compilation), mémoire GPU 10,3 Go sur 11. Sur la PGX chargée, compter 1,5 à 2 fois plus.

#### Bras estimé réinitialisé : quatre semaines (E70, 3 et 4 décembre, RTX)

SG 30, 33, 36 calculées à la suite sur la RTX (`~/scratch/v3/e70weeks_rtx.sh 30 33 36`, 3 décembre 20 h 53 → 22 h 51 UTC ;
maillages des atlas 28, 29, 31, 32, 34, 35 par `week_reset.py` sur la RTX, mêmes repère et atlas que la PGX ; sorties
rapatriées dans `out/E70/`). Écart rigide RMS aux sommets (mm) / corrélation de courbure / profondeur (mm), même repère que
la persistance (identique à celle d'E35 à toutes les semaines) :

| SG | atlas : profondeur | persistance | bras mesuré (E35, lit l'atlas w) | témoin (croissance mesurée w−2 → w−1 reportée) | estimé (ajustement w−2 → w−1 reporté) |
|---|---|---|---|---|---|
| 26 | 0,76 | 1,015 / 0,976 / 0,68 | 0,201 / 0,984 / 0,71 (−80 %) | 0,369 / 0,980 / 0,70 (−64 %) | **0,324 / 0,982 / 0,73 (−68 %)** |
| 28 | — | — | pas d'équilibre (E69) | — | — |
| 30 | 1,41 | 0,994 / 0,961 / 1,20 | 0,356 / 0,973 / 1,27 (−64 %) | 0,430 / 0,969 / 1,28 (−57 %) | = témoin (ajustement sans pas accepté) |
| 33 | 2,00 | 0,773 / 0,964 / 1,84 | 0,324 / 0,972 / 1,89 (−58 %) | 0,362 / 0,969 / 1,90 (−53 %) | = témoin (idem) |
| 36 | 2,33 | 0,392 / 0,986 / 2,25 | 0,202 / 0,989 / 2,27 (−48 %) | 0,260 / 0,988 / 2,28 (−34 %) | = témoin (idem) |

- **À égalité d'information, le modèle réinitialisé bat la persistance aux quatre semaines** : témoin de −34 % (SG 36) à −64 %
  (SG 26), très au-delà du seuil d'E33 ; corrélation de courbure au niveau de la persistance ou au-dessus ; profondeur plus
  proche de l'atlas. L'écart au bras mesuré (0,06 à 0,17 mm) est le coût de l'hypothèse de persistance de la croissance.
- **L'ajustement n'a pris aucun pas à SG 30, 33, 36** (`out/E70/w{28,31,34}/fit.log`) : dès la première itération, la perte
  d'essai tend, quand le pas tend vers 0, vers une valeur **plus haute** que la référence (SG 30 : 2,385 contre 2,363 ; même
  forme aux deux autres), comme pour |F| à SG 28 (E69) : la référence et les essais ne sont pas calculés au même état. La
  cause probable est `--relax 300` (pas amortis à chaque équilibre d'essai, qui partent du repos de l'atlas et ne retombent pas
  sur l'équilibre de référence obtenu par Newton depuis `--relax0 0`) ; non vérifié. `--keep-best` a rendu l'itéré de départ :
  a ajusté = a mesuré reporté, coefficients de la loi nuls, donc **estimé = témoin**. Seule SG 26 a un ajustement effectif
  (60 itérations, −12 % face au témoin).
- **Coût mesuré** (RTX) : SG 26, 3 h ; SG 30, 33, 36, 40 à 45 min chacune (maillages 10 à 20 min, ajustement sans pas 11 à
  13 min, témoin 4 à 6 min, estimé 5 à 8 min).

Reste à faire pour le critère d'E70 (estimé) : refaire les ajustements de SG 30, 33, 36 avec `--relax 0` (équilibres d'essai par
Newton seul, comme le bras réinitialisé), environ 2 h par semaine sur la RTX ; le témoin, lui, est acquis.

#### Bras estimé réinitialisé : même protocole aux quatre semaines (E121, 4 décembre, RTX)

**Cause du refus de pas à SG 30, 33, 36 (E70)** : `--min-growth 0` relevait à 0, dès le premier essai, les croissances
mesurées négatives de la table de départ (référence non bornée, essais bornés) : sommets à a < 0, SG 26 569 (minimum
−0,044), SG 30 1 962 (−0,128), SG 33 2 347 (−0,081), SG 36 3 558 (−0,063). Preuve par `--probe` (sans bornes) à SG 30 : perte
2,363366 aux pas 1e-6 à 1/32, 2,352262 au pas 1 (prévision linéaire 2,352683), contre 2,3855 au pas 1/32 avec la borne. Les
pistes « branches d'équilibre » et « paires de contact » sont écartées (même état à 2e-6 mm, mêmes 8 895 paires).
Correctif : `adjoint_week --min-growth-table` (borne basse = min(borne, valeur de départ) par sommet ; défaut inchangé).

Les quatre semaines refaites avec ce correctif (décision de François du 4 décembre, SG 26 comprise pour un protocole identique ;
`~/scratch/v3/e121_rtx.sh 30 33 36 26`, 10 h 37 → 15 h 48 UTC ; ajustements d'E70 gardés sous `out/E70/w*/fit_e70`). Chaque
ajustement prend ses 60 itérations, aucun élément retourné ; écart rigide RMS sur l'atlas w−1 : SG 26 0,169 → 0,145 ; SG 30
0,311 → 0,260 ; SG 33 0,304 → 0,270 ; SG 36 0,254 → 0,252. Écart rigide RMS aux sommets contre l'atlas w (mm) / corrélation de
courbure / profondeur (mm), même repère :

| SG | atlas : profondeur | persistance | bras mesuré (lit l'atlas w) | témoin (croissance mesurée reportée) | estimé (ajustement reporté) | estimé / témoin |
|---|---|---|---|---|---|---|
| 26 | 0,76 | 1,015 / 0,976 / 0,68 | 0,201 / 0,984 / 0,71 (−80 %) | 0,369 / 0,980 / 0,70 (−64 %) | 0,471 / 0,982 / 0,72 (−54 %) | +28 % |
| 28 | — | — | pas d'équilibre (E69) | — | — | — |
| 30 | 1,41 | 0,994 / 0,961 / 1,20 | 0,356 / 0,973 / 1,27 (−64 %) | 0,430 / 0,969 / 1,28 (−57 %) | 0,409 / 0,973 / 1,33 (−59 %) | −5 % |
| 33 | 2,00 | 0,773 / 0,964 / 1,84 | 0,324 / 0,972 / 1,89 (−58 %) | 0,362 / 0,969 / 1,90 (−53 %) | 0,370 / 0,972 / 1,94 (−52 %) | +2 % |
| 36 | 2,33 | 0,392 / 0,986 / 2,25 | 0,202 / 0,989 / 2,27 (−48 %) | 0,260 / 0,988 / 2,28 (−34 %) | 0,263 / 0,988 / 2,30 (−33 %) | +1 % |

**Lecture.**
- À égalité d'information, **le modèle réinitialisé bat la persistance aux quatre semaines, de −33 à −64 %** (estimé et témoin),
  très au-delà du seuil d'E33 ; corrélation de courbure au niveau de la persistance ou au-dessus ; profondeur plus proche de
  l'atlas (×0,94 à ×0,99 contre ×0,85 à ×0,97 pour la persistance).
- **L'ajustement de la semaine précédente n'améliore pas la prédiction** : estimé et témoin sont à quelques pour cent l'un de
  l'autre à SG 30, 33, 36 (−5 à +2 %), et l'estimé est moins bon à SG 26 (+28 %). L'ajustement colle mieux à la semaine
  connue (écart sur l'atlas w−1 réduit de 1 à 16 %), mais ce qu'il ajoute à la croissance mesurée ne persiste pas d'une semaine
  à la suivante. L'ancien estimé de SG 26 (E70, sans le correctif : 0,324 mm, −68 %) montre la même fragilité dans l'autre
  sens : à une semaine, l'écart entre deux ajustements voisins vaut l'écart entre estimé et témoin.
- L'écart au bras mesuré (0,06 à 0,17 mm pour le témoin) est le coût de l'hypothèse de persistance de la croissance.
- **Réserve** : une seule semaine de prédiction, un seul hémisphère, SG 28 vide (E69) ; la persistance de la croissance mesurée
  (témoin) est le meilleur prédicteur simple trouvé ici.

**Coût** (RTX 2080 Ti) : ajustement 55 à 81 min, estimé 5 à 12 min par semaine ; environ 5 h pour les quatre semaines.

### Hémisphère droit : maillage SG 21 et entrées (E34, tâche 4, 19 novembre 2026)

**Recette** : `tools/hemi_chain.sh` (`HEMI=right`), qui enchaîne les outils du gauche rendus indifférents au côté
(`tools/hemi.py` : le côté se lit dans le nom du maillage, `w21_right_610k` ; TetGen en ligne de commande, sans pyvista
ni le module Python `tetgen`). Pour le gauche, rien ne change : les tables nodales (lissage 200), les tenseurs du cœur
et les entrées de SG 26 régénérés par les outils modifiés sont **identiques au bit près** à
`data/meshes/w21_left_610k.nodal_{a,h,core}.npy` et à `data/adjoint_prep/w26` (écart maximal 0).

**Maillage** (`tools/atlas_to_mesh.py`, atlas pial et blanc SG 21 de l'hémisphère droit, 32 492 sommets de surface en tête
dans l'ordre de l'atlas, `-pq1.5/10Y`) : volume maximal de 0,11305 mm³, soit 3,15e-6 en unités normalisées du gauche
(`--maxvol-mm3`, pour que les deux hémisphères aient la même densité en mm, malgré des échelles de normalisation
différentes : 32,99 mm à gauche, 33,49 mm à droite). Même repère de Tallinen, centre de gravité et échelle propres au côté.
Le maillage de référence du gauche a été fait avec le module Python de TetGen (une autre version) : avec le programme
`tetgen` de la PGX, le gauche donne 609 800 tétraèdres (contre 609 834) à ce volume maximal, avec les mêmes sommets de
surface, le même masque de croissance (écart maximal 0 sur les 32 492 sommets) et le même repère (`cog_mm`, `maxd_mm`).
Qualité, côte à côte (maillages scindés `_s`, ceux de la chaîne ; `tools/mesh_quality.py`) :

| | gauche `w21_left_610k_s` | droit `w21_right_610k_s` |
|---|---|---|
| nœuds / tétraèdres | 115 778 / 610 828 | 113 010 / 612 656 |
| volume des tétraèdres, médiane (min) | 1,38e-6 (2,45e-9) | 1,29e-6 (4,00e-9) |
| angle dièdre minimal ; sous 5° ; sous 10° | 1,51° ; 0,09 % ; 0,31 % | 2,61° ; 0,00 % ; 0,01 % |
| angle dièdre maximal | 177,0° | 175,7° |
| rapport arête max / min, médiane | 1,50 | 1,59 |
| tétraèdres corticaux | 225 470 | 216 585 |
| épaisseur corticale / arête équivalente : médiane (décile bas) | 2,30 (1,18) | 2,28 (1,24) |
| tétraèdres à quatre nœuds de surface scindés (arêtes) | 307 | 189 |

Le droit a autant d'éléments (+0,3 %), des angles un peu meilleurs et la même résolution dans l'épaisseur corticale
(2,3 éléments en médiane). Le maillage du gauche n'a pas été refait : il reste celui de la référence.

**Deux écarts à la recette du gauche, imposés par la géométrie de l'atlas droit** (le gauche garde ses valeurs) :
- **Plan médian** : le gauche place le plan au point le plus médial de l'atlas, et l'atlas s'en éloigne ensuite (aucun sommet
  de la cible au-delà du plan de SG 28 à 36). Dans le repère du droit, c'est l'inverse : l'atlas droit dérive vers la
  ligne médiane, jusqu'à 2,7 mm au-delà du point le plus médial de SG 21 (cible de SG 28 : 121 sommets au-delà du plan
  placé à SG 21, 162 à SG 36). Un plan à ce niveau aurait repoussé la surface en dehors de l'atlas. Le plan du droit est
  donc au point le plus médial **de SG 21 à 36** (`--medial-weeks 21 36`, y' = −0,6579 au lieu de −0,5759) ; pour le gauche,
  cette règle donne 0,3909 contre 0,3902 : la même, à 0,1 mm près.
- **Mur médial** (sommets qui ne croissent pas) : le gauche le prend à moins de 8 mm du point le plus médial. À droite, la
  face médiale n'est pas parallèle à x et cette distance en retient 2 607 sommets (8,0 %) au lieu de 4 056 (12,5 %) pour le
  gauche, alors que le même nombre de sommets minces à normale médiale existe (5 096 à droite, 5 003 à gauche). Distance de
  11 mm : 4 021 sommets (12,4 %), la même part que le gauche. Choix par la part, non par l'anatomie : à vérifier à l'œil
  sur la surface (`out/E34/` ne contient pas de rendu).

### Table 1 droite face à la gauche (E34, 19 au 23 novembre 2026)

**Chaînes** (`HEMI=right tools/hemi_chain.sh remodel paper eval`, PGX, 19 novembre, 10 h 43 à 22 h 35 UTC, code 0) :
croissance mesurée de SG 22 à 36 sans arrêt (`out/remodel_right_r0857/chain.json`), estimée de SG 22 à 36
(`out/paper_right_r0857/fit<SG>_lbm`, sélection `loss`) ; aucun NaN, **aucun élément retourné** dans les deux bras. Le
gauche à 0,857 avait pris le même temps (environ 11 h pour l'estimée ; les 28 h annoncées supposaient une PGX chargée).
Seule particularité : à SG 27 et 28, l'ajustement de l'estimée s'arrête à l'itération 2 (« no decrease ») et `keep-best`
garde l'itéré 1, la loi restant presque celle de SG 26 ; le gauche fait de même à SG 30 et 31.

**Protocole égal** : chaque côté est évalué sur ses propres cibles, celles de sa chaîne à 0,857
(`data/full_paper{,_right}_r0857/prep/w{w}/target.npy`). Le tableau gauche de la section E33 ci-dessus utilisait les
cibles de la chaîne à 2 ; réévalué sur les siennes (`out/scorecard/t1_r0857_cibles_propres`, `gyroxide eval`, mêmes
sorties de chaîne), il ne change pas en corrélation ni en IG (écart < 1e-12), de 0,5 % au plus en profondeur et de 3,6 % au
plus en écart rigide (S²⁰⁰). Droit : `out/scorecard/t1_right_r0857`. Sélection `loss` des deux côtés.

Droit / gauche (écart relatif du droit au gauche) ; RMS : écart rigide ; profondeur et IG : rapport au même indice de
l'atlas de la semaine :

| SG | bras | RMS sommets (mm) | RMS S²⁰⁰ (mm) | corrélation | profondeur / atlas | IG / atlas |
|---|---|---|---|---|---|---|
| 26 | persistance | 0,99 / 1,00 (−0,8 %) | 0,93 / 0,93 (−0,3 %) | 0,975 / 0,976 (−0,1 %) | 0,901 / 0,894 (+0,8 %) | 0,991 / 0,990 (+0,1 %) |
| 26 | estimée | 0,29 / 0,33 (−10,8 %) | 0,16 / 0,21 (−24,8 %) | 0,923 / 0,931 (−0,9 %) | 0,944 / 0,920 (+2,6 %) | 0,988 / 0,991 (−0,3 %) |
| 26 | mesurée | 0,49 / 0,51 (−4,2 %) | 0,28 / 0,30 (−6,6 %) | 0,827 / 0,836 (−1,0 %) | 0,871 / 0,845 (+3,0 %) | 0,976 / 0,977 (−0,1 %) |
| 28 | persistance | 1,01 / 0,99 (+1,3 %) | 0,88 / 0,88 (+0,5 %) | 0,957 / 0,962 (−0,5 %) | 0,841 / 0,861 (−2,3 %) | 0,976 / 0,978 (−0,2 %) |
| 28 | estimée | 0,85 / 0,65 (+30,3 %) | 0,48 / 0,41 (+17,4 %) | 0,804 / 0,901 (−10,8 %) | 0,751 / 0,863 (−13,0 %) | 0,947 / 0,968 (−2,2 %) |
| 28 | mesurée | 1,11 / 1,15 (−3,5 %) | 0,66 / 0,70 (−5,6 %) | 0,643 / 0,653 (−1,4 %) | 0,691 / 0,701 (−1,5 %) | 0,934 / 0,938 (−0,4 %) |
| 30 | persistance | 1,05 / 1,04 (+0,4 %) | 0,91 / 0,91 (+0,3 %) | 0,951 / 0,961 (−1,1 %) | 0,830 / 0,847 (−2,0 %) | 0,965 / 0,965 (+0,1 %) |
| 30 | estimée | 1,12 / 1,12 (−0,4 %) | 0,61 / 0,66 (−7,9 %) | 0,825 / 0,849 (−2,8 %) | 0,685 / 0,748 (−8,4 %) | 0,910 / 0,921 (−1,2 %) |
| 30 | mesurée | 1,70 / 1,80 (−5,3 %) | 0,99 / 1,09 (−9,0 %) | 0,479 / 0,484 (−0,9 %) | 0,538 / 0,556 (−3,1 %) | 0,876 / 0,879 (−0,3 %) |
| 33 | persistance | 0,82 / 0,81 (+1,8 %) | 0,68 / 0,68 (−0,8 %) | 0,952 / 0,964 (−1,3 %) | 0,915 / 0,916 (−0,2 %) | 0,979 / 0,975 (+0,4 %) |
| 33 | estimée | 1,60 / 1,73 (−7,5 %) | 0,92 / 1,06 (−13,2 %) | 0,840 / 0,845 (−0,6 %) | 0,659 / 0,653 (+1,0 %) | 0,860 / 0,859 (+0,1 %) |
| 33 | mesurée | 2,30 / 2,41 (−4,4 %) | 1,23 / 1,36 (−9,3 %) | 0,323 / 0,354 (−8,8 %) | 0,434 / 0,435 (−0,2 %) | 0,800 / 0,801 (−0,2 %) |
| 36 | persistance | 0,45 / 0,41 (+10,6 %) | 0,36 / 0,33 (+8,7 %) | 0,982 / 0,986 (−0,4 %) | 0,964 / 0,964 (+0,1 %) | 0,988 / 0,989 (−0,1 %) |
| 36 | estimée | 1,80 / 1,93 (−6,7 %) | 1,09 / 1,22 (−10,4 %) | 0,880 / 0,882 (−0,1 %) | 0,675 / 0,672 (+0,5 %) | 0,846 / 0,839 (+0,8 %) |
| 36 | mesurée | 2,56 / 2,66 (−3,7 %) | 1,33 / 1,44 (−7,4 %) | 0,288 / 0,307 (−6,2 %) | 0,397 / 0,392 (+1,3 %) | 0,764 / 0,763 (+0,2 %) |

Seuil de variabilité d'E33 (étendue de trois exécutions, SG 32 → 33) : écart rigide 0,07 % (RMS) et 0,5 % (p95),
corrélation 1,5 %, profondeur 1,3 %, IG 0,5 %. Ce seuil mesure le bruit d'une exécution à l'autre, pas la différence
anatomique entre deux hémisphères : les écarts qui le dépassent disent que les côtés diffèrent, pas lequel est « juste ».

**Lecture.**
- **Les conclusions de la Table 1 gauche valent à droite.** La croissance mesurée s'éloigne de l'atlas et perd ses plis
  (corrélation 0,29 à SG 36, profondeur à 40 % de l'atlas). L'estimée garde une corrélation de 0,80 à 0,92. La
  persistance gagne en corrélation à toutes les semaines, et en écart rigide à SG 33 et 36 (0,82 et 0,45 mm contre
  1,60 et 1,80) ; l'estimée gagne à SG 26 et 28 ; SG 30 est à égalité (1,12 contre 1,05). C'est le même classement
  qu'à gauche, semaine par semaine.
- **SG 33 et 36 : les deux côtés concordent** en corrélation, profondeur et IG (écarts de 0,1 à 1,3 %, sous le seuil ou
  à sa limite pour l'IG). Le droit est plus près de l'atlas en écart rigide (−7 à −13 %), au-delà du seuil, sans que le
  classement change.
- **SG 28 : le droit estimé est nettement moins bon** (corrélation −10,8 %, profondeur −13 %, écart rigide +30 %). C'est
  la semaine qui suit les deux ajustements arrêtés à l'itération 1 (SG 27 et 28) ; l'écart se résorbe dès SG 30 en écart
  rigide et à SG 33 en corrélation. Le gauche a le même arrêt à SG 30 et 31 sans écart comparable : l'arrêt précoce
  n'explique pas tout, à regarder avec l'équilibre de SG 27 → 28 qui ne converge pas (E69).
- La persistance diffère de 0 à 2,3 % entre côtés de SG 26 à 33, et de 10 % en écart rigide à SG 36 (0,45 contre 0,41 mm) :
  l'atlas droit varie un peu plus de SG 35 à 36.

### Reste à faire pour P02

- Tâche 3 (rapport μ_g/μ_w) : faite (bras mesuré à 0,5 / 0,857 / 1 ; chaîne estimée à 0,857 ; variabilité de SG 32 → 33).
  Reste la décision sur la valeur unique du rapport dans les trois bras (voir ci-dessus).
- Tâche 4 : faite (E34). Maillage SG 21 droit, chaînes mesurée et estimée à 0,857 (sélection `loss`) et Table 1 droite face à la gauche, chaque côté sur ses propres cibles (voir ci-dessus) : même classement des trois bras qu'à gauche ; SG 28 estimé moins bon à droite. Non fait : le contrôle à l'œil du mur médial droit.
- Tâche 5 : bras de persistance équitable. Fait : bras mesuré réinitialisé, SG 26, 30, 33, 36 (SG 28 : équilibre non convergé). Reste : le bras estimé réinitialisé (un ajustement d'une semaine depuis l'atlas w−1), SG 28, les six autres semaines.

## Identifiabilité et incertitude (P04, E11, première tranche : vérité synthétique à SG 29)

**Protocole** (`tools/synthetic_truth.py`, sorties `out/E11/syn1/`) : vérité = a par sommet, c et k de la loi de `fit29_lbm`
plus une perturbation lisse connue (30 % de l'écart type, S²⁰⁰ et S³⁰) ; équilibre de la vérité (`adjoint_week --stress`,
|F| 4,1e-3 → 9,5e-6) ; cible lissée à la rugosité de l'atlas (arête 20,7 µm ; le modèle donne 18,1 µm sans lissage, donc
k = 0) ; inversion depuis la croissance mesurée (état de départ `ckpt_w29_from_lbm29`), deux fois : `inv_law` (a + loi
c, k, protocole habituel) et `inv_free` (a, c, k libres par sommet) ; erreur de récupération par bande de modes de
Laplace-Beltrami (900 modes, jusqu'à 6,1 mm).

**Résultat : l'inversion ne descend pas, dans les deux cas, dès la première itération.** Perte de départ 1,022e1
(RMS absolu 1,08 mm) ; pas de recherche linéaire 1 à 1/32 refusés (perte 1,0489e1 à pas 1, puis non-décroissance) alors
que la décroissance attendue est de 2,3e-2 (`inv_law`) et 2,6e-1 (`inv_free`) ; aucun pas accepté : la sortie est le
point de départ, les coefficients de loi sont nuls, et **l'erreur de récupération vaut 1,00 dans toutes les bandes et pour
tous les champs (corrélation 0, rapport 0)**. Ce n'est donc pas une mesure d'identifiabilité : la direction de descente
n'en est pas une, ce que la perte seule ne permet pas d'attribuer. Candidats, non départagés ici : l'adjoint des champs
par sommet trop faible de 5 à 36 % (V2, enquête V3), le non-déterminisme du contact (P03), la raideur de la perte à
niveau lissé k = 10.
**Non fait** : tâche 2 (sensibilités et Sobol : l'exemple `adjoint_week` n'a pas de sortie de sensibilité aux scalaires
μ_w/μ_g, K, H, β ; à écrire), tâche 3 (attend V3).

### Pourquoi l'inversion synthétique ne descendait pas, et sensibilités aux scalaires (E46, 12 novembre)

Départ synthétique de SG 29 (cible de `out/E11/syn1/prep`, croissance mesurée comme point de départ, hémisphère gauche, maillage 610 k, GPU f32) ;
`adjoint_week --check` avec `CHECK_HS` (V4 : pas, différence finie centrée de la perte contre l'adjoint, direction −g normalisée à 0,01 h de variation
maximale) ; `out/E46/*.log` sur la PGX.

**Cause de la non-descente : l'état de départ n'est pas un équilibre (V4), ni l'adjoint, ni le contact, ni la raideur de la perte.** Sans correction,
l'itération de Newton cale au départ (|F| = 5,4e-5, tolérance 1e-5, aucun nœud sur le plan médian au lieu de 19 à l'équilibre) et la perte de départ vaut
10,2205 alors que celle de l'équilibre convergé vaut 10,3821 : la perte **le long de −g est au-dessus de celle du départ de 0,28 pour h = 0,05, 0,25 pour
h = 0,156, 0,22 pour h = 0,31, 0,14 pour h = 0,6** (E11 : +0,27 au premier pas), alors que la pente de l'adjoint annonce une baisse. Aucun pas de la recherche
linéaire ne peut être accepté. Avec `--newton-kick 5` (V4), le départ est convergé (19 nœuds sur le plan, |F| = 9,9e-6) et la perte baisse le long de −g :

| h (pas de la recherche linéaire à h = 5, 2,5, 1,25, 0,62, 0,31, 0,16) | 0,156 | 0,3125 | 0,625 | 1,25 | 2,5 | 5 |
|---|---|---|---|---|---|---|
| champs libres (a, c, k), variation de la perte | −0,030 | −0,066 | −0,145 | −0,302 | −0,618 | −1,238 |
| variation annoncée par l'adjoint (pente × h) | −0,036 | −0,073 | −0,146 | −0,292 | −0,583 | −1,166 |
| rapport différence finie centrée / adjoint | 1,000 | 1,084 | 1,086 | 1,086 | 1,108 | 1,123 |
| loi (a + c, k) , variation de la perte | +0,003 | −0,000 | −0,007 | −0,022 | −0,051 | −0,115 |
| rapport différence finie centrée / adjoint | 1,011 | 1,004 | 1,002 | 1,004 | 1,122 | 1,122 |

Contrôles (champs libres, mêmes pas) : plan médian et contact coupés (`cfg_nc_nomid`) : base 10,3859, rapport 1,000 / 1,001 / 1,002 à h = 0,05 / 0,156 / 0,31, 1,086 à 0,62 ;
contact coupé, plan médian gardé : base 10,3825, 1,001 / 1,000 / 1,083 : **le contact et le plan médian n'y changent rien une fois l'état convergé**. L'adjoint
(champs libres) est à 0,1 % de la différence finie jusqu'à h = 0,156 ; pour la loi il est à 1 % (pas jusqu'à 1,25, h = 0,05 : bruit, voir ci-dessous).
**Bruit de convergence** : le Newton s'arrête à |F| ≈ 1e-5 ; la perte au point de départ est celle d'un état à ce résidu, et les perturbations en voient un
autre : saut de +0,0067 (0,07 %) entre le départ et ±h pour la loi, dont la pente est petite (−2,3e-2 par unité de h) : la recherche linéaire de la loi, aux
petits pas, peut encore refuser un pas dont la baisse annoncée est de l'ordre de ce bruit (0,004 au pas 1/32). Non testé : `--force-tol` plus petit.

**Sensibilités locales aux scalaires** (`adjoint_week --sensitivity`, tâche 2) : dL/d ln p au départ (perte 10,3821), par l'adjoint (λ · ∂F/∂p, ∂F/∂p par
différence centrée de la force à x fixé, linéaire en μ et en K donc sans erreur de pas) contre la différence finie de la perte à l'équilibre recalculé :

| scalaire | dL/d ln p (adjoint) | différence finie (pas relatif 2 % ; 5 %) | rapport |
|---|---|---|---|
| μ_w/μ_g (1,167) | +1,601 | +1,592 ; +1,593 | 0,994 ; 0,995 |
| K (5) | −1,223 | −1,218 ; −1,227 | 0,997 ; 1,003 |
| H, échelle de l'épaississement (c uniforme : H → H exp δ) | −3,042 | −2,994 (δ = 5e-4) ; −3,050 (1e-3) ; −1,755 (3e-3) | 0,984 ; 1,003 ; 0,577 |

(contact coupé : mêmes valeurs à 0,1 %). La perte baisse quand H augmente ou K augmente, et monte avec μ_w/μ_g ; en variation relative, **H pèse environ 2 fois
plus que μ_w/μ_g et 2,5 fois plus que K**. La réponse à H n'est linéaire que sur δ < 2e-3 (le rapport tombe à 0,58 à δ = 3e-3, 0,79 à 0,01 et 0,72 à 0,03 dans un premier essai : coude de la
perte) : les sensibilités locales à H ne s'extrapolent pas. Sous `--newton-kick 5` (nécessaire : sans lui l'état calé fausse l'adjoint, V4).
β (poids de la régularisation des arêtes) n'agit sur la perte que par l'écart des champs à leur départ : sa sensibilité est exactement zéro à ce départ
(champs nuls) ; elle se calcule au point ajusté (dL/dβ = ½ Σ arêtes (Δ(θ − θ0))²), qui n'existe pas encore ici (l'inversion de E11 ne descendait pas).

**Sobol sur trois scalaires** (`tools/sobol_scalars.py`, `adjoint_week --eval-points`, `out/E46/sobol/`) : plan de Saltelli N = 128 (640 équilibres, `--newton-kick 5`,
équilibre recalculé à chaque point depuis celui du départ), facteurs μ_w/μ_g dans 1,167 ± 30 %, K dans 5 ± 30 %, H par δ de c dans ±0,15 (H entre exp(−0,15) et
exp(0,15)) ; **sur l'hémisphère de SG 29, pas sur `data/slab_cs`** (absent de cette machine, sa région n'est pas reconstructible) ; β exclu (sensibilité nulle au
départ, voir plus haut). 606 équilibres sur 640 ont convergé (résidu < 1e-3) ; les 34 qui n'ont pas convergé sont à grand δ de c (75 % de convergence pour δ > 0,09,
100 % sous 0,03) et à grand K (88 % au-dessus de 5,5) : le plan perd 25 lignes sur 128 et l'estimation s'appuie sur 103 lignes (les points écartés sont des
épaississements forts : le résultat vaut pour la zone où l'équilibre se calcule).
Perte moyenne 11,27, écart type 0,37 (de 9,18 à 12,18).

| facteur | S1 (Saltelli, IC 95 % bootstrap) | ST (Jansen) | part de variance, régression linéaire (606 points) |
|---|---|---|---|
| μ_w/μ_g | 0,45 [0,19 ; 0,75] | 0,57 [0,45 ; 0,75] | 61 % (pente +0,47 par demi-largeur) |
| K | 0,25 [0,04 ; 0,51] | 0,41 [0,32 ; 0,50] | 35 % (−0,36) |
| H (δ de c) | −0,04 [−0,14 ; 0,06] | 0,11 [0,03 ; 0,21] | 0 % (−0,03) |

Une régression linéaire à trois facteurs explique 93 % de la variance de la perte (95 % avec les termes quadratiques) : sur ces amplitudes **la perte à l'équilibre
est presque additive en μ_w/μ_g et K, et ne dépend pas de H** (perte moyenne par tranche de δ : 11,24 ; 11,25 ; 11,29 ; 11,22 ; 11,32, soit ±0,05 sur un écart type
de 0,37). Cela ne contredit pas la sensibilité locale à H (−3,04 par unité de ln H, la plus forte des trois) : celle-ci n'est linéaire que sur δ < 2e-3 (coude
de la perte, rapports 0,58 à 3e-3 puis 0,72 à 0,03), et sur ±0,15 l'effet moyen disparaît. Lecture pour P04 : sur la perte seule, μ_w/μ_g et K se partagent la
variance (et sont donc identifiables à partir d'elle, avec K moins bien) et l'échelle de H est invisible. Réserves : la somme des S1 (0,66) est sous la part linéaire (0,96) : écart non expliqué (les 103 lignes retenues ne sont pas un tirage uniforme, les
épaississements forts en sont absents, et l'intervalle de chaque S1 est large) ; l'indice total de H (0,11) mêle interactions et bruit de
convergence (|F| ≈ 1e-5, voir plus haut : 0,007 sur la perte, soit 3e-4 de la variance, trop petit pour l'expliquer seul : non départagé) ; le critère
sondé est la perte à un seul niveau lissé (k = 10), pas l'erreur par bande des plis.
**Correctif de l'outil** : le premier calcul de S1 n'était pas centré (la moyenne de la perte, 11,3, est trente fois son écart type : S1 sortait à +1,04 et +1,06,
intervalles de ±5) ; centré, avec un test de décalage (`test_decalage`, Ishigami + 100).


### Vérité synthétique de SG 29, refaite avec `--newton-kick 5` (E11, 15 novembre)

Même vérité, même cible et même départ que ci-dessus (`out/E11/syn1`), avec l'état de départ convergé (V4 : `--newton-kick 5`, fusionné dans la branche à `5be9133`) ;
sorties dans `out/E11/syn2/` (PGX). **Contrôle du gradient au départ** (`CHECK_HS=0,05 ; 0,25`, champs libres) : différence finie centrée −0,2335 contre adjoint −0,2333, rapport
**1,0009 (h = 0,05) et 1,0016 (h = 0,25)**. **L'inversion descend, dans les deux cas.**

| | perte de forme | RMS absolu (k = 0) | itérations |
|---|---|---|---|
| départ | 10,38 | 1,176 mm | — |
| `inv_law` (a + loi c, k) | 3,51 (arrêt à 60 itérations, la perte baissait encore de 0,11 par itération) | 0,653 mm | 60 |
| `inv_free` (a, c, k libres par sommet) | 0,23 (13 pas refusés par la recherche linéaire avant l'arrêt) | 0,154 mm | 48 |

Aucun élément retourné à l'équilibre ajusté. Erreur de récupération par bande de modes de Laplace-Beltrami (corrélation avec la vérité ; rapport = norme récupérée / norme vraie ;
erreur relative), 900 modes jusqu'à 6,1 mm (`tools/synthetic_truth.py analyse`) :

| champ | bande | `inv_law` corr / rapport / erreur | `inv_free` corr / rapport / erreur |
|---|---|---|---|
| a | lobes > 40 mm | 0,06 / 1,84 / 2,04 | −0,21 / 2,54 / 2,92 |
| a | primaires 15–40 mm | 0,43 / 0,80 / 0,97 | 0,00 / 1,49 / 1,80 |
| a | secondaires 6–15 mm | 0,67 / 0,61 / 0,75 | 0,56 / 1,19 / 1,04 |
| c | lobes > 40 mm | 0,98 / 0,20 / 0,81 | 0,95 / 0,19 / 0,82 |
| c | primaires | 0,95 / 0,20 / 0,81 | 0,91 / 0,25 / 0,78 |
| c | secondaires | 0,96 / 0,25 / 0,77 | 0,90 / 0,41 / 0,65 |
| k | lobes > 40 mm | 0,90 / 0,61 / 0,53 | 0,96 / 0,73 / 0,36 |
| k | primaires | 0,94 / 0,48 / 0,57 | 0,91 / 0,60 / 0,52 |
| k | secondaires | 0,93 / 0,45 / 0,60 | 0,82 / 0,83 / 0,57 |
| c + k | lobes / primaires / secondaires | 0,80 / 0,94 / 0,98 ; rapport 0,30 | 0,92 / 0,95 / 0,92 ; rapport 0,40–0,51 |

Lecture. (1) **Le motif de c et de k est retrouvé à toutes les échelles (corrélation 0,8 à 0,98) mais pas leur amplitude** : c n'est récupéré qu'à 19–41 % de la norme vraie
(erreur relative 0,65–0,82), k à 45–83 %. La surface s'ajuste pourtant à 0,15 mm (`inv_free`) : une partie de l'écart se recopie dans un autre champ. (2) **a n'est pas
identifié** : corrélation de −0,21 à 0,67, et inférieure à 0,1 aux grandes échelles (lobes, plis primaires) ; l'erreur relative dépasse 0,75 partout, avec un rapport
supérieur à 1 pour les champs libres (a absorbe ce que c et k ne rendent pas : compensation entre champs, déjà vue sur les régions, conditionnement 22–29). (3) Les
champs libres ajustent mieux la surface que la loi (perte 0,23 contre 3,5, mais avec 3 × 32 492 degrés de liberté contre 46 coefficients, et une loi arrêtée par le nombre d'itérations) sans mieux
récupérer c ni k aux grandes échelles : l'ajustement de la surface n'implique pas la récupération des champs. (4) Limites : un seul tirage de la perturbation (30 % de l'écart
type) ; `inv_law` non convergée ; départ à la croissance mesurée (pas à zéro) ; β = 1e-4 et bande ±50 inchangés (la réduction d'amplitude de c peut venir en partie de β : non testé). **Non fait : tâche 3
(Laplace)** : elle exige des produits hessien-vecteur de la perte par rapport à θ (aucune sortie de ce genre dans `adjoint_week` : le `--lanczos` existant porte sur la raideur K, pas sur la hessienne de l'inversion) ;
voir la question de l'étape.

### Essai β = 1e-5 sur `inv_free` (E11, 18 novembre)

Décision du 17 novembre : refaire `inv_free` de la section précédente, à l'identique (même vérité, cible, départ, `--newton-kick 5`), avec β = 1e-5 au lieu de 1e-4, pour voir si l'amplitude
de c remonte. Sorties dans `out/E11/syn3/` (PGX), calcul de 1 h 18 après compilation.

| | β = 1e-4 (`syn2`) | β = 1e-5 (`syn3`) |
|---|---|---|
| perte de forme finale | 0,23 | 0,45 |
| RMS absolu (k = 0) | 0,154 mm | 0,191 mm |
| itérations | 48 | 33 (« no decrease », 6 pas refusés) |

Récupération (rapport des normes récupérée / vraie ; corrélation) :

| champ | bande | `syn2` rapport / corr | `syn3` rapport / corr |
|---|---|---|---|
| c | lobes > 40 mm | 0,19 / 0,95 | 0,15 / 0,94 |
| c | primaires 15–40 mm | 0,25 / 0,91 | 0,21 / 0,90 |
| c | secondaires 6–15 mm | 0,41 / 0,90 | 0,36 / 0,89 |
| k | lobes | 0,73 / 0,96 | 0,59 / 0,97 |
| k | primaires | 0,60 / 0,91 | 0,52 / 0,88 |
| k | secondaires | 0,78 / 0,82 | 0,78 / 0,82 |

Lecture. **Diminuer β ne fait pas remonter l'amplitude de c** : elle baisse (rapport de 0,19–0,41 à 0,15–0,36), la corrélation reste à 0,89–0,94, et l'inversion s'arrête plus tôt
avec une perte deux fois plus grande (la recherche linéaire échoue à l'itération 34 : pas accepté de 1 à 1/32 tous refusés, alors que la décroissance attendue est de 7,7e-2). La
réduction d'amplitude de c n'est donc pas due à β, du moins dans cet intervalle ; elle vient de l'identifiabilité (la surface s'ajuste en recopiant l'écart dans d'autres champs, voir
a). **Reproductibilité non mesurée** (un seul passage par réglage, pas de répétition de `syn2` ; le non-déterminisme du contact, P03, pourrait faire varier les chiffres) : l'écart de perte
(×2) et le sens de l'écart d'amplitude vont dans le même sens que « β plus petit n'aide pas », mais les écarts de rapport (0,03 à 0,14) ne sont pas à interpréter comme un effet mesuré. **Point de
départ retenu pour E56 (Laplace) : `syn2`** (meilleure perte, 0,23 contre 0,45).

### Laplace : produits hessien-vecteur par différences de gradients adjoints, test de symétrie (E56, 18 novembre)

Outil : `adjoint_week --hessvec test|blocks|within|lanczos` (gyroxide@0d012a4). H_m v = [g(θ + s v) − g(θ − s v)] / 2s − β L v, avec g le gradient adjoint (perte de données + régularisation), βL la
hessienne exacte de la régularisation (Laplacien du graphe, par bloc), s = ε / max|v| (ε = plus grand changement d'un paramètre). Deux équilibres et deux adjoints par produit :
**70 s** sur la PGX au repos (230 à 950 s quand trois calculs se partagent la machine). Point : `syn2` de E11 (β = 1e-4, perte 0,23 contre 0,45 pour `syn3`), champs libres (a, c, k), même
normalisation des niveaux que l'inversion (`--level-norm`, perte de départ 6,0987e-4 et 6,3563e-4 ; sans elle, `--theta-init` renormalise au point ajusté et change la fonction). Vecteurs : bruit
blanc lissé par S²⁰, normé à max = 1 par bloc, graine fixe.

**Reproductibilité du point de base** : quatre rechargements du même θ donnent une perte de 0,2103, 0,2099, 0,2100 et 0,2222 (tolérances serrées) contre 0,2304 à la fin de `inv_free` :
l'équilibre n'est pas reproduit à mieux que 3 à 8 % près sur la perte, d'un lancement à l'autre (|F| de 1e-5 à 3e-5).

**Test de symétrie, vecteurs aléatoires pleins (critère : 5 %)** — `|wᵀHu − uᵀHw| / max` :

| réglage | paire 0 | paire 1 | paire 2 |
|---|---|---|---|
| ε = 1e-3 (tolérances de l'inversion) | 0,23 | **1,95** (−5,05 contre +5,32) | 0,42 |
| ε = 4e-3 | 0,27 (8,39 contre 11,51) | 0,27 (−4,11 contre −3,00) | — |
| ε = 4e-3, CG 3000 à 1e-6, Newton 1e-7 / 1e-6 | 0,16 (9,20 contre 11,00) | — | — |

**Indépendance en ε** (|H u(ε₁) − H u(ε₂)| / |H u(ε₁)| ; écart du quotient de Rayleigh uᵀHu) : 1e-3 contre 4e-3 : 0,17 (Rayleigh 4,3 %) ; 4e-3 contre 1,6e-2 : **3,9** (Rayleigh 48 %), et 2,5
(37 %) avec les tolérances serrées. Aucun ε ne tient les deux critères : à 1e-3 les termes croisés sont du bruit (signes opposés), à 4e-3 ils ont le bon signe mais restent asymétriques de 16 à 27 %,
à 1,6e-2 la réponse n'est plus linéaire (le tirage de contact change : 10 853 contre 10 830 paires de contact en θ ± s à ε = 4e-3, 48 nœuds de plan médian des deux côtés).
Serrer les tolérances de l'équilibre et de l'adjoint ramène l'asymétrie de 27 à 16 %, pas à 5 %.

**Où est l'asymétrie** (ε = 4e-3, tolérances de l'inversion ; vecteurs portés par un seul bloc) :

| couple | uᵢᵀ H uⱼ contre uⱼᵀ H uᵢ | écart |
|---|---|---|
| (c, c) | −1,296 contre −1,331 | **2,6 %** |
| (k, k) | 2,122 contre 2,188 | **3,0 %** |
| (c, k) | −0,530 contre −0,506 | **4,6 %** |
| (a, k) | 1,759 contre 1,734 | **1,4 %** |
| (a, a) | 1,461 contre 1,745 | 16 % |
| (a, c) | −0,490 contre −0,166 | **66 %** |

Les blocs c et k, seuls ou couplés, tiennent la symétrie à 5 % ; **l'asymétrie vient du bloc a** (hessienne a–a à 16 %, couplage a–c à 66 %, mais a–k à 1,4 %). Les termes diagonaux valent 27 à 53
(uᵀHu), les termes croisés 0,2 à 2 : l'asymétrie de a–c (0,3) est de l'ordre de 1 % de la diagonale. La cause n'est pas établie ; pistes : le gradient adjoint de a (`vjp_growth` à travers la croissance
du manteau et l'épaisseur multiplicative `--thick-mult`), les changements de paires de contact entre θ + s v et θ − s v, ou le bruit de l'équilibre (3 à 8 %).

Conclusion de la tâche 3 à ce stade : **le test de symétrie à 5 % n'est pas tenu** pour la hessienne complète (a, c, k) ; Lanczos n'a pas été lancé (consigne : arrêt à ce point). `tools/laplace_posterior.py`
(écart type a posteriori par bande, formule de Woodbury avec le Laplacien β pour a priori, étalonnage du bruit sur le résidu) est écrit mais **non validé** (un essai sur des données factices n'a pas fini en 30 min : factorisation
et résolutions creuses lentes sous charge ; non relancé).

#### Hessienne conditionnelle (c, k), a figé : test de symétrie (E56, 18 novembre)

`--hv-blocks 1,2` (hessienne P H P, a figé) ; point `syn2`, ε = 4e-3, trois paires de vecteurs aléatoires dans l'espace (c, k)
(`out/E56/ck_test/`, 106 à 240 s par produit sur la machine chargée). Le critère de l'étape est la différence relative des deux
produits scalaires ; il est **non tenu**, et **l'indépendance en ε** ne l'est pas non plus :

| paire | wᵀH u | uᵀH w | différence relative | différence absolue / (‖w‖ ‖H u‖) |
|---|---|---|---|---|
| 0 | 5,95 | 6,95 | 14,4 % | 0,10 % |
| 1 | −0,092 | −0,252 | 63 % | 0,05 % |
| 2 | −3,65 | −3,87 | 5,9 % | 0,02 % |

Indépendance en ε (paire 0, ε = 4e-3 contre 8e-3) : écart de H u 9,3 % (cible 5 %), quotient de Rayleigh uᵀH u 1,4 %. Le critère
« différence relative des produits scalaires » est mal conditionné pour des vecteurs aléatoires : ‖H u‖ vaut 5 à 16 pour
‖u‖ ≈ 65, mais wᵀH u est presque nul (annulations), si bien que 0,16 à 1,0 d'asymétrie absolue paraît énorme alors qu'elle vaut
0,02 à 0,26 % de ‖w‖ ‖H u‖. Ce n'est pas démontré suffisant : l'erreur de H u elle-même (9,3 % entre deux ε) est du même ordre que
les directions à faible valeur propre, que Lanczos et l'incertitude lisent justement. Lanczos n'a pas été lancé (consigne).

#### Test de symétrie normalisé (c, k), a figé : non tenu (E56, 19 novembre)

**Critère changé après coup, par décision de François (18 novembre, 23 h 01 UTC)** : la symétrie ne se juge plus sur les produits
scalaires wᵀH u et uᵀH w de vecteurs aléatoires (mal conditionnés : presque nuls, voir l'essai précédent, 14,4 % / 63 % / 5,9 %),
mais sur w = H u : ‖H u‖² = wᵀH u contre uᵀH(H u), à 5 %, et sur l'indépendance en ε de H u (ε = 4e-3 contre 8e-3), à 5 %.
`adjoint_week --hessvec ntest` (gyroxide@13ea669) ; point `syn2`, blocs c et k libres, a figé, trois vecteurs aléatoires u ;
sorties `out/E56/ck_ntest/` (`hv_ntest.json`, `hv_ntest.log`), 115 à 341 s par produit sur la machine chargée.

| paire | ‖H u‖² | uᵀH(H u) | écart relatif | pas s du produit H w |
|---|---|---|---|---|
| 0 | 212,3 | 808,9 | **73,8 %** | 1,03e-3 |
| 1 | 33,05 | 30,75 | **7,0 %** | 4,65e-3 |
| 2 | 27,77 | 27,33 | 1,6 % | 3,45e-3 |

Indépendance en ε (paire 0 seulement, ε = 4e-3 contre 8e-3) : écart de H u **7,6 %** (cible 5 %). Les deux autres paires n'ont pas
eu la mesure en ε 8e-3 (le script s'arrête au premier test pour la paire 0 seulement).

**Verdict : non tenu.** Seule la paire 2 passe. La paire 0 est très loin (74 %), la paire 1 à 7 %, et l'indépendance en ε à 7,6 %.
Le pas relatif s du second produit (plus petit quand ‖H u‖ est grand ; règle exacte du code non relue ici) est le plus petit pour la paire 0 (1,03e-3),
ce qui amplifie le bruit de l'équilibre (|F| ≈ 1e-5, 45 à 52 nœuds sur le plan médian, 10 800 à 10 900 paires de contact qui
changent d'un équilibre à l'autre) ; mais les paires 1 et 2 (s de 3,5e-3 à 4,7e-3) ne se classent pas selon s (7,0 % pour s = 4,65e-3, 1,6 % pour
s = 3,45e-3) : le seul chiffre ne permet pas de conclure à une règle sur s. Pas de Lanczos (décision de François : « s'il n'est pas tenu :
decision de nouveau, sans Lanczos »). `tools/laplace_posterior.py` reste validé seulement sur le cas connu 8 × 8 ; l'écart type par sommet, le rapport
écart type / variation par échelle et la comparaison c contre k ne sont pas faits.

**Ce que ce résultat ne dit pas** : a reste non identifié (E11) et la hessienne conditionnelle (a figé) sous-estime l'incertitude réelle
de c et k, quelle que soit la qualité de H ; ni que Lanczos serait inutilisable (le quotient de Rayleigh uᵀH u s'est montré stable à
1,4 % entre ε = 4e-3 et 8e-3 : les grandes valeurs propres, qui portent la mise à jour de rang faible de la formule de Woodbury, sont
mieux connues que le bruit de H u ne le laisse craindre ; les petites, qui fixent l'incertitude des directions mal contraintes, sont celles que le
bruit abîme).

#### Lanczos tel quel, valeurs de Ritz : non stables, P04 close sans Laplace (E56, 3 et 4 décembre)

**Décision de François (19 novembre)** : Lanczos tel quel, lu avec réserve ; contrôle : stabilité des valeurs de Ritz entre 40 et
80 pas et entre deux ε ; si elles tiennent, écart type par sommet de c et k ; sinon P04 close sans Laplace, sans nouvelle
question. Calcul (PGX, `~/scratch/v3/e56lz.sh`, 3 décembre 14 h 21 → 22 h 14 UTC, environ 4 min 20 s par produit, GPU partagé
avec medoxide) : Lanczos à réorthogonalisation complète sur (c, k), a figé, point `syn2`, ε = 4e-3, 80 pas
(`out/E56/ck_lanczos/`) ; puis 40 pas à ε = 8e-3, même vecteur de départ (`out/E56/ck_lanczos_e8/`). Valeurs de Ritz : valeurs
propres de la tridiagonale (`lanczos_{alpha,beta}.npy`) tronquée à 40 ou 80 pas.

| rang | ε = 4e-3, 80 pas | ε = 4e-3, 40 pas | ε = 8e-3, 40 pas | 40 contre 80 pas | 4e-3 contre 8e-3 |
|---|---|---|---|---|---|
| 1 | 92,81 | 92,81 | 28,35 | 0,0 % | **69,5 %** |
| 2 | 4,183 | 4,183 | 4,423 | 0,0 % | 5,7 % |
| 3 | 2,547 | 2,547 | 3,760 | 0,0 % | **47,6 %** |
| 4 | 2,260 | 2,260 | 2,365 | 0,0 % | 4,6 % |
| 5 | 1,873 | 1,873 | 1,936 | 0,0 % | 3,3 % |
| 6 à 15 | 1,77 à 0,76 | idem (rang 15 : 3,6 %) | 1,79 à 0,77 | ≤ 3,6 % | 0,5 à 10,2 % |
| plus petite | **−6,82** | −6,82 | −1,45 | | |

- **Entre 40 et 80 pas** : les quinze plus grandes valeurs de Ritz ont convergé (écart nul jusqu'au rang 14, 3,6 % au rang 15) ;
  Lanczos lui-même n'est pas en cause.
- **Entre ε = 4e-3 et 8e-3 : non stables.** La plus grande valeur change d'un facteur 3,3 (92,8 → 28,4) et la troisième de 48 % ;
  les rangs 4 à 15 restent entre 0,5 et 10 %.
- **La hessienne n'est pas positive** : 8 valeurs de Ritz négatives sur 80 à ε = 4e-3, jusqu'à −6,82 (7,4 % de la plus grande),
  4 sur 40 à ε = 8e-3 (−1,45). Au minimum de la perte, la hessienne conditionnelle devrait être positive : ces directions sont
  le bruit du produit hessien-vecteur (équilibres à |F| ≈ 1e-5, paires de contact et nœuds du plan médian qui changent d'un
  équilibre à l'autre), le même que celui des tests de symétrie.

**Verdict, règle du 19 novembre appliquée : les valeurs de Ritz ne tiennent pas, P04 est close sans Laplace.**
L'approximation de Laplace (écart type par sommet de c et k, rapport écart type / variation par échelle) **n'est pas obtenue, à
cause du bruit de l'équilibre** : la hessienne par différences de gradients adjoints n'est ni symétrique à 5 % (tests du
18 et du 19 novembre) ni indépendante de ε, et elle a des valeurs propres négatives. L'identifiabilité de P04 s'appuie donc sur les
sensibilités (E46), les indices de Sobol et la récupération synthétique (E11, β = 1e-5) ; **a reste non identifié** (E11).
`tools/laplace_posterior.py` reste validé sur le cas connu 8 × 8 et n'a pas servi. Piste si P07 en a besoin : réduire le bruit des
équilibres (tolérance de Newton plus serrée, ensemble de contact gelé entre les deux équilibres d'un produit) avant tout autre
Lanczos, ou un Kalman d'ensemble, sans dérivée.

## Trajectoires de croissance (P07, E61, 18 novembre 2026)

Conception de P07 (tâche 1), validée par François le 18 novembre (décisions en fin de section). Branche `l2-trajectoires`, créée depuis
`l3-identifiabilite` (qui contient `l1-isbi`, V4 et les outils de P04 ; ni V4 ni `l1-isbi` ne sont dans `main`).

### Ce qui existe et ce qu'on remplace

Chaîne estimée (`tools/paper_chain.sh`, `out/paper_r0857/fit<SG>_lbm`) : quinze ajustements, un par semaine (SG 22 à 36), chacun à 32 492 sommets de
a (+ 46 coefficients de loi pour c et k). Chaque semaine part de `ckpt_w<n>_from_lbm<n>` : l'état ajusté de la semaine précédente, déplacé comme la chaîne de
croissance mesurée, avec la correction de a reportée sur les lignes suivantes de la table (`chain_week.py`). Le a du modèle est
a_i(t) = √(aire_i(t) / aire_i(SG 21)) − 1 (table nodale de l'atlas, une ligne par semaine, t = (SG − 21)/15, moyenne 0 → 0,86). Un ajustement hebdomadaire
est un problème **statique** : équilibre quasi statique du checkpoint sous la croissance a(t_n) tenue fixe, perte multi-échelle cumulée (lissages 10 puis 0, 30 + 30 itérations
de L-BFGS), régularisation β sur le graphe. Rien ne relie les semaines sauf l'état de départ : aucun contrainte en temps sur a, aucune extrapolation possible,
15 × 32 492 paramètres libres.

### Paramétrage retenu

Par sommet i, avec une forme normalisée f(0) = 0 :

- sigmoïde : a_i(t) = A_i · [σ((t − t0_i)/r_i) − σ(−t0_i/r_i)] / N, puis Gompertz (σ remplacée par exp(−exp(−z))) ; N fixe l'échelle de A_i (A_i = valeur finale du motif) ;
  trois paramètres par sommet : amplitude A_i, début t0_i, durée r_i (≈ 3 × 32 492 au lieu de 15 × 32 492 ; avec une vitesse maximale A_i / (4 r_i) pour les cartes).
- **Départ** : l'ajustement par sommet de la croissance mesurée de SG 22 à 30 (le modèle part donc de la croissance de l'atlas, comme la chaîne).
- **Étages imbriqués** (a n'est pas identifié, E11 : on n'ajoute un degré de liberté que s'il est utile) : A seul (t0 et r globaux ajustés, 32 492 + 2 paramètres) → + t0_i → + r_i.
- **Régularisation spatiale** sur le graphe de la surface, sur les écarts au départ : (β_A/2) Σ_arêtes (δA_i − δA_j)² + (β_t/2) Σ (δt0_i − δt0_j)² + (β_r/2) Σ (δln r_i − δln r_j)², plus un rappel
  (α/2) |δp|² vers le départ, **plus fort que celui de la chaîne** (décision de P04 : a avec une régularisation forte). Les paramètres sont adimensionnés par leur échelle typique
  (A ≈ 0,8 ; t0 ≈ 0,5 ; r ≈ 0,2) pour que β et α aient le sens de `--beta` et `--alpha` de la chaîne (β = 1e-4 au départ).
- **c et k** (loi à 46 coefficients) : première exécution avec les coefficients **gelés** à ceux de la chaîne de chaque semaine (`--freeze-fields`, ce qui isole l'apport de a),
  seconde avec des coefficients affines en t partagés (2 × 46 paramètres, rappel vers la chaîne). Pas de sigmoïde sur c et k tant que la loi suffit.

### Plancher de représentation (mesuré, `tools/trajectoire_plancher.py`, `out/E61/plancher.txt`)

Résidu relatif ||Y − modèle||² / ||Y||² de SG 22 à 30 (9 semaines), par sommet :

| série | rang 1 (A_i × courbe commune) | sigmoïde | Gompertz |
|---|---|---|---|
| croissance mesurée | 0,0052 | 0,0008 | 0,0006 |
| a ajusté de la chaîne | 0,0119 | 0,0019 | 0,0019 |
| correction chaîne − mesuré (énergie 2 860 ; rms 0,154 à SG 29) | 0,0524 | **0,0180** | 0,0184 |

La sigmoïde (ou Gompertz) reproduit la croissance mesurée à 3 % d'écart rms et **98,2 %** de l'énergie de la correction que la chaîne apporte ; la correction est presque de rang 1 (95 %), c'est-à-dire
surtout un changement d'amplitude par sommet sur une courbe commune : cela plaide pour les étages imbriqués (A d'abord). Le modèle n'est donc pas limité par la forme, mais la
chaîne, elle, n'améliore pas beaucoup le départ (écart absolu de début → fin, SG 24 à 29 : 0,163 → 0,147, 0,260 → 0,250, 0,391 → 0,354, 0,584 → 0,512, 0,748 → 0,669, 0,915 → 0,854 mm ; SG 30 : aucun gain, l'itéré
retenu est le départ ; SG 22–23 : 0,028 → 0,020, 0,076 → 0,063).

### Coût joint et gradient (tâche 2)

- Coût : L(p) = Σ_{n=22}^{30} w_n L_n(θ(t_n; p)) + R(p), L_n la perte hebdomadaire de la chaîne (multi-échelle cumulative, lissages 10 et 0, mêmes poids), **w_n = 1 / L_n(départ)** (chaque semaine pèse
  autant ; variante à poids 1 en sensibilité : elle donne plus de poids aux semaines tardives, où la perte est la plus grande).
- **Branche suivie** : les 9 équilibres partent des checkpoints **fixes** de la chaîne (`ckpt_w<n>_from_lbm<n>`) ; l'équilibre de la semaine n ne dépend que de θ(t_n), pas des autres semaines. La trajectoire n'est donc pas
  intégrée de SG 21 à SG 30 ; elle contraint les semaines entre elles par la forme et par la régularisation. Limite à dire : ces checkpoints portent l'histoire de la chaîne ; une cohérence d'avance complète
  (régénérer les checkpoints depuis la trajectoire ajustée par `gyroxide run --resume`, puis réajuster, 2 passes externes) est une suite, pas la première version.
- Un seul `Problem` (même maillage `w21_left_610k_s` pour toutes les semaines) : par semaine, on échange l'état de départ, la cible (`prep/w<n>`), le tableau de croissance et l'équilibre chaud conservé de
  l'itération précédente (2,8 Mo par semaine) ; pas de rechargement (27 à 33 s d'installation par semaine) à chaque itération.
- Gradient : pour chaque semaine, l'adjoint de `adjoint_week` donne dL_n/dθ(t_n) (sommets de surface ; les nœuds intérieurs prennent la valeur de leur propriétaire) ; le gradient des paramètres est la somme, sommet par sommet,
  de dL_n/dθ_i · ∂a_i(t_n)/∂p_i (dérivées analytiques de la sigmoïde et de Gompertz), plus celui de R. Mise en œuvre : **mode de `adjoint_week`** (`--trajectory`, le `Problem` n'étant pas une bibliothèque) plutôt qu'un
  nouvel exemple de 3 000 lignes ; L-BFGS et recherche linéaire d'Armijo inchangés (le pas maximal porte sur les paramètres adimensionnés).

### Critères chiffrés (tâche 3) — à valider

1. **Gradient** : rapport différence finie centrée / adjoint de la perte jointe, dans une direction lisse aléatoire de l'espace des paramètres, à h = 0,05 et 0,25 (`CHECK_HS`, V4) : **1 ± 0,01** aux deux pas (V4 : 1,0005 à 1,005 ;
   E11 : 1,0009 et 1,0016).
2. **Équilibre ne dépendant que de θ(t_n)** : pour 3 semaines (SG 24, 27, 30), l'équilibre repart (a) du checkpoint, (b) de l'équilibre chaud d'une autre itération ; écart de perte < 0,2 % et écart rms des nœuds < 0,01 mm
   (le bruit de convergence vu : 0,07 % de la perte, E46 ; 0,18 % entre exécutions, E33).
3. **Ajustement** : écart absolu rms (cortex) de la semaine n au plus **10 % au-dessus** de la chaîne pour chaque semaine de SG 22 à 30, **et** moyenne sur ces semaines au plus 10 % au-dessus. Mise en garde chiffrée :
   la chaîne gagne peu sur son départ (4 à 17 % de SG 23 à 29, aucun à SG 30), donc ce critère seul est tenu par la croissance mesurée à SG 29 et 30 (0,915 contre 0,854 : +7 % ; 1,140 contre 1,140) ; je propose d'ajouter
   **la part du gain de la chaîne retrouvée ≥ 70 %** sur SG 24 à 29 : (départ − joint) / (départ − chaîne). La mesure se fait par `gyroxide eval` / `deviation_mm.json`, au même itéré sélectionné (`--select-by loss`).
4. **Paramètres** : 3 × 32 492 (étage complet) contre 15 × 32 492 ; cartes de A, t0, vitesse maximale rapportées **à part, avec leur dispersion** (voir plus bas) ; aucun élément retourné.

### Ce qu'on apprend sur a, et comment le présenter (E11, E56)

La vérité synthétique de SG 29 (E11) ne retrouve pas a (corrélation < 0,1 aux grandes échelles) : a se compense avec c et k. Conséquences pour P07 : (1) les cartes de A, t0, r sont présentées comme
**une croissance mécaniquement suffisante**, pas comme la croissance de l'atlas retrouvée ; (2) leur dispersion est mesurée, pas supposée : trois départs (croissance mesurée, chaîne, croissance mesurée perturbée par une
carte lisse connue) donnent trois jeux de cartes ; rapport écart entre départs / variation spatiale des cartes, par bande de longueur d'onde (lobes, primaires, secondaires), comme le critère de P04 ;
(3) un essai de récupération sur trajectoire synthétique connue (vérité de P04 étendue aux 9 semaines : seulement des équilibres directs, sans inversion préalable) dira si le paramétrage rend A, t0, r **mieux**
identifiables que a semaine par semaine ; il est proposé en option (une étape), non requis par le critère.

### Budget de calcul (PGX)

- Itération jointe = 9 équilibres + 9 adjoints. La chaîne coûte 158 min pour SG 23 à 30 en 60 itérations par semaine, soit environ 2,6 min par itération jointe (machine partagée) ; avec les pas rejetés de la recherche
  linéaire, **≈ 4 min**. Équilibre + adjoint seuls : ≈ 35 s par semaine (E56 : 70 s pour deux équilibres et deux adjoints, machine au repos).
- Trois étages : A (60 itérations), + t0 (40), + r (40) = 140 itérations, **≈ 9 à 10 h** machine au repos, 20 à 30 h machine partagée (jusqu'à 3 × avec trois calculs concurrents). Gompertz : un second passage identique.
- Tâche 2, contrôle du gradient : 4 équilibres + 4 adjoints par semaine → 5 min. Tâche 2, vérification de la branche : 3 semaines × 2 équilibres, 6 min.
- Mémoire : un seul `Problem` + 9 états chauds de 2,8 Mo ; à mesurer à la première exécution (RSS).

### Décisions de François (18 novembre 2026, après-midi) : toutes les recommandations

1. **Paramétrage** : étages A → t0 → r, sigmoïde puis Gompertz.
2. **c et k** : coefficients gelés à ceux de la chaîne pour le premier ajustement (`--freeze-fields`) ; affines en t ensuite, seulement si nécessaire.
3. **Critère 3** : « au plus 10 % au-dessus de la chaîne » **et** part du gain de la chaîne retrouvée ≥ 70 % sur SG 24 à 29.
4. **Poids des semaines** : normalisés par la perte de départ (w_n = 1 / L_n(départ)) ; poids 1 en sensibilité.
5. **Branche suivie** à checkpoints fixes de la chaîne pour la première version ; la cohérence d'avance en suite.

### Mise en œuvre (tâche 2)

- `gyroxide-model::trajectory` (module de la bibliothèque, testé) : courbes sigmoïde et Gompertz normalisées par sommet (f(0) = 0, f(1) = A),
  dérivées analytiques en A, t0 et r, ajustement par sommet de la croissance mesurée (amplitude seule en forme fermée ; trois paramètres par
  Gauss-Newton amorti). Les dérivées sont contrôlées par différences finies dans les tests.
- À faire ensuite : le mode `--trajectory` d'`adjoint_week` (échange par semaine de l'état de départ, de la cible et de la table de croissance dans un seul
  `Problem`, coût joint, gradient assemblé par ces dérivées, régularisation spatiale), le contrôle du gradient par différences finies (critère 1) et
  l'ajustement joint en arrière-plan.

### Mode trajectoire (E125, 8 décembre 2026)

Reprise d'E61 (décision de François du 8 décembre). Choix de mise en œuvre, qui s'écarte de « un seul `Problem` » prévu plus haut :

- `adjoint_week --eval-grad <dossier>` : à un theta donné (`--theta-init`), équilibre depuis le checkpoint, perte de la semaine au dernier
  niveau avec tous les niveaux cumulés (normalisation de la chaîne par `--level-norm`), gradient par l'adjoint, puis arrêt ; écrit
  `eval.json`, `grad.npy` (a par sommet de surface, puis coefficients des champs) et `x_eq.npy`. Avec `--beta 0 --alpha 0`, c'est le
  gradient de la seule perte de données.
- `tools/trajectory_fit.py` : courbes (sigmoïde, Gompertz) et dérivées, étages A → t0 → r, régularisation sur les paramètres
  adimensionnés, coût joint et L-BFGS (scipy) ; chaque évaluation lance `adjoint_week --eval-grad` pour les 9 semaines, **en
  parallèle** (`--parallel`), ce qui remplace l'échange d'état dans un seul `Problem` (plus simple, et parallèle entre semaines ;
  prix : 30 s d'installation et l'équilibre depuis le checkpoint à chaque évaluation, sans état chaud). c et k : coefficients de la
  chaîne de la semaine (theta de `fit<n>_lbm`), non ajustés. Les courbes sont réécrites en Python (le module Rust
  `gyroxide-model::trajectory` reste, testé) ; tests : `tools/tests/test_trajectory_fit.py` (dérivées contre différences finies,
  étages, gradient du coût joint avec un évaluateur factice).
- Essai court (PGX chargée à 94 % par d'autres calculs, SG 25 seule) : une évaluation en 15 min, dont 48 s pour l'adjoint ;
  l'équilibre de départ (`--relax0 3000`) domine.
- **Contrôle du gradient (critère 1) : non tenu** (8 décembre, PGX ; direction lisse, étage A) : rapport différence finie / adjoint
  1,70 à h = 0,05 et 2,06 à h = 0,25 ; par semaine 1,2 à 2,3 de SG 22 à 27, 0,95 à 1,14 de SG 24 et 28 à 30. **Cause** (diagnostic du
  9 décembre, SG 23) : des **modes mous** de l'équilibre aux semaines précoces ; le Newton s'arrête vers |F| = 1e-5, la position de
  l'équilibre le long de ces modes dépend du décalage du solveur (K + σI : perte 4,737 → 4,804 quand σ passe de 1e-3 à 1e-5 fois le
  quotient de Rayleigh), la perte n'est pas lisse à moins de 1e-3 près sur a, et l'adjoint, calculé avec le même décalage, sous-estime
  la réponse dans ces directions. Ce n'est pas une erreur du mode trajectoire : la chaîne hebdomadaire utilise le même gradient.
  **Décision de François (9 décembre)** : ajuster avec ce gradient, critère 1 déclaré non tenu, jugement sur le critère 3.
- **Échec du premier ajustement** (PGX, parti le 10 décembre à 21 h, arrêté le 11 à 4 h 10, étage A) : à la 21e évaluation,
  `adjoint_week` a planté sur un NaN à SG 27 (`deviation_mm`, tri). Le point essayé par la recherche linéaire de L-BFGS-B avait
  t0 ≈ 1,06 et r ≈ 0,030 (dernier point accepté : t0 = 0,401, r = 0,100) : a ≈ 2·10⁻⁹ à SG 27, croissance nulle de SG 22 à 30 ;
  à SG 26, le même point donnait un équilibre non atteint (|F| 8,1e-3 → 6,4e-3, perte 12,2 au lieu de 5,7). **Cause** : à l'étage
  A, t0 et r étaient communs et libres, sans bornes ; leur gradient, somme sur les 32 492 sommets, écrasait celui des A par sommet.
  En 21 évaluations (6 itérations acceptées, 18 min chacune, 9 semaines en parallèle), J n'est passé que de 9,000 à 8,776, et tout
  par t0 (−0,049) et r (−0,024) : les A n'avaient pas bougé (écart maximal 7·10⁻⁴) ; des essais à J = 1517 et 115 ont forcé des reculs.
- **Correction (15 décembre, choix de François « corriger puis relancer »)** :
  - bornes de domaine dans L-BFGS-B : A ≥ 0,05, t0 dans [0,2 ; 0,8], r dans [0,05 ; 0,3] ; le départ est ramené dans les bornes ;
  - étage A : **t0 et r fixes** (valeurs de `--init`), seuls les A par sommet sont libres ; à l'étage At0, r est commun et porté par la
    variable N · z (gradient = moyenne des gradients par sommet, à l'échelle des composantes par sommet) ;
  - `adjoint_week --eval-grad` : si l'équilibre de départ n'est pas fini ou si |F| final dépasse `--eval-max-residual` (défaut
    1e-3 ; les évaluations saines de l'échec restaient sous 1,3e-4), écrit `eval.json` avec une perte infinie et sort avec le code 3 ;
    `trajectory_fit.py` en fait J = +∞ (la recherche linéaire recule ; si L-BFGS-B ne progresse plus, l'étage se termine et
    `params_final.npz` est écrit) ; `deviation_mm` trie avec `total_cmp` ;
  - `--depart depart.npz` reprend les poids w_n d'un passage précédent sans réévaluer le départ mesuré ; reprise par
    `--init params_006.npz` (dernier point accepté).
- **Ajustement corrigé** (PGX, 15 décembre, 7 h 47 de calcul, 9 semaines en parallèle) : J 9,000 -> 6,536 (étage A, 6 itérations)
  -> 6,317 (At0, 5 itérations) -> 6,317 (full, 1 itération, sans gain). Aucune évaluation à perte infinie.
- **Critère 3** (écart absolu rms en mm à l'équilibre des paramètres finaux, contre l'ajustement final de la chaîne `paper_r0857`) :

| SG | 22 | 23 | 24 | 25 | 26 | 27 | 28 | 29 | 30 |
|---|---|---|---|---|---|---|---|---|---|
| trajectoire / chaîne | 1,30 | 1,05 | 0,97 | 0,93 | 0,99 | 1,06 | 1,09 | 1,05 | 1,03 |
| part du gain de la chaîne | 0,25 | 0,77 | 1,31 | 2,70 | 1,05 | 0,57 | 0,20 | 0,33 | — |

  Moyenne : +3,7 % au-dessus de la chaîne, part du gain 1,03 sur SG 24–29. Tenu en moyenne, pas semaine par semaine (SG 22 à +30 %,
  sur 0,026 mm contre 0,020 ; SG 27–29 sous 70 %). **Décision de François (16 décembre) : E125 partiel**, P07 reste ouvert pour P08 :
  les semaines tardives (SG 27–29) demandent plus de liberté que la sigmoïde par sommet à t0 et r communs (étage A) ou un étage full
  qui progresse.


