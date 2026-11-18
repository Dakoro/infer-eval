# Optimisation de `mul_mat_q` (Q1_0) — journal

Piste ouverte par le bilan GPU (`claude/bilan-gpu-rtx4070-bonsai8b.md`, sections 3.2, 10 et 11) : à 16 utilisateurs, Bonsai-8B suit presque l'horloge SM (sensibilité 0,84) et n'a que 1,2–1,4× d'avance sur Qwen3-8B Q4_K_M de même architecture ; `mul_mat_q` occupe ~70 % du temps avec une occupation atteinte de 17 %. Deux leviers mesurés par `ncu show` : (1) la grille stream-K (36 blocs pour 72 emplacements, 0,5 vague) ; (2) les ressources par bloc (96 registres/thread, 43 Ko de mémoire partagée → 2 blocs/SM au plus).

Matériel et logiciel : RTX 4070 Laptop (36 SM, sm_89), horloge SM verrouillée à 1 305 MHz, llama.cpp fork PrismML (commit `6447906`, 6/11/2026), Bonsai-8B Q1_0, flash attention, KV f16.

## Bilan cumulé (17/11/2026) — **+17 % à 16 utilisateurs, +8 % à 32, +8 % en préremplissage (mesure directe, étapes 1 à 3)**

| Régime | Origine | Étapes 1 à 3 | Écart médian | Écart par paire |
|---|---|---|---|---|
| Décodage 16 utilisateurs | 612,4 tok/s | **715,5 tok/s** | **+16,8 %** | +17,4 / +16,9 / +9,2 % |
| Décodage 32 utilisateurs | 847,6 tok/s | **919,2 tok/s** | **+8,4 %** | +8,4 / +8,6 / +3,7 % |
| Préremplissage 2 048 | 2 226 tok/s | **2 403 tok/s** | **+7,9 %** | +7,8 / +7,4 % (paire 3 écartée) |
| Noyau `mul_mat_q` J=16 (Nsight Compute) | 70,8 µs | **55,4 µs** | **−21,7 %** | — |
| Projection finale (`mul_mat_q` fallback) | 1 325 µs | **959 µs** | **−27,6 %** | — |

Justesse : perplexité 15,7472 ± 0,69 aux étapes 1 et 2, 15,7450 à l'étape 3 (ordre de sommation) ; `test-backend-ops -o MUL_MAT` 2 943 / 2 943 à chaque étape. Le correctif 1 est neutre par défaut (variable d'environnement absente) ; les correctifs 2 et 3 s'appliquent toujours ; le correctif 3b est activé par `-DGGML_CUDA_MMQ_Q1_0_B_LDMATRIX` (expérimental). Détail en fin de document (« Mesure directe du cumul, étapes 1 à 3 »). Mesure précédente, étapes 1 + 2 seules : +11,9 % à 16 utilisateurs, +8,8 % à 32.

## Étape 1 (16/11/2026) : grille stream-K à 2 blocs par SM — **+5,7 % à 16 utilisateurs, +3,6 % à 32**

### Correctif (`mmq-stream-k-occupancy.patch`, `ggml/src/ggml-cuda/mmq.cuh`, +40 lignes)

Dans `launch_mul_mat_q`, la grille stream-K valait `std::min(nsm, nwork)` (un bloc par SM). Variable d'environnement `GGML_CUDA_MMQ_SK_BLOCKS_PER_SM` : non définie ou 1 = comportement d'origine ; `k > 1` = `min(k, occupation)` blocs par SM ; `0` = le maximum permis par l'occupation (`cudaOccupancyMaxActiveBlocksPerMultiprocessor`, calculé une fois par instance du noyau, hypothèse mono-GPU). Le noyau stream-K et `mul_mat_q_stream_k_fixup` découpent le travail par `gridDim.x` : toute taille de grille est correcte, seul l'ordre de sommation FP32 des tuiles partielles change. Le choix entre mode tuiles (efficacité ≥ 90 %) et stream-K est inchangé. Compilé sans avertissement (CUDA 13.5, sm_89).

```cpp
// avant
const dim3 block_nums_stream_k(GGML_CUDA_CC_IS_NVIDIA(cc) && tiles_efficiency_percent >= 90 ? ntiles_dst : std::min(nsm, nwork), 1, 1);
// après
static int sk_blocks_per_sm = -1; // par instance du noyau
if (sk_blocks_per_sm < 0) { /* lecture de la variable, requête d'occupation, journal GGML_LOG_INFO */ }
const dim3 block_nums_stream_k(GGML_CUDA_CC_IS_NVIDIA(cc) && tiles_efficiency_percent >= 90 ? ntiles_dst : std::min(nsm*sk_blocks_per_sm, nwork), 1, 1);
```

### Protocole (`scripts/sk-ab.sh`)

Un seul build (`build-sk`), réglage par l'environnement : sk1 (variable absente) contre sk2 (`=2`). Deux paires par régime, ordre alterné (sk1/sk2 puis sk2/sk1), GPU refroidi à 55 °C avant chaque run (horloge libérée pendant l'attente), bench sous `infer-gpu record`. Régimes : n16 (P32, T512, 4 rép.), n32 (P32, T512, 3 rép.), pp2048 (prompt 2 048, 30 rép., témoin). Puis Nsight Compute à 16 utilisateurs avant / après.

### Justesse

- `test-backend-ops -o MUL_MAT -b CUDA0` avec sk2 : **2 943 / 2 943 tests réussis**.
- Perplexité (book.txt, 20 segments) : **15,7472 ± 0,69 dans les deux cas** (identique à la valeur MMQ du bilan).

### Débit (1 305 MHz, horloges SM et mémoire constantes, P0, 65–67 °C)

| Régime | sk1 (origine) | sk2 (2 blocs/SM) | Écart | Plage des répétitions sk1 / sk2 |
|---|---|---|---|---|
| Décodage 16 utilisateurs | 611,3 tok/s | **646,2 tok/s** | **+5,7 %** | 610,3–611,9 / 626,2–649,2 |
| Décodage 32 utilisateurs | 848,7 tok/s | **879,6 tok/s** | **+3,6 %** | 848,2–849,1 / 879,4–879,8 |
| Préremplissage 2 048 (témoin) | 2 238 tok/s | 2 238 tok/s | 0,0 % | — |

Les gains sont significatifs malgré leur taille : les deux paires et les deux ordres donnent le même écart, et les plages de répétitions ne se recouvrent pas (dispersion intra-run ≤ 0,3 % hors une répétition à 626). La règle de bruit ±3–4 % du bilan vaut pour des runs longs et chauds, pas pour ces runs refroidis de 50–60 s. La référence sk1 à 16 utilisateurs (611 tok/s) reproduit celle du bilan (606) à 1 % près.

### Nsight Compute, 16 utilisateurs (`infer-gpu ncu show`)

| `mul_mat_q<41,16,…>` | sk1 | sk2 |
|---|---|---|
| Grille | 36 blocs (0,50 vague) | **72 blocs (1,00 vague)** |
| Occupation théorique / atteinte | 33 % / 17 % | 33 % / **29 %** (13,9 warps/SM) |
| SM / mémoire (L1, partagée) / DRAM | 49 % / 53 % / 23 % | 55 % / 60 % / 26 % |
| Verdict | occupancy-bound | **balanced** |
| Part du temps | 71 % | 67 % |

`mul_mat_q_stream_k_fixup` : 7 % → 10 % du temps (deux fois plus de blocs, donc plus de tuiles partielles à recombiner ; 0,33 → 0,67 vague).

Décomposition du temps d'un pas (parts ncu × débits mesurés, sk1 = 1) : `mul_mat_q` 0,710 → 0,634 (**−11 %**) ; fixup 0,070 → 0,095 (**+35 %**) ; `flash_attn_ext_f16` 0,160 → 0,161 (inchangé, contrôle) ; quantification 0,050 → 0,047 ; total 1 → 0,946.

### Conclusions

1. **Levier (1) confirmé, gain modeste** : l'occupation atteinte passe de 17 à 29 % (×1,7), mais `mul_mat_q` ne gagne que 11 % : deux blocs par SM se partagent les mêmes unités, et le noyau n'était pas purement limité par la latence. Il est désormais « balanced » (SM 55 %, mémoire L1/partagée 60 %).
2. **Environ un tiers du gain de `mul_mat_q` est repris par le fixup** (0,076 gagné, 0,025 repris). Le +35 % sur ce noyau repose sur des parts ncu arrondies au point (7 → 10 %) : il est incertain, entre environ +20 et +60 %. Le gain net est de 5,7 % à 16 utilisateurs, 3,6 % à 32.
3. **Aucun coût ailleurs** : préremplissage inchangé, perplexité identique, tests unitaires verts. Le correctif est neutre par défaut (variable absente).

## Diagnostic après l'étape 1 (16/11/2026) : raisons d'attente des warps

Nsight Compute, sections `WarpStateStats` et `SchedulerStats`, `mul_mat_q<41,16,0,30,0>`, 19 lancements de décodage à 16 utilisateurs (ncu --page raw, `LC_ALL=C`).

| Par ordonnanceur | sk1 (36 blocs) | sk2 (72 blocs) | Écart |
|---|---|---|---|
| Warps actifs | 2,00 | 3,50 | +75 % |
| Warps prêts | 0,48 | 0,83 | +73 % |
| Instructions émises par cycle | 0,34 | 0,40 | **+18 %** |
| Cycles entre deux instructions d'un warp | 5,92 | 8,72 | **+47 %** |

Loi de Little vérifiée (émission = warps actifs / cycles par instruction : 2,0/5,92 = 0,34 ; 3,5/8,72 = 0,40). +75 % de warps n'apportent que +18 % d'émission parce que chaque warp attend 47 % plus longtemps : **une ressource partagée sature**, ce n'est pas un simple manque de warps.

Cycles d'attente par instruction émise (la somme donne les cycles par instruction) :

| Raison | sk1 | sk2 | Écart | Signification |
|---|---|---|---|---|
| MIO throttle | 0,70 | **1,69** | **+0,99** | file des instructions de mémoire partagée pleine |
| not selected | 0,40 | 1,05 | +0,65 | warp prêt mais un autre a été choisi (bénin) |
| LG throttle | 0,41 | 0,74 | +0,33 | file des chargements globaux pleine |
| math pipe throttle | 0,39 | 0,68 | +0,30 | unité de calcul (entiers / conversions) occupée |
| barrier | 0,44 | 0,73 | +0,29 | attente à `__syncthreads` |
| IMC miss | 0,28 | 0,51 | +0,23 | cache des constantes (paramètres du noyau) |
| dispatch stall | 0,13 | 0,28 | +0,15 | |
| short scoreboard | 0,27 | 0,37 | +0,10 | latence mémoire partagée |
| wait | 0,92 | 0,98 | +0,06 | dépendances à latence fixe |
| long scoreboard | 0,91 | 0,62 | **−0,29** | latence mémoire globale, mieux masquée |
| selected | 1,00 | 1,00 | — | émission |
| **Total** | **5,92** | **8,72** | +2,80 | |

Note : les lignes listées somment à 5,85 (sk1) et 8,65 (sk2) ; ~0,07 cycle par instruction, identique dans les deux cas, relève de raisons non listées (à identifier dans la page raw).

Lecture : la mémoire globale n'est plus le problème (long scoreboard en baisse, DRAM à 26 %). Le noyau est limité par **le nombre d'instructions autour des tensor cores** : files mémoire partagée (MIO) et chargements globaux (LG), unités de calcul. **Le levier (2) (plus de blocs par SM) est déprioritisé** : il ajouterait des warps qui se disputeraient les mêmes files.

### Analyse du code machine (cuobjdump, CUDA 13.5, sm_89 ; comptes statiques)

`mul_mat_q<41,16,…>` : 1 712 instructions, dont **32 IMMA** (le travail utile), 176 PRMT (dépliage des bits), 128 conversions entier → flottant + 128 FMUL + 128 FFMA (application des facteurs d'échelle après chaque IMMA), 114 lectures en mémoire partagée (72 scalaires), 63 écritures (47 scalaires, 16 `STS.128`), 65 chargements globaux dont **48 sur 16 bits** (`LDG.E.U16`), 13 barrières. 0 octet de débordement de registres.

Causes repérées dans le code (`mmq-load-tiles.cuh`, `mmq-vec-dot.cuh`) :
1. **Facteurs d'échelle chargés de façon redondante.** Q1_0 a un facteur fp16 pour 128 poids ; le chargeur l'écrit en 4 copies (format Q8_0 : un facteur par 32) et chaque warp ne traite qu'**une ligne par itération** : 16 itérations par tuile, 8 voies utiles sur 32. Plus d'instructions de chargement / écriture pour les facteurs que pour les poids 1 bit.
2. **Chargements de poids sur 16 bits** : un bloc Q1_0 fait 18 octets (alignement 2), d'où `LDG.E.U16` ; des chargements plus larges demanderaient de réorganiser les poids au chargement du modèle.
3. **Produit scalaire générique Q8_0** (`vec_dot_q8_0_q8_1_mma`) : relit le facteur de x et applique `C*dA*dB` tous les 32 éléments, alors que le facteur de x est constant sur 128.
4. Les poids dépliés sont déjà écrits en `STS.128` (vectorisé par le compilateur).

## Étape 2 (16/11/2026) : chargement des facteurs d'échelle Q1_0 réparti sur les voies — **noyau −7,6 %, projection finale −25 %, +3,2 % à 32 utilisateurs**

### Correctif (`mmq-q1_0-scale-load.patch`, `mmq-load-tiles.cuh`, +13 / −2 lignes)

La boucle des facteurs couvre `warp_size / scale_entries_per_row` = 4 lignes par itération de warp (au lieu d'une) : 4 itérations par tuile au lieu de 16. Mêmes valeurs écrites aux mêmes emplacements (format inchangé, produit scalaire inchangé). Garde pour les tailles de tuile non multiples, `static_assert` sur la division du warp.

Effet sur le code machine (statique, compilé) :
- variante principale J=16 : `LDG.E.U16` 48 → **24**, écritures scalaires en mémoire partagée 47 → **23**, conversions fp16 → fp32 32 → **8**, total 1 712 → **1 600** (−6,5 %), registres inchangés (96) ;
- **variante `fallback`** (bords de matrice ; ici la projection finale vers le vocabulaire, 1 185 blocs, mode tuiles) : **154 → 118 registres**, ce qui permet 2 blocs par SM au lieu de 1 (effet de bord non prévu).

### Protocole (`scripts/ab.sh`)

Deux builds : A = `build-sk` (correctif 1 seul), B = `build-ld` (correctifs 1 + 2), tous deux avec `GGML_CUDA_MMQ_SK_BLOCKS_PER_SM=2`. Justesse (test-backend-ops, perplexité) pour A et B ; débit en paires alternées (n16, n32, pp2048) ; Nsight Compute (`ncu show`, raisons d'attente, compteurs dynamiques d'instructions et conflits de banc).

### Justesse

`test-backend-ops -o MUL_MAT -b CUDA0` : 2 943 / 2 943 pour A et B. Perplexité : 15,7472 ± 0,69 pour A et B.

### Nsight Compute (horloges fixées par ncu, indépendant de la chaleur) — mesure de référence de l'étape

| `mul_mat_q<41,16,0,…>` (19 lancements, moyenne par lancement) | A (sk2) | B (ld) | Écart |
|---|---|---|---|
| Durée | 61,9 µs | **57,2 µs** | **−7,6 %** |
| Instructions exécutées | 4,46 M | 4,04 M | −9,4 % |
| Chargements globaux | 215 040 | 129 024 | **−40 %** |
| Écritures en mémoire partagée | 215 616 | 129 600 | **−40 %** |
| Lectures en mémoire partagée (hors `ldmatrix`, cf. étape 3) | 319 272 | 319 272 | 0 |
| Instructions émises par cycle et par ordonnanceur | 0,404 | 0,398 | ≈ |
| Cycles par instruction | 8,72 | 9,01 | +3 % |
| Attente LG throttle (cycles absolus = ratio × instructions) | 3,22 M | 2,78 M | −14 % |
| Attente MIO throttle (cycles absolus) | 7,50 M | 6,51 M | −13 % |
| Attente long scoreboard (cycles absolus) | 2,75 M | 3,91 M | **+42 %** |
| Attente short scoreboard (cycles absolus) | 1,64 M | 1,87 M | +14 % |
| Conflits de banc, écritures en mémoire partagée | 238 906 | 265 345 | +11 % |

| `mul_mat_q<41,16,1,…>` (fallback, 1 lancement par pas) | A | B | Écart |
|---|---|---|---|
| Durée | 1 324 µs | **998 µs** | **−24,6 %** |
| Instructions | 115,4 M | 92,4 M | −20 % |
| Chargements globaux / écritures en mémoire partagée | 4,55 M / 4,56 M | 2,73 M / 2,74 M | −40 % |
| Warps actifs par ordonnanceur (émission × cycles/instr.) | ≈ 2,0 | ≈ 3,9 | ×2 (154 → 118 registres) |

Effet attendu sur un pas à 16 utilisateurs (24,8 ms) : −1,27 ms (`mul_mat_q` J=16 : 67 % du temps × 7,6 %) − 0,33 ms (projection finale) ≈ **−6,4 % de temps, soit ≈ +6–7 % de débit**. Estimation : parts ncu arrondies et noyaux sérialisés à horloges de ncu.

`ncu show` (B) : `mul_mat_q` 65 % du temps (67 % en A), SM 47 % (55 %), mémoire L1/partagée 62 % (60 %), DRAM 28 % (26 %), verdict *memory-bound* (au sens L1 / mémoire partagée).

### Débit (1 305 MHz, séance de l'après-midi)

| Régime | Paire 1 (A → B) | Paire 2 (B → A) | Médiane A → B | Verdict |
|---|---|---|---|---|
| 32 utilisateurs | 860,5 → 887,3 (+3,1 %) | 873,3 → 901,6 (+3,2 %) | 866,9 → 894,5 (**+3,2 %**) | net (plages 836–877 / 887–902) |
| 16 utilisateurs | 625,8 → 670,5 (+7,1 %) | 641,6 → 638,0 (−0,6 %) | 633,7 → 654,3 (+3,2 %) | non tranché par le débit seul |
| Préremplissage 2 048 | +1,6 % | +2,3 % | 2 202 → 2 244 (+1,9 %) | bruit probable |

Séance bruitée : GPU à 58 °C au repos (six attentes de refroidissement de 10 min atteintes, série de 1 h 30), décrochages ponctuels de l'horloge mémoire (6 001 / 7 001 MHz) y compris en référence, sk2 à 16 utilisateurs à 613–644 tok/s contre 642–649 le matin ; les runs A baissent tous au fil des répétitions (−3 à −5 %), les runs B presque pas (asymétrie non expliquée, probablement thermique). **Le verdict de l'étape repose sur Nsight Compute.**

### Conclusions

1. **Objectif atteint** : −40 % de chargements globaux et d'écritures en mémoire partagée, files LG et MIO soulagées de 13–14 %, noyau principal −7,6 %, projection finale −25 % (registres libérés → 2 blocs par SM).
2. **Effet secondaire** : l'attente de la mémoire globale augmente (+42 % en cycles) : chaque chargement de facteurs couvre maintenant 4 lignes de la matrice (4 lignes de cache par instruction au lieu d'une). Elle reprend une partie du gain.
3. **Nouveau conflit de banc** (+11 % sur les écritures en mémoire partagée) : les 4 lignes écrites par un warp (pas de 76 entiers, soit 12 bancs) se recouvrent partiellement (lignes 0 et 3). Coût faible, corrigeable par un décalage.
4. **Les lectures en mémoire partagée (319 000 par lancement, inchangées) sont désormais la principale charge de la file MIO** : cible de l'étape 3.
5. Méthode : quand le débit d'une séance est trop bruité, les durées de noyau et compteurs d'instructions de Nsight Compute (horloges fixées) tranchent.

## Mesure directe du cumul (16/11/2026, 18 h 20 – 19 h 10) : origine contre étapes 1 + 2

### Protocole

`scripts/ab.sh` : A = origine (`build-sk`, variable `GGML_CUDA_MMQ_SK_BLOCKS_PER_SM` absente : comportement du fork), B = étapes 1 + 2 (`build-ld`, `=2`). Trois paires alternées (A/B, B/A, A/B) par régime, n16 et n32, `COOL_C=60` (attentes de refroidissement de 25 s à 5 min, aucune limite de 10 min atteinte), puis Nsight Compute (`ncu show`, raisons d'attente, compteurs dynamiques). Justesse déjà vérifiée aux étapes 1 et 2 (non refaite).

### Débit (1 305 MHz, 63–72 °C)

| Régime | Paire 1 (A → B) | Paire 2 (B → A) | Paire 3 (A → B) | Médiane A → B |
|---|---|---|---|---|
| 16 utilisateurs | 611,0 → 666,3 (**+9,1 %**) | 595,7 → 678,0 (**+13,8 %**) | 579,7 → 661,9 (**+14,2 %**) | 595,7 → 666,3 (**+11,9 %**) |
| 32 utilisateurs | 822,8 → 914,6 (**+11,2 %**) | 820,9 → 893,3 (**+8,8 %**) | 803,8 → 852,0 (**+6,0 %**) | 820,9 → 893,3 (**+8,8 %**) |

Les six paires sont positives, dans les deux ordres ; plages des répétitions à 16 utilisateurs sans recouvrement (576–611 contre 642–687). L'origine se dégrade au fil de la séance (611 → 596 → 580 tok/s à 16 utilisateurs, décrochages de l'horloge mémoire à 6 001 / 7 001 MHz en paire 3) davantage que B (666 / 678 / 662) : l'écart de la paire 1, la plus froide (+9,1 %), est l'estimation la plus prudente. La référence d'origine de la paire 1 (611,0 tok/s) reproduit celle de l'étape 1 (611,3).

### Nsight Compute (horloges fixées par ncu)

| `mul_mat_q<41,16,0,…>` (19 lancements, moyenne par lancement) | Origine | Étapes 1 + 2 | Écart |
|---|---|---|---|
| Durée | 70,5 µs | **57,8 µs** | **−17,9 %** |
| Instructions exécutées | 4,42 M | 4,04 M | −8,5 % |
| Instructions émises par cycle et par ordonnanceur | 0,339 | 0,396 | **+17 %** |
| Chargements globaux | 215 040 | 129 024 | −40 % |
| Écritures en mémoire partagée | 215 328 | 129 600 | −40 % |
| Lectures en mémoire partagée (hors `ldmatrix`) | 318 801 | 319 272 | ≈ |
| Conflits de banc, écritures / lectures en mémoire partagée | 229 376 / 0 | 265 159 / 808 | +16 % / négligeable |

| Projection finale (`mul_mat_q<41,16,1,…>`) | Origine | Étapes 1 + 2 | Écart |
|---|---|---|---|
| Durée | 1 330 µs | **1 009 µs** | **−24,1 %** |

`ncu show` : `mul_mat_q` 69 % → 62 % du temps (occupation atteinte 17 → 30 %, verdict *occupancy-bound* → *memory-bound* au sens L1 / mémoire partagée) ; `mul_mat_q_stream_k_fixup` 7 → 11 % ; `flash_attn_ext_f16` 18 → 20 %.

Cohérence : les étapes séparées donnaient 70,5 → 61,9 µs (−12,1 %, mesure de l'origine de ce soir comparée au sk2 de l'après-midi) puis −7,6 %, soit −18,8 % combinés, contre −17,9 % mesurés directement. À partir des parts `ncu show`, le temps d'un pas (hors projection finale, absente de l'échantillon de 40 noyaux) passe à 0,913 (flash attention : 0,18 → 0,183, inchangé, contrôle ; fixup : 0,07 → 0,10) ; avec la projection finale (−0,32 ms sur 26,2 ms), **gain prédit ≈ +11 %, mesuré +9 à +14 % (médiane +11,9 %)** à 16 utilisateurs.

### Conclusions

1. **Gain cumulé établi : +12 % à 16 utilisateurs (+9 % au plus prudent), +9 % à 32**, avec un modèle de prédiction par Nsight Compute qui retrouve le débit mesuré.
2. Le noyau principal gagne 18 % ; l'occupation atteinte passe de 17 à 30 %, le débit d'émission de +17 %, pour 8,5 % d'instructions en moins.
3. Indicatif : l'avance de Bonsai sur Qwen3-8B Q4_K_M à 16 utilisateurs (1,36× dans la section 11 du bilan, réglages T256) passerait à ≈ 1,5× ; à confirmer par une mesure dans les mêmes conditions.

## Étape 3 (16–17/11/2026) : produit scalaire spécialisé Q1_0 et tuiles B par `ldmatrix` — **noyau J=16 ≈ −6,5 %, ≈ +2,5 % à 16 utilisateurs**

Détail complet (analyse, prévisions écrites avant chaque mesure, compteurs) : `claude/optim-mul_mat_q-etape3.md`.

### Correctifs

- **Correctif 3, vd** (`mmq-q1_0-vec-dot.patch`, `mmq-vec-dot.cuh` +96 lignes, `mmq.cuh` 1 ligne) : `ggml_cuda_mmq_vec_dot_q1_0_q8_1_mma`, branche NVIDIA (AMD garde le code générique). Facteur de x lu une fois par bloc de 128 ; `Σ C·dB` sur les 4 sous-blocs puis une multiplication par dA. FMUL 128 → 32 dans le noyau J=16.
- **Correctif 3b, vb2** (`mmq-q1_0-b-ldmatrix.patch` + `mmq-q1_0-b-ldmatrix-j16.patch`, drapeau `-DGGML_CUDA_MMQ_Q1_0_B_LDMATRIX`) : tuiles B (activations) chargées par `ldmatrix.x4` (deux sous-blocs à la fois) au lieu de 16 `LDS` scalaires, **pour J ≤ 16 seulement** : la première version (toutes J) passait à 1 bloc/SM pour J=24/32 et débordait pour J ≥ 96 ; corrigée avant toute mesure.

Constat préalable : l'hypothèse de départ (relectures de dA) ne valait rien en lectures partagées — le compilateur fusionnait déjà les 4 copies en un `LDS.128` ; 62 % des lectures du produit scalaire étaient les tuiles B.

### Résultats (Nsight Compute, horloges fixées ; débit à 1 305 MHz, 3 paires alternées)

| | ld → vd | vd → vb2 |
|---|---|---|
| Durée noyau J=16 | 58,06 → 57,14 µs (**−1,6 %**) | 56,20 → 53,38 µs (**−5,0 %**) |
| Instructions J=16 | −8,2 % (FMUL, hors file MIO) | −4,9 % (lectures partagées) |
| Attente MIO (cycles absolus) | **+17 %** | **−17 %** |
| Projection finale | −0,4 % | −3,5 % |
| Débit 16 / 32 utilisateurs (médiane) | +0,3 % / +0,9 % | +2,2 % / 0,0 % |
| Préremplissage 2 048 | +3,2 % (3 paires sur 3, à confirmer) | 0,0 % |
| Justesse | 2 943 / 2 943 ; PPL 15,7450 (−0,0022) | 2 943 / 2 943 ; PPL 15,7450 (identique) |

Diagnostic intermédiaire (`diag-mio.sh`) : vb transporte le même volume de mémoire partagée que vd (722 k wavefronts de lecture, ≈ 45 % du débit crête) avec moins d'instructions, à IPC inchangée.

### Conclusions

1. **La file MIO est limitée par le nombre d'instructions, pas par le volume de mémoire partagée.** Retirer des instructions hors MIO (FMUL de vd : −8 % d'instructions) ne fait qu'allonger l'attente à la file (+17 %) et ne paie presque rien (−1,6 %) ; retirer des instructions MIO à volume égal (vb2) paie directement (−17 % d'attente MIO, −5 % de durée). Toutes les prévisions de vb2 ont été tenues ; celles de vd ont été manquées, et c'est cette erreur qui a orienté vers vb2.
2. **Nouveau deuxième goulot : la latence des chargements globaux** (long scoreboard +24 % sur J=16, +33 % sur la projection finale avec vb2), comme après l'étape 2.
3. **vd et vb2 retenus ensemble.** Cumul de l'étape 3, chaîné sur deux séances : noyau J=16 ≈ −6,5 %, projection finale ≈ −3,9 %, débit ≈ +2,5 % à 16 utilisateurs, ≈ +1 % à 32. À 32 utilisateurs, le décodage utilise une variante J > 16, que vb2 ne touche pas. Mesure directe du cumul : section suivante.
4. **Méthode** : `smsp__inst_executed_op_shared_ld` ne compte pas les `ldmatrix` (vb2/vd mesuré 0,28, contre 0,27 attendu sans eux) ; le contrôle « 319 000 lectures = 26 × itérations » des étapes 2 et 3 était circulaire. Vérifier registres et débordements de toutes les variantes de J avant de livrer un correctif.
5. Test instable probable sur `pq2_0` (`build-ld` à 2 941 / 2 943 un soir, 2 943 / 2 943 l'après-midi), sans lien avec les correctifs.

## Mesure directe du cumul, étapes 1 à 3 (17/11/2026, 9 h 15 – 9 h 50) : origine contre `build-vb`

### Protocole

`scripts/ab.sh` : A = origine (`build-sk`, variable absente), B = étapes 1 à 3 (`build-vb` : correctifs 1, 2, 3 et 3b, `GGML_CUDA_MMQ_SK_BLOCKS_PER_SM=2`). Trois paires alternées par régime (n16, n32, pp2048), `COOL_C=60`, puis Nsight Compute. Justesse non refaite (`SKIP_CHECKS=1`) : établie pour les deux builds (origine 15,7472 ; `build-vb` 15,7450, 2 943 / 2 943). Séance du matin : GPU à 39 °C au départ, 50–71 °C pendant la série, attentes de refroidissement de 5 s à 3 min 16.

### Débit (1 305 MHz)

| Régime | Paire 1 (A → B) | Paire 2 (B → A) | Paire 3 (A → B) | Médiane A → B |
|---|---|---|---|---|
| 16 utilisateurs | 609,6 → 715,5 (**+17,4 %**) | 613,9 → 717,9 (**+16,9 %**) | 612,4 → 668,9 (+9,2 %) | 612,4 → 715,5 (**+16,8 %**) |
| 32 utilisateurs | 847,6 → 919,2 (**+8,4 %**) | 849,2 → 922,0 (**+8,6 %**) | 846,6 → 877,7 (+3,7 %) | 847,6 → 919,2 (**+8,4 %**) |
| Préremplissage 2 048 | 2 226 → 2 400 (**+7,8 %**) | 2 237 → 2 404 (**+7,4 %**) | 2 017 → 2 403 (écartée) | 2 226 → 2 403 (**+7,9 %**) |

- L'origine est très stable (609,6 / 613,9 / 612,4 tok/s à 16 utilisateurs, 846,6–849,2 à 32) et reproduit les références de l'étape 1 (611,3) et de la paire 1 du cumul précédent (611,0).
- Paire 3 (70–71 °C, la plus chaude) : les runs `build-vb` sont plus bas et irréguliers (661–693 à 16 utilisateurs, 893 → 868 à 32), contre 715–922 en paires 1 et 2. Cause non identifiée (horloges SM et mémoire à 1 305 / 8 001 MHz, P0) ; même asymétrie que dans les séances chaudes précédentes, mais en sens inverse (l'optimisé baisse, pas l'origine). Estimation prudente : +9 % à 16 utilisateurs, +4 % à 32.
- Paire 3 en préremplissage : le run d'origine a un échantillon d'horloge mémoire à **810 MHz** (810 / 8 001) et des répétitions de 1 984 à 2 123 tok/s : écarté. Sur les paires 1 et 2, le préremplissage gagne +7,4 à +7,8 %, plus que la somme des étapes mesurées séparément (étape 2 +1,9 %, vd +3,2 %, toutes deux jugées incertaines) : ces gains étaient réels.
- Comparaison avec le chaînage des étapes : prévu +14,7 % à 16 utilisateurs, +9,8 % à 32 ; mesuré +16,8 % et +8,4 %.

### Nsight Compute (horloges fixées par ncu)

| `mul_mat_q<41,16,0,…>` (19 lancements, moyenne par lancement) | Origine | Étapes 1 à 3 | Écart |
|---|---|---|---|
| Durée | 70,77 µs | **55,39 µs** | **−21,7 %** |
| Instructions exécutées | 4,42 M | 3,53 M | −20,2 % |
| Instructions émises par cycle et par ordonnanceur | 0,339 | 0,374 | +10 % |
| Chargements globaux | 215 040 | 129 024 | −40 % |
| Écritures en mémoire partagée | 215 328 | 129 600 | −40 % |
| Lectures en mémoire partagée (hors `ldmatrix`) | 318 801 | 89 896 | −72 % |
| Grille, registres, occupation atteinte | 36 blocs, 96, 17 % | 72 blocs, 118, 31 % | — |

| Projection finale (`mul_mat_q<41,16,1,…>`) | Origine | Étapes 1 à 3 | Écart |
|---|---|---|---|
| Durée | 1 324,9 µs | **959,3 µs** | **−27,6 %** |

Les cycles d'attente absolus ne se comparent pas directement ici (deux fois plus de warps résidents par SM) : l'attente MIO double (3,1 → 6,3 M cycles-warps), le long scoreboard passe de 4,1 à 4,7 M.

`ncu show`, 16 utilisateurs : `mul_mat_q` 68 → 62 % du temps (SM 48 → 37 %, mémoire L1 / partagée 52 → 65 %, DRAM 30 → 34 %, verdict *occupancy-bound* → *memory-bound*) ; `flash_attn_ext_f16` 18 → 20 % (DRAM 87 %, inchangé) ; `mul_mat_q_stream_k_fixup` 8 → 11 % ; quantification 5 → 6 %.

Cohérence : temps d'un pas (hors projection finale) d'après la part de `mul_mat_q` : 0,68 × 0,783 / 0,62 = 0,86 ; d'après flash attention (noyau inchangé, témoin) : 0,18 / 0,20 = 0,90 (parts arrondies au point). Avec la projection finale (−0,37 ms sur ≈ 26 ms), **gain prédit +13 à +18 %, mesuré +16,8 %** à 16 utilisateurs.

### Conclusions

1. **Gain cumulé établi : +17 % à 16 utilisateurs (+9 % au plus prudent, paire 3), +8 % à 32, +8 % en préremplissage** ; noyau principal −22 %, projection finale −28 %. Justesse : perplexité 15,7472 → 15,7450, tests unitaires verts.
2. Indicatif : l'avance de Bonsai sur Qwen3-8B Q4_K_M à 16 utilisateurs (1,36× dans la section 11 du bilan, réglages T256) passerait à ≈ 1,6× ; à confirmer par une mesure dans les mêmes conditions.
3. Répartition d'un pas à 16 utilisateurs : `mul_mat_q` 62 %, flash attention 20 % (déjà à 87 % de la DRAM), fixup 11 %, quantification 6 %. **Le fixup devient la cible la plus nette hors `mul_mat_q`** (8 → 11 % ; il recombine deux fois plus de tuiles partielles depuis l'étape 1).
4. Le gain à 32 utilisateurs (+8,4 %) reste celui des étapes 1 et 2 : la variante J utilisée à 32 n'est pas touchée par vb2.

## Pistes suivantes

- **Coût du fixup** (11 % du temps à 16 utilisateurs) : grille stream-K choisie pour limiter le nombre de tuiles coupées, ou fixup fusionné / parallélisé autrement.
- **Latence des chargements globaux** (deuxième goulot de `mul_mat_q` après l'étape 3) : préchargement des poids de la tuile suivante pendant le produit scalaire (double tampon), dans la marge de registres (118 pour J=16, 2 blocs/SM jusqu'à 128).
- **Décodage à 32 utilisateurs** : identifier la variante J utilisée ; `ldmatrix` pour J=24/32 sans surcoût de registres (tuiles B une à une).
- **Préremplissage** : le gain de +7,6 % est réel ; l'attribuer par ncu sur les noyaux à J élevé (étape 2 et vd).
- **Moins d'instructions MIO** : facteurs dB (4 `LDS.128` par appel), écritures scalaires des facteurs ; facteur de x stocké une fois par bloc (attention à la latence globale).
- **Conflit de banc des facteurs** (étape 2) : décaler l'affectation voies → lignes pour que les 4 lignes tombent sur des bancs disjoints.
- **Avance sur Qwen3-8B Q4_K_M** dans les mêmes conditions (T512, même séance), avec et sans les correctifs (le correctif 1 s'applique aussi à Q4_K_M).
- **Chargements de poids plus larges** : réorganisation des poids Q1_0 au chargement (facteurs et bits séparés, alignés sur 16 octets) pour des `LDG.128` ; changement plus lourd.
- **Généralité** (argument pour les mainteneurs) : réglage stream-K sur Qwen3-8B Q4_K_M à 16 utilisateurs et, plus tard, sur le GB10 du Spark (48 SM). Le correctif 2 vaut aussi pour Q2_0 / PQ2_0 (même structure de boucle dans `mmq-load-tiles.cuh`, non modifiée).
- **Envoi en amont** : retirer la variable d'environnement et le `static` mono-GPU (correctif 1), le drapeau de compilation (correctif 3b) ; contacter les mainteneurs du fork.
- **Levier (2)** (3–4 blocs/SM) : déprioritisé tant que les files MIO / LG saturent.
- **Protocole** : séance du matin nettement plus stable (origine à ±0,4 % entre paires) ; `COOL_C=60` l'après-midi et le soir ; trois paires alternées ; dossier de sortie neuf pour chaque série (doublons dans `runs.tsv` sinon). Échantillon d'horloge mémoire à 810 MHz vu le 17/11 (orig-pp2048-p3) : à surveiller.
- Outil : raison de bridage « idle » sous `-lgc` toujours à vérifier.
