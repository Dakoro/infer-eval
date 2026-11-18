# Optimisation de `mul_mat_q` (Q1_0) — étape 3 : analyse et prévisions (avant mesure)

Suite de `claude/optim-mul_mat_q.md` (étapes 1 et 2). Rédigé le 16/11/2026 au soir, **avant toute mesure** : ce document contient l'analyse du code machine et les prévisions chiffrées ; les résultats seront ajoutés ici puis reportés dans le journal.

Référence : fork PrismML `6447906` + correctifs 1 et 2 (= `build-ld`). Compilation de contrôle : `mmq-instance-q1_0.cu`, nvcc 13.5.37 (wheels pip), `-O3 -use_fast_math -arch=sm_89`, désassemblage cuobjdump / nvdisasm. La référence recompilée redonne les chiffres du journal (J=16 : 1 600 instructions, 96 registres ; fallback : 118 registres).

## 1. Constat : l'hypothèse de départ ne tient qu'à moitié

Hypothèse : le produit scalaire générique relit le facteur de x (dA) 4 fois par bloc de 128 ; le lire une fois réduirait les lectures en mémoire partagée (file MIO).

**Ce que montre le code machine** (noyau J=16, un appel de `vec_dot` = 128 éléments = 1 bloc Q1_0) :

| Lectures en mémoire partagée par appel | Instructions | Part |
|---|---|---|
| Tuiles B (activations y, `load_generic`) | 16 `LDS` scalaires | 62 % |
| Tuiles A (poids dépliés, `ldmatrix`) | 4 `LDSM.x4` | 15 % |
| Facteurs de y (dB) | 4 `LDS.128` | 15 % |
| **Facteurs de x (dA)** | **2 `LDS.128`** | **8 %** |
| Total | 26 | |

- Le compilateur a déjà fusionné les 4 copies de dA en un `LDS.128` par ligne : **dA ne représente que 2 instructions de lecture sur 26, et on ne peut pas en supprimer** (2 `LDS.128` deviennent 2 `LDS`). Le volet « moins de lectures en mémoire partagée » de l'hypothèse est donc nul en nombre d'instructions.
- Contrôle dynamique : 26 lectures × 2 appels × ≈ 10,65 itérations × 576 warps = 319 000, soit le compteur mesuré (319 272). **Toutes les lectures en mémoire partagée du noyau sont dans le produit scalaire, et 62 % sont les tuiles B.**
- Le volet « moins de FMUL » tient : par IMMA, 4 conversions + 4 FMUL + 4 FFMA ; les 4 FMUL calculent `dA*dB`.
- Répartition dynamique par itération (256 éléments) : chargeur ≈ 277 instructions, produit scalaire ≈ 271, soit moitié-moitié.

## 2. Correctif 3 (`mmq-q1_0-vec-dot.patch`) : produit scalaire spécialisé Q1_0

`ggml_cuda_mmq_vec_dot_q1_0_q8_1_mma` (`mmq-vec-dot.cuh`, +96 lignes ; aiguillage dans `mmq.cuh`, 1 ligne). Branche NVIDIA seulement ; AMD renvoie au code générique. dA lu une fois par appel ; `acc = Σ C·dB` sur les 4 sous-blocs ; `sum += acc·dA` une fois. Format des tuiles et chargeur inchangés. `static_assert(QK1_0 == 4*MMQ_TILE_NE_K)`. Seul l'ordre de sommation FP32 change.

Code machine (statique, compilé) :

| | Référence (ld) | Correctif 3 (vd) |
|---|---|---|
| J=16 : instructions | 1 600 | **1 504** (−6,0 %) |
| J=16 : FMUL / FFMA / conversions | 128 / 128 / 128 | **32** / 128 / 128 |
| J=16 : lectures partagées (LDS + LDSM) | 98 + 16 | 98 + 16 (dont `LDS.128` : 24 → 16) |
| J=16 : registres | 96 | 98 (toujours 2 blocs/SM) |
| Fallback J=16 : instructions / registres | 1 712 / 118 | 1 616 / **114** |
| Produit scalaire, par itération | 271 | **225** (−17 %) |
| Débordements de registres | 0 | 0 |

Autres J (préremplissage) : registres en baisse pour J=24, 96, 112, 128 (118→107, 224→202, 254→209, 240→216), en hausse pour J=48 et 80 (144→162, 168→183). À surveiller sur le témoin pp2048.

### Prévisions (écrites avant mesure), vd contre ld

| Grandeur (noyau J=16, par lancement, Nsight Compute) | ld (mesuré) | vd (prévu) |
|---|---|---|
| Instructions exécutées | 4,04 M | **3,76 M (−7 %)**, ± 0,03 M |
| Lectures en mémoire partagée | 319 272 | **inchangé** (± 0,5 %) |
| Chargements globaux / écritures partagées | 129 024 / 129 600 | inchangés |
| Durée | 57,2–57,8 µs | **−2 à −5 %** (centre −3,5 %, ≈ 55,5 µs) |
| Attente MIO (cycles absolus) | 6,51 M | ≈ inchangée (± 5 %) |
| Projection finale (fallback) : instructions / durée | 92,4 M / ≈ 1 000 µs | −6 à −7 % / −2 à −5 % |
| Débit 16 utilisateurs | 666 tok/s | **+1,5 à +3 %** (sous le bruit : verdict par ncu) |
| Débit 32 utilisateurs | 893 tok/s | +1 à +2,5 % |
| Préremplissage 2 048 | — | 0 ± bruit |
| Justesse | 15,7472 ; 2 943 / 2 943 | perplexité égale à ± 0,001 ; tests verts |

Raison de la fourchette basse sur la durée : les FMUL supprimés ne passent ni par la file MIO ni par la file LG, les deux ressources saturées. À l'étape 2, −9,4 % d'instructions (toutes sur ces files) avaient donné −7,6 % de durée ; ici −7 % d'instructions hors files devraient donner nettement moins.

**Seuil d'abandon** : durée du noyau J=16 en baisse de moins de 1,5 % → correctif non retenu (une fonction de plus à maintenir pour rien).

## 3. Correctif 3b, expérimental (`mmq-q1_0-b-ldmatrix.patch`) : tuiles B par `ldmatrix`

C'est lui qui vise réellement la cible (lectures en mémoire partagée). Activé à la compilation par `-DGGML_CUDA_MMQ_Q1_0_B_LDMATRIX` ; sans ce drapeau, le code machine est identique à vd (vérifié octet pour octet sur le désassemblage). Un `ldmatrix.x4` charge les tuiles B de deux sous-blocs consécutifs : 16 `LDS` → 4 `LDSM` par appel.

| | vd | vb (vd + drapeau) |
|---|---|---|
| Lectures partagées par appel | 26 | **14** (−46 %) |
| Produit scalaire, par itération | 225 | 210 |
| J=16 : registres | 98 | **118** (2 blocs/SM) |
| Fallback J=16 : registres | 114 | **128** (2 × 256 × 128 = 65 536 : exactement la limite) |
| J ≥ 64 : registres | 168–216 | 254–255 |

Prévisions, vb contre vd : lectures en mémoire partagée **≈ 172 000 par lancement (−46 %)**, instructions ≈ 3,67 M (−2,5 %). **Durée : signe non prévisible, entre −6 % et +3 %.** Inconnues : coût d'un `LDSM.x4` dans la file MIO par rapport à 4 `LDS` (le commentaire amont dit `load_generic` « faster than load_ldmatrix », sans préciser le matériel ni le régime) ; hausse des registres (+20) ; projection finale à la limite des 2 blocs/SM (si ncu montre 1 bloc/SM, elle régresse) ; préremplissage à risque (J élevés à 255 registres). Critère de lecture : cycles d'attente MIO absolus et durée du noyau. La justesse de ce correctif n'a pas pu être exécutée ici (pas de GPU) : `test-backend-ops` est obligatoire avant toute mesure de débit.

## 4. Protocole

`scripts/ab.sh`, `COOL_C=60 PAIRS=3 NCU=1`, les deux configurations avec `GGML_CUDA_MMQ_SK_BLOCKS_PER_SM=2` :
1. A = `build-ld`, B = `build-vd` → `results/exp-ab-vd` ;
2. si vd est retenu : A = `build-vd`, B = `build-vb` → `results/exp-ab-vb`.

## 5. Résultats

À compléter après mesure.

## 6. Pistes repérées pendant l'analyse

- **Facteur de x stocké une seule fois par bloc** (au lieu de 4 copies) : la boucle des facteurs du chargeur passerait de 4 itérations à 1 par tuile (−3 `LDG.U16` et −3 `STS` sur 12 et 23) ; mais chaque chargement toucherait 16 lignes de la matrice (4 aujourd'hui), ce qui avait augmenté l'attente mémoire globale à l'étape 2.
- **Chargeur = moitié des instructions dynamiques** (176 PRMT statiques pour le dépliage des bits) : cible possible d'une étape 4.
