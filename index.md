# Projet Inference — index et backlog

Mis à jour le 17/11/2026 (10 h : cumul des étapes 1 à 3 mesuré directement).

## Documents

| Document | Contenu | État |
|---|---|---|
| `claude/bilan-gpu-rtx4070-bonsai8b.md` | Mesures RTX 4070 Laptop × Bonsai-8B (sessions des 15 et 16/11), pièges de mesure et corrections d'`infer-gpu`, protocole, préparation DGX Spark, feuille de route labo, RTX PRO 6000 | Mesures 4070 faites ; Spark et prod à venir |
| `claude/optim-mul_mat_q.md` | Journal d'optimisation de `mul_mat_q` (Q1_0) dans le fork PrismML de llama.cpp | Étapes 1 à 3 mesurées ; **cumul direct : +17 % à 16 utilisateurs, +8 % à 32, +8 % en préremplissage**, noyau J=16 −22 %, projection finale −28 % |
| `claude/optim-mul_mat_q-etape3.md` | Étape 3 en détail : analyse du code machine, correctifs vd et vb2, prévisions avant chaque mesure, diagnostic MIO, compteurs | Close le 17/11 ; synthèse dans le journal |

## État

- **RTX 4070 Laptop** : chiffres de référence à horloge verrouillée (1 305 MHz), sensibilité à l'horloge par format, origine de la dérive, cuBLAS écarté.
- **Optimisation** : trois étapes (grille stream-K à 2 blocs/SM ; chargement des facteurs Q1_0 ; produit scalaire spécialisé et tuiles B par `ldmatrix` pour J ≤ 16), mesurées ensemble contre l'origine le 17/11 au matin : **+16,8 % à 16 utilisateurs (+9 % au plus prudent), +8,4 % à 32, +7,9 % en préremplissage** ; prédiction par Nsight Compute (+13 à +18 %) cohérente. Temps d'un pas à 16 utilisateurs : `mul_mat_q` 62 %, flash attention 20 %, fixup 11 %, quantification 6 %. Prochaines cibles : fixup, latence des chargements globaux, variante J du décodage à 32 utilisateurs.
- **DGX Spark (×2)** : campagnes et liste de vérification prêtes, aucune mesure.
- **RTX PRO 6000** : à planifier (décision de sécurité sur les compteurs).

## Backlog

### Données à vérifier (relecture du 16/11)

- [ ] Version de CUDA : 13.2 dans le bilan, 13.5 dans le journal.
- [ ] Commit du fork llama.cpp utilisé pour les sessions du bilan (`6447906` d'après le journal, à confirmer).
- [ ] Décodage à 32 utilisateurs (bilan, section 2) : moyenne de 827 tok/s hors de la plage affichée (841 → 829).
- [ ] Raisons d'attente des warps : identifier les ~0,07 cycle par instruction non listés (lignes : 5,85 et 8,65 ; totaux : 5,92 et 8,72).
- [ ] Répétition sk2 à 626 tok/s (étape 1, 16 utilisateurs) : cause de l'écart avec les autres (~649).
- [ ] `test-backend-ops` sur `build-ld` : 2 941 / 2 943 le 16/11 au soir (`pq2_0`, juste au-dessus du seuil), 2 943 / 2 943 l'après-midi ; 5 passages pour confirmer un test instable, à signaler au fork.
- [ ] Paire 3 du cumul du 17/11 : runs `build-vb` bas et irréguliers à 70–71 °C (661–693 tok/s à 16 utilisateurs, contre 715–718), horloges constantes ; cause à identifier.
- [ ] Échantillon d'horloge mémoire à 810 MHz (orig-pp2048-p3, 17/11) : vérifier dans la trace (P-state, raison de bridage).

### Méthode

- [ ] Justesse du correctif stream-K dans le régime de décodage : vérifier si la perplexité et le préremplissage passent par le mode tuiles ; ajouter une comparaison des logits ou des tokens générés à lot 16 (vaut aussi pour vb2, dont le chemin J ≤ 16 n'est couvert que par `test-backend-ops`).
- [ ] Bruit de mesure par régime et par protocole : séance du matin très stable (origine à ±0,4 % entre paires) ; après-midi et soir plus chauds (`COOL_C=60`, verdict par Nsight Compute quand le débit ne tranche pas) ; 5 paires ou plus pour un intervalle.
- [ ] Variation de la durée ncu de la référence entre séances (≈ ±1 %) : à prendre en compte pour les seuils d'abandon.
- [ ] Avant chaque correctif : registres et débordements de **toutes** les variantes de J.
- [ ] Ajouter `smsp__inst_executed_op_ldsm.sum` (nom à vérifier) aux métriques d'`ab.sh` : `op_shared_ld` ne compte pas les `ldmatrix`.
- [ ] Intervalle sur les sensibilités à l'horloge (3 points, 3 répétitions ; la série Qwen3-1.7B Q8_0 n'est pas monotone).
- [ ] Charge représentative : rejouer les points clés via infer-eval sur `llama-server` (latence par utilisateur, délai du premier token, J/token).
- [ ] Liens vers les sources des repères publics de la feuille de route labo.

### Optimisation de `mul_mat_q`

- [x] Étapes 1 et 2, mesure directe de leur cumul — faits le 16/11 : +11,9 % (n16), +8,8 % (n32).
- [x] Étape 3 (vd, diagnostic MIO, vb2) — faite le 16–17/11.
- [x] Mesure directe du cumul origine contre étapes 1 à 3 — faite le 17/11 : +16,8 % (n16), +8,4 % (n32), +7,9 % (pp2048) ; noyau J=16 −21,7 %, projection finale −27,6 %.
- [ ] Fixer une cible chiffrée (avance sur Qwen3-8B Q4_K_M à 16 utilisateurs, ≈ 1,6× indicatif) et un seuil d'abandon par étape.
- [ ] Avance sur Qwen3-8B Q4_K_M dans les mêmes conditions (T512, même séance), avec et sans correctifs.
- [ ] Fixup stream-K (11 % du temps à 16 utilisateurs) : réduire le nombre de tuiles coupées ou son coût.
- [ ] Latence des chargements globaux (deuxième goulot de `mul_mat_q`) : préchargement de la tuile suivante (double tampon) dans la marge de registres.
- [ ] Identifier la variante J du décodage à 32 utilisateurs ; `ldmatrix` pour J=24/32 sans surcoût de registres.
- [ ] Préremplissage : attribuer le +7,6 % par ncu sur les noyaux à J élevé.
- [ ] Étape 2 : conflit de banc des écritures de facteurs (+11 à +16 %).
- [ ] Généralité du gain de l'étape 1 : Qwen3-8B Q4_K_M, 1 605 MHz, horloge libre, puis GB10. Étape 2 : étendre à Q2_0 / PQ2_0.
- [ ] Avant envoi en amont : remplacer le `static` mono-GPU et la variable d'environnement (correctif 1), retirer le drapeau de compilation (correctif 3b).
- [ ] Contacter les mainteneurs du fork.
- [ ] Pistes : moins d'instructions MIO (facteurs dB, écritures des facteurs, facteur de x stocké une fois) ; chargements de poids plus larges ; levier (2) déprioritisé.

### Outil `infer-gpu`

- [ ] Fusionner les 4 correctifs dans la branche et taguer ; noter le commit et l'emplacement des résultats bruts dans chaque document.
- [ ] Raison de bridage « idle » (bit 0x1) sous `-lgc` : comparer avec `nvidia-smi -q -d PERFORMANCE`.
- [ ] Alerte « horloge mémoire / P-state abaissés » dans `infer-gpu analyze`.
- [ ] GPU Metrics distantes : valider sur les deux Spark (testées sur simulateur) ; chronogrammes distants.
- [ ] `ncu show` : contrôle sur un rapport réel du GB10.
- [ ] Calcul automatique des cycles d'attente absolus (ratio × instructions) et de leur écart A/B dans `exp_summary.py` ou `ncu show`.
- [ ] `diag-mio.sh` : ajouter `gpu__time_duration` ; l'intégrer à `scripts/`.
- [ ] `ab.sh` / `run_one` : doublons dans `runs.tsv` quand un dossier de sortie est réutilisé ; refuser un dossier non vide ou remplacer la ligne d'un run de même nom (fait dans `cumul3.sh`, à reporter dans `ab.sh`).

### Expériences 4070

- [ ] Verrouillage de l'horloge mémoire (`-lmc`, option `LOCK_MEM` de `drift.sh`) pour confirmer le mécanisme thermique.
- [ ] Montée inexpliquée du run cuBLAS a (90,6 → 99,1 tok/s) : trace Nsight Systems.
- [ ] Petits modèles (Qwen3-1.7B Q4_0) : séparer décompression et coût fixe par token.

### Labo et production

- [ ] Premier accès Spark : liste de vérification (bilan, section 6), puis `spark-bonsai.yaml`.
- [ ] Lien ConnectX-7 : débit réel avant toute mesure à deux Spark.
- [ ] Feuille de route labo, étapes 2 à 4 (bilan, section 7).
- [ ] RTX PRO 6000 : accord de l'équipe sur l'ouverture des compteurs, fenêtre de maintenance.

### Organisation du projet

- [ ] Scinder le bilan : résultats 4070, protocole et pièges de mesure, feuille de route labo.
- [ ] Description et instructions du projet (conventions : horloge verrouillée, seuil de significativité, unités).

## Corrections appliquées

- 16/11, journal, conclusion 2 de l'étape 1 : le fixup reprend environ un tiers du gain de `mul_mat_q` (et non près de la moitié) ; incertitude sur le +35 % signalée.
- 16/11, journal : note sur la somme du tableau des raisons d'attente.
- 16/11, bilan, section 8.2 : ~32 Go de trafic = 28 fois le format 1 bit (14 fois pour l'écriture FP16 seule) ; le « 91 prédits, 91 mesurés » reformulé en contrôle de cohérence.
- 16/11, bilan, sections 1 et 2 : écart de version CUDA, commit du fork et plage à 32 utilisateurs marqués « à vérifier ».
- 16/11, étape 3 (22 h 30) : vb livré sans vérifier les variantes J > 16 ; corrigé par vb2 avant toute mesure.
- 17/11, étape 3 : le compteur `op_shared_ld` exclut les `ldmatrix` ; le contrôle « 26 lectures × 10,65 itérations » était circulaire. Journal et document de l'étape 3 annotés.
- 17/11, journal : bilan en tête remplacé par la mesure directe des étapes 1 à 3 (les chiffres chaînés de l'étape 3 restent dans sa section).
