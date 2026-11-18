#!/usr/bin/env bash
# decision2.sh : avance de Bonsai-8B sur Qwen3-8B Q4_K_M à 16 utilisateurs, même séance, régime n16s (P32, T256 :
# la seule taille qui tient en 8 Go avec Qwen ; mêmes réglages que la section 11 du bilan).
# Origine (build-sk, variable absente) contre build-vb (=2) pour chaque modèle. Prérequis : ab-n16s.patch appliqué.
# Usage, depuis la racine d'infer-eval : bash decision2.sh   (MODEL = Bonsai-8B, QWEN = Qwen3-8B Q4_K_M exportés)
set -u
L=${LLAMA:-$HOME/projects/test-inference/bonsai-lab/llama.cpp}
: "${MODEL:?export MODEL=<chemin du GGUF Bonsai-8B>}"
: "${QWEN:?export QWEN=<chemin du GGUF Qwen3-8B Q4_K_M>}"
if ! grep -q 'n16s)' scripts/ab.sh; then
  echo "scripts/ab.sh ne connaît pas le régime n16s : applique d'abord ab-n16s.patch"
else
  for m in qwen bonsai; do
    OUT=results/exp-dec2-$m
    if [ -e "$OUT/runs.tsv" ]; then echo "$OUT existe déjà : ignoré"; continue; fi
    if [ $m = qwen ]; then M=$QWEN; else M=$MODEL; fi
    echo "##### $m"
    MODEL=$M A_BIN=$L/build-sk/bin B_BIN=$L/build-vb/bin A_LABEL=orig B_LABEL=e123 \
      A_ENV= B_ENV=GGML_CUDA_MMQ_SK_BLOCKS_PER_SM=2 \
      REGIMES=n16s PAIRS=3 NCU=0 SKIP_CHECKS=1 COOL_C=${COOL_C:-60} OUT=$OUT bash scripts/ab.sh
  done
fi
