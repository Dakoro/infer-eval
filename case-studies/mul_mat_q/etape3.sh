#!/usr/bin/env bash
# Étape 3 de l'optimisation de mul_mat_q : compile build-vd (et build-vb avec VB=1), puis lance scripts/ab.sh.
# À lancer avec `bash etape3.sh <build|vd|vb>` ; ne pas coller dans le terminal.
#   build : applique les deux correctifs et compile build-vd (+ build-vb si VB=1)
#   vd    : A = build-ld, B = build-vd  -> results/exp-ab-vd
#   vb    : A = build-vd, B = build-vb  -> results/exp-ab-vb
# Variables : LLAMA (arbre llama.cpp), EVAL (infer-eval), PATCHES (dossier des correctifs), MODEL (GGUF Bonsai-8B)
set -u
LLAMA=${LLAMA:-$HOME/projects/test-inference/bonsai-lab/llama.cpp}
EVAL=${EVAL:-$HOME/projects/infer-eval}
PATCHES=${PATCHES:-$(cd "$(dirname "$0")" && pwd)}
SK=GGML_CUDA_MMQ_SK_BLOCKS_PER_SM=2

case ${1:-} in
  build)
    cd "$LLAMA" || exit 1
    for p in mmq-q1_0-vec-dot.patch mmq-q1_0-b-ldmatrix.patch; do
      if git apply --reverse --check "$PATCHES/$p" 2> /dev/null; then
        echo "$p : déjà appliqué"
      else
        git apply --check "$PATCHES/$p" || { echo "$p ne s'applique pas (correctifs 1 et 2 présents ?)"; exit 1; }
        git apply "$PATCHES/$p" && echo "$p : appliqué"
      fi
    done
    # mêmes options que build-ld : on reprend son cache CMake (sans les chemins propres au dossier)
    OPTS=$(grep -E '^(GGML_|LLAMA_|CMAKE_BUILD_TYPE|CMAKE_CUDA_ARCHITECTURES)[A-Z0-9_]*:(BOOL|STRING)=' build-ld/CMakeCache.txt \
           | sed -E 's/^([^:]+):[A-Z]+=(.*)$/-D\1=\2/' | grep -v '=$')
    # shellcheck disable=SC2086
    cmake -B build-vd $OPTS > build-vd.cmake.log 2>&1 || { tail -20 build-vd.cmake.log; exit 1; }
    nice cmake --build build-vd -j 4 --target llama-batched-bench llama-perplexity test-backend-ops 2>&1 | tail -3
    if [ "${VB:-0}" = 1 ]; then
      # shellcheck disable=SC2086
      cmake -B build-vb $OPTS -DCMAKE_CUDA_FLAGS=-DGGML_CUDA_MMQ_Q1_0_B_LDMATRIX > build-vb.cmake.log 2>&1 || { tail -20 build-vb.cmake.log; exit 1; }
      nice cmake --build build-vb -j 4 --target llama-batched-bench llama-perplexity test-backend-ops 2>&1 | tail -3
    fi
    ls -l build-v*/bin/llama-batched-bench build-v*/bin/test-backend-ops
    ;;
  vd)
    cd "$EVAL" || exit 1
    : "${MODEL:?export MODEL=<chemin du GGUF Bonsai-8B>}"
    A_BIN=$LLAMA/build-ld/bin B_BIN=$LLAMA/build-vd/bin A_LABEL=ld B_LABEL=vd A_ENV=$SK B_ENV=$SK \
      COOL_C=${COOL_C:-60} PAIRS=${PAIRS:-3} NCU=${NCU:-1} OUT=results/exp-ab-vd bash scripts/ab.sh
    ;;
  vb)
    cd "$EVAL" || exit 1
    : "${MODEL:?export MODEL=<chemin du GGUF Bonsai-8B>}"
    A_BIN=$LLAMA/build-vd/bin B_BIN=$LLAMA/build-vb/bin A_LABEL=vd B_LABEL=vb A_ENV=$SK B_ENV=$SK \
      COOL_C=${COOL_C:-60} PAIRS=${PAIRS:-3} NCU=${NCU:-1} OUT=results/exp-ab-vb bash scripts/ab.sh
    ;;
  *) echo "usage : bash etape3.sh <build|vd|vb>" ;;
esac
