#!/usr/bin/env bash
# decision.sh : mesures qui décident de l'étape 4 (aucun nouveau code).
#   A. Débit Qwen3-8B Q4_K_M, origine (build-sk, variable absente) contre build-vb (=2) : seul le correctif 1 s'applique au Q4_K_M.
#      16 utilisateurs seulement (à 32, poids 5 Go + cache KV 2,5 Go dépassent les 8 Go).
#   B. Bonsai, 1 paire origine / e123 dans la même séance (référence pour le rapport Bonsai / Qwen).
#   C. Nsight Compute lancement par lancement (build-vb, =2) : mul_mat_q et fixup, à 16 et 32 utilisateurs.
# Usage, depuis la racine d'infer-eval : bash decision.sh   (MODEL = Bonsai-8B, QWEN = Qwen3-8B Q4_K_M exportés)
# Facultatif : LLAMA, PARTS="A B C", COOL_C=60
set -u
L=${LLAMA:-$HOME/projects/test-inference/bonsai-lab/llama.cpp}
: "${MODEL:?export MODEL=<chemin du GGUF Bonsai-8B>}"
: "${QWEN:?export QWEN=<chemin du GGUF Qwen3-8B Q4_K_M>}"
PARTS=${PARTS:-"A B C"}
DIR=$(cd "$(dirname "$0")" && pwd)
SK=GGML_CUDA_MMQ_SK_BLOCKS_PER_SM=2

fresh() { if [ -e "$1/runs.tsv" ]; then echo "$1/runs.tsv existe déjà : supprime ce dossier ou change PARTS"; return 1; fi; }

for part in $PARTS; do
  case $part in
    A)
      echo "##### A. Qwen3-8B Q4_K_M, origine contre correctif 1"
      fresh results/exp-dec-qwen && \
      MODEL=$QWEN A_BIN=$L/build-sk/bin B_BIN=$L/build-vb/bin A_LABEL=orig B_LABEL=e123 A_ENV= B_ENV=$SK \
        REGIMES=n16 PAIRS=3 NCU=0 SKIP_CHECKS=1 COOL_C=${COOL_C:-60} OUT=results/exp-dec-qwen bash scripts/ab.sh
      ;;
    B)
      echo "##### B. Bonsai-8B, 1 paire de référence"
      fresh results/exp-dec-bonsai && \
      A_BIN=$L/build-sk/bin B_BIN=$L/build-vb/bin A_LABEL=orig B_LABEL=e123 A_ENV= B_ENV=$SK \
        REGIMES="n16 n32" PAIRS=1 NCU=0 SKIP_CHECKS=1 COOL_C=${COOL_C:-60} OUT=results/exp-dec-bonsai bash scripts/ab.sh
      ;;
    C)
      echo "##### C. Nsight Compute lancement par lancement (build-vb)"
      mkdir -p results/exp-dec-ncu results/counters
      for n in 16 32; do
        REP=results/counters/ncu-launch-n$n
        rm -f "$REP.ncu-rep"
        env $SK ncu --target-processes all --graph-profiling node --kernel-name regex:mul_mat_q \
          --launch-skip 2000 --launch-count 80 \
          --metrics gpu__time_duration.sum,launch__grid_size,launch__registers_per_thread,launch__occupancy_limit_registers,sm__warps_active.avg.pct_of_peak_sustained_active \
          -o "$REP" "$L/build-vb/bin/llama-batched-bench" -m "$MODEL" -ngl 99 -fa on \
          -c $((n * 600)) -npp 32 -ntg 64 -npl $n > "results/exp-dec-ncu/ncu-n$n.log" 2>&1
        if [ -f "$REP.ncu-rep" ]; then
          LC_ALL=C ncu --import "$REP.ncu-rep" --page raw --csv > "results/exp-dec-ncu/launches-n$n.csv" 2>&1
          python3 "$DIR/ncu_launches.py" "results/exp-dec-ncu/launches-n$n.csv" | tee "results/exp-dec-ncu/launches-n$n.txt"
        else
          echo "  pas de rapport pour n=$n, fin du journal :"; tail -5 "results/exp-dec-ncu/ncu-n$n.log"
        fi
      done
      ;;
  esac
done
