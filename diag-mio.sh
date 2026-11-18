#!/usr/bin/env bash
# diag-mio.sh : Nsight Compute sur mul_mat_q (décodage, 16 utilisateurs) avec l'utilisation des unités
# (ComputeWorkloadAnalysis) et le détail de la mémoire partagée (MemoryWorkloadAnalysis_Tables).
# But : savoir si la file MIO sature par le nombre d'instructions ou par le volume de la mémoire partagée
# (wavefronts), avant de lancer la mesure complète de vb.
# Usage, depuis la racine d'infer-eval : bash diag-mio.sh   (MODEL exporté ; BUILDS="ld vd vb" par défaut)
set -u
LLAMA=${LLAMA:-$HOME/projects/test-inference/bonsai-lab/llama.cpp}
: "${MODEL:?export MODEL=<chemin du GGUF Bonsai-8B>}"
OUT=${OUT:-results/exp-diag-mio}
mkdir -p "$OUT" results/counters
ARGS=(-m "$MODEL" -ngl 99 -fa on -c 9216 -npp 32 -ntg 64 -npl 16)
for L in ${BUILDS:-ld vd vb}; do
  BIN=$LLAMA/build-$L/bin
  REP=results/counters/ncu-mio-$L
  if [ ! -x "$BIN/llama-batched-bench" ]; then echo "build-$L absent : ignoré"; continue; fi
  echo "=== $L ==="
  rm -f "$REP.ncu-rep"
  GGML_CUDA_MMQ_SK_BLOCKS_PER_SM=2 ncu --target-processes all --graph-profiling node --kernel-name mul_mat_q \
    --launch-skip 2000 --launch-count 20 \
    --section LaunchStats --section Occupancy --section ComputeWorkloadAnalysis \
    --section MemoryWorkloadAnalysis_Tables --section InstructionStats \
    -o "$REP" "$BIN/llama-batched-bench" "${ARGS[@]}" > "$OUT/ncu-$L.log" 2>&1
  if [ ! -f "$REP.ncu-rep" ]; then echo "  pas de rapport, fin du journal :"; tail -5 "$OUT/ncu-$L.log"; continue; fi
  LC_ALL=C ncu --import "$REP.ncu-rep" --page details --print-summary per-kernel > "$OUT/details-$L.txt" 2>&1
  LC_ALL=C ncu --import "$REP.ncu-rep" --page raw --print-summary per-kernel 2>&1 \
    | grep -E "gpu__time_duration.avg|inst_executed_pipe_[a-z_]+\.sum |pipe_[a-z_]+(cycles_active|inst_executed).*pct|wavefronts_mem_shared|launch__registers_per_thread|launch__occupancy_limit|warps_active.avg.pct" \
    > "$OUT/pipes-$L.txt"
  echo "  $OUT/details-$L.txt ($(wc -l < "$OUT/details-$L.txt") lignes), $OUT/pipes-$L.txt ($(wc -l < "$OUT/pipes-$L.txt") lignes)"
done
