#!/usr/bin/env bash
# Comparaison A/B entre deux configurations (build et/ou variable d'environnement) de llama.cpp.
# Par défaut, étape 2 de l'optimisation de mul_mat_q :
#   A = sk2 : build-sk (correctif 1 seul),          GGML_CUDA_MMQ_SK_BLOCKS_PER_SM=2
#   B = ld  : build-ld (correctifs 1 + 2, scales),  GGML_CUDA_MMQ_SK_BLOCKS_PER_SM=2
# Runs alternés A/B puis B/A, GPU refroidi avant chacun, horloge verrouillée, bench sous `infer-gpu record`.
#
# Usage, depuis la racine d'infer-eval :
#   export MODEL=<Bonsai-8B.gguf> A_BIN=<.../build-sk/bin> B_BIN=<.../build-ld/bin>
#   bash scripts/ab.sh
# Facultatif : A_LABEL A_ENV B_LABEL B_ENV (ENV = "VAR=valeur" ou vide), PAIRS=2, CLOCK=1305,
#              REGIMES="n16 n32 pp2048" (n16s : T256, tient en 8 Go avec Qwen3-8B Q4_K_M), NCU=1 (profils Nsight Compute + raisons d'attente),
#              SKIP_CHECKS=1, OUT=results/exp-ab, FORCE=1 (ou --force : réutiliser un OUT non vide)
set -u
if [ "${1:-}" = "--force" ]; then FORCE=1; fi
MODEL=${MODEL:?export MODEL=<chemin du GGUF Bonsai-8B>}
A_BIN=${A_BIN:?export A_BIN=<binaires de la configuration A>}
B_BIN=${B_BIN:?export B_BIN=<binaires de la configuration B>}
A_LABEL=${A_LABEL:-sk2}; A_ENV=${A_ENV-GGML_CUDA_MMQ_SK_BLOCKS_PER_SM=2}
B_LABEL=${B_LABEL:-ld};  B_ENV=${B_ENV-GGML_CUDA_MMQ_SK_BLOCKS_PER_SM=2}
CORPUS=${CORPUS:-book.txt}
OUT=${OUT:-results/exp-ab}
CLOCK=${CLOCK:-1305}
PAIRS=${PAIRS:-2}
REGIMES=${REGIMES:-"n16 n32 pp2048"}
NCU=${NCU:-0}

source "$(dirname "$0")/exp-lib.sh"
check_out_dir || exit 1
mkdir -p "$OUT" results/counters

regime_args() {
  case $1 in
    n16)    echo "-c 9216 -npp 32 -ntg 512 -npl 16,16,16,16" ;;
    n32)    echo "-c 17408 -npp 32 -ntg 512 -npl 32,32,32" ;;
    n16s)   echo "-c 5120 -npp 32 -ntg 256 -npl 16,16,16,16" ;;
    pp2048) echo "-c 4096 -npp 2048 -ntg 1 -npl $(printf '1,%.0s' {1..30} | sed 's/,$//')" ;;
  esac
}

# cfg <A|B> : positionne LABEL, BINX, ENVX
cfg() { if [ "$1" = A ]; then LABEL=$A_LABEL; BINX=$A_BIN; ENVX=$A_ENV; else LABEL=$B_LABEL; BINX=$B_BIN; ENVX=$B_ENV; fi; }
# with_env <ENV> <commande...> : lance la commande avec ENV seul en plus (variable du correctif 1 retirée sinon)
with_env() { local e=$1; shift; if [ -n "$e" ]; then env "$e" "$@"; else env -u GGML_CUDA_MMQ_SK_BLOCKS_PER_SM "$@"; fi; }

# --- 1. Justesse -----------------------------------------------------------------------------
if [ "${SKIP_CHECKS:-0}" != 1 ]; then
  echo "=== Justesse ==="
  for c in A B; do
    cfg $c
    if [ -x "$BINX/test-backend-ops" ]; then
      with_env "$ENVX" "$BINX/test-backend-ops" -o MUL_MAT -b CUDA0 > "$OUT/test-backend-ops-$LABEL.log" 2>&1
      echo "  test-backend-ops $LABEL : $(grep -E 'tests passed' "$OUT/test-backend-ops-$LABEL.log" | tail -1 | xargs)"
      grep -E 'FAIL' "$OUT/test-backend-ops-$LABEL.log" | head -5
    else
      echo "  test-backend-ops absent de $BINX : ignoré"
    fi
    if [ -f "$CORPUS" ]; then
      with_env "$ENVX" "$BINX/llama-perplexity" -m "$MODEL" -ngl 99 -f "$CORPUS" --chunks 20 > "$OUT/ppl-$LABEL.log" 2>&1
      echo "  perplexité $LABEL : $(grep -oE 'Final estimate: PPL = [0-9.]+ \+/- [0-9.]+' "$OUT/ppl-$LABEL.log")"
    fi
  done
fi

# --- 2. Débit, alternance A/B ----------------------------------------------------------------
start_sudo || { echo "sudo nécessaire pour verrouiller l'horloge"; exit 1; }
set_clock "$CLOCK" || exit 1
echo "=== Débit à $CLOCK MHz, $PAIRS paire(s) : $A_LABEL contre $B_LABEL ==="
for p in $(seq 1 "$PAIRS"); do
  if [ $((p % 2)) = 1 ]; then order="A B"; else order="B A"; fi
  for r in $REGIMES; do
    for c in $order; do
      cfg $c
      cool_down
      unset GGML_CUDA_MMQ_SK_BLOCKS_PER_SM
      [ -n "$ENVX" ] && export "${ENVX?}"
      # shellcheck disable=SC2046
      run_one "$LABEL-$r-p$p" bonsai8b-q1_0 "$MODEL" "$CLOCK" "$r" "$LABEL" f16 "$BINX" -- \
        -m "$MODEL" -ngl 99 -fa on $(regime_args "$r")
      [ -n "$ENVX" ] && unset "${ENVX%%=*}"
    done
  done
done

# --- 3. Nsight Compute (facultatif) ----------------------------------------------------------
if [ "$NCU" = 1 ]; then
  BENCH_NCU=(-m "$MODEL" -ngl 99 -fa on -c 9216 -npp 32 -ntg 64 -npl 16)
  METRICS=gpu__time_duration.sum,smsp__inst_executed.sum,smsp__inst_executed_op_global_ld.sum,smsp__inst_executed_op_shared_ld.sum,smsp__inst_executed_op_shared_st.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum
  for c in A B; do
    cfg $c
    echo "=== Nsight Compute, 16 utilisateurs : $LABEL ==="
    cool_down
    with_env "$ENVX" uv run infer-gpu ncu run -o "results/counters/ncu-$LABEL-n16" --skip 2000 --count 40 -- \
      "$BINX/llama-batched-bench" "${BENCH_NCU[@]}" > "$OUT/ncu-$LABEL.log" 2>&1
    uv run infer-gpu ncu show "results/counters/ncu-$LABEL-n16.ncu-rep" > "$OUT/ncu-show-$LABEL.txt" 2>&1
    head -8 "$OUT/ncu-show-$LABEL.txt"
    cool_down
    with_env "$ENVX" ncu --target-processes all --graph-profiling node --kernel-name mul_mat_q \
      --launch-skip 2000 --launch-count 20 --section WarpStateStats --section SchedulerStats --metrics "$METRICS" \
      -f -o "results/counters/ncu-stall-$LABEL" "$BINX/llama-batched-bench" "${BENCH_NCU[@]}" > /dev/null 2>&1
    LC_ALL=C ncu --import "results/counters/ncu-stall-$LABEL.ncu-rep" --page raw --print-summary per-kernel \
      | grep -E "issue_stalled_[a-z_]+_per_issue_active|warp_latency_per_inst_issued|inst_executed|bank_conflicts|gpu__time_duration|Issued Warp|issue_active" \
      > "$OUT/stall-$LABEL.txt"
    echo "  raisons d'attente : $OUT/stall-$LABEL.txt ($(wc -l < "$OUT/stall-$LABEL.txt") lignes)"
  done
fi

echo
uv run python scripts/exp_summary.py "$OUT"
