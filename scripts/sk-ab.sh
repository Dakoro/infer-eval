#!/usr/bin/env bash
# Étape 1 de l'optimisation de mul_mat_q : grille stream-K à 2 blocs par SM au lieu de 1.
# Un seul build (correctif mmq-stream-k-occupancy.patch), le réglage passe par l'environnement :
#   sk1 = GGML_CUDA_MMQ_SK_BLOCKS_PER_SM non défini (comportement d'origine, 36 blocs)
#   sk2 = GGML_CUDA_MMQ_SK_BLOCKS_PER_SM=2         (72 blocs si l'occupation le permet)
# Runs alternés sk1/sk2 puis sk2/sk1 (pour neutraliser la dérive thermique), GPU refroidi avant chacun,
# horloge verrouillée, bench sous `infer-gpu record`.
#
# Usage, depuis la racine d'infer-eval :
#   export BIN=<.../build-sk/bin> MODEL=<Bonsai-8B.gguf> CORPUS=<book.txt>
#   bash scripts/sk-ab.sh
# Facultatif : PAIRS=2  CLOCK=1305  REGIMES="n16 n32 pp2048"  NCU=1 (profil Nsight Compute avant/après)
#              SKIP_CHECKS=1 (sauter justesse : test-backend-ops et perplexité)
set -u
BIN=${BIN:?export BIN=<dossier des binaires du build corrigé>}
MODEL=${MODEL:?export MODEL=<chemin du GGUF Bonsai-8B>}
CORPUS=${CORPUS:-$HOME/projects/infer-eval/book.txt}
OUT=${OUT:-results/exp-sk}
CLOCK=${CLOCK:-1305}
PAIRS=${PAIRS:-2}
REGIMES=${REGIMES:-"n16 n32 pp2048"}
NCU=${NCU:-0}
VAR=GGML_CUDA_MMQ_SK_BLOCKS_PER_SM

source "$(dirname "$0")/exp-lib.sh"
mkdir -p "$OUT"

regime_args() {
  case $1 in
    n16)    echo "-c 9216 -npp 32 -ntg 512 -npl 16,16,16,16" ;;
    n32)    echo "-c 17408 -npp 32 -ntg 512 -npl 32,32,32" ;;
    pp2048) echo "-c 4096 -npp 2048 -ntg 1 -npl $(printf '1,%.0s' {1..30} | sed 's/,$//')" ;;
  esac
}

with_setting() {  # with_setting sk1|sk2 <commande...>
  if [ "$1" = sk2 ]; then shift; env "$VAR=2" "$@"; else shift; env -u "$VAR" "$@"; fi
}

# --- 0. Le correctif est-il dans ce build ? -------------------------------------------------
if ! cat "$BIN"/libggml-cuda.so* "$BIN/llama-batched-bench" 2> /dev/null | grep -aq "$VAR"; then
  echo "Attention : $VAR introuvable dans le build ($BIN) : correctif appliqué et recompilé ?"
fi

# --- 1. Justesse (sans verrouillage d'horloge) ----------------------------------------------
if [ "${SKIP_CHECKS:-0}" != 1 ]; then
  echo "=== Justesse ==="
  if [ -x "$BIN/test-backend-ops" ]; then
    with_setting sk2 "$BIN/test-backend-ops" -o MUL_MAT -b CUDA0 > "$OUT/test-backend-ops-sk2.log" 2>&1
    echo "  test-backend-ops (sk2) : $(grep -c ' OK' "$OUT/test-backend-ops-sk2.log") OK, $(grep -c 'FAIL' "$OUT/test-backend-ops-sk2.log") FAIL ; $(grep -E 'tests passed|Backend .*: (OK|FAIL)' "$OUT/test-backend-ops-sk2.log" | tail -1)"
    grep -E 'q1_0.*FAIL' "$OUT/test-backend-ops-sk2.log" | head -5
  else
    echo "  test-backend-ops absent de $BIN (cible à compiler) : étape ignorée"
  fi
  if [ -f "$CORPUS" ]; then
    for s in sk1 sk2; do
      with_setting $s "$BIN/llama-perplexity" -m "$MODEL" -ngl 99 -f "$CORPUS" --chunks 20 > "$OUT/ppl-$s.log" 2>&1
      echo "  perplexité $s : $(grep -oE 'Final estimate: PPL = [0-9.]+ \+/- [0-9.]+' "$OUT/ppl-$s.log")"
    done
  else
    echo "  corpus $CORPUS absent : perplexité ignorée"
  fi
fi

# --- 2. Débit, alternance sk1/sk2 ------------------------------------------------------------
start_sudo || { echo "sudo nécessaire pour verrouiller l'horloge"; exit 1; }
set_clock "$CLOCK" || exit 1
echo "=== Débit à $CLOCK MHz, $PAIRS paire(s) ==="
for p in $(seq 1 "$PAIRS"); do
  if [ $((p % 2)) = 1 ]; then order="sk1 sk2"; else order="sk2 sk1"; fi
  for r in $REGIMES; do
    for s in $order; do
      cool_down
      if [ "$s" = sk2 ]; then export "$VAR=2"; else unset "$VAR"; fi
      # shellcheck disable=SC2046
      run_one "$s-$r-p$p" bonsai8b-q1_0 "$MODEL" "$CLOCK" "$r" "$s" f16 "$BIN" -- \
        -m "$MODEL" -ngl 99 -fa on $(regime_args "$r")
      [ "$s" = sk2 ] && grep -h "$VAR" "$OUT/$s-$r-p$p.log" | sed 's/^.*launch_mul_mat_q: /    /' | sort -u | head -6
      unset "$VAR"
    done
  done
done

# --- 3. Nsight Compute avant / après (facultatif) --------------------------------------------
if [ "$NCU" = 1 ]; then
  echo "=== Nsight Compute, 16 utilisateurs ==="
  for s in sk1 sk2; do
    cool_down
    with_setting $s uv run infer-gpu ncu run -o "results/counters/ncu-$s-n16" --skip 2000 --count 40 -- \
      "$BIN/llama-batched-bench" -m "$MODEL" -ngl 99 -fa on -c 9216 -npp 32 -ntg 64 -npl 16 > "$OUT/ncu-$s.log" 2>&1
    echo "--- $s"
    uv run infer-gpu ncu show "results/counters/ncu-$s-n16.ncu-rep" 2>&1 | tee "$OUT/ncu-show-$s.txt" | head -20
  done
fi

echo
uv run python scripts/exp_summary.py "$OUT"
