#!/usr/bin/env bash
# Expérience B : origine de la dérive restante à horloge SM verrouillée (bilan §2 et §8).
#   KV q8_0, N=16 : 550 → 525 tok/s (−5 %) ; cuBLAS forcé, N=16 : 98 → 83 tok/s (−15 %) ;
#   KV f16, N=16 : plat (602 → 609) → témoin.
# Chaque condition est lancée deux fois de suite, dans deux processus distincts :
#   a = départ froid (GPU < COOL_C), b = départ chaud (juste après a).
#   - cause thermique / horloges : a dérive, b démarre déjà bas et reste plat ;
#   - cause logicielle liée au processus : b repart haut et redérive comme a.
# `infer-gpu record` trace horloges SM et mémoire, P-state, raisons de bridage, température, puissance.
#
# Usage, depuis la racine d'infer-eval :
#   export BIN=<build MMQ> BIN_CUBLAS=<build-cublas/bin> MODEL=<Bonsai-8B.gguf>
#   bash scripts/drift.sh
# Facultatif : LOCK_MEM=<MHz> pour refaire q8 et cuBLAS avec l'horloge mémoire verrouillée aussi
#   (fréquences possibles : nvidia-smi -q -d SUPPORTED_CLOCKS | grep -m5 Memory)
set -u
BIN=${BIN:?export BIN=<dossier des binaires llama.cpp>}
MODEL=${MODEL:?export MODEL=<chemin du GGUF Bonsai-8B>}
BIN_CUBLAS=${BIN_CUBLAS:-}
OUT=${OUT:-results/exp-drift}
CLOCK=${CLOCK:-1305}
LOCK_MEM=${LOCK_MEM:-}

source "$(dirname "$0")/exp-lib.sh"
mkdir -p "$OUT"
start_sudo || { echo "sudo nécessaire pour verrouiller l'horloge"; exit 1; }
set_clock "$CLOCK" || exit 1

# 8 répétitions par run pour voir une tendance (≈ 2 min en MMQ, ≈ 6 min en cuBLAS)
MMQ_ARGS="-m $MODEL -ngl 99 -fa on -c 9216 -npp 32 -ntg 512 -npl 16,16,16,16,16,16,16,16"
CUBLAS_ARGS="-m $MODEL -ngl 99 -fa on -c 5120 -npp 32 -ntg 256 -npl 16,16,16,16,16,16,16,16"

pair() {  # pair <préfixe> <build> <kv> <dossier binaires> <args...>
  local p=$1 build=$2 kv=$3 bin=$4; shift 4
  cool_down
  run_one "$p-a" bonsai8b-q1_0 "$MODEL" "$CLOCK" n16 "$build" "$kv" "$bin" -- "$@"
  run_one "$p-b" bonsai8b-q1_0 "$MODEL" "$CLOCK" n16 "$build" "$kv" "$bin" -- "$@"
}

# shellcheck disable=SC2086
pair f16    mmq f16  "$BIN" $MMQ_ARGS
# shellcheck disable=SC2086
pair q8     mmq q8_0 "$BIN" $MMQ_ARGS -ctk q8_0 -ctv q8_0
if [ -n "$BIN_CUBLAS" ]; then
  # shellcheck disable=SC2086
  pair cublas cublas f16 "$BIN_CUBLAS" $CUBLAS_ARGS
else
  echo "BIN_CUBLAS non défini : condition cuBLAS ignorée"
fi

if [ -n "$LOCK_MEM" ]; then
  if sudo nvidia-smi -lmc "$LOCK_MEM,$LOCK_MEM" > /dev/null; then
    echo "=== horloge mémoire verrouillée à $LOCK_MEM MHz ==="
    # shellcheck disable=SC2086
    pair q8-lmc mmq q8_0 "$BIN" $MMQ_ARGS -ctk q8_0 -ctv q8_0
    # shellcheck disable=SC2086
    [ -n "$BIN_CUBLAS" ] && pair cublas-lmc cublas f16 "$BIN_CUBLAS" $CUBLAS_ARGS
    sudo nvidia-smi -rmc > /dev/null
  else
    echo "verrouillage de l'horloge mémoire refusé par le pilote : étape ignorée"
  fi
fi

echo
uv run python scripts/exp_summary.py "$OUT" --reps
