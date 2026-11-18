#!/usr/bin/env bash
# Expérience A : sensibilité du débit de décodage à l'horloge SM selon le format des poids.
# Hypothèse (bilan §3.1) : Bonsai Q1_0 perd ~17 % quand l'horloge baisse de 34 % (décompression
# 1 bit sur les cœurs CUDA) ; un modèle Q4/Q8 serait presque insensible à l'horloge.
#
# Usage, depuis la racine d'infer-eval :
#   export BIN=<dossier de llama-batched-bench (build MMQ habituel)> MODEL=<Bonsai-8B.gguf> MODELS_DIR=~/models
#   bash scripts/clock-sweep.sh
# Réglages facultatifs : CLOCKS="1005 1305 1605"  REGIMES="n1 n16"  COOL_C=55  OUT=results/exp-clock
set -u
BIN=${BIN:?export BIN=<dossier des binaires llama.cpp>}
MODEL=${MODEL:?export MODEL=<chemin du GGUF Bonsai-8B>}
MODELS_DIR=${MODELS_DIR:-$HOME/models}
OUT=${OUT:-results/exp-clock}
CLOCKS=${CLOCKS:-"1005 1305 1605"}
REGIMES=${REGIMES:-"n1 n16"}
# étiquette=chemin ; Qwen3-8B = même architecture que Bonsai-8B (36 couches, GQA 32/8, même cache KV)
MODELS=${MODELS:-"bonsai8b-q1_0=$MODEL
qwen3-8b-q4_k_m=$MODELS_DIR/Qwen_Qwen3-8B-Q4_K_M.gguf
qwen3-1.7b-q4_0=$MODELS_DIR/Qwen_Qwen3-1.7B-Q4_0.gguf
qwen3-1.7b-q8_0=$MODELS_DIR/Qwen3-1.7B-Q8_0.gguf"}

source "$(dirname "$0")/exp-lib.sh"
mkdir -p "$OUT"
start_sudo || { echo "sudo nécessaire pour verrouiller l'horloge"; exit 1; }

regime_args() {
  case $1 in
    n1)  echo "-c 2048 -npp 32 -ntg 1024 -npl 1,1,1" ;;      # 3 répétitions
    n16) echo "-c 5120 -npp 32 -ntg 256 -npl 16,16,16" ;;    # (32+256)×16 = 4 608 ≤ 5 120
  esac
}

for clk in $CLOCKS; do
  set_clock "$clk" || continue
  echo "=== horloge $clk ==="
  while IFS= read -r spec; do
    [ -n "$spec" ] || continue
    label=${spec%%=*}; path=${spec#*=}
    if [ ! -f "$path" ]; then echo "absent : $path (ignoré)"; continue; fi
    for r in $REGIMES; do
      cool_down
      # shellcheck disable=SC2046
      run_one "$label-$r-$clk" "$label" "$path" "$clk" "$r" mmq f16 "$BIN" -- \
        -m "$path" -ngl 99 -fa on $(regime_args "$r")
    done
  done <<< "$MODELS"
done

echo
uv run python scripts/exp_summary.py "$OUT"
