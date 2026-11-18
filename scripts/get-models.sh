#!/usr/bin/env bash
# Télécharge les modèles témoins de l'expérience A dans MODELS_DIR (~8,5 Go au total).
#   Qwen3-8B Q4_K_M  5,03 Go : même architecture que Bonsai-8B, 4,3× plus d'octets lus par token
#   Qwen3-1.7B Q4_0  1,23 Go : même volume d'octets que Bonsai (1,16 Go), format 4 bits simple
#   Qwen3-1.7B Q8_0  2,17 Go : format 8 bits, décompression minimale
set -u
MODELS_DIR=${MODELS_DIR:-$HOME/models}
mkdir -p "$MODELS_DIR"
dl() { uvx --from huggingface_hub hf download "$1" "$2" --local-dir "$MODELS_DIR"; }
dl bartowski/Qwen_Qwen3-8B-GGUF      Qwen_Qwen3-8B-Q4_K_M.gguf
dl bartowski/Qwen_Qwen3-1.7B-GGUF     Qwen_Qwen3-1.7B-Q4_0.gguf
dl ggml-org/Qwen3-1.7B-GGUF          Qwen3-1.7B-Q8_0.gguf
ls -l "$MODELS_DIR"/*.gguf
