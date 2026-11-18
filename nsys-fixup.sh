#!/usr/bin/env bash
# nsys-fixup.sh : part réelle du fixup stream-K dans un pas de décodage (exécution normale, graphes CUDA, sans la
# sérialisation de Nsight Compute). Borne haute du gain d'une fusion du fixup dans mul_mat_q.
# Usage, depuis la racine d'infer-eval : bash nsys-fixup.sh   (MODEL exporté ; BUILD=build-vb par défaut)
set -u
L=${LLAMA:-$HOME/projects/test-inference/bonsai-lab/llama.cpp}
: "${MODEL:?export MODEL=<chemin du GGUF Bonsai-8B>}"
BIN=$L/${BUILD:-build-vb}/bin
OUT=results/exp-dec-nsys
mkdir -p "$OUT"
sudo -v || { echo "sudo nécessaire pour verrouiller l'horloge"; }
sudo nvidia-smi -lgc 1305,1305 > /dev/null
for n in 16 32; do
  REP=$OUT/nsys-n$n
  GGML_CUDA_MMQ_SK_BLOCKS_PER_SM=2 nsys profile -t cuda --cuda-graph-trace=node --force-overwrite true -o "$REP" \
    "$BIN/llama-batched-bench" -m "$MODEL" -ngl 99 -fa on -c $((n * 600)) -npp 32 -ntg 256 -npl $n > "$OUT/run-n$n.log" 2>&1
  grep -E '^\|[ ]+[0-9]' "$OUT/run-n$n.log"
  nsys stats -q -r cuda_gpu_kern_sum -f csv -o "$OUT/kern-n$n" "$REP.nsys-rep" > /dev/null 2>&1
  python3 - "$OUT/kern-n${n}_cuda_gpu_kern_sum.csv" <<'EOF'
import csv, re, sys
rows = list(csv.DictReader(open(sys.argv[1])))
tot = sum(float(r["Total Time (ns)"]) for r in rows)
print(f"  total GPU {tot/1e6:.1f} ms")
for r in sorted(rows, key=lambda r: -float(r["Total Time (ns)"]))[:8]:
    name = re.sub(r"\(.*", "", r["Name"])[:60]
    print(f"  {100*float(r['Total Time (ns)'])/tot:5.1f} %  {int(r['Instances']):>6} x {float(r['Avg (ns)'])/1e3:7.1f} us  {name}")
EOF
done
sudo nvidia-smi -rgc > /dev/null
