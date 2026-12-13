"""Kernel-level capture with Nsight Systems, and where the GPU time goes.

The server is started under `nsys launch` (CUDA tracing loaded but idle), and a
capture is opened with `nsys start` / `nsys stop` for a few seconds of one level.
`nsys stats` then gives the time per kernel, which is grouped into categories
that matter for LLM inference (GEMM, attention, norms, communication...).
"""

from __future__ import annotations

import csv
import io
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

# Order matters: the first match wins (e.g. "fmha_cutlass" is attention, not GEMM;
# MoE routing/gating kernels such as topkGatingSoftmax are MoE, not attention/sampling).
CATEGORIES: list[tuple[str, str]] = [
    ("communication", r"nccl|all_?reduce|all_?gather|reduce_?scatter|cross_device|custom_?ar|one_?shot|two_?shot"),
    ("moe", r"moe|router|routing|gating|align_block_size|unpermute|expert"),
    ("attention", r"flash|fmha|attn|attention|paged|batch_?decode|batch_?prefill|xformers|soft_?max|mla_|"
                  r"reshape_and_cache|kv_?cache"),
    ("gemm", r"gemm|gemv|cutlass|cublas|xmma|wgmma|hmma|imma|matmul|mul_mat|mmq|mmvq|mmf|marlin|machete|"
             r"split_?k|nvjet|cijk|dot_?product|dequantize_mul"),
    ("quantization", r"quant"),
    ("norm", r"rms_?norm|fused_add_rms|norm"),
    ("rope", r"rope|rotary"),
    ("activation", r"silu|gelu|swiglu|geglu|act_and_mul|gated_mlp|relu|glu|sigmoid"),
    ("sampling", r"sampl|top_?k|top_?p|argmax|arg_?sort|multinomial|logit|penalt|radix_sort"),
    ("memory", r"memcpy|memset|copy|cpy|concat|get_rows|gather|scatter|index|embedding|transpose|permute|"
               r"contiguous|fill|cat_"),
    ("elementwise", r"elementwise|vectorized|unrolled|bin_bcast|add|mul|scale|reduce|sum"),
]
_COMPILED = [(c, re.compile(p, re.I)) for c, p in CATEGORIES]


def category(name: str) -> str:
    for c, rx in _COMPILED:
        if rx.search(name):
            return c
    return "other"


def available() -> bool:
    return shutil.which("nsys") is not None


# ------------------------------------------------------------------ capture
def launch_prefix(session: str) -> list[str]:
    """Prefix for the server command: CUDA tracing injected, collection off until `start`."""
    return ["nsys", "launch", f"--session-new={session}", "--trace=cuda,nvtx",
            # vLLM and SGLang run the model in child processes, and decode in CUDA graphs:
            # without these two options their kernels are missing or collapsed into one graph.
            "--trace-fork-before-exec=true", "--cuda-graph-trace=node"]


def _run(argv: list[str], timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout)


def start(session: str, output: Path, extra: list[str] | None = None) -> subprocess.CompletedProcess:
    argv = ["nsys", "start", f"--session={session}", f"--output={output}", "--force-overwrite=true", *(extra or [])]
    p = _run(argv, 60)
    out = (p.stderr or "") + (p.stdout or "")
    if p.returncode != 0 and extra and re.search(r"unrecognized|unknown option|invalid option", out, re.I):
        from .hwmetrics import legacy_args  # older nsys: --gpu-metrics-device
        p = _run(legacy_args(argv), 60)
    return p


def stop(session: str) -> subprocess.CompletedProcess:
    return _run(["nsys", "stop", f"--session={session}"], 600)


def shutdown(session: str) -> None:
    try:
        _run(["nsys", "shutdown", f"--session={session}"], 60)
    except (subprocess.TimeoutExpired, OSError):
        pass


# -------------------------------------------------------------------- stats
def parse_stats_csv(text: str) -> list[dict[str, Any]]:
    """Rows of an `nsys stats --format csv` report printed to the console (banner lines skipped)."""
    lines = text.splitlines()
    start_i = next((i for i, l in enumerate(lines) if "Total Time (ns)" in l), None)
    if start_i is None:
        return []
    block = []
    for l in lines[start_i:]:
        if not l.strip():
            break
        block.append(l)
    rows = []
    for d in csv.DictReader(io.StringIO("\n".join(block))):
        name = d.get("Name") or d.get("Operation") or ""
        try:
            rows.append({
                "name": name,
                "total_ns": float(d["Total Time (ns)"]),
                "instances": int(float(d.get("Instances") or d.get("Count") or 0)),
                "avg_ns": float(d.get("Avg (ns)") or 0),
                "med_ns": float(d.get("Med (ns)") or 0),
            })
        except (KeyError, ValueError):
            continue
    return rows


def stats(rep: Path) -> tuple[list[dict], list[dict]]:
    """Kernel and memory-operation summaries of an .nsys-rep file."""
    out = []
    for report in ("cuda_gpu_kern_sum", "cuda_gpu_mem_time_sum"):
        p = _run(["nsys", "stats", "--report", report, "--format", "csv", "--force-export=true", str(rep)], 1800)
        out.append(parse_stats_csv(p.stdout))
    return out[0], out[1]


def breakdown(kern: list[dict], mem: list[dict] | None = None, wall_s: float | None = None) -> dict[str, Any]:
    """GPU time by category, plus the heaviest kernels."""
    cats: dict[str, dict[str, float]] = {}
    for r in kern:
        c = cats.setdefault(category(r["name"]), {"time_ns": 0.0, "instances": 0})
        c["time_ns"] += r["total_ns"]
        c["instances"] += r["instances"]
    for r in mem or []:
        c = cats.setdefault("memcpy", {"time_ns": 0.0, "instances": 0})
        c["time_ns"] += r["total_ns"]
        c["instances"] += r["instances"]
    total = sum(c["time_ns"] for c in cats.values())
    for c in cats.values():
        c["share"] = c["time_ns"] / total if total else 0.0
    top = sorted(kern, key=lambda r: -r["total_ns"])[:10]
    out: dict[str, Any] = {
        "total_gpu_ms": total / 1e6,
        "kernels": len(kern),
        "launches": sum(r["instances"] for r in kern),
        "categories": dict(sorted(cats.items(), key=lambda kv: -kv[1]["time_ns"])),
        "top": [{"name": r["name"][:160], "category": category(r["name"]), "total_ms": r["total_ns"] / 1e6,
                 "instances": r["instances"], "avg_us": r["avg_ns"] / 1e3,
                 "share": r["total_ns"] / total if total else 0} for r in top],
    }
    if wall_s:
        # Kernel time over wall time: the GPU's real busy fraction (above 1 with concurrent streams).
        out["capture_s"] = wall_s
        out["kernel_time_per_wall"] = total / 1e9 / wall_s
        out["launches_per_s"] = out["launches"] / wall_s
        launches = out["launches"]
        if launches:
            out["mean_kernel_us"] = total / launches / 1e3
    return out
