"""Nsight Compute: which hardware units each heavy kernel uses, as a % of their peak.

Nsight Compute replays every selected kernel several times to read all its counters,
so it serialises the GPU and slows the program a lot: never measure latencies under
it. It is meant to characterise a handful of kernels (the GEMV of decode, the
attention of prefill...), run against a short standalone program such as
`llama-batched-bench` or `vllm bench latency`.
"""

from __future__ import annotations

import csv
import io
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .kernels import CATEGORIES, category

SECTIONS = ["SpeedOfLight", "ComputeWorkloadAnalysis", "MemoryWorkloadAnalysis", "Occupancy", "LaunchStats"]
# Default selection: the kernels that dominate LLM inference.
DEFAULT_REGEX = "|".join(p for c, p in CATEGORIES if c in ("gemm", "attention"))

# Column -> metric names (first present wins). Patterns allow for chip differences.
COLUMNS: dict[str, list[str]] = {
    "duration_us": ["gpu__time_duration.sum"],
    "sm_pct": ["sm__throughput.avg.pct_of_peak_sustained_elapsed"],
    "memory_pct": ["gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"],
    "dram_pct": ["dram__throughput.avg.pct_of_peak_sustained_elapsed",
                 "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"],
    "l2_pct": ["lts__throughput.avg.pct_of_peak_sustained_elapsed"],
    "l1_pct": ["l1tex__throughput.avg.pct_of_peak_sustained_active",
               "l1tex__throughput.avg.pct_of_peak_sustained_elapsed"],
    "occupancy_pct": ["sm__warps_active.avg.pct_of_peak_sustained_active"],
    "grid": ["launch__grid_size"],
    "block": ["launch__block_size"],
    "registers": ["launch__registers_per_thread"],
}
# Tensor pipes: the name depends on the chip (hmma on Ampere/Ada, other pipes on Hopper and
# Blackwell). Every matching column is read and the busiest pipe is kept.
TENSOR = re.compile(r"^sm__(pipe_tensor\w*_cycles_active|inst_executed_pipe_tensor\w*)\.avg\.pct_of_peak_sustained_active$")


def available() -> bool:
    return shutil.which("ncu") is not None


def run_argv(out: Path, command: list[str], kernel_regex: str = DEFAULT_REGEX, skip: int = 0,
             count: int = 20, sections: list[str] | None = None) -> list[str]:
    argv = ["ncu", "--target-processes", "all", "--graph-profiling", "node",
            "--kernel-name", f"regex:{kernel_regex}", "--launch-skip", str(skip), "--launch-count", str(count)]
    for s in sections or SECTIONS:
        argv += ["--section", s]
    return argv + ["--export", str(out), "--force-overwrite", *command]


def export_raw(rep: Path) -> str:
    p = subprocess.run(["ncu", "--import", str(rep), "--csv", "--page", "raw"], capture_output=True, text=True,
                       timeout=900)
    if p.returncode != 0:
        raise RuntimeError(f"ncu --import failed: {(p.stderr or p.stdout)[-300:]}")
    return p.stdout


def _float(v: str) -> float | None:
    v = (v or "").strip().replace(",", "")
    try:
        return float(v)
    except ValueError:
        return None


def parse_raw(text: str) -> list[dict[str, Any]]:
    """One dict per profiled kernel launch, from `ncu --csv --page raw` (units row skipped)."""
    lines = [l for l in text.splitlines() if l.startswith('"')]  # drop ==PROF== banner lines
    rows = list(csv.reader(io.StringIO("\n".join(lines))))
    if not rows:
        return []
    header = rows[0]
    idx = {h: i for i, h in enumerate(header)}
    name_col = idx.get("Kernel Name", idx.get("Function Name"))
    id_col = idx.get("ID")
    unit = ""
    if len(rows) > 1 and "gpu__time_duration.sum" in idx and id_col is not None and _float(rows[1][id_col]) is None:
        unit = rows[1][idx["gpu__time_duration.sum"]].strip()
    # gpu__time_duration is reported in ns unless ncu was asked to convert units.
    scale = {"us": 1, "usecond": 1, "ms": 1e3, "msecond": 1e3}.get(unit, 1e-3)
    out = []
    for r in rows[1:]:
        if len(r) != len(header):
            continue
        if id_col is not None and _float(r[id_col]) is None:
            continue  # the units row
        d: dict[str, Any] = {"name": r[name_col] if name_col is not None else "?"}
        for col, names in COLUMNS.items():
            for n in names:
                if n in idx and _float(r[idx[n]]) is not None:
                    d[col] = _float(r[idx[n]])
                    break
        tens = [_float(r[i]) for h, i in idx.items() if TENSOR.match(h)]
        tens = [t for t in tens if t is not None]
        if tens:
            d["tensor_pct"] = max(tens)
        if "duration_us" in d:
            d["duration_us"] *= scale
        out.append(d)
    return out


def bound(d: dict[str, Any]) -> str:
    sm, mem = d.get("sm_pct"), d.get("memory_pct")
    if sm is None or mem is None:
        return "?"
    if max(sm, mem) < 40:
        return "latency-bound"  # neither units nor memory near their peak: too little parallelism
    if mem >= sm * 1.2:
        return "memory-bound"
    if sm >= mem * 1.2:
        return "compute-bound"
    return "balanced"


def summarize(launches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Launches grouped by kernel name: time-weighted means of each unit's utilisation."""
    groups: dict[str, list[dict]] = {}
    for d in launches:
        groups.setdefault(d["name"], []).append(d)
    total = sum(d.get("duration_us") or 0 for d in launches) or 1.0
    out = []
    for name, ds in groups.items():
        w = [d.get("duration_us") or 1.0 for d in ds]
        row: dict[str, Any] = {"name": name, "category": category(name), "launches": len(ds),
                               "time_us": sum(d.get("duration_us") or 0 for d in ds)}
        row["share"] = row["time_us"] / total
        for col in ("sm_pct", "memory_pct", "dram_pct", "l2_pct", "l1_pct", "tensor_pct", "occupancy_pct"):
            vals = [(d[col], wi) for d, wi in zip(ds, w) if d.get(col) is not None]
            if vals:
                row[col] = sum(v * wi for v, wi in vals) / sum(wi for _, wi in vals)
        for col in ("grid", "block", "registers"):
            if ds[0].get(col) is not None:
                row[col] = ds[0][col]
        row["bound"] = bound(row)
        out.append(row)
    return sorted(out, key=lambda r: -r["time_us"])


def load_report(rep: Path) -> dict[str, Any]:
    """Summary of an .ncu-rep, cached next to it as <name>.json."""
    cache = rep.with_suffix(".json")
    if cache.exists() and cache.stat().st_mtime >= rep.stat().st_mtime:
        return json.loads(cache.read_text(encoding="utf-8"))
    if not available():
        return {"error": "ncu not in PATH: cannot read the report here"}
    try:
        kernels = summarize(parse_raw(export_raw(rep)))
        res: dict[str, Any] = {"report": rep.name, "kernels": kernels}
    except (RuntimeError, subprocess.TimeoutExpired) as e:
        res = {"report": rep.name, "error": str(e)}
    cache.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res
