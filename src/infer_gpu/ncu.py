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
    # Occupancy section: achieved (measured) and theoretical (what the launch resources allow).
    "occupancy_pct": ["sm__warps_active.avg.pct_of_peak_sustained_active"],
    "occupancy_theoretical_pct": ["sm__maximum_warps_per_active_cycle_pct"],
    "warps_per_sm": ["sm__warps_active.avg.per_cycle_active"],
    "warps_per_sm_theoretical": ["sm__maximum_warps_avg_per_active_cycle"],
    # Blocks per SM each resource would allow; the smallest one sets the theoretical occupancy.
    "limit_registers": ["launch__occupancy_limit_registers"],
    "limit_shared_mem": ["launch__occupancy_limit_shared_mem"],
    "limit_warps": ["launch__occupancy_limit_warps"],
    "limit_blocks": ["launch__occupancy_limit_blocks"],
    "limit_barriers": ["launch__occupancy_limit_barriers"],
    # Launch statistics.
    "grid": ["launch__grid_size"],
    "block": ["launch__block_size"],
    "registers": ["launch__registers_per_thread"],
    "smem_total_b": ["launch__shared_mem_per_block"],  # dynamic + static + driver-reserved
    "smem_dynamic_b": ["launch__shared_mem_per_block_dynamic"],
    "smem_static_b": ["launch__shared_mem_per_block_static"],
    "sm_count": ["launch__sm_count"],
    "waves": ["launch__waves_per_multiprocessor"],
}
# Columns averaged over the launches of a kernel (time-weighted); the others are taken from its first launch.
MEAN_COLS = ("sm_pct", "memory_pct", "dram_pct", "l2_pct", "l1_pct", "tensor_pct", "occupancy_pct",
             "occupancy_theoretical_pct", "warps_per_sm", "warps_per_sm_theoretical", "waves")
LIMITS = [("limit_registers", "registers"), ("limit_shared_mem", "shared memory"), ("limit_warps", "warps"),
          ("limit_blocks", "blocks"), ("limit_barriers", "barriers")]
# Byte-valued metrics are printed with an SI prefix that depends on the value, and sometimes a
# per-something suffix: "byte/block", "Kbyte/block", "Mbyte"...
_BYTES = {"byte": 1, "kbyte": 1e3, "mbyte": 1e6, "gbyte": 1e9, "kibyte": 1024, "mibyte": 1024 ** 2}


def _byte_scale(unit: str) -> float:
    return _BYTES.get(unit.split("/")[0].strip().lower(), 1)
# Verdict thresholds (% of peak).
OCC_LOW = 25.0     # achieved occupancy below this: too few warps to hide latency
PEAK_LOW = 40.0    # no unit above this: latency-bound
PEAK_MID = 60.0    # below this with a low occupancy: occupancy-bound
# Tensor pipes: the name depends on the chip (hmma on Ampere/Ada, other pipes on Hopper and
# Blackwell). Every matching column is read and the busiest pipe is kept.
TENSOR = re.compile(r"^sm__(pipe_tensor\w*_cycles_active|inst_executed_pipe_tensor\w*)\.avg\.pct_of_peak_sustained_active$")


def available() -> bool:
    return shutil.which("ncu") is not None


def run_argv(out: Path, command: list[str], kernel_regex: str = DEFAULT_REGEX, skip: int = 0,
             count: int = 20, sections: list[str] | None = None) -> list[str]:
    argv = ["ncu", "--target-processes", "all", "--graph-profiling", "node",
            "--kernel-name-base", "demangled", "--kernel-name", f"regex:{kernel_regex}",
            "--launch-skip", str(skip), "--launch-count", str(count)]
    for s in sections or SECTIONS:
        argv += ["--section", s]
    return argv + ["--export", str(out), "--force-overwrite", *command]


def export_raw(rep: Path) -> str:
    p = subprocess.run(["ncu", "--import", str(rep), "--csv", "--page", "raw"], capture_output=True, text=True,
                       timeout=900)
    if p.returncode != 0:
        raise RuntimeError(f"ncu --import failed: {(p.stderr or p.stdout)[-300:]}")
    return p.stdout


_THOUSANDS = re.compile(r"^-?[1-9]\d{0,2}(,\d{3})+(\.\d+)?$")


def _float(v: str) -> float | None:
    """Numbers as ncu prints them: "40,000" (thousands), "33.33", and, for a few metrics under a
    French or German locale, a decimal comma ("0,50" waves per SM with ncu 2025.4)."""
    v = (v or "").strip()
    if "," in v:
        if _THOUSANDS.match(v):
            v = v.replace(",", "")
        elif "." not in v and v.count(",") == 1:
            v = v.replace(",", ".")
        else:
            v = v.replace(",", "")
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
    units: dict[str, str] = {}
    if len(rows) > 1 and id_col is not None and _float(rows[1][id_col]) is None:
        units = {h: rows[1][i].strip() for h, i in idx.items() if i < len(rows[1])}
    # gpu__time_duration is reported in ns unless ncu was asked to convert units.
    scale = {"us": 1, "usecond": 1, "ms": 1e3, "msecond": 1e3}.get(units.get("gpu__time_duration.sum", ""), 1e-3)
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
                    if col.endswith("_b"):
                        d[col] *= _byte_scale(units.get(n, "byte"))
                    break
        tens = [_float(r[i]) for h, i in idx.items() if TENSOR.match(h)]
        tens = [t for t in tens if t is not None]
        if tens:
            d["tensor_pct"] = max(tens)
        if "duration_us" in d:
            d["duration_us"] *= scale
        out.append(d)
    return out


def _waves_from_grid(d: dict[str, Any], blocks_per_sm: float | None = None) -> float | None:
    """Waves = grid / (blocks per SM x SMs). Recomputed as a check: the printed value has proved
    fragile (locale-dependent decimal separator); the computed one wins when they disagree."""
    if blocks_per_sm is None:
        lim = [d[c] for c, _ in LIMITS if d.get(c) is not None]
        blocks_per_sm = min(lim) if lim else None
    if blocks_per_sm and d.get("grid") and d.get("sm_count"):
        return d["grid"] / (blocks_per_sm * d["sm_count"])
    return None


def occupancy(d: dict[str, Any]) -> dict[str, Any]:
    """Blocks per SM, the resource(s) that set that number, and why achieved < theoretical."""
    lim = {label: d[col] for col, label in LIMITS if d.get(col) is not None}
    out: dict[str, Any] = {}
    if lim:
        n = min(lim.values())
        out["blocks_per_sm"] = n
        out["limiters"] = [label for label, v in lim.items() if v == n]
        out["limits"] = lim
    th, ach, waves = d.get("occupancy_theoretical_pct"), d.get("occupancy_pct"), d.get("waves")
    # Already checked launch by launch when the row comes from summarize() (grids vary between launches).
    if not d.get("waves_checked"):
        calc = _waves_from_grid(d, out.get("blocks_per_sm"))
        if calc is not None and (waves is None or abs(waves - calc) > 0.05 * calc + 0.01):
            out["waves"], out["waves_source"] = calc, "computed from the grid"
            waves = calc
    if th and ach is not None and ach < 0.8 * th:
        if waves is not None and waves < 1:
            out["gap"] = "grid"  # fewer blocks than the SMs could hold: part of each SM stays empty
        else:
            out["gap"] = "tail"  # last partial wave, uneven block durations, or blocks waiting on each other
    return out


def limiter_label(d: dict[str, Any]) -> str:
    """Short form for tables: "registers+shared memory", or "grid" when the grid, not resources, limits."""
    o = occupancy(d)
    if not o.get("limiters"):
        return "–"
    lab = "+".join(o["limiters"]).replace("shared memory", "smem").replace("registers", "regs")
    return lab + (" / grid" if o.get("gap") == "grid" else "")


def occupancy_notes(d: dict[str, Any]) -> list[str]:
    """Plain-language reading of the Occupancy and LaunchStats sections of one kernel."""
    o = occupancy(d)
    notes: list[str] = []
    shape = []
    if d.get("grid_range"):
        lo, hi = d["grid_range"]
        shape.append(f"{lo:.0f} to {hi:.0f} blocks depending on the launch"
                     + (f" on {d['sm_count']:.0f} SMs" if d.get("sm_count") else ""))
    elif d.get("grid") is not None:
        shape.append(f"{d['grid']:.0f} blocks" + (f" on {d['sm_count']:.0f} SMs" if d.get("sm_count") else ""))
    if d.get("block") is not None:
        shape.append(f"{d['block']:.0f} threads/block")
    if d.get("registers") is not None:
        shape.append(f"{d['registers']:.0f} registers/thread")
    smem = d.get("smem_total_b")
    if smem is None:
        smem = (d.get("smem_dynamic_b") or 0) + (d.get("smem_static_b") or 0) or None
    if smem:
        dyn = d.get("smem_dynamic_b")
        shape.append(f"{smem / 1000:.1f} KB shared memory/block"
                     + (f" ({dyn / 1000:.1f} KB dynamic)" if dyn and d.get("smem_total_b") else ""))
    if shape:
        notes.append("Launch: " + ", ".join(shape) + ".")
    if o.get("blocks_per_sm") is not None:
        others = ", ".join(f"{k} {v:.0f}" for k, v in o["limits"].items() if k not in o["limiters"])
        notes.append(f"At most {o['blocks_per_sm']:.0f} block(s) per SM, limited by {' and '.join(o['limiters'])}"
                     + (f" (the other limits allow: {others})" if others else "") + ".")
    th, ach = d.get("occupancy_theoretical_pct"), d.get("occupancy_pct")
    if th is not None or ach is not None:
        txt = []
        if th is not None:
            w = d.get("warps_per_sm_theoretical")
            txt.append(f"theoretical {th:.1f} %" + (f" ({w:.1f} warps/SM)" if w is not None else ""))
        if ach is not None:
            w = d.get("warps_per_sm")
            txt.append(f"achieved {ach:.1f} %" + (f" ({w:.1f} warps/SM)" if w is not None else ""))
        notes.append("Occupancy: " + ", ".join(txt) + ".")
    waves = d.get("waves")
    if o.get("gap") == "grid":
        need = ""
        if o.get("blocks_per_sm") and d.get("sm_count") and not d.get("grid_range"):
            need = (f" Reaching the theoretical occupancy needs {o['blocks_per_sm'] * d['sm_count']:.0f} blocks "
                    f"({o['blocks_per_sm']:.0f} per SM)" + (f", the grid has {d['grid']:.0f}" if d.get("grid") else "")
                    + ".")
        notes.append(f"The grid is only {waves:.2f} wave(s)" + (" on average" if d.get("grid_range") else "")
                     + ": SMs get fewer blocks than they could hold, so the "
                     "achieved occupancy stays below the theoretical one." + need)
    elif o.get("gap") == "tail":
        notes.append("Achieved occupancy well below theoretical"
                     + (f" with {waves:.2f} waves" if waves is not None else "")
                     + ": partial last wave, uneven block durations, or blocks waiting on each other.")
    elif waves is not None and waves < 1:
        notes.append(f"The grid is {waves:.2f} wave(s): some SMs get no block at all.")
    res = [x for x in o.get("limiters", []) if x not in ("warps", "blocks")]
    if th is not None and th < 50 and res:
        hint = {"registers": "fewer registers per thread", "shared memory": "smaller tiles in shared memory",
                "barriers": "fewer barriers per block"}
        notes.append(f"The theoretical occupancy itself is capped by {' and '.join(res)} per block: "
                     f"{'reducing it' if len(res) == 1 else 'reducing them'} ("
                     + ", ".join(hint.get(x, x) for x in res) + ") lets more blocks share an SM.")
    return notes


def bound(d: dict[str, Any]) -> str:
    sm, mem = d.get("sm_pct"), d.get("memory_pct")
    if sm is None or mem is None:
        return "?"
    occ = d.get("occupancy_pct")
    if max(sm, mem) < PEAK_MID and occ is not None and occ < OCC_LOW:
        return "occupancy-bound"  # nothing saturated and too few warps in flight to hide latency
    if max(sm, mem) < PEAK_LOW:
        return "latency-bound"  # neither units nor memory near their peak, though warps are there
    if mem >= sm * 1.2:
        return "memory-bound"
    if sm >= mem * 1.2:
        return "compute-bound"
    return "balanced"


def summarize(launches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Launches grouped by kernel name: time-weighted means of each unit's utilisation."""
    groups: dict[str, list[dict]] = {}
    fixed: dict[str, int] = {}
    for d in launches:
        calc = _waves_from_grid(d)
        if calc is not None and (d.get("waves") is None or abs(d["waves"] - calc) > 0.05 * calc + 0.01):
            d = dict(d, waves=calc)
            fixed[d["name"]] = fixed.get(d["name"], 0) + 1
        groups.setdefault(d["name"], []).append(d)
    total = sum(d.get("duration_us") or 0 for d in launches) or 1.0
    out = []
    for name, ds in groups.items():
        w = [d.get("duration_us") or 1.0 for d in ds]
        row: dict[str, Any] = {"name": name, "category": category(name), "launches": len(ds),
                               "time_us": sum(d.get("duration_us") or 0 for d in ds)}
        row["share"] = row["time_us"] / total
        for col in MEAN_COLS:
            vals = [(d[col], wi) for d, wi in zip(ds, w) if d.get(col) is not None]
            if vals:
                row[col] = sum(v * wi for v, wi in vals) / sum(wi for _, wi in vals)
        for col in COLUMNS:
            if col not in MEAN_COLS and col != "duration_us" and ds[0].get(col) is not None:
                row[col] = ds[0][col]
        row["waves_checked"] = True
        if fixed.get(name):
            row["waves_source"] = "computed from the grid"
        if len({d.get("grid") for d in ds}) > 1:
            row["grid_range"] = [min(d["grid"] for d in ds if d.get("grid") is not None),
                                 max(d["grid"] for d in ds if d.get("grid") is not None)]
        row.update(occupancy(row))
        row["bound"] = bound(row)
        out.append(row)
    return sorted(out, key=lambda r: -r["time_us"])


CACHE_VERSION = 4  # bump when the summary gains fields: older caches are rebuilt from the report


def load_report(rep: Path) -> dict[str, Any]:
    """Summary of an .ncu-rep, cached next to it as <name>.json."""
    cache = rep.with_suffix(".json")
    old: dict[str, Any] | None = None
    if cache.exists() and cache.stat().st_mtime >= rep.stat().st_mtime:
        old = json.loads(cache.read_text(encoding="utf-8"))
        if old.get("version") == CACHE_VERSION:
            return old
    if not available():
        if old and old.get("kernels"):
            # An older cache and no ncu to rebuild it: keep its figures, recompute the verdicts.
            for k in old["kernels"]:
                k.update(occupancy(k))
                k["bound"] = bound(k)
            old["note"] = "summary from an older cache (ncu not in PATH): occupancy details missing"
            return old
        return {"error": "ncu not in PATH: cannot read the report here"}
    try:
        kernels = summarize(parse_raw(export_raw(rep)))
        res: dict[str, Any] = {"report": rep.name, "version": CACHE_VERSION, "kernels": kernels}
    except (RuntimeError, subprocess.TimeoutExpired) as e:
        res = {"report": rep.name, "error": str(e)}
    cache.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res
