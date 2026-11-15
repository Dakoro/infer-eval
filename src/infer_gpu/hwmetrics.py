"""Nsight Systems GPU Metrics: hardware performance counters sampled at ~10 kHz.

Unlike NVML, these say *which parts* of the GPU work: SMs active, tensor pipes,
DRAM read/write bandwidth, PCIe, warp occupancy. Sampling is system-wide (it
watches the GPU, not a process), cheap, and supported on consumer and pro GPUs
(Turing and newer: AD10x such as the RTX 4070, GB20x such as the RTX PRO 6000).

Capture: a dedicated nsys session runs `sleep`; `nsys start --gpu-metrics-devices`
opens a collection for a few seconds of a level. The engine itself is not traced,
so this also works for engines in Docker or in attach mode.
Requires access to GPU performance counters (root, or the driver option
NVreg_RestrictProfilingToAdminUsers=0), and no other profiler holding them
(stop dcgm-exporter / DCGM profiling during the campaign).
"""

from __future__ import annotations

import json
import re
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

# Standard keys -> metric-name patterns. Names differ across nsys versions and chips
# ("SMs Active", "SM Active [Throughput %]"...), so they are matched loosely.
# One metric often comes in several units ("GR Active [Cycles Active]" and "[Throughput %]");
# percentage keys only accept the "%" variant (or a name without unit, as in older nsys).
KEYS: list[tuple[str, str]] = [
    ("gr_active", r"^gr(aphics)? active"),
    ("sm_active", r"^sms? active"),
    ("sm_issue", r"^sms? issue"),
    ("tensor_active", r"tensor.*active|^tensor"),
    ("warps_in_flight", r"^(compute )?warps in flight"),
    ("unallocated_warps", r"unallocated warps"),
    ("pixel_warps", r"^pixel warps in flight"),
    ("vertex_warps", r"^vertex.*warps in flight"),
    ("dram_read", r"dram read"),
    ("dram_write", r"dram write"),
    ("pcie_rx", r"pcie (rx|read) throughput"),
    ("pcie_tx", r"pcie (tx|write) throughput"),
    ("nvlink_rx", r"nvlink (rx|read)"),
    ("nvlink_tx", r"nvlink (tx|write)"),
]
# Clocks, sampled at the GPU-metrics rate (finer than NVML's).
CLOCKS = [("gpc_mhz", r"^gpc clock"), ("sys_mhz", r"^sys clock")]
_RX = [(k, re.compile(p, re.I)) for k, p in KEYS]
_CLK = [(k, re.compile(p, re.I)) for k, p in CLOCKS]


def key_of(name: str) -> str | None:
    unit = re.search(r"\[([^\]]*)\]\s*$", name)
    if unit and "%" not in unit.group(1):
        return None  # cycles, requests, warps per cycle...: not a % of peak
    for k, rx in _RX:
        if rx.search(name):
            return k
    return None


def clock_key(name: str) -> str | None:
    for k, rx in _CLK:
        if rx.search(name):
            return k
    return None


def to_mhz(v: float) -> float:
    """Clock values are stored in Hz by some nsys versions despite the [MHz] label."""
    return v / 1e6 if v > 1e5 else v


# ------------------------------------------------------------------ capture
def launch_argv(session: str) -> list[str]:
    """A do-nothing process to hang the interactive session on (nothing of it is traced)."""
    return ["nsys", "launch", f"--session-new={session}", "--trace=none", "sleep", "604800"]


def start_args(devices: str, hz: int, metric_set: str | None) -> list[str]:
    args = [f"--gpu-metrics-devices={devices}", f"--gpu-metrics-frequency={hz}"]
    if metric_set:
        args.append(f"--gpu-metrics-set={metric_set}")
    return args


def legacy_args(args: list[str]) -> list[str]:
    """Nsight Systems before 2024.x spells the option --gpu-metrics-device (singular)."""
    return [a.replace("--gpu-metrics-devices=", "--gpu-metrics-device=") for a in args]


# --------------------------------------------------------------------- read
def export_sqlite(rep: Path) -> Path:
    out = rep.with_suffix(".sqlite")
    if out.exists() and out.stat().st_mtime >= rep.stat().st_mtime:
        return out
    p = subprocess.run(["nsys", "export", "--type=sqlite", "--force-overwrite=true", f"--output={out}", str(rep)],
                       capture_output=True, text=True, timeout=1800)
    if p.returncode != 0 or not out.exists():
        raise RuntimeError(f"nsys export failed: {(p.stderr or p.stdout)[-300:]}")
    return out


def summarize_sqlite(db: Path, bin_ms: float = 50.0) -> dict[str, Any]:
    """Mean of every metric over the capture, the SM-idle share, and a binned timeline."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "GPU_METRICS" not in tables or "TARGET_INFO_GPU_METRICS" not in tables:
            return {"error": "no GPU metrics in the capture (unsupported GPU, missing permission, "
                             "or another profiler such as DCGM holds the counters)"}
        rows = con.execute("""
            SELECT t.typeId, t.metricName, AVG(m.value), COUNT(*), MIN(m.timestamp), MAX(m.timestamp)
            FROM GPU_METRICS m JOIN TARGET_INFO_GPU_METRICS t ON m.typeId = t.typeId AND m.metricId = t.metricId
            GROUP BY t.typeId, t.metricName""").fetchall()
        if not rows:
            return {"error": "GPU metrics table is empty"}
        t_min = min(r[4] for r in rows)
        t_max = max(r[5] for r in rows)
        gpus = sorted({r[0] for r in rows})
        per_gpu: dict[int, dict[str, float]] = {g: {} for g in gpus}
        for type_id, name, avg, _n, _a, _b in rows:
            per_gpu[type_id][name] = avg
        names = sorted({r[1] for r in rows})
        out: dict[str, Any] = {
            "gpus": len(gpus), "duration_s": (t_max - t_min) / 1e9,
            "samples": max(r[3] for r in rows), "metrics": {},
        }
        out["hz"] = out["samples"] / out["duration_s"] if out["duration_s"] > 0 else None
        # Wall-clock time of the first sample: timestamps count from the session start, whose
        # UTC time nsys stores. Used to place captures taken on other nodes on the local clock.
        if "TARGET_INFO_SESSION_START_TIME" in tables:
            r0 = con.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME LIMIT 1").fetchone()
            if r0 and r0[0]:
                out["start_unix"] = (r0[0] + t_min) / 1e9
        for name in names:
            vals = [per_gpu[g][name] for g in gpus if name in per_gpu[g]]
            out["metrics"][name] = sum(vals) / len(vals)
        # Standard keys: the first metric name that matches each pattern.
        std: dict[str, float] = {}
        std_names: dict[str, str] = {}
        for name in names:
            k = key_of(name)
            if k and k not in std:
                std[k], std_names[k] = out["metrics"][name], name
            ck = clock_key(name)
            if ck and ck not in std:
                std[ck], std_names[ck] = to_mhz(out["metrics"][name]), name
        if "dram_read" in std or "dram_write" in std:
            std["dram_total"] = std.get("dram_read", 0) + std.get("dram_write", 0)
        out["std"], out["std_names"] = std, std_names

        # Share of samples with almost no SM active: the GPU starved for work, exactly.
        if "sm_active" in std_names:
            r = con.execute("""
                SELECT SUM(CASE WHEN m.value < 5 THEN 1 ELSE 0 END) * 1.0 / COUNT(*)
                FROM GPU_METRICS m JOIN TARGET_INFO_GPU_METRICS t ON m.typeId = t.typeId AND m.metricId = t.metricId
                WHERE t.metricName = ?""", (std_names["sm_active"],)).fetchone()
            out["sm_idle_share"] = r[0]
        # Binned timeline of the standard metrics, for the plots.
        wanted = {v: k for k, v in std_names.items()}
        if wanted:
            q = ",".join("?" * len(wanted))
            tl: dict[str, list[tuple[float, float]]] = {}
            for b, name, avg in con.execute(f"""
                    SELECT CAST((m.timestamp - ?) / ? AS INTEGER) AS b, t.metricName, AVG(m.value)
                    FROM GPU_METRICS m JOIN TARGET_INFO_GPU_METRICS t
                      ON m.typeId = t.typeId AND m.metricId = t.metricId
                    WHERE t.metricName IN ({q}) GROUP BY b, t.metricName ORDER BY b""",
                    (t_min, bin_ms * 1e6, *wanted)):
                tl.setdefault(wanted[name], []).append((b * bin_ms / 1000, avg))
            out["timeline"] = tl
        return out
    finally:
        con.close()


def remote_captures(d: Path) -> dict[str, dict]:
    """`gpu_metrics.<host>.json` files: GPU Metrics captured on other nodes for this run."""
    out = {}
    for p in sorted(d.glob("gpu_metrics.*.json")):
        out[p.name[len("gpu_metrics."):-len(".json")]] = json.loads(p.read_text(encoding="utf-8"))
    return out


def summarize_capture(d: Path, info: dict, log=print, tag: str | None = None) -> dict[str, Any]:
    """Summary of one level's capture, cached in gpu_metrics_summary.json (.<host>.json for a remote node)."""
    cache = d / (f"gpu_metrics_summary.{tag}.json" if tag else "gpu_metrics_summary.json")
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    rep = d / info.get("file", "gpu_metrics.nsys-rep")
    if not rep.exists():
        return {"error": info.get("error") or "no .nsys-rep file"}
    try:
        db = rep.with_suffix(".sqlite")
        if not db.exists():
            import shutil
            if shutil.which("nsys") is None:
                return {"error": "nsys not in PATH: cannot export the capture here"}
            log(f"   nsys export {rep}")
            db = export_sqlite(rep)
        s = summarize_sqlite(db)
    except (RuntimeError, sqlite3.Error, subprocess.TimeoutExpired) as e:
        s = {"error": str(e)}
    s["capture_start_s"] = info.get("start_s")
    s["overlaps_window"] = info.get("overlaps_window")
    if info.get("error") and not s.get("error"):
        s["error"] = info["error"]
    cache.write_text(json.dumps(s, indent=2), encoding="utf-8")
    return s


# Intermediate materialisation: DRAM written about as much as read (and enough traffic to matter).
MATERIALISE_READ_MIN = 15.0   # % of peak read bandwidth
MATERIALISE_RATIO = 0.5       # write / read at or above this


def materialised(std: dict[str, float]) -> bool:
    rd, wr = std.get("dram_read"), std.get("dram_write")
    return rd is not None and wr is not None and rd >= MATERIALISE_READ_MIN and wr >= MATERIALISE_RATIO * rd


def findings(s: dict[str, Any], kind: str | None) -> list[str]:
    """Diagnosis from hardware counters. Thresholds are deliberately conservative."""
    std = s.get("std") or {}
    f: list[str] = []
    sm, tens, dram = std.get("sm_active"), std.get("tensor_active"), std.get("dram_total")
    idle = s.get("sm_idle_share")
    warps = std.get("warps_in_flight")
    if sm is not None and sm < 5 and (warps is None or warps < 1):
        gfx = (std.get("pixel_warps") or 0) + (std.get("vertex_warps") or 0)
        f.append(f"No compute work during the capture (SMs active {sm:.1f}%"
                 + (", only graphics warps: the display or desktop" if gfx > 0.5 else "")
                 + "): the GPU was idle. Check that the inference load was running while sampling.")
        return f
    if idle is not None and idle > 0.2:
        f.append(f"SMs idle in {idle:.0%} of the 10 kHz samples: the GPU waits for work between kernels "
                 "(launch overhead, CPU scheduling, synchronisations).")
    mat = materialised(std)
    if mat:
        rd, wr = std["dram_read"], std["dram_write"]
        f.append(f"Intermediate materialisation: DRAM write ({wr:.0f}%) close to read ({rd:.0f}%). Data is written "
                 "then read back instead of the weights being streamed once per step: typically weights "
                 "dequantised into a temporary buffer before a GEMM (decompress-then-GEMM path, e.g. cuBLAS forced "
                 "on a quantised model), or large intermediate activations or KV copies"
                 + (" (at prefill, part of it is the activations of the long batch)" if kind == "prefill" else "")
                 + ". Fused kernels that read the compact format directly (MMQ, Marlin...) avoid this traffic.")
    if dram is not None and tens is not None:
        if dram >= 50 and tens < 20:
            rw = (f" (read {std['dram_read']:.0f}%, write {std['dram_write']:.0f}%)"
                  if std.get("dram_read") is not None and std.get("dram_write") is not None else "")
            f.append(f"Memory-bound (hardware counters): DRAM traffic at {dram:.0f}% of peak{rw} while tensor "
                     f"pipes are active {tens:.0f}% of the time."
                     + ("" if mat else " Typical of decode: weights streamed once per step."))
        elif tens >= 40:
            f.append(f"Compute-bound (hardware counters): tensor pipes active {tens:.0f}%, DRAM at {dram:.0f}%. "
                     "Typical of prefill and large batches.")
        elif sm is not None and sm >= 70 and dram < 40 and tens < 20:
            f.append(f"SMs busy ({sm:.0f}%) but neither tensor pipes ({tens:.0f}%) nor DRAM ({dram:.0f}%) are: "
                     "time goes to non-tensor work (dequantisation, elementwise, attention softmax) or latency.")
    return f
