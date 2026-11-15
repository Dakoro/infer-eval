"""Load GPU traces: infer-gpu's `gpu_trace.csv`, or the 1 Hz `gpu.csv` written by nvidia-smi."""

from __future__ import annotations

import csv
import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .record import meta_path


@dataclass
class Trace:
    """Samples of one GPU, sorted by time. Missing values are None."""

    gpu: int
    t: list[float] = field(default_factory=list)
    cols: dict[str, list[float | None]] = field(default_factory=dict)

    def col(self, name: str) -> list[float | None]:
        return self.cols.get(name) or [None] * len(self.t)

    def has(self, name: str) -> bool:
        return any(v is not None for v in self.cols.get(name, []))


@dataclass
class TraceSet:
    traces: dict[int, Trace]
    meta: dict[str, Any]
    source: str  # "infer-gpu" | "nvidia-smi"
    # Offset to add to request times (relative to the level start) to land on trace time.
    aligned: bool = True

    def device(self, gpu: int) -> dict[str, Any]:
        for d in self.meta.get("devices", []):
            if d.get("index") == gpu:
                return d
        return {}


def _num(s: str) -> float | None:
    if s == "" or s is None:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def load_infer_gpu(path: Path) -> TraceSet:
    traces: dict[int, Trace] = {}
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        header = next(r, None)
        if not header:
            return TraceSet({}, {}, "infer-gpu")
        names = header[2:]
        for row in r:
            if len(row) < 2:
                continue
            t, g = _num(row[0]), _num(row[1])
            if t is None or g is None:
                continue  # partial last line of a killed recorder
            tr = traces.get(int(g))
            if tr is None:
                tr = traces[int(g)] = Trace(int(g), [], {n: [] for n in names})
            tr.t.append(t)
            for n, v in zip(names, row[2:] + [""] * (len(names) - len(row) + 2)):
                tr.cols[n].append(_num(v))
    mp = meta_path(path)
    meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    return TraceSet(traces, meta, "infer-gpu")


_SMI = {"utilization.gpu": "util_pct", "memory.used": "mem_used_mib", "temperature.gpu": "temp_c",
        "power.draw": "power_w", "clocks.sm": "sm_mhz", "clocks_event_reasons.active": "clk_reasons",
        "clocks_throttle_reasons.active": "clk_reasons"}


def load_nvidia_smi(path: Path, n_gpus: int = 1) -> TraceSet:
    """infer-eval's legacy 1 Hz file. It has no GPU index and wall-clock timestamps, so rows are
    assigned to GPUs in turn and t=0 is the first sample (the sampler starts just before the load)."""
    traces = {g: Trace(g, [], {v: [] for v in set(_SMI.values())}) for g in range(n_gpus)}
    t_first = None
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f, skipinitialspace=True)
        header = None
        k = 0
        for row in r:
            if not row:
                continue
            if row[0].startswith("timestamp"):
                header = [h.split(" [")[0].strip() for h in row]
                continue
            if header is None:
                continue
            try:
                ts = dt.datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
            except ValueError:
                continue
            t_first = ts if t_first is None else t_first
            tr = traces[k % n_gpus]
            k += 1
            tr.t.append(ts - t_first)
            for name, val in zip(header[1:], row[1:]):
                col = _SMI.get(name)
                if col is None:
                    continue
                val = val.strip()
                if col == "clk_reasons":
                    try:
                        tr.cols[col].append(float(int(val, 16)))
                    except ValueError:
                        tr.cols[col].append(None)
                else:
                    tr.cols[col].append(_num(val))
    return TraceSet({g: t for g, t in traces.items() if t.t}, {"devices": []}, "nvidia-smi", aligned=False)


def load_level(d: Path, n_gpus: int = 1) -> TraceSet | None:
    """The trace of one infer-eval run directory (`<level>/r<n>/`), if any."""
    if (d / "gpu_trace.csv").exists():
        return load_infer_gpu(d / "gpu_trace.csv")
    if (d / "gpu.csv").exists():
        ts = load_nvidia_smi(d / "gpu.csv", n_gpus)
        return ts if ts.traces else None
    return None
