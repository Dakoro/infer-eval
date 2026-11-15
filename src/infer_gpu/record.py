"""High-rate GPU recorder.

Writes one CSV row per GPU per tick. Timestamps are `time.perf_counter()`, which
on Linux is CLOCK_MONOTONIC: the same clock in every process of the machine. A
load generator in another process (infer-eval) can therefore align its request
timestamps on the trace exactly, without wall-clock jitter.

The recorder runs in its own process on purpose: sampling NVML at 20-100 Hz from
inside the load generator would compete with its event loop for the GIL and
distort the latencies it measures.
"""

from __future__ import annotations

import csv
import json
import math
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from . import __version__
from .nvml import GPM_METRICS, Device, GpmSampler, NvmlUnavailable, load, system_info

COLUMNS = ["t", "gpu", "util_pct", "mem_util_pct", "mem_used_mib", "power_w", "energy_j", "temp_c",
           "sm_mhz", "mem_mhz", "pstate", "clk_reasons", "pcie_rx_mibs", "pcie_tx_mibs", *GPM_METRICS]


def meta_path(trace: Path) -> Path:
    return trace.with_name(trace.stem + ".meta.json")


def describe(gpus: list[int] | None = None, gpm: bool = True) -> dict[str, Any]:
    """Description of the machine's GPUs and what can be measured on each."""
    nv = load()
    try:
        n = nv.nvmlDeviceGetCount()
        idx = gpus if gpus else list(range(n))
        return {"system": system_info(nv), "devices": [Device(nv, i, gpm).describe() for i in idx]}
    finally:
        nv.nvmlShutdown()


class _PcieThread(threading.Thread):
    """PCIe counters block ~20 ms per read, so they are polled off the sampling loop."""

    def __init__(self, devices: list[Device], period_s: float):
        super().__init__(daemon=True)
        self.devices, self.period = devices, period_s
        self.latest: dict[int, tuple[float, float | None, float | None]] = {}
        self.stop_ev = threading.Event()

    def run(self):
        while not self.stop_ev.is_set():
            t0 = time.perf_counter()
            for d in self.devices:
                rx, tx = d.read_pcie()
                self.latest[d.index] = (time.perf_counter(), rx, tx)
            self.stop_ev.wait(max(0.0, self.period - (time.perf_counter() - t0)))


def _fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        if not math.isfinite(v):
            return ""
        return f"{v:.6f}".rstrip("0").rstrip(".") if abs(v) < 1e6 else f"{v:.1f}"
    return str(v)


def record(out: Path, hz: float = 20.0, gpus: list[int] | None = None, duration_s: float | None = None,
           gpm: bool = True, gpm_interval_s: float = 0.1, pcie: bool = True, pcie_period_s: float = 1.0,
           command: list[str] | None = None, until_stdin_eof: bool = False, log=print) -> int:
    """Sample until SIGTERM/SIGINT, `duration_s`, or the end of `command`. Returns an exit code."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        nv = load()
    except NvmlUnavailable as e:
        log(f"infer-gpu record: {e}")
        return 3
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda *_: stop.set())
    if until_stdin_eof:
        # Remote use over ssh: closing the connection's stdin stops the recorder cleanly.
        def watch():
            try:
                while sys.stdin.read(4096):
                    pass
            except (OSError, ValueError):
                pass
            stop.set()
        threading.Thread(target=watch, daemon=True).start()

    try:
        n = nv.nvmlDeviceGetCount()
        idx = gpus if gpus else list(range(n))
        devices = [Device(nv, i, gpm) for i in idx]
        gpms: dict[int, GpmSampler] = {}
        for d in devices:
            if d.gpm_ids:
                try:
                    gpms[d.index] = GpmSampler(d)
                except Exception as e:  # noqa: BLE001
                    log(f"GPU {d.index}: GPM unavailable ({e})")
                    d.gpm_ids = {}
        # GPM gives PCIe traffic without blocking; the slow counters are for the other GPUs.
        slow = [d for d in devices if d.supported.get("pcie") and d.index not in gpms] if pcie else []
        pcie_thread = _PcieThread(slow, pcie_period_s) if slow else None

        period = 1.0 / hz
        gpm_every = max(1, round(gpm_interval_s * hz))
        meta = {
            "tool": "infer-gpu", "version": __version__, "clock": "time.perf_counter (CLOCK_MONOTONIC)",
            "perf_at_start": time.perf_counter(), "unix_at_start": time.time(),
            "hz_requested": hz, "gpm_interval_s": gpm_every / hz if gpms else None,
            "pcie_period_s": pcie_period_s if pcie_thread else None,
            **describe_devices(nv, devices),
        }
        # The meta file is the readiness signal: a caller may start its load once it exists.
        meta_path(out).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if until_stdin_eof:
            print("READY", flush=True)

        if pcie_thread:
            pcie_thread.start()
        seen_pcie: dict[int, float] = {}
        ticks = rows = late = 0
        proc = subprocess.Popen(command) if command else None
        t_start = time.perf_counter()
        next_t = t_start
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(COLUMNS)
            while not stop.is_set():
                now = time.perf_counter()
                if duration_s is not None and now - t_start >= duration_s:
                    break
                if proc is not None and proc.poll() is not None:
                    break
                for d in devices:
                    t = time.perf_counter()
                    v: dict[str, Any] = d.read()
                    if d.index in gpms and ticks % gpm_every == 0 and ticks > 0:
                        v.update(gpms[d.index].step())
                    if pcie_thread and d.index in pcie_thread.latest:
                        ts, rx, tx = pcie_thread.latest[d.index]
                        if seen_pcie.get(d.index) != ts:  # write each PCIe reading once
                            seen_pcie[d.index] = ts
                            v["pcie_rx_mibs"], v["pcie_tx_mibs"] = rx, tx
                    v["t"], v["gpu"] = round(t, 6), d.index
                    w.writerow([_fmt(v.get(c)) for c in COLUMNS])
                    rows += 1
                ticks += 1
                if ticks % max(1, int(hz)) == 0:
                    f.flush()
                next_t += period
                delay = next_t - time.perf_counter()
                if delay > 0:
                    stop.wait(delay)
                else:
                    late += 1
                    if delay < -period:  # too far behind: drop ticks rather than burst
                        next_t = time.perf_counter()
        elapsed = time.perf_counter() - t_start
        if pcie_thread:
            pcie_thread.stop_ev.set()
        for g in gpms.values():
            g.close()
        meta.update({"ticks": ticks, "rows": rows, "elapsed_s": round(elapsed, 3),
                     "hz_achieved": round(ticks / elapsed, 2) if elapsed > 0 else None, "late_ticks": late})
        meta_path(out).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
            return proc.returncode or 0
        return 0
    finally:
        try:
            nv.nvmlShutdown()
        except Exception:  # noqa: BLE001
            pass


def describe_devices(nv, devices: list[Device]) -> dict[str, Any]:
    return {"system": system_info(nv), "devices": [d.describe() for d in devices]}
