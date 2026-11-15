"""GPU telemetry: infer-gpu's NVML recorder when available, else nvidia-smi at 1 Hz."""

from __future__ import annotations

import csv
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

QUERY = "timestamp,utilization.gpu,memory.used,temperature.gpu,power.draw,clocks.sm,clocks_event_reasons.active"
COUNTERS = {
    "sw_power_cap_s": "SW Power Capping",
    "sw_thermal_s": "SW Thermal Slowdown",
    "hw_thermal_s": "HW Thermal Slowdown",
    "hw_power_brake_s": "HW Power Braking",
}


def available() -> bool:
    return shutil.which("nvidia-smi") is not None


def temperature() -> float | None:
    if not available():
        return None
    out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True)
    try:
        return float(out.stdout.splitlines()[0])
    except (IndexError, ValueError):
        return None


def throttle_counters() -> dict[str, float]:
    """Cumulative seconds per throttling reason since the driver loaded (missing ones are omitted)."""
    if not available():
        return {}
    out = subprocess.run(["nvidia-smi", "-q", "-d", "PERFORMANCE"], capture_output=True, text=True).stdout
    res = {}
    for key, label in COUNTERS.items():
        m = re.search(re.escape(label) + r"\s*:\s*(\d+)\s*us", out)
        if m:
            res[key] = int(m.group(1)) / 1e6
    return res


def wait_cool(target_c: float | None, timeout_s: float, log=print) -> None:
    if target_c is None or not available():
        return
    start = time.monotonic()
    t = temperature()
    while t is not None and t > target_c:
        if time.monotonic() - start > timeout_s:
            log(f"    still {t:.0f} °C after {timeout_s:.0f} s, continuing")
            return
        time.sleep(5)
        t = temperature()
    if t is not None:
        log(f"    GPU at {t:.0f} °C")


class Sampler:
    """GPU samples for the duration of a level.

    Prefers infer-gpu's recorder (NVML at `hz`, in its own process, timestamps on the
    same monotonic clock as the load client) and writes `gpu_trace.csv`. Falls back to
    `nvidia-smi -l 1` into `gpu.csv` when NVML cannot be loaded.
    """

    def __init__(self, path: Path, opts=None, log=print):
        self.path = path  # legacy gpu.csv
        self.trace = path.with_name("gpu_trace.csv")
        self.opts = opts
        self.log = log
        self.proc = None
        self._f = None
        self.mode: str | None = None

    def _start_recorder(self) -> bool:
        o = self.opts
        argv = [sys.executable, "-m", "infer_gpu", "record", "-o", str(self.trace)]
        if o is not None:
            argv += ["--hz", str(o.hz)]
            if o.gpus:
                argv += ["--gpus", ",".join(str(g) for g in o.gpus)]
            if not o.gpm:
                argv.append("--no-gpm")
            if not o.pcie:
                argv.append("--no-pcie")
        meta = self.trace.with_name(self.trace.stem + ".meta.json")
        meta.unlink(missing_ok=True)  # left by an interrupted run: it would signal readiness too early
        self._f = open(self.trace.with_name("gpu_recorder.log"), "w", encoding="utf-8")
        self.proc = subprocess.Popen(argv, stdout=self._f, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if meta.exists():  # written once NVML is up, before the first sample
                return True
            if self.proc.poll() is not None:
                break
            time.sleep(0.05)
        if self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait()
        self.proc = None
        self._f.close()
        self._f = None
        for p in (self.trace, meta):
            p.unlink(missing_ok=True)
        return False

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if _recorder_importable() and self._start_recorder():
            self.mode = "infer-gpu"
        elif available():
            self._f = open(self.path, "w", encoding="utf-8")
            self.proc = subprocess.Popen(
                ["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,nounits", "-l", "1"],
                stdout=self._f, stderr=subprocess.DEVNULL)
            self.mode = "nvidia-smi"
        return self

    def __exit__(self, *exc):
        if self.proc:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if self._f:
            self._f.close()

    def summary(self, t0: float | None = None, warmup_s: float = 0.0, duration_s: float | None = None) -> dict:
        """Figures for summary.json, over the measurement window when it is known."""
        if self.mode == "infer-gpu" and self.trace.exists():
            from infer_gpu.analysis import aggregate_gpus, window_stats
            from infer_gpu.trace import load_infer_gpu
            ts = load_infer_gpu(self.trace)
            if not ts.traces:
                return {}
            lo = (t0 or 0.0) + warmup_s
            hi = lo + duration_s if duration_s is not None else float("inf")
            a = aggregate_gpus([window_stats(tr, lo, hi, ts.device(g)) for g, tr in sorted(ts.traces.items())])
            keys = {"power_w_mean": "gpu_power_w_mean", "temp_c_max": "gpu_temp_c_max",
                    "temp_c_end": "gpu_temp_c_end", "util_pct_mean": "gpu_util_pct_mean",
                    "energy_j": "gpu_energy_j", "sm_mhz_mean": "gpu_sm_mhz_mean",
                    "mem_used_mib_max": "gpu_mem_used_mib_max", "thr_sw_power_cap": "gpu_power_capped_share",
                    "gpm_tensor_mean": "gpu_tensor_pct_mean", "gpm_dram_bw_mean": "gpu_dram_bw_pct_mean"}
            out = {new: a[old] for old, new in keys.items() if a.get(old) is not None}
            out["gpu_trace"] = "gpu_trace.csv"
            return out
        if not self.path.exists():
            return {}
        power, temp, util = [], [], []
        with open(self.path, encoding="utf-8") as f:
            for row in csv.reader(f):
                if not row or row[0].startswith("timestamp"):
                    continue
                try:
                    util.append(float(row[1]))
                    temp.append(float(row[3]))
                    power.append(float(row[4]))
                except (IndexError, ValueError):
                    continue
        if not power:
            return {}
        return {
            "gpu_power_w_mean": sum(power) / len(power),
            "gpu_temp_c_max": max(temp),
            "gpu_temp_c_end": temp[-1],
            "gpu_util_pct_mean": sum(util) / len(util),
        }


def _recorder_importable() -> bool:
    try:
        import importlib.util
        return importlib.util.find_spec("infer_gpu") is not None and importlib.util.find_spec("pynvml") is not None
    except Exception:  # noqa: BLE001
        return False
