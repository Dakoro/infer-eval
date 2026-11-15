"""GPU telemetry with nvidia-smi: 1 Hz samples and the driver's throttling counters."""

from __future__ import annotations

import csv
import re
import shutil
import subprocess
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
    """Runs `nvidia-smi -l 1` into a CSV file for the duration of a level."""

    def __init__(self, path: Path):
        self.path = path
        self.proc = None
        self._f = None

    def __enter__(self):
        if available():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._f = open(self.path, "w", encoding="utf-8")
            self.proc = subprocess.Popen(
                ["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,nounits", "-l", "1"],
                stdout=self._f, stderr=subprocess.DEVNULL)
        return self

    def __exit__(self, *exc):
        if self.proc:
            self.proc.terminate()
            self.proc.wait()
        if self._f:
            self._f.close()

    def summary(self) -> dict:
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
