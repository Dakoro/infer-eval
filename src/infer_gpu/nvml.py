"""NVML access: device description, capability probing and one-shot reads.

Every metric is probed once per device. A metric the driver or the GPU does not
support is switched off for that device (its column stays empty) instead of
raising on every sample.
"""

from __future__ import annotations

import math
from typing import Any, Callable

# Clock-event (throttle) reasons: NVML bit -> short name used in traces and reports.
REASONS = {
    0x001: "idle",
    0x002: "app_clocks",
    0x004: "sw_power_cap",
    0x008: "hw_slowdown",
    0x010: "sync_boost",
    0x020: "sw_thermal",
    0x040: "hw_thermal",
    0x080: "hw_power_brake",
    0x100: "display_clocks",
}
# Reasons that mean "the GPU ran slower than it could have" during inference.
LIMITING = ("sw_power_cap", "hw_slowdown", "sw_thermal", "hw_thermal", "hw_power_brake")

# GPM metrics (Hopper and newer): trace column -> NVML constant name.
GPM_METRICS = {
    "gpm_sm_util": "NVML_GPM_METRIC_SM_UTIL",
    "gpm_sm_occ": "NVML_GPM_METRIC_SM_OCCUPANCY",
    "gpm_tensor": "NVML_GPM_METRIC_ANY_TENSOR_UTIL",
    "gpm_dram_bw": "NVML_GPM_METRIC_DRAM_BW_UTIL",
    "gpm_fp16": "NVML_GPM_METRIC_FP16_UTIL",
    "gpm_fp32": "NVML_GPM_METRIC_FP32_UTIL",
    "gpm_pcie_rx_mibs": "NVML_GPM_METRIC_PCIE_RX_PER_SEC",
    "gpm_pcie_tx_mibs": "NVML_GPM_METRIC_PCIE_TX_PER_SEC",
}


class NvmlUnavailable(RuntimeError):
    pass


def load():
    """Import pynvml and initialise NVML, or raise NvmlUnavailable."""
    try:
        import pynvml  # provided by the nvidia-ml-py package
    except ImportError as e:
        raise NvmlUnavailable("pynvml not installed (uv sync --extra gpu)") from e
    try:
        pynvml.nvmlInit()
    except Exception as e:  # noqa: BLE001 - NVMLError, OSError when libnvidia-ml is missing
        raise NvmlUnavailable(f"NVML init failed: {e}") from e
    return pynvml


def _s(v) -> str:
    return v.decode() if isinstance(v, bytes) else str(v)


def _try(fn: Callable, *args, default=None):
    try:
        return fn(*args)
    except Exception:  # noqa: BLE001
        return default


def field_value(nv, fv) -> float | None:
    """Value of a c_nvmlFieldValue_t, whatever its type."""
    if getattr(fv, "nvmlReturn", 0) != 0:
        return None
    t = fv.valueType
    v = fv.value
    return float({0: v.dVal, 1: v.uiVal, 2: v.ulVal, 3: v.ullVal, 4: v.sllVal}.get(t, getattr(v, "siVal", 0)))


class Device:
    """One GPU: static description plus the fast per-sample reads it supports."""

    def __init__(self, nv, index: int, gpm: bool = True):
        self.nv = nv
        self.index = index
        self.h = nv.nvmlDeviceGetHandleByIndex(index)
        self.reasons_fn = (getattr(nv, "nvmlDeviceGetCurrentClocksEventReasons", None)
                           or getattr(nv, "nvmlDeviceGetCurrentClocksThrottleReasons", None))
        self.power_instant = getattr(nv, "NVML_FI_DEV_POWER_INSTANT", None)
        self.supported: dict[str, bool] = {}
        self._probe()
        self.gpm_ids: dict[str, int] = {}
        if gpm:
            self._probe_gpm()

    # ------------------------------------------------------------- probing
    def _probe(self) -> None:
        nv, h = self.nv, self.h
        checks = {
            "util": lambda: nv.nvmlDeviceGetUtilizationRates(h),
            "memory": lambda: nv.nvmlDeviceGetMemoryInfo(h),
            "power_instant": lambda: (self.power_instant is not None and
                                      field_value(nv, nv.nvmlDeviceGetFieldValues(h, [self.power_instant])[0])
                                      is not None) or None,
            "power": lambda: nv.nvmlDeviceGetPowerUsage(h),
            "energy": lambda: nv.nvmlDeviceGetTotalEnergyConsumption(h),
            "temp": lambda: nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU),
            "sm_clock": lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM),
            "mem_clock": lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM),
            "pstate": lambda: nv.nvmlDeviceGetPerformanceState(h),
            "reasons": lambda: self.reasons_fn(h) if self.reasons_fn else None,
            "pcie": lambda: nv.nvmlDeviceGetPcieThroughput(h, nv.NVML_PCIE_UTIL_RX_BYTES),
        }
        for k, fn in checks.items():
            self.supported[k] = _try(fn) is not None

    def _probe_gpm(self) -> None:
        nv = self.nv
        if not hasattr(nv, "nvmlGpmQueryDeviceSupport"):
            return
        sup = _try(nv.nvmlGpmQueryDeviceSupport, self.h)
        if not sup or not getattr(sup, "isSupportedDevice", 0):
            return
        self.gpm_ids = {col: getattr(nv, const) for col, const in GPM_METRICS.items() if hasattr(nv, const)}

    # ---------------------------------------------------------- description
    def describe(self) -> dict[str, Any]:
        nv, h = self.nv, self.h
        mem = _try(nv.nvmlDeviceGetMemoryInfo, h)
        bus = _try(nv.nvmlDeviceGetMemoryBusWidth, h)
        max_mem = _try(nv.nvmlDeviceGetMaxClockInfo, h, nv.NVML_CLOCK_MEM)
        limit = _try(nv.nvmlDeviceGetEnforcedPowerLimit, h) or _try(nv.nvmlDeviceGetPowerManagementLimit, h)
        cc = _try(nv.nvmlDeviceGetCudaComputeCapability, h)
        # bytes/clock = bus width / 8, two transfers per clock. Matches the datasheet for
        # GDDR6/6X and HBM2e/3 (RTX 4090: 1008 GB/s, A100: 1555, H100 SXM: 3352); unreliable
        # for unified LPDDR memory (Grace/GB10): override with --peak-bw-gbs there.
        peak_bw = bus / 8 * max_mem * 1e6 * 2 / 1e9 if bus and max_mem else None
        return {
            "index": self.index,
            "name": _s(_try(nv.nvmlDeviceGetName, h, default="?")),
            "uuid": _s(_try(nv.nvmlDeviceGetUUID, h, default="?")),
            "pci_bus_id": _s(getattr(_try(nv.nvmlDeviceGetPciInfo, h), "busId", "?")),
            "compute_capability": f"{cc[0]}.{cc[1]}" if cc else None,
            "memory_total_mib": mem.total / 2**20 if mem else None,
            "power_limit_w": limit / 1000 if limit else None,
            "max_sm_mhz": _try(nv.nvmlDeviceGetMaxClockInfo, h, nv.NVML_CLOCK_SM),
            # Advertised boost clock: the realistic ceiling (max_sm_mhz is rarely reached, never on laptops).
            "boost_sm_mhz": _try(nv.nvmlDeviceGetMaxCustomerBoostClock, h, nv.NVML_CLOCK_SM),
            "max_mem_mhz": max_mem,
            "memory_bus_width": bus,
            "peak_mem_bw_gbs_est": None if peak_bw is None else round(peak_bw, 1),
            "pcie_max_gen": _try(nv.nvmlDeviceGetMaxPcieLinkGeneration, h),
            "pcie_max_width": _try(nv.nvmlDeviceGetMaxPcieLinkWidth, h),
            "supported": dict(self.supported),
            "gpm": sorted(self.gpm_ids),
        }

    # ---------------------------------------------------------------- reads
    def read(self) -> dict[str, float | None]:
        """Fast metrics, one sample. Unsupported or failing reads are None."""
        nv, h, sup = self.nv, self.h, self.supported
        out: dict[str, float | None] = {}
        if sup["util"]:
            u = _try(nv.nvmlDeviceGetUtilizationRates, h)
            out["util_pct"] = None if u is None else float(u.gpu)
            out["mem_util_pct"] = None if u is None else float(u.memory)
        if sup["memory"]:
            m = _try(nv.nvmlDeviceGetMemoryInfo, h)
            out["mem_used_mib"] = None if m is None else m.used / 2**20
        if sup["power_instant"]:
            fv = _try(nv.nvmlDeviceGetFieldValues, h, [self.power_instant])
            p = field_value(nv, fv[0]) if fv else None
            out["power_w"] = None if p is None else p / 1000
        elif sup["power"]:
            p = _try(nv.nvmlDeviceGetPowerUsage, h)
            out["power_w"] = None if p is None else p / 1000
        if sup["energy"]:
            e = _try(nv.nvmlDeviceGetTotalEnergyConsumption, h)
            out["energy_j"] = None if e is None else e / 1000
        if sup["temp"]:
            out["temp_c"] = _try(nv.nvmlDeviceGetTemperature, h, nv.NVML_TEMPERATURE_GPU)
        if sup["sm_clock"]:
            out["sm_mhz"] = _try(nv.nvmlDeviceGetClockInfo, h, nv.NVML_CLOCK_SM)
        if sup["mem_clock"]:
            out["mem_mhz"] = _try(nv.nvmlDeviceGetClockInfo, h, nv.NVML_CLOCK_MEM)
        if sup["pstate"]:
            out["pstate"] = _try(nv.nvmlDeviceGetPerformanceState, h)
        if sup["reasons"]:
            out["clk_reasons"] = _try(self.reasons_fn, h)
        return out

    def read_pcie(self) -> tuple[float | None, float | None]:
        """PCIe RX/TX in MiB/s. Each NVML call blocks for a ~20 ms sampling window."""
        nv, h = self.nv, self.h
        rx = _try(nv.nvmlDeviceGetPcieThroughput, h, nv.NVML_PCIE_UTIL_RX_BYTES)
        tx = _try(nv.nvmlDeviceGetPcieThroughput, h, nv.NVML_PCIE_UTIL_TX_BYTES)
        return (None if rx is None else rx / 1024, None if tx is None else tx / 1024)


class GpmSampler:
    """GPM metrics between two snapshots of the device counters."""

    def __init__(self, dev: Device):
        self.dev = dev
        nv = dev.nv
        self.prev = nv.nvmlGpmSampleAlloc()
        self.cur = nv.nvmlGpmSampleAlloc()
        nv.nvmlGpmSampleGet(dev.h, self.prev)
        self.ok = True

    def step(self) -> dict[str, float | None]:
        nv = self.dev.nv
        try:
            nv.nvmlGpmSampleGet(self.dev.h, self.cur)
            mg = nv.c_nvmlGpmMetricsGet_t()
            mg.version = nv.NVML_GPM_METRICS_GET_VERSION
            mg.numMetrics = len(self.dev.gpm_ids)
            mg.sample1, mg.sample2 = self.prev, self.cur
            cols = list(self.dev.gpm_ids)
            for i, col in enumerate(cols):
                mg.metrics[i].metricId = self.dev.gpm_ids[col]
            nv.nvmlGpmMetricsGet(mg)
            out = {}
            for i, col in enumerate(cols):
                m = mg.metrics[i]
                v = float(m.value)
                out[col] = v if m.nvmlReturn == 0 and math.isfinite(v) else None
        except Exception:  # noqa: BLE001
            out = {c: None for c in self.dev.gpm_ids}
        self.prev, self.cur = self.cur, self.prev
        return out

    def close(self) -> None:
        for s in (self.prev, self.cur):
            _try(self.dev.nv.nvmlGpmSampleFree, s)


def system_info(nv) -> dict[str, Any]:
    cuda = _try(nv.nvmlSystemGetCudaDriverVersion)
    return {
        "driver": _s(_try(nv.nvmlSystemGetDriverVersion, default="?")),
        "cuda_driver": f"{cuda // 1000}.{cuda % 1000 // 10}" if cuda else None,
        "nvml": _s(_try(nv.nvmlSystemGetNVMLVersion, default="?")),
    }


def reasons_names(mask: int | None) -> list[str]:
    if not mask:
        return []
    return [n for bit, n in REASONS.items() if mask & bit]
