"""Stand-in for nvidia-ml-py in tests: a simulated GPU whose readings follow the wall clock.

Put this directory first on PYTHONPATH. FAKE_NVML_GPUS sets the GPU count (default 1),
FAKE_NVML_GPM=1 makes the devices report GPM support, FAKE_NVML_CAP_W sets the power at
which the fake starts reporting a software power cap.
"""

import math
import os
import time
from types import SimpleNamespace

NVML_TEMPERATURE_GPU = 0
NVML_CLOCK_SM = 1
NVML_CLOCK_MEM = 2
NVML_PCIE_UTIL_TX_BYTES = 0
NVML_PCIE_UTIL_RX_BYTES = 1
NVML_FI_DEV_POWER_INSTANT = 186
NVML_GPM_METRIC_SM_UTIL = 2
NVML_GPM_METRIC_SM_OCCUPANCY = 3
NVML_GPM_METRIC_ANY_TENSOR_UTIL = 5
NVML_GPM_METRIC_DRAM_BW_UTIL = 10
NVML_GPM_METRIC_FP16_UTIL = 13
NVML_GPM_METRIC_FP32_UTIL = 12
NVML_GPM_METRIC_PCIE_TX_PER_SEC = 20
NVML_GPM_METRIC_PCIE_RX_PER_SEC = 21
NVML_GPM_METRICS_GET_VERSION = 1

_T0 = time.perf_counter()
_CAP = float(os.environ.get("FAKE_NVML_CAP_W", "280"))


class NVMLError(Exception):
    pass


def _gpm():
    return os.environ.get("FAKE_NVML_GPM") == "1"


def _phase(h):
    t = time.perf_counter() - _T0
    return t, 0.5 + 0.5 * math.sin(t * 2.0 + h)


def nvmlInit():
    pass


def nvmlShutdown():
    pass


def nvmlDeviceGetCount():
    return int(os.environ.get("FAKE_NVML_GPUS", "1"))


def nvmlDeviceGetHandleByIndex(i):
    return i


def nvmlSystemGetDriverVersion():
    return "570.00"


def nvmlSystemGetCudaDriverVersion():
    return 12080


def nvmlSystemGetNVMLVersion():
    return "12.570.00"


def nvmlDeviceGetName(h):
    return b"Fake RTX 4090"


def nvmlDeviceGetUUID(h):
    return f"GPU-fake-{h}"


def nvmlDeviceGetPciInfo(h):
    return SimpleNamespace(busId=f"00000000:0{h + 1}:00.0".encode())


def nvmlDeviceGetCudaComputeCapability(h):
    return (8, 9)


def nvmlDeviceGetMemoryInfo(h, version=None):
    _, x = _phase(h)
    return SimpleNamespace(total=24 * 2**30, used=int((18 + x) * 2**30), free=0)


def nvmlDeviceGetMemoryBusWidth(h):
    return 384


def nvmlDeviceGetMaxClockInfo(h, kind):
    return 2520 if kind == NVML_CLOCK_SM else 10501


def nvmlDeviceGetMaxCustomerBoostClock(h, kind):
    return 2520


def nvmlDeviceGetEnforcedPowerLimit(h):
    return 300000


def nvmlDeviceGetMaxPcieLinkGeneration(h):
    return 4


def nvmlDeviceGetMaxPcieLinkWidth(h):
    return 16


def _power(h):
    _, x = _phase(h)
    return 120 + 180 * x


def nvmlDeviceGetUtilizationRates(h):
    _, x = _phase(h)
    return SimpleNamespace(gpu=int(40 + 60 * x), memory=int(20 + 50 * x))


def nvmlDeviceGetFieldValues(h, ids):
    out = []
    for fid in ids:
        out.append(SimpleNamespace(fieldId=fid, nvmlReturn=0, valueType=1,
                                   value=SimpleNamespace(dVal=0.0, uiVal=int(_power(h) * 1000), ulVal=0,
                                                         ullVal=0, sllVal=0, siVal=0)))
    return out


def nvmlDeviceGetPowerUsage(h):
    return int(_power(h) * 1000)


def nvmlDeviceGetTotalEnergyConsumption(h):
    # Integral of _power: 120 t + 90 (t - cos(2t + h) / 2), in mJ.
    t, _ = _phase(h)
    return int((120 * t + 90 * (t - (math.cos(t * 2.0 + h) - math.cos(h)) / 2.0)) * 1000) + 10**9


def nvmlDeviceGetTemperature(h, kind):
    t, _ = _phase(h)
    return int(50 + min(25, t * 2))


def nvmlDeviceGetClockInfo(h, kind):
    if kind == NVML_CLOCK_MEM:
        return 10501
    return 2100 if _power(h) > _CAP else 2520


def nvmlDeviceGetPerformanceState(h):
    return 0


def nvmlDeviceGetCurrentClocksEventReasons(h):
    return 0x4 if _power(h) > _CAP else 0x0


def nvmlDeviceGetPcieThroughput(h, counter):
    time.sleep(0.02)
    return 2048 if counter == NVML_PCIE_UTIL_RX_BYTES else 1024


# -------------------------------------------------------------------- GPM
def nvmlGpmQueryDeviceSupport(h):
    return SimpleNamespace(version=1, isSupportedDevice=1 if _gpm() else 0)


class _Sample:
    t = None


def nvmlGpmSampleAlloc():
    return _Sample()


def nvmlGpmSampleFree(s):
    pass


def nvmlGpmSampleGet(h, s):
    s.t = time.perf_counter()
    s.h = h
    return s


class _Metric:
    def __init__(self):
        self.metricId = 0
        self.nvmlReturn = 0
        self.value = 0.0


class c_nvmlGpmMetricsGet_t:
    def __init__(self):
        self.version = 0
        self.numMetrics = 0
        self.sample1 = self.sample2 = None
        self.metrics = [_Metric() for _ in range(98)]


def nvmlGpmMetricsGet(mg):
    _, x = _phase(mg.sample2.h)
    vals = {2: 30 + 60 * x, 3: 20 + 30 * x, 5: 70 * x, 10: 80 - 40 * x, 13: 5.0, 12: 10.0, 20: 50.0, 21: 120.0}
    for i in range(mg.numMetrics):
        m = mg.metrics[i]
        m.value = vals.get(m.metricId, 0.0)
        m.nvmlReturn = 0
    return mg
