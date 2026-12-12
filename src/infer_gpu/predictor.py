"""Analytical performance predictor, Pareto frontier explorer, and empirical calibrator.

Independent standalone module within ``infer_gpu`` (stdlib + optional PyYAML).

Design principles:
- **Critical-path modeling (WeaveLayer Table A.1 / Appendix B):** never blindly sum overlapping
  components; combine memory, compute, and TP communication according to ``overlap_mode``.
- **Asymmetric frontier pruning (WeaveLayer):** false pruning permanently loses a winning config,
  whereas a false launch costs one run. Feasible points are classified into ``PARETO_CORE``,
  ``EXPLORE_BORDERLINE`` (within ``slack_pct`` of the front), or ``DOMINATED``.
- **Empirical recalibration with drift & staleness guards (µSmith + WeaveLayer):** calibrate
  efficiency factors within physical bounds ``(0, 1.05]``, surface large residuals with missing-
  bottleneck hypotheses, flag monotonic drift correlated with ``run_order``, and warn on stale
  ``source_commit`` calibrations.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import math
import subprocess
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Sequence

from .analysis import bits_per_weight

OverlapMode = Literal["serial", "compute_mem", "full_overlap"]
BottleneckKind = Literal["memory_bw", "compute", "comm_tp", "launch_overhead", "oom"]
FrontierStatus = Literal["PARETO_CORE", "EXPLORE_BORDERLINE", "DOMINATED"]

EFF_MIN = 0.05
EFF_MAX = 1.05
OVERHEAD_MAX_US = 50_000.0


# ---------------------------------------------------------------------------
# Serialization helpers (JSON / YAML, no new mandatory dependencies)
# ---------------------------------------------------------------------------

def _load_structured(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    suf = path.suffix.lower()
    if suf == ".json":
        return json.loads(text)
    if suf in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                f"PyYAML is required to read {path}; install pyyaml or pass a .json file."
            ) from exc
        return yaml.safe_load(text)
    # Fallback: try JSON first, then YAML
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ValueError(f"Could not parse {path} as JSON and PyYAML is unavailable.") from exc
        return yaml.safe_load(text)


def _dump_structured(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suf = path.suffix.lower()
    if suf in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                f"PyYAML is required to write {path}; install pyyaml or use a .json path."
            ) from exc
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        return
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _finite_pos(val: float, name: str) -> float:
    v = float(val)
    if not math.isfinite(v) or v <= 0.0:
        raise ValueError(f"{name} must be finite and > 0 (got {val!r})")
    return v


def _finite_nonneg(val: float, name: str) -> float:
    v = float(val)
    if not math.isfinite(v) or v < 0.0:
        raise ValueError(f"{name} must be finite and >= 0 (got {val!r})")
    return v


def _parse_bits(val: Any, default: float) -> float:
    if val is None:
        return default
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return _finite_pos(float(val), "bits")
    if isinstance(val, str):
        s = val.strip()
        try:
            return _finite_pos(float(s), "bits")
        except ValueError:
            bpw = bits_per_weight(s)
            if bpw is not None:
                return float(bpw)
    raise ValueError(f"Unrecognized bit width / precision: {val!r}")


def current_git_commit(cwd: Path | None = None) -> str | None:
    """Best-effort short git SHA of the working tree, or None outside git."""
    try:
        pr = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if pr.returncode == 0:
            sha = pr.stdout.strip()
            return sha or None
    except (OSError, subprocess.SubprocessError):
        pass
    return None


# ---------------------------------------------------------------------------
# Core serializable specifications
# ---------------------------------------------------------------------------

@dataclass
class HardwareSpec:
    """Per-GPU / node hardware characteristics for analytical inference prediction.

    ``peak_bw_gbs``, ``peak_tflops``, and ``vram_gb`` are *per-GPU* figures; when
    ``tp_size > 1`` the model shards weights, KV cache, and compute across ``tp_size``
    GPUs connected by ``interconnect_bw_gbs`` / ``interconnect_lat_us``.
    """

    name: str
    peak_bw_gbs: float
    peak_tflops: float
    vram_gb: float
    unified_memory: bool = False
    tp_size: int = 1
    interconnect_bw_gbs: float = 0.0
    interconnect_lat_us: float = 0.0
    kernel_launch_overhead_us: float = 0.0
    sol_memcpy_gbs: float | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        self.peak_bw_gbs = _finite_pos(self.peak_bw_gbs, "peak_bw_gbs")
        if self.sol_memcpy_gbs is not None:
            self.sol_memcpy_gbs = _finite_pos(self.sol_memcpy_gbs, "sol_memcpy_gbs")
        self.peak_tflops = _finite_pos(self.peak_tflops, "peak_tflops")
        self.vram_gb = _finite_pos(self.vram_gb, "vram_gb")
        self.unified_memory = bool(self.unified_memory)
        self.tp_size = int(self.tp_size)
        if self.tp_size < 1:
            raise ValueError(f"tp_size must be >= 1 (got {self.tp_size})")
        self.interconnect_bw_gbs = _finite_nonneg(self.interconnect_bw_gbs, "interconnect_bw_gbs")
        self.interconnect_lat_us = _finite_nonneg(self.interconnect_lat_us, "interconnect_lat_us")
        self.kernel_launch_overhead_us = _finite_nonneg(
            self.kernel_launch_overhead_us, "kernel_launch_overhead_us"
        )

    @property
    def effective_bw_gbs(self) -> float:
        """Reference memory bandwidth: measured SOL memcpy if provided, else datasheet peak."""
        return self.sol_memcpy_gbs if self.sol_memcpy_gbs is not None else self.peak_bw_gbs

    @property
    def usable_vram_gb(self) -> float:
        """Usable memory budget per GPU (accounts for OS share on unified-memory platforms)."""
        return self.vram_gb * (0.90 if self.unified_memory else 0.95)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d["sol_memcpy_gbs"] is None:
            del d["sol_memcpy_gbs"]
        if not d["notes"]:
            del d["notes"]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HardwareSpec":
        bw = data.get("peak_bw_gbs")
        sol = data.get("sol_memcpy_gbs")
        if bw is None and sol is not None:
            bw = sol
        if bw is None:
            raise ValueError("HardwareSpec requires 'peak_bw_gbs' or 'sol_memcpy_gbs'.")
        return cls(
            name=str(data.get("name", "custom-hw")),
            peak_bw_gbs=float(bw),
            peak_tflops=float(data["peak_tflops"]),
            vram_gb=float(data["vram_gb"]),
            unified_memory=bool(data.get("unified_memory", False)),
            tp_size=int(data.get("tp_size", 1)),
            interconnect_bw_gbs=float(data.get("interconnect_bw_gbs", 0.0)),
            interconnect_lat_us=float(data.get("interconnect_lat_us", 0.0)),
            kernel_launch_overhead_us=float(data.get("kernel_launch_overhead_us", 0.0)),
            sol_memcpy_gbs=float(sol) if sol is not None else None,
            notes=str(data.get("notes", "")),
        )


HARDWARE_PRESETS: dict[str, HardwareSpec] = {
    "dgx-spark-gb10": HardwareSpec(
        name="dgx-spark-gb10",
        peak_bw_gbs=273.0,
        peak_tflops=165.0,
        vram_gb=128.0,
        unified_memory=True,
        tp_size=1,
        interconnect_bw_gbs=23.0,
        interconnect_lat_us=18.0,
        kernel_launch_overhead_us=350.0,
        notes="NVIDIA DGX Spark (GB10 sm_121, 128 GB LPDDR5X unified, 273 GB/s, onboard CX-7 200GbE).",
    ),
    "dgx-spark-2x-cx7": HardwareSpec(
        name="dgx-spark-2x-cx7",
        peak_bw_gbs=273.0,
        peak_tflops=165.0,
        vram_gb=128.0,
        unified_memory=True,
        tp_size=2,
        interconnect_bw_gbs=23.0,
        interconnect_lat_us=18.0,
        kernel_launch_overhead_us=450.0,
        notes="2x DGX Spark (GB10 sm_121) with TP=2 over ConnectX-7 (~184 Gbit/s ≈ 23 GB/s, ~18 us lat).",
    ),
    "rtx-pro-6000": HardwareSpec(
        name="rtx-pro-6000",
        peak_bw_gbs=1792.0,
        peak_tflops=500.0,
        vram_gb=96.0,
        unified_memory=False,
        tp_size=1,
        interconnect_bw_gbs=50.0,
        interconnect_lat_us=8.0,
        kernel_launch_overhead_us=250.0,
        notes="NVIDIA RTX PRO 6000 Blackwell (GB202 sm_120, 96 GB GDDR7, 1792 GB/s, PCIe Gen5 x16).",
    ),
    "rtx-4070-laptop": HardwareSpec(
        name="rtx-4070-laptop",
        peak_bw_gbs=256.0,
        peak_tflops=65.0,
        vram_gb=8.0,
        unified_memory=False,
        tp_size=1,
        interconnect_bw_gbs=0.0,
        interconnect_lat_us=0.0,
        kernel_launch_overhead_us=300.0,
        notes="NVIDIA RTX 4070 Laptop GPU (AD104 sm_89, 8 GB GDDR6, 256 GB/s).",
    ),
}


@dataclass
class ModelSpec:
    """Dense or Mixture-of-Experts LLM architecture specification."""

    name: str
    total_params_b: float
    active_params_b: float
    num_layers: int
    hidden_dim: int
    kv_heads: int
    head_dim: int
    num_experts: int = 1
    experts_per_tok: int = 1
    weight_bits: float = 16.0
    kv_bits: float = 16.0
    dequant_overhead_factor: float = 1.0

    def __post_init__(self) -> None:
        self.total_params_b = _finite_pos(self.total_params_b, "total_params_b")
        if self.active_params_b is None:
            self.active_params_b = self.total_params_b
        self.active_params_b = _finite_pos(self.active_params_b, "active_params_b")
        if self.active_params_b > self.total_params_b * (1.0 + 1e-9):
            raise ValueError(
                f"active_params_b ({self.active_params_b}) cannot exceed total_params_b ({self.total_params_b})"
            )
        self.active_params_b = min(self.active_params_b, self.total_params_b)
        self.num_layers = int(self.num_layers)
        self.hidden_dim = int(self.hidden_dim)
        self.kv_heads = int(self.kv_heads)
        self.head_dim = int(self.head_dim)
        self.num_experts = int(self.num_experts)
        self.experts_per_tok = int(self.experts_per_tok)
        for nm, val in (
            ("num_layers", self.num_layers),
            ("hidden_dim", self.hidden_dim),
            ("kv_heads", self.kv_heads),
            ("head_dim", self.head_dim),
            ("num_experts", self.num_experts),
            ("experts_per_tok", self.experts_per_tok),
        ):
            if val < 1:
                raise ValueError(f"{nm} must be >= 1 (got {val})")
        if self.experts_per_tok > self.num_experts:
            raise ValueError(
                f"experts_per_tok ({self.experts_per_tok}) cannot exceed num_experts ({self.num_experts})"
            )
        self.weight_bits = _finite_pos(self.weight_bits, "weight_bits")
        self.kv_bits = _finite_pos(self.kv_bits, "kv_bits")
        self.dequant_overhead_factor = _finite_pos(
            self.dequant_overhead_factor, "dequant_overhead_factor"
        )

    @property
    def is_moe(self) -> bool:
        return (
            self.num_experts > 1
            and self.experts_per_tok < self.num_experts
            and self.active_params_b < self.total_params_b
        )

    def expected_unique_experts(self, n_tokens: int) -> float:
        """Expected number of distinct routed experts activated across ``n_tokens`` tokens.

        Assumes each token independently routes to ``k = experts_per_tok`` distinct experts
        out of ``E = num_experts``: ``E[U(N)] = E * (1 - (1 - k / E)^N)``.
        """
        if not self.is_moe:
            return float(self.num_experts)
        n = max(1, int(n_tokens))
        e = float(self.num_experts)
        k = float(self.experts_per_tok)
        p_not_picked = max(0.0, 1.0 - k / e)
        return e * (1.0 - (p_not_picked ** n))

    def effective_params_b(self, n_tokens: int) -> float:
        """Expected parameter count (billions) whose weights are read in a step of ``n_tokens``.

        - Dense models: always ``total_params_b``.
        - MoE models: equals ``active_params_b`` at ``n_tokens == 1`` and converges
          probabilistically to ``total_params_b`` as ``n_tokens`` grows.
        """
        if not self.is_moe:
            return self.total_params_b
        e = float(self.num_experts)
        k = float(self.experts_per_tok)
        u_n = self.expected_unique_experts(n_tokens)
        frac_extra = (u_n - k) / (e - k)
        return self.active_params_b + frac_extra * (self.total_params_b - self.active_params_b)

    def kv_bytes_per_token(self) -> float:
        """Total KV cache bytes per token across all layers (K + V)."""
        return 2.0 * self.num_layers * self.kv_heads * self.head_dim * (self.kv_bits / 8.0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelSpec":
        total = data.get("total_params_b", data.get("params_b"))
        if total is None:
            raise ValueError("ModelSpec requires 'total_params_b' (or 'params_b').")
        total_f = float(total)
        active = data.get("active_params_b")
        active_f = total_f if active is None else float(active)
        wb_raw = data.get("weight_bits", data.get("precision"))
        weight_bits = _parse_bits(wb_raw, 16.0)
        kv_bits = _parse_bits(data.get("kv_bits"), 16.0)
        return cls(
            name=str(data.get("name", "custom-model")),
            total_params_b=total_f,
            active_params_b=active_f,
            num_layers=int(data["num_layers"]),
            hidden_dim=int(data["hidden_dim"]),
            kv_heads=int(data["kv_heads"]),
            head_dim=int(data["head_dim"]),
            num_experts=int(data.get("num_experts", 1)),
            experts_per_tok=int(data.get("experts_per_tok", 1)),
            weight_bits=weight_bits,
            kv_bits=kv_bits,
            dequant_overhead_factor=float(data.get("dequant_overhead_factor", 1.0)),
        )


@dataclass
class WorkloadSpec:
    """Inference workload parameters for a single operating point."""

    concurrency: int
    prompt_len: int
    gen_len: int = 256
    prefix_cache_hit_ratio: float = 0.0
    overlap_mode: OverlapMode = "compute_mem"

    def __post_init__(self) -> None:
        self.concurrency = int(self.concurrency)
        self.prompt_len = int(self.prompt_len)
        self.gen_len = int(self.gen_len)
        if self.concurrency < 1:
            raise ValueError(f"concurrency must be >= 1 (got {self.concurrency})")
        if self.prompt_len < 1:
            raise ValueError(f"prompt_len must be >= 1 (got {self.prompt_len})")
        if self.gen_len < 1:
            raise ValueError(f"gen_len must be >= 1 (got {self.gen_len})")
        self.prefix_cache_hit_ratio = float(self.prefix_cache_hit_ratio)
        if not math.isfinite(self.prefix_cache_hit_ratio) or not (0.0 <= self.prefix_cache_hit_ratio <= 1.0):
            raise ValueError(
                f"prefix_cache_hit_ratio must be in [0, 1] (got {self.prefix_cache_hit_ratio})"
            )
        if self.overlap_mode not in ("serial", "compute_mem", "full_overlap"):
            raise ValueError(f"Invalid overlap_mode: {self.overlap_mode!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkloadSpec":
        return cls(
            concurrency=int(data["concurrency"]),
            prompt_len=int(data["prompt_len"]),
            gen_len=int(data.get("gen_len", 256)),
            prefix_cache_hit_ratio=float(data.get("prefix_cache_hit_ratio", 0.0)),
            overlap_mode=data.get("overlap_mode", "compute_mem"),
        )


@dataclass
class CalibrationFactors:
    """Empirical efficiency and overhead factors with full traceability metadata."""

    bw_eff: float = 0.78
    compute_eff: float = 0.55
    comm_eff: float = 0.70
    fixed_step_overhead_us: float = 0.0
    calibrated_at: str | None = None
    source_commit: str | None = None
    machine: str | None = None
    n_observations: int = 0
    mape_pct: float | None = None

    def __post_init__(self) -> None:
        for nm in ("bw_eff", "compute_eff", "comm_eff"):
            v = float(getattr(self, nm))
            if not math.isfinite(v) or not (0.0 < v <= EFF_MAX):
                raise ValueError(f"{nm} must be in (0, {EFF_MAX}] (got {v!r})")
            setattr(self, nm, v)
        self.fixed_step_overhead_us = _finite_nonneg(
            self.fixed_step_overhead_us, "fixed_step_overhead_us"
        )
        self.n_observations = int(self.n_observations)
        if self.n_observations < 0:
            raise ValueError(f"n_observations must be >= 0 (got {self.n_observations})")
        if self.mape_pct is not None:
            self.mape_pct = _finite_nonneg(self.mape_pct, "mape_pct")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CalibrationFactors":
        return cls(
            bw_eff=float(data.get("bw_eff", 0.78)),
            compute_eff=float(data.get("compute_eff", 0.55)),
            comm_eff=float(data.get("comm_eff", 0.70)),
            fixed_step_overhead_us=float(data.get("fixed_step_overhead_us", 0.0)),
            calibrated_at=data.get("calibrated_at"),
            source_commit=data.get("source_commit"),
            machine=data.get("machine"),
            n_observations=int(data.get("n_observations", 0)),
            mape_pct=float(data["mape_pct"]) if data.get("mape_pct") is not None else None,
        )


# ---------------------------------------------------------------------------
# Spec loaders / savers
# ---------------------------------------------------------------------------

def load_hardware(spec: str | Path) -> HardwareSpec:
    """Resolve a built-in hardware preset name or load a YAML/JSON HardwareSpec file."""
    key = str(spec).strip().lower()
    if key in HARDWARE_PRESETS:
        return replace(HARDWARE_PRESETS[key])
    p = Path(spec).expanduser()
    if not p.is_file():
        presets = ", ".join(sorted(HARDWARE_PRESETS))
        raise FileNotFoundError(
            f"Unknown hardware preset or missing file: {spec!r} (presets: {presets})"
        )
    raw = _load_structured(p)
    if not isinstance(raw, dict):
        raise ValueError(f"Hardware file {p} must contain a mapping.")
    if "hardware" in raw and isinstance(raw["hardware"], dict):
        raw = raw["hardware"]
    return HardwareSpec.from_dict(raw)


def load_model(path: str | Path, model_name: str | None = None) -> ModelSpec:
    """Load a ModelSpec from a YAML/JSON file (flat spec or registry mapping)."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Model file not found: {p}")
    raw = _load_structured(p)
    if not isinstance(raw, dict):
        raise ValueError(f"Model file {p} must contain a mapping.")
    if "model" in raw and isinstance(raw["model"], dict):
        raw = raw["model"]
    elif "models" in raw and isinstance(raw["models"], dict):
        models = raw["models"]
        if model_name is not None:
            if model_name not in models:
                raise KeyError(f"Model {model_name!r} not found in {p} (available: {list(models)})")
            entry = dict(models[model_name])
            entry.setdefault("name", model_name)
            raw = entry
        elif len(models) == 1:
            only_name, only_val = next(iter(models.items()))
            entry = dict(only_val)
            entry.setdefault("name", only_name)
            raw = entry
        else:
            raise ValueError(
                f"{p} defines multiple models ({list(models)}); pass a single-model file or model_name."
            )
    return ModelSpec.from_dict(raw)


def load_calibration(path: str | Path) -> CalibrationFactors:
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Calibration file not found: {p}")
    raw = _load_structured(p)
    if not isinstance(raw, dict):
        raise ValueError(f"Calibration file {p} must contain a mapping.")
    if "calibration" in raw and isinstance(raw["calibration"], dict):
        raw = raw["calibration"]
    return CalibrationFactors.from_dict(raw)


def save_calibration(cal: CalibrationFactors, path: str | Path) -> Path:
    p = Path(path).expanduser()
    _dump_structured(cal.to_dict(), p)
    return p


def check_calibration_freshness(
    cal: CalibrationFactors,
    *,
    current_commit: str | None = None,
) -> list[str]:
    """Return staleness warnings if a loaded calibration targets a different git commit."""
    warnings: list[str] = []
    if cal.source_commit and current_commit and cal.source_commit != current_commit:
        warnings.append(
            f"Stale calibration: calibrated on commit '{cal.source_commit}' "
            f"(current commit is '{current_commit}'). Re-run `infer-gpu calibrate` after code/kernel changes."
        )
    return warnings


# ---------------------------------------------------------------------------
# Analytical point prediction
# ---------------------------------------------------------------------------

@dataclass
class Prediction:
    """Analytical prediction for one (hardware, model, workload, calibration) point."""

    weights_ms: float
    kv_read_ms: float
    compute_ms: float
    comm_ms: float
    overhead_ms: float
    tpot_ms: float
    tpot_ms_low: float
    tpot_ms_high: float
    interactivity_tok_s: float
    ttft_ms: float
    throughput_tok_s_per_gpu: float
    kv_vram_gb: float
    total_vram_gb: float
    fits_vram: bool
    bottleneck: BottleneckKind
    effective_params_b: float
    overlap_mode: OverlapMode

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _combine_critical_path(
    mem_ms: float,
    compute_ms: float,
    comm_ms: float,
    overhead_ms: float,
    overlap_mode: OverlapMode,
) -> float:
    if overlap_mode == "serial":
        return mem_ms + compute_ms + comm_ms + overhead_ms
    if overlap_mode == "compute_mem":
        return max(mem_ms, compute_ms) + comm_ms + overhead_ms
    if overlap_mode == "full_overlap":
        return max(mem_ms, compute_ms, comm_ms) + overhead_ms
    raise ValueError(f"Unsupported overlap_mode: {overlap_mode!r}")


def _allreduce_ms(
    n_tokens: int,
    model: ModelSpec,
    hw: HardwareSpec,
    cal: CalibrationFactors,
) -> float:
    tp = hw.tp_size
    if tp <= 1:
        return 0.0
    if hw.interconnect_bw_gbs <= 0.0:
        raise ValueError(
            f"tp_size={tp} on {hw.name!r} requires interconnect_bw_gbs > 0."
        )
    # 2 AllReduces per transformer layer (post-attention & post-FFN/MoE).
    # Activations communicated in FP16/BF16 (2 bytes/element).
    payload_bytes = float(n_tokens) * model.hidden_dim * 2.0
    ring_bytes_per_gpu = 2.0 * ((tp - 1.0) / tp) * payload_bytes
    eff_comm_bw_gbs = hw.interconnect_bw_gbs * cal.comm_eff
    per_ar_ms = (hw.interconnect_lat_us / 1000.0) + (ring_bytes_per_gpu / (eff_comm_bw_gbs * 1e6))
    return 2.0 * model.num_layers * per_ar_ms


def predict_point(
    hw: HardwareSpec,
    model: ModelSpec,
    workload: WorkloadSpec,
    cal: CalibrationFactors | None = None,
) -> Prediction:
    """Predict decode TPOT, TTFT, throughput/GPU, VRAM footprint, and bottleneck."""
    cal = cal if cal is not None else CalibrationFactors()
    tp = hw.tp_size
    n = workload.concurrency
    l_in = workload.prompt_len
    l_out = workload.gen_len
    h_hit = workload.prefix_cache_hit_ratio

    # --- 1. Memory footprint per GPU (decimal GB, consistent with analysis.py) ---
    kv_tp_div = float(min(tp, max(1, model.kv_heads)))
    weights_total_bytes = model.total_params_b * 1e9 * (model.weight_bits / 8.0)
    weights_gpu_gb = (weights_total_bytes / tp) / 1e9

    kv_tok_bytes = model.kv_bytes_per_token()
    kv_max_bytes_gpu = (n * (l_in + l_out) * kv_tok_bytes) / kv_tp_div
    kv_vram_gb = kv_max_bytes_gpu / 1e9

    # Chunked-prefill activation buffer + framework CUDA context overhead
    act_gpu_gb = (n * min(l_in, 2048) * model.hidden_dim * 4.0) / (tp * 1e9)
    runtime_gb = min(1.5, 0.12 * hw.vram_gb)
    total_vram_gb = weights_gpu_gb + kv_vram_gb + act_gpu_gb + runtime_gb
    fits_vram = total_vram_gb <= hw.usable_vram_gb

    # --- 2. Decode step components ---
    eff_bw_gbs = hw.effective_bw_gbs * cal.bw_eff
    eff_tflops = hw.peak_tflops * cal.compute_eff
    l_avg = l_in + 0.5 * l_out

    eff_params_b = model.effective_params_b(n)
    step_weights_gb_gpu = (eff_params_b * (model.weight_bits / 8.0)) / tp
    weights_ms = (step_weights_gb_gpu / eff_bw_gbs) * 1000.0 * model.dequant_overhead_factor

    step_kv_gb_gpu = (n * l_avg * kv_tok_bytes) / (kv_tp_div * 1e9)
    kv_read_ms = (step_kv_gb_gpu / eff_bw_gbs) * 1000.0
    mem_ms = weights_ms + kv_read_ms

    # Decode FLOPs: GEMM scales with active_params_b per token; attention scales with l_avg.
    gemm_flops = 2.0 * n * model.active_params_b * 1e9
    attn_flops = 4.0 * n * model.num_layers * model.hidden_dim * l_avg
    compute_ms = ((gemm_flops + attn_flops) / tp) / (eff_tflops * 1e9)

    comm_ms = _allreduce_ms(n, model, hw, cal)
    overhead_ms = (hw.kernel_launch_overhead_us + cal.fixed_step_overhead_us) / 1000.0

    tpot_ms = _combine_critical_path(mem_ms, compute_ms, comm_ms, overhead_ms, workload.overlap_mode)

    # --- 3. Prefill / TTFT ---
    l_eff = max(1.0, l_in * (1.0 - h_hit))
    pp_eff_params_b = model.effective_params_b(max(1, int(round(l_eff))))
    pp_weights_ms = (
        ((pp_eff_params_b * (model.weight_bits / 8.0)) / tp)
        / eff_bw_gbs
        * 1000.0
        * model.dequant_overhead_factor
    )
    # Write new tokens' KV + read cached prefix tokens' KV
    pp_kv_bytes_gpu = (l_eff + l_in * h_hit) * kv_tok_bytes / kv_tp_div
    pp_kv_ms = (pp_kv_bytes_gpu / 1e9) / eff_bw_gbs * 1000.0
    pp_mem_ms = pp_weights_ms + pp_kv_ms

    pp_gemm_flops = 2.0 * l_eff * model.active_params_b * 1e9
    # Causal attention: l_eff new tokens attend on average to l_in * (1 + h_hit) / 2 tokens
    pp_attn_flops = 2.0 * model.num_layers * model.hidden_dim * l_eff * l_in * (1.0 + h_hit)
    pp_compute_ms = ((pp_gemm_flops + pp_attn_flops) / tp) / (eff_tflops * 1e9)
    pp_comm_ms = _allreduce_ms(max(1, int(round(l_eff))), model, hw, cal)
    ttft_ms = _combine_critical_path(
        pp_mem_ms, pp_compute_ms, pp_comm_ms, overhead_ms, workload.overlap_mode
    )

    # --- 4. Derived rates (closed-loop steady-state throughput per GPU) ---
    interactivity_tok_s = 1000.0 / tpot_ms
    # Cycle time for N concurrent requests (prefill serialized on GPU + batched decode):
    # Matches the closed-loop formula: out_tok_s = 1 / (ttft_s / gen_len + tpot_s / N).
    cycle_s = (n * (ttft_ms / 1000.0)) + (l_out * (tpot_ms / 1000.0))
    system_out_tok_s = (n * l_out) / cycle_s
    throughput_tok_s_per_gpu = system_out_tok_s / tp

    # --- 5. Bottleneck classification ---
    if not fits_vram:
        bottleneck: BottleneckKind = "oom"
    else:
        components: dict[BottleneckKind, float] = {
            "memory_bw": mem_ms,
            "compute": compute_ms,
            "comm_tp": comm_ms,
            "launch_overhead": overhead_ms,
        }
        bottleneck = max(components, key=lambda k: components[k])

    # --- 6. Uncertainty band ---
    if cal.mape_pct is not None and cal.n_observations >= 3:
        rel_unc = max(0.05, min(0.40, 1.5 * (cal.mape_pct / 100.0)))
    else:
        rel_unc = 0.20 + (0.05 if tp > 1 else 0.0) + (0.05 if model.is_moe else 0.0)
    tpot_ms_low = max(1e-6, tpot_ms * (1.0 - rel_unc))
    tpot_ms_high = tpot_ms * (1.0 + rel_unc)

    return Prediction(
        weights_ms=weights_ms,
        kv_read_ms=kv_read_ms,
        compute_ms=compute_ms,
        comm_ms=comm_ms,
        overhead_ms=overhead_ms,
        tpot_ms=tpot_ms,
        tpot_ms_low=tpot_ms_low,
        tpot_ms_high=tpot_ms_high,
        interactivity_tok_s=interactivity_tok_s,
        ttft_ms=ttft_ms,
        throughput_tok_s_per_gpu=throughput_tok_s_per_gpu,
        kv_vram_gb=kv_vram_gb,
        total_vram_gb=total_vram_gb,
        fits_vram=fits_vram,
        bottleneck=bottleneck,
        effective_params_b=eff_params_b,
        overlap_mode=workload.overlap_mode,
    )


# ---------------------------------------------------------------------------
# Pareto frontier sweep with WeaveLayer asymmetric classification
# ---------------------------------------------------------------------------

@dataclass
class SweepGrid:
    """Parameter grid for ``sweep_frontier``."""

    weight_bits: Sequence[float] = (16.0,)
    concurrency: Sequence[int] = (1, 4, 8, 16)
    tp_size: Sequence[int] = (1,)
    prompt_len: int = 4096
    gen_len: int = 256
    prefix_cache_hit_ratio: float = 0.0
    overlap_mode: OverlapMode = "compute_mem"


@dataclass
class CandidatePoint:
    """One feasible configuration evaluated on the Pareto frontier."""

    weight_bits: float
    concurrency: int
    tp_size: int
    prediction: Prediction
    status: FrontierStatus
    distance_to_front_pct: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "weight_bits": self.weight_bits,
            "concurrency": self.concurrency,
            "tp_size": self.tp_size,
            "status": self.status,
            "distance_to_front_pct": self.distance_to_front_pct,
            "prediction": self.prediction.to_dict(),
        }


def _dominates(a: Prediction, b: Prediction) -> bool:
    """True iff ``a`` strictly dominates ``b`` on (interactivity_tok_s, throughput_tok_s_per_gpu)."""
    return (
        a.interactivity_tok_s >= b.interactivity_tok_s
        and a.throughput_tok_s_per_gpu >= b.throughput_tok_s_per_gpu
        and (
            a.interactivity_tok_s > b.interactivity_tok_s
            or a.throughput_tok_s_per_gpu > b.throughput_tok_s_per_gpu
        )
    )


def sweep_frontier(
    hw: HardwareSpec,
    model: ModelSpec,
    grid: SweepGrid | dict[str, Any],
    cal: CalibrationFactors | None = None,
    *,
    slack_pct: float = 15.0,
) -> list[CandidatePoint]:
    """Sweep ``(weight_bits, concurrency, tp_size)``, filter OOM, and classify Pareto frontier.

    Asymmetric decision rule (WeaveLayer):
    - ``PARETO_CORE``: non-dominated feasible point on the 2D frontier
      ``(interactivity_tok_s, throughput_tok_s_per_gpu)``.
    - ``EXPLORE_BORDERLINE``: dominated by <= ``slack_pct`` % (keep for empirical probing).
    - ``DOMINATED``: strictly dominated beyond ``slack_pct`` %.
    """
    slack_pct = _finite_nonneg(slack_pct, "slack_pct")
    if isinstance(grid, dict):
        g = SweepGrid(
            weight_bits=tuple(float(b) for b in grid.get("weight_bits", (model.weight_bits,))),
            concurrency=tuple(int(n) for n in grid.get("concurrency", (1, 4, 8, 16))),
            tp_size=tuple(int(t) for t in grid.get("tp_size", (hw.tp_size,))),
            prompt_len=int(grid.get("prompt_len", 4096)),
            gen_len=int(grid.get("gen_len", 256)),
            prefix_cache_hit_ratio=float(grid.get("prefix_cache_hit_ratio", 0.0)),
            overlap_mode=grid.get("overlap_mode", "compute_mem"),
        )
    else:
        g = grid

    cal = cal if cal is not None else CalibrationFactors()
    feasible: list[tuple[float, int, int, Prediction]] = []

    for wb in g.weight_bits:
        m_i = replace(model, weight_bits=float(wb))
        for tp in g.tp_size:
            hw_i = replace(hw, tp_size=int(tp))
            for n in g.concurrency:
                w_i = WorkloadSpec(
                    concurrency=int(n),
                    prompt_len=g.prompt_len,
                    gen_len=g.gen_len,
                    prefix_cache_hit_ratio=g.prefix_cache_hit_ratio,
                    overlap_mode=g.overlap_mode,
                )
                pred = predict_point(hw_i, m_i, w_i, cal)
                if pred.fits_vram:
                    feasible.append((float(wb), int(n), int(tp), pred))

    if not feasible:
        return []

    # 1. Identify PARETO_CORE
    core_indices: set[int] = set()
    for i, (_, _, _, pi) in enumerate(feasible):
        if not any(_dominates(pj, pi) for j, (_, _, _, pj) in enumerate(feasible) if j != i):
            core_indices.add(i)

    # 2. Compute exact distance to Pareto front for dominated points:
    #    minimum multiplicative improvement eps such that (x*(1+eps), y*(1+eps)) is not dominated.
    candidates: list[CandidatePoint] = []
    for i, (wb, n, tp, pi) in enumerate(feasible):
        if i in core_indices:
            candidates.append(
                CandidatePoint(
                    weight_bits=wb,
                    concurrency=n,
                    tp_size=tp,
                    prediction=pi,
                    status="PARETO_CORE",
                    distance_to_front_pct=0.0,
                )
            )
            continue

        max_dom_ratio = 1.0
        for j in core_indices:
            pj = feasible[j][3]
            if _dominates(pj, pi):
                rx = pj.interactivity_tok_s / pi.interactivity_tok_s
                ry = pj.throughput_tok_s_per_gpu / pi.throughput_tok_s_per_gpu
                # Dominator pj ceases to dominate once (1 + eps) > min(rx, ry)
                dom_margin = min(rx, ry)
                if dom_margin > max_dom_ratio:
                    max_dom_ratio = dom_margin

        dist_pct = max(0.0, (max_dom_ratio - 1.0) * 100.0)
        status: FrontierStatus = "EXPLORE_BORDERLINE" if dist_pct <= slack_pct + 1e-9 else "DOMINATED"
        candidates.append(
            CandidatePoint(
                weight_bits=wb,
                concurrency=n,
                tp_size=tp,
                prediction=pi,
                status=status,
                distance_to_front_pct=dist_pct,
            )
        )

    # Sort neatly by throughput descending, then interactivity descending
    candidates.sort(
        key=lambda c: (
            {"PARETO_CORE": 0, "EXPLORE_BORDERLINE": 1, "DOMINATED": 2}[c.status],
            -c.prediction.throughput_tok_s_per_gpu,
            -c.prediction.interactivity_tok_s,
        )
    )
    return candidates


# ---------------------------------------------------------------------------
# Empirical calibration & residual diagnostics
# ---------------------------------------------------------------------------

@dataclass
class Observation:
    """One empirical benchmark observation used for model calibration."""

    concurrency: int
    weight_bits: float
    tp_size: int
    measured_tpot_ms: float
    measured_ttft_ms: float | None = None
    prompt_len: int = 4096
    gen_len: int = 256
    prefix_cache_hit_ratio: float = 0.0
    run_order: int | None = None
    overlap_mode: OverlapMode = "compute_mem"

    def __post_init__(self) -> None:
        self.concurrency = int(self.concurrency)
        if self.concurrency < 1:
            raise ValueError(f"Observation concurrency must be >= 1 (got {self.concurrency})")
        self.weight_bits = _finite_pos(self.weight_bits, "weight_bits")
        self.tp_size = int(self.tp_size)
        if self.tp_size < 1:
            raise ValueError(f"Observation tp_size must be >= 1 (got {self.tp_size})")
        self.measured_tpot_ms = _finite_pos(self.measured_tpot_ms, "measured_tpot_ms")
        if self.measured_ttft_ms is not None:
            self.measured_ttft_ms = _finite_pos(self.measured_ttft_ms, "measured_ttft_ms")
        self.prompt_len = int(self.prompt_len)
        self.gen_len = int(self.gen_len)
        if self.prompt_len < 1 or self.gen_len < 1:
            raise ValueError("Observation prompt_len and gen_len must be >= 1.")
        self.prefix_cache_hit_ratio = float(self.prefix_cache_hit_ratio)
        if not (0.0 <= self.prefix_cache_hit_ratio <= 1.0):
            raise ValueError(f"prefix_cache_hit_ratio must be in [0, 1] (got {self.prefix_cache_hit_ratio})")
        if self.run_order is not None:
            self.run_order = int(self.run_order)
        if self.overlap_mode not in ("serial", "compute_mem", "full_overlap"):
            raise ValueError(f"Invalid overlap_mode: {self.overlap_mode!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ResidualPoint:
    """Prediction residual for a single observation with bottleneck diagnosis."""

    index: int
    concurrency: int
    weight_bits: float
    tp_size: int
    measured_tpot_ms: float
    predicted_tpot_ms: float
    rel_error_pct: float
    bottleneck: BottleneckKind
    run_order: int | None = None
    hypothesis: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CalibrationReport:
    """Outcome and diagnostics of ``calibrate_from_observations``."""

    n_observations: int
    mape_before_pct: float
    mape_after_pct: float
    residuals: list[ResidualPoint] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    drift_spearman_rho: float | None = None
    initial_factors: dict[str, Any] = field(default_factory=dict)
    calibrated_factors: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_observations": self.n_observations,
            "mape_before_pct": self.mape_before_pct,
            "mape_after_pct": self.mape_after_pct,
            "drift_spearman_rho": self.drift_spearman_rho,
            "warnings": list(self.warnings),
            "initial_factors": self.initial_factors,
            "calibrated_factors": self.calibrated_factors,
            "residuals": [r.to_dict() for r in self.residuals],
        }


def _opt_float(row: dict[str, Any], keys: Sequence[str]) -> float | None:
    for k in keys:
        v = row.get(k)
        if v is None or v == "":
            continue
        return float(v)
    return None


def _opt_int(row: dict[str, Any], keys: Sequence[str]) -> int | None:
    v = _opt_float(row, keys)
    return int(round(v)) if v is not None else None


def _parse_observation_row(
    row: dict[str, Any],
    *,
    default_weight_bits: float,
    default_tp_size: int,
    default_prompt_len: int,
    default_gen_len: int,
    default_overlap_mode: OverlapMode,
) -> Observation:
    conc = _opt_int(row, ("concurrency", "batch", "n"))
    if conc is None:
        raise ValueError(f"Observation missing 'concurrency': {row!r}")

    wb_raw = row.get("weight_bits")
    if wb_raw is None or wb_raw == "":
        wb_raw = row.get("precision")
    weight_bits = _parse_bits(wb_raw, default_weight_bits)

    tp = _opt_int(row, ("tp_size", "tp", "gpus_traced", "gpus"))
    tp_size = default_tp_size if tp is None else tp

    tpot = _opt_float(row, ("measured_tpot_ms", "tpot_ms_p50", "tpot_ms", "itl_ms_p50"))
    if tpot is None:
        raise ValueError(f"Observation missing 'measured_tpot_ms' (or 'tpot_ms_p50'): {row!r}")

    ttft = _opt_float(row, ("measured_ttft_ms", "ttft_ms_p50", "ttft_ms"))
    prompt_len = _opt_int(row, ("prompt_len", "prompt_tokens", "mean_prompt_tokens", "ctx"))
    gen_len = _opt_int(row, ("gen_len", "output_tokens", "mean_output_tokens"))
    hit = _opt_float(row, ("prefix_cache_hit_ratio",))
    run_order = _opt_int(row, ("run_order", "order", "repeat_index"))
    overlap = row.get("overlap_mode") or default_overlap_mode

    return Observation(
        concurrency=conc,
        weight_bits=weight_bits,
        tp_size=tp_size,
        measured_tpot_ms=tpot,
        measured_ttft_ms=ttft,
        prompt_len=default_prompt_len if prompt_len is None else prompt_len,
        gen_len=default_gen_len if gen_len is None else gen_len,
        prefix_cache_hit_ratio=0.0 if hit is None else hit,
        run_order=run_order,
        overlap_mode=overlap,
    )


def load_observations(
    source: Sequence[Observation | dict[str, Any]] | str | Path,
    *,
    default_weight_bits: float = 16.0,
    default_tp_size: int = 1,
    default_prompt_len: int = 4096,
    default_gen_len: int = 256,
    default_overlap_mode: OverlapMode = "compute_mem",
) -> list[Observation]:
    """Load observations from an in-memory sequence, JSON file, or CSV file.

    Accepts both simple tables (``concurrency, weight_bits, tp_size, measured_tpot_ms, ...``)
    and ``infer-gpu`` exports (``tpot_ms_p50``, ``ttft_ms_p50``, ``precision``, ``gpus_traced``).
    """
    rows: list[Any]
    if isinstance(source, (str, Path)):
        p = Path(source).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Observations file not found: {p}")
        if p.suffix.lower() == ".csv":
            with p.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
        else:
            raw = _load_structured(p)
            if isinstance(raw, list):
                rows = raw
            elif isinstance(raw, dict):
                for key in ("observations", "runs", "rows", "levels"):
                    if isinstance(raw.get(key), list):
                        rows = raw[key]
                        break
                else:
                    # Single infer-gpu summary / analysis dict
                    rows = [raw]
            else:
                raise ValueError(f"Unsupported observations structure in {p}")
    else:
        rows = list(source)

    if not rows:
        raise ValueError("No observations provided for calibration.")

    out: list[Observation] = []
    for idx, item in enumerate(rows):
        if isinstance(item, Observation):
            out.append(item)
        elif isinstance(item, dict):
            try:
                out.append(
                    _parse_observation_row(
                        item,
                        default_weight_bits=default_weight_bits,
                        default_tp_size=default_tp_size,
                        default_prompt_len=default_prompt_len,
                        default_gen_len=default_gen_len,
                        default_overlap_mode=default_overlap_mode,
                    )
                )
            except ValueError as exc:
                raise ValueError(f"Invalid observation at row {idx}: {exc}") from exc
        else:
            raise TypeError(f"Observation at index {idx} must be Observation or dict (got {type(item).__name__})")
    return out


def _spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None

    def _ranks(vals: Sequence[float]) -> list[float]:
        indexed = sorted(enumerate(vals), key=lambda t: t[1])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
                j += 1
            avg_rank = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[indexed[k][0]] = avg_rank
            i = j + 1
        return ranks

    rx = _ranks(xs)
    ry = _ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0.0 or dy == 0.0:
        return None
    return num / (dx * dy)


def _residual_hypothesis(
    obs: Observation,
    pred: Prediction,
    model: ModelSpec,
    rel_err_pct: float,
) -> str:
    if abs(rel_err_pct) <= 10.0:
        return "Within calibrated tolerance."
    if rel_err_pct > 0.0:
        # Measured slower than predicted (model too optimistic)
        if obs.tp_size > 1:
            return (
                "Measured TPOT slower than predicted at TP>1: possible unmodeled NCCL/RDMA "
                "synchronization, network congestion, or host dispatch latency."
            )
        if obs.concurrency == 1:
            return (
                "Measured TPOT slower than predicted at N=1: possible host/kernel launch overhead, "
                "Python scheduling gaps, or memory downclocking / P-state dips."
            )
        if model.is_moe:
            return (
                "Measured TPOT slower than predicted on MoE: possible expert routing skew "
                "(load imbalance) or unfused MoE dispatch/gather overhead."
            )
        if obs.weight_bits < 16.0:
            return (
                "Measured TPOT slower than predicted on quantized weights: possible dequantization "
                "or low-occupancy kernel bottleneck (check dequant_overhead_factor / ncu)."
            )
        return (
            "Measured TPOT slower than predicted: possible KV-cache/attention kernel overhead, "
            "power-cap throttling, or thermal downclocking."
        )
    return (
        "Measured TPOT faster than predicted: possible L2/SLC cache residency, stronger compute/mem "
        "overlap, or higher effective bandwidth than modeled."
    )


def _eval_observations(
    obs_list: list[Observation],
    hw: HardwareSpec,
    model: ModelSpec,
    cal: CalibrationFactors,
) -> tuple[float, float, list[Prediction]]:
    """Return (loss, tpot_mape_pct, predictions)."""
    tpot_errs: list[float] = []
    ttft_errs: list[float] = []
    preds: list[Prediction] = []
    for o in obs_list:
        hw_i = replace(hw, tp_size=o.tp_size)
        m_i = replace(model, weight_bits=o.weight_bits)
        w_i = WorkloadSpec(
            concurrency=o.concurrency,
            prompt_len=o.prompt_len,
            gen_len=o.gen_len,
            prefix_cache_hit_ratio=o.prefix_cache_hit_ratio,
            overlap_mode=o.overlap_mode,
        )
        p = predict_point(hw_i, m_i, w_i, cal)
        preds.append(p)
        tpot_errs.append(abs(p.tpot_ms - o.measured_tpot_ms) / o.measured_tpot_ms)
        if o.measured_ttft_ms is not None:
            ttft_errs.append(abs(p.ttft_ms - o.measured_ttft_ms) / o.measured_ttft_ms)

    tpot_mape = (sum(tpot_errs) / len(tpot_errs)) * 100.0
    loss = tpot_mape
    if ttft_errs:
        loss += 0.25 * (sum(ttft_errs) / len(ttft_errs)) * 100.0
    return loss, tpot_mape, preds


def calibrate_from_observations(
    observations: Sequence[Observation | dict[str, Any]] | str | Path,
    hw: HardwareSpec,
    model: ModelSpec,
    init_cal: CalibrationFactors | None = None,
    *,
    current_commit: str | None = None,
    machine: str | None = None,
    default_prompt_len: int = 4096,
    default_gen_len: int = 256,
    default_overlap_mode: OverlapMode = "compute_mem",
) -> tuple[CalibrationFactors, CalibrationReport]:
    """Recalibrate ``CalibrationFactors`` from empirical observations within physical bounds.

    Rejects empty or non-positive observations (anti-vacuous fit), fits active factors via
    bounded coarse-to-fine coordinate search (zero external dependencies), reports top residuals
    with missing-bottleneck hypotheses, and warns on monotonic ``run_order`` drift or stale
    ``source_commit``.
    """
    init = replace(init_cal) if init_cal is not None else CalibrationFactors()
    obs_list = load_observations(
        observations,
        default_weight_bits=model.weight_bits,
        default_tp_size=hw.tp_size,
        default_prompt_len=default_prompt_len,
        default_gen_len=default_gen_len,
        default_overlap_mode=default_overlap_mode,
    )

    warnings: list[str] = []
    warnings.extend(check_calibration_freshness(init, current_commit=current_commit))

    init_loss, mape_before, init_preds = _eval_observations(obs_list, hw, model, init)

    # Determine which parameters are identifiable from this observation set
    fit_comm = any(o.tp_size > 1 for o in obs_list)
    fit_compute = any(o.measured_ttft_ms is not None for o in obs_list) or any(
        p.compute_ms >= 0.4 * (p.weights_ms + p.kv_read_ms) for p in init_preds
    )
    fit_overhead = len(obs_list) >= 2

    def _clamp(bw: float, comp: float, comm: float, ovh: float) -> tuple[float, float, float, float]:
        return (
            min(EFF_MAX, max(EFF_MIN, bw)),
            min(EFF_MAX, max(EFF_MIN, comp)),
            min(EFF_MAX, max(EFF_MIN, comm)),
            min(OVERHEAD_MAX_US, max(0.0, ovh)),
        )

    def _make_cal(vec: tuple[float, float, float, float]) -> CalibrationFactors:
        return CalibrationFactors(
            bw_eff=vec[0],
            compute_eff=vec[1],
            comm_eff=vec[2],
            fixed_step_overhead_us=vec[3],
        )

    def _objective(vec: tuple[float, float, float, float]) -> float:
        loss, _, _ = _eval_observations(obs_list, hw, model, _make_cal(vec))
        # Tiny tie-breaker keeping weakly-identified parameters near init
        reg = 1e-4 * (
            (vec[0] - init.bw_eff) ** 2
            + (vec[1] - init.compute_eff) ** 2
            + (vec[2] - init.comm_eff) ** 2
            + ((vec[3] - init.fixed_step_overhead_us) / 10_000.0) ** 2
        )
        return loss + reg

    best_vec = (init.bw_eff, init.compute_eff, init.comm_eff, init.fixed_step_overhead_us)
    best_obj = _objective(best_vec)

    # Analytical ratio seed for bw_eff
    bw_ratios = [
        init.bw_eff * (p.tpot_ms / o.measured_tpot_ms)
        for p, o in zip(init_preds, obs_list)
        if o.measured_tpot_ms > 0
    ]
    if bw_ratios:
        bw_ratios.sort()
        med_bw = bw_ratios[len(bw_ratios) // 2]
        cand = _clamp(med_bw, init.compute_eff, init.comm_eff, 0.0)
        obj = _objective(cand)
        if obj < best_obj:
            best_vec, best_obj = cand, obj

    # Coarse grid exploration over active parameters
    bw_grid = (0.20, 0.40, 0.60, 0.80, 0.98)
    comp_grid = (0.25, 0.55, 0.85) if fit_compute else (init.compute_eff,)
    comm_grid = (0.30, 0.60, 0.90) if fit_comm else (init.comm_eff,)
    ovh_grid = (0.0, 300.0, 1500.0, 5000.0) if fit_overhead else (init.fixed_step_overhead_us,)

    for bw in bw_grid:
        for comp in comp_grid:
            for comm in comm_grid:
                for ovh in ovh_grid:
                    cand = _clamp(bw, comp, comm, ovh)
                    obj = _objective(cand)
                    if obj < best_obj:
                        best_vec, best_obj = cand, obj

    # Coordinate pattern refinement (Hooke-Jeeves style, deterministic)
    active_dims = [0]
    if fit_compute:
        active_dims.append(1)
    if fit_comm:
        active_dims.append(2)
    if fit_overhead:
        active_dims.append(3)

    steps = [0.15, 0.15, 0.15, 1000.0]
    for _ in range(90):
        improved = False
        start_vec = best_vec
        for d in active_dims:
            for sign in (-1.0, 1.0):
                trial = list(best_vec)
                trial[d] += sign * steps[d]
                cand = _clamp(trial[0], trial[1], trial[2], trial[3])
                obj = _objective(cand)
                if obj + 1e-9 < best_obj:
                    best_vec, best_obj = cand, obj
                    improved = True
        if improved:
            # Pattern extrapolation move along the improving direction
            ext = [best_vec[i] + (best_vec[i] - start_vec[i]) for i in range(4)]
            cand = _clamp(ext[0], ext[1], ext[2], ext[3])
            obj = _objective(cand)
            if obj + 1e-9 < best_obj:
                best_vec, best_obj = cand, obj
        else:
            for d in active_dims:
                steps[d] *= 0.5
            if all(steps[d] < (1e-4 if d < 3 else 0.5) for d in active_dims):
                break

    final_loss, mape_after, final_preds = _eval_observations(
        obs_list, hw, model, _make_cal(best_vec)
    )
    # Guard against tie-breaker ever raising raw loss above init
    if final_loss > init_loss + 1e-9:
        best_vec = (init.bw_eff, init.compute_eff, init.comm_eff, init.fixed_step_overhead_us)
        final_loss, mape_after, final_preds = init_loss, mape_before, init_preds

    calibrated = CalibrationFactors(
        bw_eff=round(best_vec[0], 6),
        compute_eff=round(best_vec[1], 6),
        comm_eff=round(best_vec[2], 6),
        fixed_step_overhead_us=round(best_vec[3], 3),
        calibrated_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        source_commit=current_commit if current_commit is not None else init.source_commit,
        machine=machine or hw.name,
        n_observations=len(obs_list),
        mape_pct=round(mape_after, 4),
    )

    # Residuals sorted by |rel_error_pct| descending
    residuals: list[ResidualPoint] = []
    ordered_pairs: list[tuple[int, float]] = []
    for idx, (o, p) in enumerate(zip(obs_list, final_preds)):
        rel_err_pct = ((o.measured_tpot_ms - p.tpot_ms) / p.tpot_ms) * 100.0
        if o.run_order is not None:
            ordered_pairs.append((o.run_order, rel_err_pct / 100.0))
        residuals.append(
            ResidualPoint(
                index=idx,
                concurrency=o.concurrency,
                weight_bits=o.weight_bits,
                tp_size=o.tp_size,
                measured_tpot_ms=o.measured_tpot_ms,
                predicted_tpot_ms=p.tpot_ms,
                rel_error_pct=rel_err_pct,
                bottleneck=p.bottleneck,
                run_order=o.run_order,
                hypothesis=_residual_hypothesis(o, p, model, rel_err_pct),
            )
        )
    residuals.sort(key=lambda r: abs(r.rel_error_pct), reverse=True)

    # Monotonic drift detection correlated with run_order (WeaveLayer rule #3)
    drift_rho: float | None = None
    if len(ordered_pairs) >= 4:
        ordered_pairs.sort(key=lambda t: t[0])
        xs = [float(t[0]) for t in ordered_pairs]
        ys = [t[1] for t in ordered_pairs]
        drift_rho = _spearman_rho(xs, ys)
        spread = max(ys) - min(ys)
        if drift_rho is not None and abs(drift_rho) >= 0.75 and spread >= 0.04:
            direction = "increasing (slowdown)" if drift_rho > 0 else "decreasing (speedup)"
            warnings.append(
                f"Monotonic residual drift correlated with run_order "
                f"(Spearman rho={drift_rho:+.2f}, residual span {spread * 100:.1f}%, {direction}): "
                "runs may not be interleaved or thermal/cache steady state was not reached."
            )

    if mape_after > 15.0:
        warnings.append(
            f"Post-calibration MAPE remains high ({mape_after:.1f}%): inspect top residuals "
            "for an unmodeled bottleneck (kernel occupancy, routing skew, or interconnect)."
        )

    report = CalibrationReport(
        n_observations=len(obs_list),
        mape_before_pct=mape_before,
        mape_after_pct=mape_after,
        residuals=residuals,
        warnings=warnings,
        drift_spearman_rho=drift_rho,
        initial_factors=init.to_dict(),
        calibrated_factors=calibrated.to_dict(),
    )
    return calibrated, report


# ---------------------------------------------------------------------------
# Human-readable formatters for CLI
# ---------------------------------------------------------------------------

def format_prediction_table(
    hw: HardwareSpec,
    model: ModelSpec,
    candidates: Sequence[CandidatePoint],
    *,
    oom_count: int = 0,
    warnings: Sequence[str] = (),
) -> str:
    lines: list[str] = [
        f"Hardware: {hw.name} (BW {hw.effective_bw_gbs:.0f} GB/s, {hw.peak_tflops:.0f} TFLOPS, "
        f"{hw.vram_gb:.0f} GB {'unified' if hw.unified_memory else 'VRAM'})",
        f"Model:    {model.name} ({model.total_params_b:g}B total"
        + (f" / {model.active_params_b:g}B active, MoE {model.num_experts}x top-{model.experts_per_tok}" if model.is_moe else ", dense")
        + f", {model.num_layers}L)",
    ]
    for w in warnings:
        lines.append(f"WARNING:  {w}")
    if not candidates:
        lines.append(f"No feasible configurations found (OOM filtered: {oom_count}).")
        return "\n".join(lines)

    lines.append("")
    lines.append(
        f"{'bits':>5} {'TP':>3} {'N':>4} {'TPOT ms':>10} {'[low..high]':>15} "
        f"{'tok/s/u':>8} {'tok/s/GPU':>10} {'TTFT ms':>9} {'VRAM GB':>8} "
        f"{'bottleneck':<15} {'status':<18} {'gap%':>5}"
    )
    lines.append("-" * 121)
    for c in candidates:
        p = c.prediction
        band = f"[{p.tpot_ms_low:.1f}..{p.tpot_ms_high:.1f}]"
        lines.append(
            f"{c.weight_bits:5.4g} {c.tp_size:3d} {c.concurrency:4d} "
            f"{p.tpot_ms:10.2f} {band:>15} "
            f"{p.interactivity_tok_s:8.1f} {p.throughput_tok_s_per_gpu:10.1f} "
            f"{p.ttft_ms:9.1f} {p.total_vram_gb:8.1f} "
            f"{p.bottleneck:<15} {c.status:<18} {c.distance_to_front_pct:5.1f}"
        )
    if oom_count > 0:
        lines.append(f"\nFiltered {oom_count} OOM configuration(s).")
    return "\n".join(lines)


def format_calibration_report(cal: CalibrationFactors, report: CalibrationReport) -> str:
    lines: list[str] = [
        f"Calibrated on {report.n_observations} observation(s) for {cal.machine or 'unknown'}",
        f"MAPE:    {report.mape_before_pct:.2f}% -> {report.mape_after_pct:.2f}%",
        f"Factors: bw_eff={cal.bw_eff:.3f}, compute_eff={cal.compute_eff:.3f}, "
        f"comm_eff={cal.comm_eff:.3f}, fixed_step_overhead_us={cal.fixed_step_overhead_us:.1f}",
    ]
    if cal.source_commit:
        lines.append(f"Commit:  {cal.source_commit}")
    for w in report.warnings:
        lines.append(f"WARNING: {w}")
    if report.residuals:
        lines.append("\nTop residuals:")
        lines.append(
            f"  {'bits':>5} {'TP':>3} {'N':>4} {'meas ms':>9} {'pred ms':>9} {'err%':>8}  hypothesis"
        )
        for r in report.residuals[:5]:
            lines.append(
                f"  {r.weight_bits:5.4g} {r.tp_size:3d} {r.concurrency:4d} "
                f"{r.measured_tpot_ms:9.2f} {r.predicted_tpot_ms:9.2f} {r.rel_error_pct:+7.1f}%  {r.hypothesis}"
            )
    return "\n".join(lines)
