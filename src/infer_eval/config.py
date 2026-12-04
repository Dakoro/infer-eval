"""Campaign and model-registry configuration (YAML -> dataclasses)."""

from __future__ import annotations

import dataclasses as dc
from pathlib import Path
from typing import Any

import yaml

ENGINES = ("llamacpp", "vllm", "sglang", "generic")
SCENARIO_KINDS = ("prefill", "decode", "closed", "open", "native")


class ConfigError(ValueError):
    pass


def _check_keys(d: dict, allowed: set[str], section: str) -> None:
    unknown = set(d) - allowed
    if unknown:
        raise ConfigError(f"{section}: unknown option(s): {', '.join(sorted(unknown))}")


def _as_list(v: Any) -> list:
    if v is None:
        return []
    return list(v) if isinstance(v, (list, tuple)) else [v]


@dc.dataclass
class Artifact:
    """Weights of one model for one engine."""

    path: str
    precision: str = "unknown"
    binary: str | None = None  # llama.cpp: directory or path of llama-server
    extra_args: list[str] = dc.field(default_factory=list)


@dc.dataclass
class Model:
    name: str
    tokenizer: str = "server"  # "server" (ask the engine) or "hf:<repo>"
    context: int | None = None
    family: str | None = None
    params_b: float | None = None
    active_params_b: float | None = None  # MoE: parameters used per token (None = dense)
    artifacts: dict[str, Artifact] = dc.field(default_factory=dict)


@dc.dataclass
class EngineSpec:
    name: str
    mode: str = "launch"  # launch | attach
    url: str | None = None  # attach mode (or to override host/port)
    port: int | None = None
    image: str | None = None  # launch in this Docker image instead of a local binary
    binary: str | None = None
    extra_args: list[str] = dc.field(default_factory=list)
    extra_body: dict[str, Any] = dc.field(default_factory=dict)
    env: dict[str, str] = dc.field(default_factory=dict)
    ctx_per_slot: int | None = None
    slots: int | None = None  # max concurrent sequences; default = what the scenario needs
    startup_timeout_s: float = 900.0
    # Generic/custom engine overrides
    argv: list[str] = dc.field(default_factory=list)
    health_path: str | None = None
    endpoint_path: str | None = None
    metrics_path: str | None = None
    model_id: str | None = None
    request_fields: dict[str, Any] = dc.field(default_factory=dict)
    response_fields: dict[str, str] = dc.field(default_factory=dict)


@dc.dataclass
class Measurement:
    warmup_s: float = 120.0
    duration_s: float = 120.0
    repeats: int = 3
    cool_below_c: float | None = None
    cool_timeout_s: float = 600.0
    drain_s: float = 60.0
    request_timeout_s: float = 600.0


@dc.dataclass
class SLO:
    ttft_ms: float = 1000.0
    itl_ms: float = 50.0
    attainment: float = 0.95
    ttfo_ms: float | None = None
    itl_p99_ms: float | None = None


@dc.dataclass
class RemoteNode:
    """Another machine of the cluster whose GPUs are recorded too (over ssh)."""

    host: str  # ssh destination, e.g. spark-2 or user@10.0.0.2
    workdir: str = "~/infer-eval"  # infer-eval checkout on that machine
    run: str = "uv run --no-sync infer-gpu"  # how to call infer-gpu there
    gpus: list[int] = dc.field(default_factory=list)
    ssh_args: list[str] = dc.field(default_factory=list)


@dc.dataclass
class GpuOptions:
    """GPU recording (infer-gpu) and optional Nsight Systems kernel capture."""

    hz: float = 20.0
    gpus: list[int] = dc.field(default_factory=list)  # NVML indices; empty = all
    gpm: bool = True
    pcie: bool = True
    kernels: bool = False
    kernel_scenarios: list[str] = dc.field(default_factory=list)  # empty = all
    kernel_levels: list[str] = dc.field(default_factory=list)  # level labels; empty = all
    capture_s: float = 5.0
    # Nsight Systems GPU Metrics (hardware counters: SM, tensor, DRAM, PCIe), sampled system-wide.
    metrics: bool = False
    metric_scenarios: list[str] = dc.field(default_factory=list)  # empty = all
    metric_levels: list[str] = dc.field(default_factory=list)  # empty = all
    metrics_capture_s: float = 5.0
    metrics_hz: int = 10000
    metrics_set: str | None = None  # alias from `nsys profile --gpu-metrics-set=help`
    remote: list[RemoteNode] = dc.field(default_factory=list)


@dc.dataclass
class Scenario:
    name: str
    kind: str
    prompt_tokens: list[int] = dc.field(default_factory=list)
    output_tokens: list[int] = dc.field(default_factory=list)
    concurrency: list[int] = dc.field(default_factory=list)
    rates: list[float] = dc.field(default_factory=list)
    batch: list[int] = dc.field(default_factory=list)
    warmup_s: float | None = None
    duration_s: float | None = None
    repeats: int | None = None
    slots: int | None = None  # open loop: server slots to provision


@dc.dataclass
class Campaign:
    name: str
    machine: str
    models: list[Model]
    engines: list[EngineSpec]
    scenarios: list[Scenario]
    measurement: Measurement = dc.field(default_factory=Measurement)
    slo: SLO = dc.field(default_factory=SLO)
    gpu: GpuOptions = dc.field(default_factory=GpuOptions)
    corpus: str | None = None
    api: str = "completions"  # completions | chat
    temperature: float = 0.0
    seed: int = 42
    prompt_pool: int = 256
    output_dir: str = "results"
    source_path: str | None = None


def _artifact(d: Any) -> Artifact:
    if isinstance(d, str):
        return Artifact(path=d)
    return Artifact(
        path=str(d["path"]),
        precision=str(d.get("precision", "unknown")),
        binary=d.get("binary"),
        extra_args=[str(x) for x in _as_list(d.get("extra_args"))],
    )


def _model(name: str, d: dict) -> Model:
    arts = {}
    for eng, a in (d.get("artifacts") or {}).items():
        if eng not in ENGINES:
            raise ConfigError(f"model {name}: unknown engine '{eng}' (expected one of {ENGINES})")
        arts[eng] = _artifact(a)
    return Model(
        name=name,
        tokenizer=str(d.get("tokenizer", "server")),
        context=d.get("context"),
        family=d.get("family"),
        params_b=d.get("params_b"),
        active_params_b=d.get("active_params_b"),
        artifacts=arts,
    )


def load_registry(path: str | Path) -> dict[str, Model]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    models = data.get("models", data)
    return {name: _model(name, d or {}) for name, d in models.items()}


def _scenario(d: dict) -> Scenario:
    kind = d.get("kind")
    if kind not in SCENARIO_KINDS:
        raise ConfigError(f"scenario {d.get('name')}: kind must be one of {SCENARIO_KINDS}")
    s = Scenario(
        name=str(d.get("name", kind)),
        kind=kind,
        prompt_tokens=[int(x) for x in _as_list(d.get("prompt_tokens"))],
        output_tokens=[int(x) for x in _as_list(d.get("output_tokens"))],
        concurrency=[int(x) for x in _as_list(d.get("concurrency"))],
        rates=[float(x) for x in _as_list(d.get("rates"))],
        batch=[int(x) for x in _as_list(d.get("batch"))],
        warmup_s=d.get("warmup_s"),
        duration_s=d.get("duration_s"),
        repeats=d.get("repeats"),
        slots=d.get("slots"),
    )
    # Defaults that make each kind meaningful.
    if kind == "prefill":
        s.prompt_tokens = s.prompt_tokens or [128, 512, 2048]
        s.output_tokens = [1]
        s.concurrency = s.concurrency or [1]
    elif kind == "decode":
        s.prompt_tokens = s.prompt_tokens or [32]
        s.output_tokens = s.output_tokens or [256]
        s.concurrency = s.concurrency or [1]
    elif kind == "closed":
        if not (s.prompt_tokens and s.output_tokens and s.concurrency):
            raise ConfigError(f"scenario {s.name}: closed needs prompt_tokens, output_tokens, concurrency")
    elif kind == "open":
        if not (s.prompt_tokens and s.output_tokens and s.rates):
            raise ConfigError(f"scenario {s.name}: open needs prompt_tokens, output_tokens, rates")
    elif kind == "native":
        s.prompt_tokens = s.prompt_tokens or [512]
        s.output_tokens = s.output_tokens or [128]
        s.batch = s.batch or [1, 2, 4, 8, 16, 32]
    return s


def _engine(name: str, d: dict | None) -> EngineSpec:
    if name not in ENGINES:
        raise ConfigError(f"unknown engine '{name}' (expected one of {ENGINES})")
    d = d or {}
    _check_keys(d, {"mode", "url", "port", "image", "binary", "extra_args", "extra_body", "env",
                    "ctx_per_slot", "slots", "parallel", "startup_timeout_s",
                    "argv", "health_path", "endpoint_path", "metrics_path", "model_id",
                    "request_fields", "response_fields"}, f"engines.{name}")
    mode = d.get("mode", "launch")
    if mode not in ("launch", "attach"):
        raise ConfigError(f"engine {name}: mode must be launch or attach")
    if mode == "attach" and not d.get("url"):
        raise ConfigError(f"engine {name}: attach mode needs a url")
    return EngineSpec(
        name=name,
        mode=mode,
        url=d.get("url"),
        port=d.get("port"),
        image=d.get("image"),
        binary=d.get("binary"),
        extra_args=[str(x) for x in _as_list(d.get("extra_args"))],
        extra_body=dict(d.get("extra_body") or {}),
        env={str(k): str(v) for k, v in (d.get("env") or {}).items()},
        ctx_per_slot=d.get("ctx_per_slot"),
        slots=d.get("slots") or d.get("parallel"),
        startup_timeout_s=float(d.get("startup_timeout_s", 900)),
        argv=[str(x) for x in _as_list(d.get("argv"))],
        health_path=d.get("health_path"),
        endpoint_path=d.get("endpoint_path"),
        metrics_path=d.get("metrics_path"),
        model_id=d.get("model_id"),
        request_fields=dict(d.get("request_fields") or {}),
        response_fields={str(k): str(v) for k, v in (d.get("response_fields") or {}).items()},
    )


def _gpu(d: Any) -> GpuOptions:
    d = d or {}
    _check_keys(d, {"hz", "gpus", "gpm", "pcie", "kernels", "metrics", "remote"}, "gpu")
    k = d.get("kernels")
    if k is True:
        k = {}
    g = GpuOptions(
        hz=float(d.get("hz", 20.0)),
        gpus=[int(x) for x in _as_list(d.get("gpus"))],
        gpm=bool(d.get("gpm", True)),
        pcie=bool(d.get("pcie", True)),
        kernels=isinstance(k, dict),
    )
    if isinstance(k, dict):
        _check_keys(k, {"scenarios", "levels", "capture_s"}, "gpu.kernels")
        g.kernel_scenarios = [str(x) for x in _as_list(k.get("scenarios"))]
        g.kernel_levels = [str(x) for x in _as_list(k.get("levels"))]
        g.capture_s = float(k.get("capture_s", 5.0))
    m = d.get("metrics")
    if m is True:
        m = {}
    if isinstance(m, dict):
        _check_keys(m, {"scenarios", "levels", "capture_s", "hz", "set"}, "gpu.metrics")
        g.metrics = True
        g.metric_scenarios = [str(x) for x in _as_list(m.get("scenarios"))]
        g.metric_levels = [str(x) for x in _as_list(m.get("levels"))]
        g.metrics_capture_s = float(m.get("capture_s", 5.0))
        g.metrics_hz = int(m.get("hz", 10000))
        g.metrics_set = m.get("set")
        if not 10 <= g.metrics_hz <= 200000:
            raise ConfigError("gpu.metrics.hz must be in [10, 200000]")
    for r in _as_list(d.get("remote")):
        if isinstance(r, str):
            r = {"host": r}
        if not isinstance(r, dict) or not r.get("host"):
            raise ConfigError("gpu.remote entries need a host")
        _check_keys(r, {"host", "workdir", "run", "gpus", "ssh_args"}, "gpu.remote")
        g.remote.append(RemoteNode(
            host=str(r["host"]), workdir=str(r.get("workdir", "~/infer-eval")),
            run=str(r.get("run", "uv run --no-sync infer-gpu")),
            gpus=[int(x) for x in _as_list(r.get("gpus"))],
            ssh_args=[str(x) for x in _as_list(r.get("ssh_args"))]))
    if not 0 < g.hz <= 200:
        raise ConfigError("gpu.hz must be in (0, 200]")
    return g


def load_campaign(path: str | Path) -> Campaign:
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = path.parent

    registry: dict[str, Model] = {}
    if data.get("registry"):
        registry = load_registry(base / data["registry"])
    models_field = data.get("models")
    models: list[Model] = []
    if isinstance(models_field, dict):  # inline definitions
        models = [_model(n, d or {}) for n, d in models_field.items()]
    else:
        for name in _as_list(models_field):
            if name not in registry:
                raise ConfigError(f"model '{name}' not found in registry {data.get('registry')}")
            models.append(registry[name])
    if not models:
        raise ConfigError("campaign has no models")

    engines = [_engine(n, d) for n, d in (data.get("engines") or {}).items()]
    if not engines:
        raise ConfigError("campaign has no engines")
    scenarios = [_scenario(d) for d in (data.get("scenarios") or [])]
    if not scenarios:
        raise ConfigError("campaign has no scenarios")

    m = data.get("measurement") or {}
    s = data.get("slo") or {}
    _check_keys(m, set(Measurement.__dataclass_fields__), "measurement")
    _check_keys(s, set(SLO.__dataclass_fields__), "slo")
    corpus = data.get("corpus")
    return Campaign(
        name=str(data.get("campaign", path.stem)),
        machine=str(data.get("machine", "local")),
        models=models,
        engines=engines,
        scenarios=scenarios,
        measurement=Measurement(**m),
        slo=SLO(**s),
        gpu=_gpu(data.get("gpu")),
        corpus=str((base / corpus).resolve()) if corpus else None,
        api=str(data.get("api", "completions")),
        temperature=float(data.get("temperature", 0.0)),
        seed=int(data.get("seed", 42)),
        prompt_pool=int(data.get("prompt_pool", 256)),
        output_dir=str((base / data.get("output_dir", "results")).resolve()),
        source_path=str(path.resolve()),
    )
