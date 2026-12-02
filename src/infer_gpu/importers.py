"""Importers converting SOTA load-generator exports (AIPerf, GuideLLM) into infer-gpu's format.

Stdlib-only module. Strictly decoupled from ``infer_eval``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
import math
from pathlib import Path
from typing import Any, Iterable

from .analysis import bits_per_weight, weights_bytes
from .trace import TraceSet

_UNIT_TO_SECONDS: dict[str, float] = {
    "ns": 1e-9,
    "nanosecond": 1e-9,
    "nanoseconds": 1e-9,
    "us": 1e-6,
    "µs": 1e-6,
    "μs": 1e-6,
    "microsecond": 1e-6,
    "microseconds": 1e-6,
    "ms": 1e-3,
    "millisecond": 1e-3,
    "milliseconds": 1e-3,
    "s": 1.0,
    "sec": 1.0,
    "second": 1.0,
    "seconds": 1.0,
}


@dataclass(frozen=True)
class ClockAnchor:
    """Mapping between CLOCK_MONOTONIC (perf_counter) and Unix wall clock."""

    perf_at_start: float
    unix_at_start: float
    trace_t_min: float | None = None
    trace_t_max: float | None = None

    def unix_to_perf(self, unix_s: float) -> float:
        return self.perf_at_start + (unix_s - self.unix_at_start)

    @property
    def trace_unix_bounds(self) -> tuple[float, float] | None:
        if self.trace_t_min is None or self.trace_t_max is None:
            return None
        return (
            self.unix_at_start + (self.trace_t_min - self.perf_at_start),
            self.unix_at_start + (self.trace_t_max - self.perf_at_start),
        )


@dataclass
class ImportedRun:
    """Normalized request records and minimal summary for ``infer_gpu.analysis.analyze``."""

    source: str
    records: list[dict[str, Any]] | None
    summary: dict[str, Any]
    warnings: list[str] = field(default_factory=list)


def anchor_from_meta(
    meta: dict[str, Any],
    trace_t_min: float | None = None,
    trace_t_max: float | None = None,
) -> ClockAnchor:
    """Extract a ClockAnchor from a ``gpu_trace.meta.json`` mapping."""
    perf = meta.get("perf_at_start")
    unix = meta.get("unix_at_start")
    if perf is None or unix is None:
        raise ValueError(
            "gpu_trace.meta.json must contain 'perf_at_start' and 'unix_at_start' "
            "to align wall-clock request exports with the monotonic GPU trace."
        )
    return ClockAnchor(
        perf_at_start=float(perf),
        unix_at_start=float(unix),
        trace_t_min=trace_t_min,
        trace_t_max=trace_t_max,
    )


def anchor_from_trace(ts: TraceSet) -> ClockAnchor:
    """Build a ClockAnchor from a loaded ``TraceSet`` and its ``meta``."""
    starts = [tr.t[0] for tr in ts.traces.values() if tr.t]
    ends = [tr.t[-1] for tr in ts.traces.values() if tr.t]
    return anchor_from_meta(
        ts.meta,
        trace_t_min=min(starts) if starts else None,
        trace_t_max=max(ends) if ends else None,
    )


def model_info_from_args(
    *,
    params_b: float | None = None,
    active_params_b: float | None = None,
    precision: str | None = None,
    weights: str | Path | None = None,
) -> dict[str, Any]:
    """Build the ``info`` dict consumed by ``analysis.analyze`` / ``roofline`` without manifest.json."""
    size, src = weights_bytes(str(weights) if weights is not None else None)
    bpw = bits_per_weight(precision)
    if size is None and params_b and bpw:
        size, src = params_b * 1e9 * bpw / 8, "params x precision"
    info: dict[str, Any] = {
        "params_b": params_b,
        "active_params_b": active_params_b,
        "precision": precision,
        "weights_bytes": size,
        "weights_source": src,
    }
    if size and active_params_b and params_b and active_params_b < params_b:
        info["step_bytes"] = size * active_params_b / params_b
    return {k: v for k, v in info.items() if v is not None}


# ---------------------------------------------------------------------------
# Generic parsing and statistical helpers
# ---------------------------------------------------------------------------

def _to_unix_seconds(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            return _to_unix_seconds(float(s))
        except ValueError:
            try:
                return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
            except ValueError:
                return None
    if isinstance(val, (int, float)):
        v = float(val)
        if not math.isfinite(v) or v <= 0:
            return None
        if v >= 1e17:  # nanoseconds
            return v * 1e-9
        if v >= 1e14:  # microseconds
            return v * 1e-6
        if v >= 1e11:  # milliseconds
            return v * 1e-3
        return v
    return None


def _metric_value(obj: Any) -> float | None:
    if obj is None or isinstance(obj, bool):
        return None
    if isinstance(obj, dict):
        return _metric_value(obj.get("value")) if "value" in obj else None
    if isinstance(obj, (int, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    return None


def _unit_from_key(key: str | None, fallback: str = "ms") -> str:
    if not key:
        return fallback
    low = key.lower()
    for suffix, unit in (("_ns", "ns"), ("_us", "us"), ("_ms", "ms"), ("_s", "s")):
        if low.endswith(suffix):
            return unit
    return fallback


def _metric_to_seconds(obj: Any, default_unit: str = "ms") -> float | None:
    if obj is None or isinstance(obj, bool):
        return None
    unit = default_unit
    raw = obj
    if isinstance(obj, dict):
        raw = obj.get("value")
        if obj.get("unit"):
            unit = str(obj["unit"]).strip().lower()
    val = _metric_value(raw)
    if val is None or val < 0:
        return None
    scale = _UNIT_TO_SECONDS.get(unit, _UNIT_TO_SECONDS.get(default_unit, 1e-3))
    return val * scale


def _metric_to_int(obj: Any) -> int | None:
    v = _metric_value(obj)
    if v is None or v < 0:
        return None
    return int(round(v))


def _first_item(dicts: Iterable[dict[str, Any]], keys: Iterable[str]) -> tuple[str | None, Any]:
    for d in dicts:
        for k in keys:
            if k in d and d[k] is not None:
                return k, d[k]
    return None, None


def _percentile(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _max_in_flight(records: list[dict[str, Any]]) -> int:
    events: list[tuple[float, int]] = []
    for r in records:
        t0 = r.get("t_send")
        t1 = r.get("t_end") or r.get("t_last") or r.get("t_first")
        if t0 is None or t1 is None:
            continue
        events.append((float(t0), 1))
        events.append((float(t1), -1))
    events.sort(key=lambda e: (e[0], e[1]))
    cur = peak = 0
    for _, delta in events:
        cur += delta
        if cur > peak:
            peak = cur
    return peak


def _infer_kind(records: list[dict[str, Any]], has_rate: bool = False) -> str:
    if has_rate:
        return "open"
    outs = [
        float(r["completion_tokens"])
        for r in records
        if r.get("status") == "ok" and r.get("completion_tokens") is not None
    ]
    if outs and (_percentile(outs, 0.5) or 0.0) <= 2.0:
        return "prefill"
    return "closed"


def _check_overlap(
    anchor: ClockAnchor,
    t0_perf: float,
    warmup_s: float,
    duration_s: float,
    warnings: list[str],
) -> None:
    if anchor.trace_t_min is None or anchor.trace_t_max is None:
        return
    w0 = t0_perf + warmup_s
    w1 = w0 + duration_s
    overlap = min(w1, anchor.trace_t_max) - max(w0, anchor.trace_t_min)
    if overlap <= 0:
        warnings.append(
            f"Imported request window [{w0:.2f}, {w1:.2f}] (perf_counter s) does not overlap "
            f"GPU trace [{anchor.trace_t_min:.2f}, {anchor.trace_t_max:.2f}]. "
            "Verify that the trace and export come from the same run."
        )
    elif duration_s > 0 and overlap < 0.5 * duration_s:
        warnings.append(
            f"GPU trace covers only {overlap:.1f}s of the {duration_s:.1f}s imported window."
        )


def _finalize_run(
    *,
    source: str,
    raw_records: list[dict[str, Any]],
    anchor: ClockAnchor,
    warmup_s_override: float | None = None,
    duration_s_override: float | None = None,
    summary_hints: dict[str, Any] | None = None,
    warnings: list[str] | None = None,
) -> ImportedRun:
    """Normalize Unix-timestamped records relative to ``t0_perf`` and compute minimal summary."""
    hints = dict(summary_hints or {})
    warns = list(warnings or [])

    send_times = [r["send_unix"] for r in raw_records if r.get("send_unix") is not None]
    if not send_times:
        raise ValueError(f"{source}: no valid per-request timestamps found.")

    t0_unix = min(send_times)
    t0_perf = anchor.unix_to_perf(t0_unix)

    profiling_sends = [
        r["send_unix"]
        for r in raw_records
        if r.get("send_unix") is not None and not r.get("is_warmup", False)
    ]
    has_warmup_records = any(r.get("is_warmup", False) for r in raw_records)
    inferred_warmup = (
        max(0.0, min(profiling_sends) - t0_unix)
        if (has_warmup_records and profiling_sends)
        else 0.0
    )
    warmup_s = float(warmup_s_override) if warmup_s_override is not None else inferred_warmup

    records: list[dict[str, Any]] = []
    max_t = 0.0
    for r in raw_records:
        su = r.get("send_unix")
        if su is None:
            continue
        t_send = su - t0_unix
        t_first = (r["first_unix"] - t0_unix) if r.get("first_unix") is not None else None
        t_last = (r["last_unix"] - t0_unix) if r.get("last_unix") is not None else None
        t_end = (r["end_unix"] - t0_unix) if r.get("end_unix") is not None else None

        if t_first is not None and t_first < t_send:
            t_first = t_send
        if t_end is not None and t_end < t_send:
            t_end = t_send
        if t_last is None and t_end is not None and t_first is not None:
            t_last = max(t_first, t_end)
        elif t_last is not None and t_first is not None and t_last < t_first:
            t_last = t_first
        if t_end is not None and t_last is not None and t_end < t_last:
            t_end = t_last

        for cand in (t_send, t_first, t_last, t_end):
            if cand is not None and cand > max_t:
                max_t = cand

        records.append(
            {
                "t_send": t_send,
                "t_first": t_first,
                "t_last": t_last,
                "t_end": t_end,
                "prompt_tokens": r.get("prompt_tokens"),
                "completion_tokens": r.get("completion_tokens"),
                "status": r.get("status", "ok"),
            }
        )

    records.sort(key=lambda rec: rec["t_send"])

    if duration_s_override is not None:
        duration_s = float(duration_s_override)
    elif hints.get("duration_s") and hints["duration_s"] > 0 and not has_warmup_records:
        duration_s = float(hints["duration_s"])
    else:
        duration_s = max(0.0, max_t - warmup_s)

    if duration_s <= 0.0:
        raise ValueError(f"{source}: inferred non-positive duration ({duration_s}).")

    w0 = warmup_s
    w1 = warmup_s + duration_s

    inwin = [
        r for r in records
        if r["t_end"] is not None and (w0 <= r["t_end"] <= w1 + 1e-6)
    ]
    if not inwin:
        inwin = [r for r in records if w0 <= r["t_send"] <= w1 + 1e-6]
    ok = [r for r in inwin if r["status"] == "ok"]

    ttfts_ms: list[float] = []
    tpots_ms: list[float] = []
    prefill_tok_s: list[float] = []
    out_tokens_in_win = 0
    prompt_tokens_list: list[float] = []
    out_tokens_list: list[float] = []

    for r in ok:
        pt = r.get("prompt_tokens")
        ct = r.get("completion_tokens")
        if pt is not None:
            prompt_tokens_list.append(float(pt))
        if ct is not None:
            out_tokens_in_win += int(ct)
            out_tokens_list.append(float(ct))
        if r["t_first"] is not None:
            ttft_s = r["t_first"] - r["t_send"]
            ttfts_ms.append(ttft_s * 1000.0)
            if pt and ttft_s > 0:
                prefill_tok_s.append(pt / ttft_s)
        if (
            ct is not None
            and ct >= 2
            and r["t_first"] is not None
            and r["t_last"] is not None
            and r["t_last"] >= r["t_first"]
        ):
            tpots_ms.append(((r["t_last"] - r["t_first"]) / (ct - 1)) * 1000.0)

    system_out_tok_s = (
        out_tokens_in_win / duration_s
        if out_tokens_in_win > 0
        else hints.get("system_out_tok_s")
    )
    ttft_ms_p50 = _percentile(ttfts_ms, 0.5)
    if ttft_ms_p50 is None:
        ttft_ms_p50 = hints.get("ttft_ms_p50")
    tpot_ms_p50 = _percentile(tpots_ms, 0.5)
    if tpot_ms_p50 is None:
        tpot_ms_p50 = hints.get("tpot_ms_p50")

    concurrency = hints.get("concurrency") or _max_in_flight(records) or 1
    kind = hints.get("kind") or _infer_kind(records, has_rate=bool(hints.get("request_rate")))

    _check_overlap(anchor, t0_perf, warmup_s, duration_s, warns)

    summary: dict[str, Any] = {
        "source": source,
        "t0_perf": t0_perf,
        "warmup_s": warmup_s,
        "duration_s": duration_s,
        "system_out_tok_s": system_out_tok_s,
        "system_req_s": len(ok) / duration_s if ok else None,
        "tpot_ms_p50": tpot_ms_p50,
        "ttft_ms_p50": ttft_ms_p50,
        "ttft_ms_p95": _percentile(ttfts_ms, 0.95),
        "tpot_ms_p95": _percentile(tpots_ms, 0.95),
        "client_prefill_tok_s": _percentile(prefill_tok_s, 0.5),
        "mean_prompt_tokens": (
            sum(prompt_tokens_list) / len(prompt_tokens_list) if prompt_tokens_list else None
        ),
        "concurrency": int(concurrency),
        "kind": kind,
        "requests": len(inwin),
        "ok_requests": len(ok),
    }
    if hints.get("model"):
        summary["model"] = hints["model"]

    return ImportedRun(source=source, records=records, summary=summary, warnings=warns)


# ---------------------------------------------------------------------------
# NVIDIA AIPerf importer (ai-dynamo/aiperf)
# ---------------------------------------------------------------------------

def _resolve_aiperf_paths(path: Path) -> tuple[Path | None, Path | None]:
    if path.is_dir():
        jsonl_candidates = [
            path / "profile_export_aiperf.jsonl",
            path / "profile_export_raw.jsonl",
            path / "profile_export.jsonl",
        ]
        jsonl = next((p for p in jsonl_candidates if p.is_file()), None)
        if jsonl is None:
            found = sorted(path.glob("*aiperf*.jsonl")) or sorted(path.glob("*.jsonl"))
            jsonl = found[0] if found else None
        summary = path / "profile_export.json"
        if not summary.is_file():
            alt = path / "profile_export_aiperf.json"
            summary = alt if alt.is_file() else None
        return jsonl, summary

    if not path.is_file():
        raise FileNotFoundError(f"AIPerf export not found: {path}")

    if path.suffix == ".jsonl":
        sibling_json = path.parent / "profile_export.json"
        return path, sibling_json if sibling_json.is_file() else None

    if path.suffix == ".json":
        sibling_jsonl = path.parent / "profile_export_aiperf.jsonl"
        return (sibling_jsonl if sibling_jsonl.is_file() else None), path

    raise ValueError(f"Unsupported AIPerf export path: {path}")


def _extract_aiperf_summary_hints(data: dict[str, Any]) -> dict[str, Any]:
    hints: dict[str, Any] = {}

    def _stat_p50(key: str, default_unit: str = "ms") -> float | None:
        entry = data.get(key)
        if not isinstance(entry, dict):
            return None
        _, v = _first_item((entry,), ("p50", "median", "avg"))
        if v is None:
            return None
        s = _metric_to_seconds({"value": v, "unit": entry.get("unit", default_unit)}, default_unit)
        return s * 1000.0 if s is not None else None

    hints["ttft_ms_p50"] = _stat_p50("time_to_first_token", "ms")
    hints["tpot_ms_p50"] = _stat_p50("time_per_output_token", "ms") or _stat_p50(
        "inter_token_latency", "ms"
    )

    out_tps = data.get("output_token_throughput")
    if isinstance(out_tps, dict):
        _, v = _first_item((out_tps,), ("avg", "value", "p50"))
        if isinstance(v, (int, float)):
            hints["system_out_tok_s"] = float(v)

    dur = data.get("benchmark_duration") or data.get("duration")
    if dur is not None:
        hints["duration_s"] = _metric_to_seconds(dur, default_unit="s")

    cfg = data.get("input_config") or data.get("config") or {}
    if isinstance(cfg, dict):
        loadgen = cfg.get("loadgen") or cfg
        if isinstance(loadgen, dict):
            if loadgen.get("concurrency"):
                hints["concurrency"] = int(loadgen["concurrency"])
            if loadgen.get("request_rate"):
                hints["request_rate"] = float(loadgen["request_rate"])
        endpoint = cfg.get("endpoint") or cfg
        if isinstance(endpoint, dict):
            models = endpoint.get("model_names") or endpoint.get("model")
            if isinstance(models, list) and models:
                hints["model"] = str(models[0])
            elif isinstance(models, str):
                hints["model"] = models

    return {k: v for k, v in hints.items() if v is not None}


def _parse_aiperf_record(obj: dict[str, Any]) -> dict[str, Any] | None:
    meta = obj.get("metadata") if isinstance(obj.get("metadata"), dict) else {}
    metrics = obj.get("metrics") if isinstance(obj.get("metrics"), dict) else {}
    scopes = (metrics, meta, obj)

    _, send_raw = _first_item(
        scopes,
        (
            "request_start_ns",
            "start_ns",
            "start_timestamp_ns",
            "request_start_time",
            "start_time",
            "timestamp_ns",
            "timestamp",
        ),
    )
    send_unix = _to_unix_seconds(send_raw)
    if send_unix is None:
        return None

    _, end_raw = _first_item(
        scopes,
        ("request_end_ns", "end_ns", "end_timestamp_ns", "request_end_time", "end_time"),
    )
    end_unix = _to_unix_seconds(end_raw)

    lat_k, lat_v = _first_item(
        scopes, ("request_latency", "latency", "request_latency_ms", "request_latency_ns")
    )
    latency_s = _metric_to_seconds(lat_v, default_unit=_unit_from_key(lat_k, "ms"))
    if end_unix is None and latency_s is not None:
        end_unix = send_unix + latency_s

    _, first_raw = _first_item(scopes, ("first_token_ns", "first_token_time", "t_first_ns"))
    first_unix = _to_unix_seconds(first_raw)
    if first_unix is None:
        ttft_k, ttft_v = _first_item(
            scopes, ("time_to_first_token", "ttft", "ttft_ms", "ttft_ns")
        )
        ttft_s = _metric_to_seconds(ttft_v, default_unit=_unit_from_key(ttft_k, "ms"))
        if ttft_s is not None:
            first_unix = send_unix + ttft_s

    _, last_raw = _first_item(scopes, ("last_token_ns", "last_token_time", "t_last_ns"))
    last_unix = _to_unix_seconds(last_raw)

    responses = obj.get("responses") or obj.get("token_timestamps_ns") or obj.get("chunk_timestamps_ns")
    if isinstance(responses, list) and responses:
        ts_list: list[float] = []
        for item in responses:
            raw_ts = (
                _first_item((item,), ("timestamp_ns", "recv_ns", "time_ns", "timestamp"))[1]
                if isinstance(item, dict)
                else item
            )
            u = _to_unix_seconds(raw_ts)
            if u is not None:
                ts_list.append(u)
        if ts_list:
            if first_unix is None:
                first_unix = ts_list[0]
            if last_unix is None:
                last_unix = ts_list[-1]
            if end_unix is None:
                end_unix = ts_list[-1]

    _, pt_raw = _first_item(
        scopes, ("input_sequence_length", "isl", "prompt_tokens", "input_tokens")
    )
    prompt_tokens = _metric_to_int(pt_raw)
    _, ct_raw = _first_item(
        scopes,
        ("output_sequence_length", "osl", "completion_tokens", "output_tokens", "output_token_count"),
    )
    completion_tokens = _metric_to_int(ct_raw)

    if last_unix is None and end_unix is not None:
        last_unix = end_unix
    elif last_unix is None and first_unix is not None and completion_tokens and completion_tokens >= 2:
        tpot_k, tpot_v = _first_item(
            scopes, ("time_per_output_token", "inter_token_latency", "tpot", "itl")
        )
        tpot_s = _metric_to_seconds(tpot_v, default_unit=_unit_from_key(tpot_k, "ms"))
        if tpot_s is not None:
            last_unix = first_unix + tpot_s * (completion_tokens - 1)
            if end_unix is None:
                end_unix = last_unix

    _, err_raw = _first_item(scopes, ("error", "error_details", "error_message"))
    _, status_raw = _first_item(scopes, ("status",))
    _, http_raw = _first_item(scopes, ("http_status", "status_code"))
    http_status = _metric_to_int(http_raw)
    if (
        err_raw
        or str(status_raw or "").lower() in ("error", "failed", "failure")
        or (http_status is not None and http_status >= 400)
    ):
        status = "error"
    elif end_unix is None or first_unix is None or (completion_tokens is not None and completion_tokens == 0):
        status = "incomplete"
    else:
        status = "ok"

    _, phase_raw = _first_item(scopes, ("benchmark_phase", "phase"))
    is_warmup = bool(obj.get("is_warmup") or meta.get("is_warmup") or str(phase_raw or "").lower() == "warmup")

    return {
        "send_unix": send_unix,
        "first_unix": first_unix,
        "last_unix": last_unix,
        "end_unix": end_unix,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "status": status,
        "is_warmup": is_warmup,
    }


def load_aiperf(
    path: str | Path,
    anchor: ClockAnchor,
    *,
    warmup_s: float | None = None,
    duration_s: float | None = None,
) -> ImportedRun:
    """Load an AIPerf artifact directory, ``profile_export_aiperf.jsonl``, or ``profile_export.json``."""
    jsonl_path, json_path = _resolve_aiperf_paths(Path(path))
    warnings: list[str] = []
    hints: dict[str, Any] = {}
    raw_objects: list[dict[str, Any]] = []

    if json_path is not None:
        summary_data = json.loads(json_path.read_text(encoding="utf-8"))
        if isinstance(summary_data, dict):
            hints = _extract_aiperf_summary_hints(summary_data)
            if jsonl_path is None and isinstance(summary_data.get("records"), list):
                raw_objects = [x for x in summary_data["records"] if isinstance(x, dict)]

    if jsonl_path is not None:
        with jsonl_path.open("r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    warnings.append(f"{jsonl_path.name}:{lineno}: skipped invalid JSON ({exc})")
                    continue
                if isinstance(item, dict):
                    raw_objects.append(item)

    if not raw_objects:
        if json_path is not None and hints:
            warnings.append(
                f"{json_path.name} contains aggregate metrics only (no per-request JSONL found); "
                "phase breakdown (prefill/decode/idle_in_flight) will be skipped."
            )
            dur = duration_s or hints.get("duration_s")
            if not dur and anchor.trace_t_min is not None and anchor.trace_t_max is not None:
                dur = max(0.0, anchor.trace_t_max - anchor.trace_t_min)
            summary = {
                "source": "aiperf",
                "t0_perf": anchor.perf_at_start,
                "warmup_s": float(warmup_s or 0.0),
                "duration_s": float(dur or 0.0),
                "system_out_tok_s": hints.get("system_out_tok_s"),
                "tpot_ms_p50": hints.get("tpot_ms_p50"),
                "ttft_ms_p50": hints.get("ttft_ms_p50"),
                "concurrency": hints.get("concurrency", 1),
                "kind": "open" if hints.get("request_rate") else "closed",
            }
            return ImportedRun(source="aiperf", records=None, summary=summary, warnings=warnings)
        raise ValueError(
            f"No per-request AIPerf records found in {path} "
            "(expected profile_export_aiperf.jsonl or profile_export.json)."
        )

    parsed = [r for obj in raw_objects if (r := _parse_aiperf_record(obj)) is not None]
    return _finalize_run(
        source="aiperf",
        raw_records=parsed,
        anchor=anchor,
        warmup_s_override=warmup_s,
        duration_s_override=duration_s,
        summary_hints=hints,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# GuideLLM importer (vllm-project/guidellm)
# ---------------------------------------------------------------------------

def _resolve_guidellm_path(path: Path) -> Path:
    if path.is_dir():
        for name in ("benchmarks.json", "benchmarks.jsonl", "benchmark.json"):
            cand = path / name
            if cand.is_file():
                return cand
        found = sorted(path.glob("*.json")) + sorted(path.glob("*.jsonl"))
        if found:
            return found[0]
        raise FileNotFoundError(f"No GuideLLM benchmarks.json(.jsonl) found in {path}")
    if not path.is_file():
        raise FileNotFoundError(f"GuideLLM export not found: {path}")
    return path


def _iter_guidellm_raw_requests(bm: dict[str, Any]) -> Iterable[dict[str, Any]]:
    reqs = bm.get("requests")
    if isinstance(reqs, dict):
        for bucket, default_status in (
            ("successful", "ok"),
            ("errored", "error"),
            ("failed", "error"),
            ("incomplete", "incomplete"),
        ):
            items = reqs.get(bucket)
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict):
                        tagged = dict(item)
                        tagged.setdefault("_bucket_status", default_status)
                        yield tagged
    elif isinstance(reqs, list):
        for item in reqs:
            if isinstance(item, dict):
                yield item
    elif isinstance(bm.get("request_stats"), list):
        for item in bm["request_stats"]:
            if isinstance(item, dict):
                yield item


def _guidellm_benchmark_bounds(bm: dict[str, Any]) -> tuple[float | None, float | None]:
    rs = bm.get("run_stats") if isinstance(bm.get("run_stats"), dict) else {}
    t0 = _to_unix_seconds(_first_item((rs,), ("start_time", "start_time_s", "start_ns"))[1])
    t1 = _to_unix_seconds(_first_item((rs,), ("end_time", "end_time_s", "end_ns"))[1])
    if t0 is not None and t1 is not None:
        return t0, t1
    sends: list[float] = []
    ends: list[float] = []
    for req in _iter_guidellm_raw_requests(bm):
        u0 = _to_unix_seconds(_first_item((req,), ("start_time", "request_start_time", "start_ns"))[1])
        u1 = _to_unix_seconds(_first_item((req,), ("end_time", "request_end_time", "end_ns"))[1])
        if u0 is not None:
            sends.append(u0)
        if u1 is not None:
            ends.append(u1)
    return (min(sends) if sends else None), (max(ends) if ends else None)


def _select_guidellm_benchmark(
    benchmarks: list[dict[str, Any]],
    anchor: ClockAnchor,
    benchmark_index: int | None,
    warnings: list[str],
) -> dict[str, Any]:
    if not benchmarks:
        raise ValueError("GuideLLM export contains no benchmarks.")
    if benchmark_index is not None:
        if not (0 <= benchmark_index < len(benchmarks)):
            raise IndexError(
                f"benchmark_index={benchmark_index} out of range (0..{len(benchmarks) - 1})."
            )
        return benchmarks[benchmark_index]
    if len(benchmarks) == 1:
        return benchmarks[0]

    bounds = anchor.trace_unix_bounds
    if bounds is None:
        warnings.append(
            f"GuideLLM export has {len(benchmarks)} benchmarks and trace bounds are unknown; "
            "selecting index 0 (pass --benchmark-index to override)."
        )
        return benchmarks[0]

    tr0, tr1 = bounds
    best_idx = 0
    best_overlap = -1.0
    for i, bm in enumerate(benchmarks):
        b0, b1 = _guidellm_benchmark_bounds(bm)
        if b0 is None or b1 is None:
            continue
        ov = min(b1, tr1) - max(b0, tr0)
        if ov > best_overlap:
            best_overlap = ov
            best_idx = i

    if best_overlap <= 0:
        warnings.append(
            f"GuideLLM export has {len(benchmarks)} benchmarks, none overlapping the GPU trace; "
            f"falling back to index {best_idx} (pass --benchmark-index to override)."
        )
    return benchmarks[best_idx]


def _parse_guidellm_record(obj: dict[str, Any]) -> dict[str, Any] | None:
    send_unix = _to_unix_seconds(
        _first_item((obj,), ("start_time", "request_start_time", "start_ns", "t_send"))[1]
    )
    if send_unix is None:
        return None
    end_unix = _to_unix_seconds(
        _first_item((obj,), ("end_time", "request_end_time", "end_ns", "t_end"))[1]
    )
    first_unix = _to_unix_seconds(
        _first_item((obj,), ("first_token_time", "first_token_ns", "t_first_unix"))[1]
    )
    if first_unix is None:
        tk, tv = _first_item(
            (obj,), ("time_to_first_token_ms", "ttft_ms", "time_to_first_token_s", "time_to_first_token", "ttft_s")
        )
        delta = _metric_to_seconds(tv, default_unit=_unit_from_key(tk, "s"))
        if delta is not None:
            first_unix = send_unix + delta

    last_unix = _to_unix_seconds(
        _first_item((obj,), ("last_token_time", "last_token_ns", "t_last_unix"))[1]
    )

    timings = obj.get("token_timings") or obj.get("output_token_times")
    if isinstance(timings, list) and timings:
        ts_list = [u for t in timings if (u := _to_unix_seconds(t)) is not None]
        if ts_list:
            if first_unix is None:
                first_unix = ts_list[0]
            if last_unix is None:
                last_unix = ts_list[-1]
            if end_unix is None:
                end_unix = ts_list[-1]

    if last_unix is None and end_unix is not None:
        last_unix = end_unix

    prompt_tokens = _metric_to_int(
        _first_item((obj,), ("prompt_tokens", "input_tokens", "prompt_token_count"))[1]
    )
    completion_tokens = _metric_to_int(
        _first_item((obj,), ("output_tokens", "completion_tokens", "output_token_count"))[1]
    )

    bucket_status = obj.get("_bucket_status")
    raw_status = str(obj.get("status") or "").lower()
    if obj.get("error") or bucket_status == "error" or raw_status in ("error", "errored", "failed"):
        status = "error"
    elif bucket_status == "incomplete" or raw_status == "incomplete" or end_unix is None or first_unix is None:
        status = "incomplete"
    else:
        status = "ok"

    return {
        "send_unix": send_unix,
        "first_unix": first_unix,
        "last_unix": last_unix,
        "end_unix": end_unix,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "status": status,
        "is_warmup": bool(obj.get("is_warmup", False)),
    }


def _extract_guidellm_hints(bm: dict[str, Any]) -> dict[str, Any]:
    hints: dict[str, Any] = {}
    args = bm.get("args") if isinstance(bm.get("args"), dict) else {}
    strat = args.get("strategy") if isinstance(args.get("strategy"), dict) else {}
    if strat.get("streams") or strat.get("max_concurrency"):
        hints["concurrency"] = int(strat.get("streams") or strat.get("max_concurrency"))
    if strat.get("rate"):
        hints["request_rate"] = float(strat["rate"])
    strat_type = str(strat.get("type_") or strat.get("type") or "").lower()
    if strat_type in ("poisson", "constant", "throughput"):
        hints["kind"] = "open"
    elif strat_type in ("synchronous", "concurrent"):
        hints["kind"] = "closed"

    if args.get("model"):
        hints["model"] = str(args["model"])

    metrics = bm.get("metrics") if isinstance(bm.get("metrics"), dict) else {}

    def _p50(metric_name: str) -> float | None:
        m = metrics.get(metric_name)
        if not isinstance(m, dict):
            return None
        succ = m.get("successful") if isinstance(m.get("successful"), dict) else m
        pct = succ.get("percentiles") if isinstance(succ.get("percentiles"), dict) else succ
        _, v = _first_item((pct,), ("p50", "50", "median"))
        return float(v) if isinstance(v, (int, float)) else None

    hints["ttft_ms_p50"] = _p50("time_to_first_token_ms")
    hints["tpot_ms_p50"] = _p50("time_per_output_token_ms") or _p50("inter_token_latency_ms")
    tps = metrics.get("output_tokens_per_second")
    if isinstance(tps, dict):
        succ = tps.get("successful") if isinstance(tps.get("successful"), dict) else tps
        _, v = _first_item((succ,), ("mean", "median", "p50"))
        if isinstance(v, (int, float)):
            hints["system_out_tok_s"] = float(v)

    return {k: v for k, v in hints.items() if v is not None}


def load_guidellm(
    path: str | Path,
    anchor: ClockAnchor,
    *,
    benchmark_index: int | None = None,
    warmup_s: float | None = None,
    duration_s: float | None = None,
) -> ImportedRun:
    """Load a GuideLLM ``benchmarks.json`` / ``benchmarks.jsonl`` export or directory."""
    src = _resolve_guidellm_path(Path(path))
    warnings: list[str] = []

    if src.suffix == ".jsonl":
        benchmarks = [
            json.loads(line)
            for line in src.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        payload = json.loads(src.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and isinstance(payload.get("benchmarks"), list):
            benchmarks = payload["benchmarks"]
        elif isinstance(payload, list):
            benchmarks = payload
        elif isinstance(payload, dict):
            benchmarks = [payload]
        else:
            raise ValueError(f"Unrecognized GuideLLM JSON structure in {src}")

    bm = _select_guidellm_benchmark(benchmarks, anchor, benchmark_index, warnings)
    hints = _extract_guidellm_hints(bm)
    parsed = [r for obj in _iter_guidellm_raw_requests(bm) if (r := _parse_guidellm_record(obj)) is not None]

    return _finalize_run(
        source="guidellm",
        raw_records=parsed,
        anchor=anchor,
        warmup_s_override=warmup_s,
        duration_s_override=duration_s,
        summary_hints=hints,
        warnings=warnings,
    )
