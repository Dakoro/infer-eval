"""Turn raw request records into the figures of one level."""

from __future__ import annotations

import math
from typing import Any, Iterable

from .config import SLO


def pct(values: list[float], p: float) -> float | None:
    """Percentile with linear interpolation (numpy's default)."""
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _stats(prefix: str, values: list[float]) -> dict[str, float | None]:
    return {
        f"{prefix}_p50": pct(values, 50),
        f"{prefix}_p90": pct(values, 90),
        f"{prefix}_p95": pct(values, 95),
        f"{prefix}_p99": pct(values, 99),
    }


def _token_times(r: dict) -> list[float]:
    """Arrival time of each streamed chunk, rebuilt from the first-token time and the gaps."""
    if r.get("t_first") is None:
        return []
    out = [r["t_first"]]
    for g in r.get("gaps_ms") or []:
        out.append(out[-1] + g / 1000)
    return out


def _t_first_output(r: dict) -> float | None:
    if "t_first_output" in r:
        return r["t_first_output"]
    return r.get("t_first")


def summarize(records: Iterable[dict], warmup_s: float, duration_s: float, slo: SLO,
              max_tokens: int) -> dict[str, Any]:
    records = list(records)
    w0, w1 = warmup_s, warmup_s + duration_s
    inwin = [r for r in records if w0 <= r["t_send"] < w1]
    ok = [r for r in inwin if r["status"] == "ok"]

    ttft = [(r["t_first"] - r["t_send"]) * 1000 for r in ok]
    ttfo: list[float] = []
    has_ttfo = False
    for r in ok:
        t_fo = _t_first_output(r)
        if (r.get("reasoning_chunks") or 0) > 0 or t_fo is None or abs(t_fo - r["t_first"]) > 1e-6:
            has_ttfo = True
        if t_fo is not None:
            ttfo.append((t_fo - r["t_send"]) * 1000)
    e2e = [r["t_end"] - r["t_send"] for r in ok]
    itl = [g for r in ok for g in (r.get("gaps_ms") or [])]
    tpot = []
    for r in ok:
        n = r.get("completion_tokens") or r.get("chunks") or 0
        if n > 1 and r.get("t_last") is not None:
            tpot.append((r["t_last"] - r["t_first"]) * 1000 / (n - 1))

    # Throughput over the window: tokens and completions that landed inside it.
    toks_in_window = 0.0
    for r in records:
        times = _token_times(r)
        if not times:
            continue
        per_chunk = (r.get("completion_tokens") or len(times)) / len(times)
        toks_in_window += per_chunk * sum(1 for t in times if w0 <= t < w1)
    done_in_window = sum(1 for r in records if r["status"] == "ok" and r.get("t_end") is not None
                         and w0 <= r["t_end"] < w1)

    # SLO: a request passes if its TTFT, mean TPOT, and optional TTFO / per-request ITL p99 meet targets.
    passed = 0
    for r in ok:
        n = r.get("completion_tokens") or r.get("chunks") or 0
        t_first = (r["t_first"] - r["t_send"]) * 1000
        tp = (r["t_last"] - r["t_first"]) * 1000 / (n - 1) if n > 1 and r.get("t_last") is not None else 0
        ok_slo = t_first <= slo.ttft_ms and tp <= slo.itl_ms
        if ok_slo and slo.ttfo_ms is not None:
            t_fo = _t_first_output(r)
            ok_slo = t_fo is not None and (t_fo - r["t_send"]) * 1000 <= slo.ttfo_ms
        if ok_slo and slo.itl_p99_ms is not None:
            gaps = r.get("gaps_ms") or []
            req_p99 = pct(gaps, 99) if gaps else 0.0
            ok_slo = req_p99 is None or req_p99 <= slo.itl_p99_ms
        if ok_slo:
            passed += 1

    out_tokens = [r.get("completion_tokens") for r in ok if r.get("completion_tokens") is not None]
    in_tokens = [r.get("prompt_tokens") for r in ok if r.get("prompt_tokens") is not None]
    mean_out = sum(out_tokens) / len(out_tokens) if out_tokens else None
    mean_in = sum(in_tokens) / len(in_tokens) if in_tokens else None

    res: dict[str, Any] = {
        "requests": len(inwin),
        "ok": len(ok),
        "errors": sum(1 for r in inwin if r["status"] == "error"),
        "incomplete": sum(1 for r in records if r["status"] == "incomplete"),
        "sent_total": len(records),
        "mean_prompt_tokens": mean_in,
        "mean_output_tokens": mean_out,
        "output_length_ok": None if mean_out is None else mean_out >= 0.98 * max_tokens,
        **_stats("ttft_ms", ttft),
        **(_stats("ttfo_ms", ttfo) if has_ttfo else {}),
        **_stats("itl_ms", itl),
        **_stats("tpot_ms", tpot),
        **_stats("e2e_s", e2e),
        "system_out_tok_s": toks_in_window / duration_s,
        "system_req_s": done_in_window / duration_s,
        "slo_attainment": (passed / len(inwin)) if inwin else None,
        "offered_req_s": len(inwin) / duration_s,
    }
    # Speeds a reader compares directly.
    if res["itl_ms_p50"]:
        res["decode_tok_s_per_seq"] = 1000 / res["itl_ms_p50"]
    if res["ttft_ms_p50"] and mean_in:
        res["client_prefill_tok_s"] = mean_in / (res["ttft_ms_p50"] / 1000)

    # Per-request server timings (llama.cpp sends them in every response).
    srv = [r["server"] for r in ok if r.get("server")]
    pp = [s["prompt_n"] / s["prompt_ms"] * 1000 for s in srv if s.get("prompt_ms") and s.get("prompt_n")]
    tg = [s["predicted_n"] / s["predicted_ms"] * 1000 for s in srv if s.get("predicted_ms") and s.get("predicted_n")]
    if pp:
        res["timings_prefill_tok_s_p50"] = pct(pp, 50)
    if tg:
        res["timings_decode_tok_s_per_seq_p50"] = pct(tg, 50)
    cached = [s.get("cache_n", 0) for s in srv]
    if cached and any(cached):
        res["warning_prompt_cache_hits"] = sum(1 for c in cached if c)
    return res


def predict_closed(prompt_tokens: int, output_tokens: int, s_pp: float, s_tg: float) -> dict[str, float]:
    """Closed-loop ceiling from native micro-benchmark speeds (prefill + batched decode)."""
    t_pp = prompt_tokens / s_pp
    t_tg = output_tokens / s_tg
    x = 1 / (t_pp + t_tg)
    return {"pred_req_s": x, "pred_out_tok_s": x * output_tokens, "pred_prefill_share": t_pp / (t_pp + t_tg)}
