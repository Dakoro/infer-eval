"""GPU behaviour over one measurement window, aligned on the requests that ran in it."""

from __future__ import annotations

import bisect
import glob
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .nvml import LIMITING
from .trace import Trace, TraceSet

GPM_COLS = ("gpm_sm_util", "gpm_sm_occ", "gpm_tensor", "gpm_dram_bw", "gpm_fp16", "gpm_fp32")


# ------------------------------------------------------------------ helpers
def pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def mean(values: Iterable[float | None]) -> float | None:
    v = [x for x in values if x is not None]
    return sum(v) / len(v) if v else None


def _slope_per_min(ts: list[float], ys: list[float | None]) -> float | None:
    pts = [(t, y) for t, y in zip(ts, ys) if y is not None]
    if len(pts) < 3 or pts[-1][0] - pts[0][0] < 5:
        return None
    mt = sum(t for t, _ in pts) / len(pts)
    my = sum(y for _, y in pts) / len(pts)
    den = sum((t - mt) ** 2 for t, _ in pts)
    return None if not den else sum((t - mt) * (y - my) for t, y in pts) / den * 60


# ------------------------------------------------------------ window stats
def window_stats(tr: Trace, lo: float, hi: float, device: dict[str, Any]) -> dict[str, Any]:
    """Statistics of one GPU between trace times lo and hi."""
    idx = [i for i, t in enumerate(tr.t) if lo <= t < hi]
    out: dict[str, Any] = {"gpu": tr.gpu, "samples": len(idx)}
    if len(idx) < 2:
        return out
    ts = [tr.t[i] for i in idx]
    span = ts[-1] - ts[0]
    out["hz"] = (len(idx) - 1) / span if span > 0 else None

    def vals(c):
        col = tr.col(c)
        return [col[i] for i in idx]

    def present(c):
        return [v for v in vals(c) if v is not None]

    for c in ("util_pct", "power_w", "sm_mhz", "mem_mhz", "temp_c", *GPM_COLS):
        v = present(c)
        if v:
            out[f"{c}_mean"] = sum(v) / len(v)
    for c in ("power_w", "util_pct"):
        v = present(c)
        if v:
            out[f"{c}_p95"] = pct(v, 95)
    if present("sm_mhz"):
        out["sm_mhz_min"] = min(present("sm_mhz"))
    mem_clks = [v for v in present("mem_mhz") if v > 0]
    if mem_clks:
        out["mem_mhz_min"] = min(mem_clks)
        out["mem_mhz_max"] = max(mem_clks)
        out["mem_mhz_values"] = sorted({int(round(v)) for v in mem_clks})
        ref_mem = max(out["mem_mhz_max"], device.get("max_mem_mhz") or 0)
        if ref_mem > 0:
            out["mem_clock_ref_mhz"] = ref_mem
            out["mem_clock_ratio_min"] = out["mem_mhz_min"] / ref_mem
            out["mem_mhz_drop_share"] = sum(1 for v in mem_clks if v < 0.90 * ref_mem) / len(mem_clks)
    pstate_pts = [(t, int(round(v))) for t, v in zip(ts, vals("pstate")) if v is not None]
    if pstate_pts:
        ps_only = [p for _, p in pstate_pts]
        out["pstate_values"] = sorted(set(ps_only))
        out["pstate_non_p0_share"] = sum(1 for p in ps_only if p != 0) / len(ps_only)
        transitions: list[dict[str, Any]] = []
        prev_p = pstate_pts[0][1]
        for t_s, cur_p in pstate_pts[1:]:
            if cur_p != prev_p:
                transitions.append({"t": t_s, "from": prev_p, "to": cur_p})
                prev_p = cur_p
        out["pstate_transitions"] = transitions
        out["pstate_transition_count"] = len(transitions)
    if present("temp_c"):
        out["temp_c_max"] = max(present("temp_c"))
        out["temp_c_end"] = present("temp_c")[-1]
        out["temp_slope_c_per_min"] = _slope_per_min(ts, vals("temp_c"))
    if present("mem_used_mib"):
        out["mem_used_mib_max"] = max(present("mem_used_mib"))

    # Energy: the driver's counter when it agrees with the power readings, else the integral
    # of power. Some GPUs (seen on an RTX 4070 Laptop) report a counter ~4x too fast.
    window = hi - lo
    e = [(t, v) for t, v in zip(ts, vals("energy_j")) if v is not None]
    p = [(t, v) for t, v in zip(ts, vals("power_w")) if v is not None]
    e_counter = e_power = None
    if len(e) >= 2 and e[-1][0] > e[0][0]:
        e_counter = (e[-1][1] - e[0][1]) * window / (e[-1][0] - e[0][0])
    if len(p) >= 2 and p[-1][0] > p[0][0]:
        integral = sum((p[i + 1][0] - p[i][0]) * (p[i + 1][1] + p[i][1]) / 2 for i in range(len(p) - 1))
        e_power = integral * window / (p[-1][0] - p[0][0])
    if e_counter is not None and e_power:
        out["energy_counter_ratio"] = e_counter / e_power
    if e_counter is not None and (not e_power or 0.8 <= e_counter / e_power <= 1.25):
        out["energy_j"], out["energy_source"] = e_counter, "counter"
    elif e_power is not None:
        out["energy_j"] = e_power
        out["energy_source"] = "power integral" + (" (counter inconsistent)" if e_counter is not None else "")

    # How often the driver really refreshes power/utilisation/clocks (often 0.1-1 s): sampling
    # faster only repeats values, and shorter events are averaged away.
    for c in ("power_w", "util_pct"):
        v = vals(c)
        ch = [ts[i] for i in range(1, len(v)) if v[i] is not None and v[i] != v[i - 1]]
        if len(ch) >= 5:
            gaps = sorted(b - a for a, b in zip(ch, ch[1:]))
            out[f"{c}_refresh_s"] = gaps[len(gaps) // 2]

    # Clock-event reasons: share of samples where each limiting reason was active.
    masks = [int(m) for m in present("clk_reasons")]
    if masks:
        from .nvml import REASONS
        bit = {n: b for b, n in REASONS.items()}
        for name in LIMITING:
            out[f"thr_{name}"] = sum(1 for m in masks if m & bit[name]) / len(masks)
        any_bits = sum(bit[n] for n in LIMITING)
        out["thr_any"] = sum(1 for m in masks if m & any_bits) / len(masks)
        out["clk_idle_share"] = sum(1 for m in masks if m & bit["idle"]) / len(masks)
        out["clk_app_clocks_share"] = sum(1 for m in masks if m & bit["app_clocks"]) / len(masks)
        out["clk_idle_with_app_clocks_share"] = (
            sum(1 for m in masks if (m & bit["idle"]) and (m & bit["app_clocks"])) / len(masks)
        )

    rx = present("gpm_pcie_rx_mibs") or present("pcie_rx_mibs")
    tx = present("gpm_pcie_tx_mibs") or present("pcie_tx_mibs")
    if rx:
        out["pcie_rx_mibs_mean"] = sum(rx) / len(rx)
    if tx:
        out["pcie_tx_mibs_mean"] = sum(tx) / len(tx)

    # Ratios to the device's limits.
    ref_clock = device.get("boost_sm_mhz") or device.get("max_sm_mhz")
    if out.get("sm_mhz_mean") and ref_clock:
        out["sm_clock_ratio"] = out["sm_mhz_mean"] / ref_clock
    if out.get("power_w_mean") and device.get("power_limit_w"):
        out["power_ratio"] = out["power_w_mean"] / device["power_limit_w"]
    if out.get("mem_used_mib_max") and device.get("memory_total_mib"):
        out["mem_used_ratio"] = out["mem_used_mib_max"] / device["memory_total_mib"]
    return out


# ------------------------------------------------------------------ phases
@dataclass
class Phases:
    """Request counts as step functions of time (relative to the level start)."""

    sends: list[float]
    first: list[float]  # end of "waiting for the first token" (queue + prefill)
    ends: list[float]

    @classmethod
    def from_records(cls, records: Iterable[dict]) -> "Phases":
        s, f, e = [], [], []
        for r in records:
            if r.get("t_send") is None or r.get("t_end") is None:
                continue
            s.append(r["t_send"])
            f.append(r["t_first"] if r.get("t_first") is not None else r["t_end"])
            e.append(r["t_end"])
        return cls(sorted(s), sorted(f), sorted(e))

    def at(self, tau: float) -> tuple[int, int]:
        """(requests waiting for their first token, requests decoding) at time tau."""
        sent = bisect.bisect_right(self.sends, tau)
        first = bisect.bisect_right(self.first, tau)
        done = bisect.bisect_right(self.ends, tau)
        return sent - first, first - done


def phase_stats(tr: Trace, lo: float, hi: float, t0: float, ph: Phases) -> dict[str, Any]:
    """GPU metrics conditioned on what the requests were doing at each sample."""
    buckets: dict[str, list[int]] = {"prefill": [], "decode": [], "none": []}
    inflight = []
    for i, t in enumerate(tr.t):
        if not (lo <= t < hi):
            continue
        w, d = ph.at(t - t0)
        inflight.append(w + d)
        buckets["prefill" if w > 0 else "decode" if d > 0 else "none"].append(i)
    n = sum(len(v) for v in buckets.values())
    if not n:
        return {}
    out: dict[str, Any] = {"inflight_mean": sum(inflight) / len(inflight)}
    for name, ids in buckets.items():
        out[f"ph_{name}_share"] = len(ids) / n
        for c in ("power_w", "util_pct", "sm_mhz", "gpm_sm_util", "gpm_tensor", "gpm_dram_bw"):
            col = tr.col(c)
            m = mean(col[i] for i in ids)
            if m is not None:
                out[f"ph_{name}_{c}"] = m
    # GPU idle while work is in flight: time spent outside the GPU (HTTP, tokenisation,
    # scheduling, CPU sampling). GPM's SM activity is exact over its interval; NVML's
    # utilisation is averaged by the driver over 1/6 s to 1 s, so it blurs short gaps.
    busy_ids = buckets["prefill"] + buckets["decode"]
    if busy_ids:
        if tr.has("gpm_sm_util"):
            col, thr, src = tr.col("gpm_sm_util"), 5.0, "gpm_sm_util"
        else:
            col, thr, src = tr.col("util_pct"), 10.0, "util_pct"
        v = [col[i] for i in busy_ids if col[i] is not None]
        if v:
            out["idle_in_flight"] = sum(1 for x in v if x < thr) / len(v)
            out["idle_in_flight_source"] = src
    return out


# ---------------------------------------------------------------- roofline
# Bits per weight, used only when the weights file is not on this machine.
BITS = [
    (r"^(f32|fp32|float32)$", 32), (r"^(bf16|f16|fp16|float16|half)$", 16),
    (r"^q8_0$", 8.5), (r"(fp8|f8|e4m3|e5m2|int8|w8a8|w8a16|q8)", 8), (r"^q6_k", 6.5625),
    (r"^q5_1", 6), (r"^q5", 5.5), (r"^q4_k_m", 4.85), (r"^q4_1", 5), (r"^(q4_0|q4_k|q4_k_s)", 4.5),
    (r"^iq4", 4.25), (r"(awq|gptq|int4|w4a16|mxfp4|nf4)", 4.25), (r"nvfp4", 4.5), (r"^q3", 3.9),
    (r"^(q2|iq2)", 2.6), (r"^(q1|iq1|tq1)", 1.125),
]


def bits_per_weight(precision: str | None) -> float | None:
    p = (precision or "").lower()
    for pat, b in BITS:
        if re.search(pat, p):
            return b
    return None


def weights_bytes(path: str | None) -> tuple[int | None, str | None]:
    """Size of the model weights if they are on this machine (GGUF file, local dir, HF cache)."""
    if not path:
        return None, None
    p = os.path.expanduser(path)
    split = re.match(r"^(.*)-\d{5}-of-(\d{5})\.gguf$", p)
    if split and os.path.isfile(p):  # split GGUF: every shard holds weights
        shards = glob.glob(f"{split.group(1)}-*-of-{split.group(2)}.gguf")
        return sum(os.path.getsize(f) for f in shards), f"{len(shards)} GGUF shards"
    if os.path.isfile(p):
        return os.path.getsize(p), "file"
    files: list[str] = []
    if os.path.isdir(p):
        files = glob.glob(os.path.join(p, "*.safetensors")) or glob.glob(os.path.join(p, "*.bin"))
    elif re.match(r"^[\w.-]+/[\w.-]+$", path):
        hub = os.path.expanduser(os.environ.get("HF_HOME", "~/.cache/huggingface"))
        snap = os.path.join(hub, "hub", "models--" + path.replace("/", "--"), "snapshots", "*")
        files = glob.glob(os.path.join(snap, "*.safetensors"))
        # Several snapshots of the same repo: keep the most recent one.
        if files:
            latest = max({os.path.dirname(f) for f in files}, key=os.path.getmtime)
            files = [f for f in files if os.path.dirname(f) == latest]
    if files:
        return sum(os.path.getsize(os.path.realpath(f)) for f in files), "files"
    return None, None


def model_info(manifest: dict, model: str, engine: str) -> dict[str, Any]:
    for m in (manifest.get("campaign") or {}).get("models") or []:
        if m.get("name") != model:
            continue
        art = (m.get("artifacts") or {}).get(engine) or {}
        size, src = weights_bytes(art.get("path"))
        params = m.get("params_b")
        if size is None and params and bits_per_weight(art.get("precision")):
            size, src = params * 1e9 * bits_per_weight(art.get("precision")) / 8, "params x precision"
        active = m.get("active_params_b")
        info = {"params_b": params, "active_params_b": active, "precision": art.get("precision"),
                "weights_bytes": size, "weights_source": src}
        # MoE: a token reads only the routed experts (plus the shared layers counted in the
        # active parameters), so the bytes read per step scale with active / total.
        if size and active and params and active < params:
            info["step_bytes"] = size * active / params
        return info
    return {}


def roofline(summary: dict, info: dict, peak_bw_gbs: float | None,
             peak_tflops: float | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    kind = summary.get("kind")
    # Bytes read per decode step: all weights for a dense model, the active experts for a MoE
    # (a lower bound with several users, whose tokens are routed to different experts).
    wb = info.get("step_bytes") or info.get("weights_bytes")
    if kind in ("decode", "closed", "open"):
        # Each decode step reads every weight once; all running sequences share the step.
        # TPOT (first to last token / tokens) is immune to several tokens arriving per chunk.
        step_ms = summary.get("tpot_ms_p50") or summary.get("itl_ms_p50")
        if wb and step_ms:
            bw = wb * 1000 / step_ms / 1e9
            out["decode_weight_bw_gbs"] = bw
            if peak_bw_gbs:
                out["mbu"] = bw / peak_bw_gbs
    if kind == "prefill":
        tok_s = (summary.get("timings_prefill_tok_s_p50") or summary.get("srv_prefill_tok_s")
                 or summary.get("client_prefill_tok_s"))
        params = info.get("active_params_b") or info.get("params_b")
        if tok_s and params:
            tf = 2 * params * 1e9 * tok_s / 1e12  # 2 FLOPs per weight per token, attention excluded
            out["prefill_tflops"] = tf
            if peak_tflops:
                out["mfu"] = tf / peak_tflops
    return out


# ----------------------------------------------------------------- combine
def aggregate_gpus(per_gpu: list[dict]) -> dict[str, Any]:
    """One row for all GPUs of a level: power and energy summed, the rest averaged or maxed."""
    if not per_gpu:
        return {}
    if len(per_gpu) == 1:
        return {k: v for k, v in per_gpu[0].items() if k != "gpu"}
    out: dict[str, Any] = {"gpus": len(per_gpu)}
    keys = {k for g in per_gpu for k in g if k != "gpu"}
    _max_keys = {
        "mem_used_ratio", "mem_clock_ref_mhz", "mem_mhz_drop_share",
        "pstate_non_p0_share", "pstate_transition_count",
        "clk_idle_share", "clk_app_clocks_share", "clk_idle_with_app_clocks_share",
    }
    for k in keys:
        if k in ("mem_mhz_values", "pstate_values"):
            out[k] = sorted({x for g in per_gpu for x in (g.get(k) or [])})
            continue
        if k == "pstate_transitions":
            out[k] = [tr for g in per_gpu for tr in (g.get(k) or [])]
            continue
        vals = [g[k] for g in per_gpu if isinstance(g.get(k), (int, float)) and not isinstance(g.get(k), bool)]
        if not vals:
            out[k] = next((g[k] for g in per_gpu if k in g), None)
        elif k in ("power_w_mean", "power_w_p95", "energy_j", "pcie_rx_mibs_mean", "pcie_tx_mibs_mean"):
            out[k] = sum(vals)
        elif k.endswith("_max") or k.startswith("thr_") or k in _max_keys:
            out[k] = max(vals)
        elif k.endswith("_min"):
            out[k] = min(vals)
        else:
            out[k] = sum(vals) / len(vals)
    utils = [g.get("util_pct_mean") for g in per_gpu if g.get("util_pct_mean") is not None]
    powers = [g.get("power_w_mean") for g in per_gpu if g.get("power_w_mean") is not None]
    if len(utils) > 1:
        out["util_spread_pct"] = max(utils) - min(utils)
    if len(powers) > 1 and max(powers):
        out["power_spread_ratio"] = (max(powers) - min(powers)) / max(powers)
    return out


def efficiency(summary: dict, agg: dict) -> dict[str, Any]:
    out: dict[str, Any] = {}
    e, dur = agg.get("energy_j"), summary.get("duration_s")
    if not e or not dur:
        return out
    out_tok = (summary.get("system_out_tok_s") or 0) * dur
    reqs = (summary.get("system_req_s") or 0) * dur
    if out_tok:
        out["j_per_out_tok"] = e / out_tok
    if reqs:
        out["j_per_req"] = e / reqs
        if summary.get("kind") == "prefill" and summary.get("mean_prompt_tokens"):
            out["j_per_prompt_tok"] = e / (reqs * summary["mean_prompt_tokens"])
    if agg.get("power_w_mean") and summary.get("system_out_tok_s"):
        out["out_tok_per_s_per_w"] = summary["system_out_tok_s"] / agg["power_w_mean"]
    return out


def analyze(ts: TraceSet, summary: dict, records: list[dict] | None, info: dict | None = None,
            peak_bw_gbs: float | None = None, peak_tflops: float | None = None) -> dict[str, Any]:
    """Everything known about the GPU during one level run."""
    info = info or {}
    warm, dur = summary.get("warmup_s") or 0.0, summary.get("duration_s")
    if ts.aligned and summary.get("t0_perf") is not None:
        t0 = summary["t0_perf"]
    else:  # legacy trace, or a run without t0: the first sample stands for the level start
        t0 = min((tr.t[0] for tr in ts.traces.values() if tr.t), default=0.0)
    if dur is None:
        lo, hi = t0 + warm, max((tr.t[-1] for tr in ts.traces.values() if tr.t), default=t0) + 1e-9
    else:
        lo, hi = t0 + warm, t0 + warm + dur

    per_gpu = []
    ph = Phases.from_records(records) if records else None
    for g, tr in sorted(ts.traces.items()):
        st = window_stats(tr, lo, hi, ts.device(g))
        if ph and ts.aligned:
            st.update(phase_stats(tr, lo, hi, t0, ph))
        per_gpu.append(st)
    agg = aggregate_gpus(per_gpu)
    # Per-GPU peak; with tensor parallelism every traced GPU reads its share of the weights,
    # so the roofline is the sum over the GPUs (local and remote nodes).
    if peak_bw_gbs:
        peak_bw = peak_bw_gbs * max(1, len(ts.traces))
    else:
        bws = [ts.device(g).get("peak_mem_bw_gbs_est") for g in ts.traces]
        peak_bw = sum(bws) if bws and all(bws) else None
    if peak_tflops:
        peak_tflops = peak_tflops * max(1, len(ts.traces))
    res: dict[str, Any] = {
        "trace_source": ts.source, "aligned": ts.aligned,
        "hz_requested": ts.meta.get("hz_requested"), "hz_achieved": ts.meta.get("hz_achieved"),
        "peak_mem_bw_gbs": peak_bw, "peak_tflops": peak_tflops,
        "weights_bytes": info.get("weights_bytes"), "weights_source": info.get("weights_source"),
        "step_bytes": info.get("step_bytes"), "gpus_traced": len(ts.traces),
        **agg, **efficiency(summary, agg), **roofline(summary, info, peak_bw, peak_tflops),
    }
    res["per_gpu"] = per_gpu
    res["findings"] = findings(res, summary, ts.source)
    return res


# ---------------------------------------------------------------- findings
def findings(r: dict, s: dict, source: str = "infer-gpu") -> list[str]:
    """Plain-language diagnosis of one level run. Thresholds are deliberately conservative."""
    f: list[str] = []
    if r.get("samples", 0) < 2:
        return ["No GPU samples inside the measurement window."]
    if source == "nvidia-smi":
        f.append("1 Hz nvidia-smi trace aligned to about ±1 s: phase figures are not computed. "
                 "Rerun with infer-gpu installed for request-aligned sampling.")
    req, ach = r.get("hz_requested"), r.get("hz")
    if req and ach and ach < 0.7 * req:
        f.append(f"Recorder reached {ach:.0f} Hz of the {req:.0f} Hz requested: lower --hz or check CPU load.")

    ratio = r.get("energy_counter_ratio")
    if ratio is not None and not 0.8 <= ratio <= 1.25:
        f.append(f"The driver's energy counter runs {ratio:.1f}x the power readings: it is unreliable on this GPU, "
                 "so energy figures use the integral of power instead.")
    refresh = r.get("power_w_refresh_s") or r.get("util_pct_refresh_s")
    hz = r.get("hz")
    if refresh and hz and refresh > 2.5 / hz:
        f.append(f"NVML refreshes power, utilisation and clocks only every {refresh:.1f} s on this GPU: events "
                 f"shorter than that are averaged away (sampling at {1 / refresh:.0f}-{2 / refresh:.0f} Hz is "
                 "enough). Use Nsight GPU Metrics for finer timing.")
    sm_r, pw, pw_r = r.get("sm_clock_ratio"), r.get("power_w_mean"), r.get("power_ratio")
    cap = r.get("thr_sw_power_cap", 0)
    if cap > 0.2:
        txt = f"Power-capped {cap:.0%} of the window"
        if sm_r:
            txt += f"; SM clock averaged {sm_r:.0%} of its maximum"
        if pw and pw_r:
            txt += f", at {pw:.0f} W ({pw_r:.0%} of the limit)"
        f.append(txt + ". Throughput here is bounded by the power limit, not by the kernels.")
    therm = r.get("thr_sw_thermal", 0) + r.get("thr_hw_thermal", 0)
    if therm > 0.01:
        txt = f"Thermal slowdown {therm:.0%} of the window (max {r.get('temp_c_max', 0):.0f} °C"
        if sm_r:
            txt += f", SM clock at {sm_r:.0%} of boost"
        if pw_r:
            txt += f", power at {pw_r:.0%} of the limit"
        f.append(txt + "): cooling, not power, limits the clocks; results depend on room and chassis "
                 "temperature. Lock the clocks (nvidia-smi -lgc) for comparable runs.")
    hw = r.get("thr_hw_slowdown", 0) + r.get("thr_hw_power_brake", 0)
    if hw > 0.01:
        f.append(f"Hardware slowdown or power brake {hw:.0%} of the window: the board protected itself "
                 "(power supply, temperature). Figures are not representative.")
    slope = r.get("temp_slope_c_per_min")
    if slope is not None and slope > 1.0:
        f.append(f"Temperature still rising by {slope:.1f} °C/min in the window: thermal steady state "
                 "was not reached during warmup, so longer runs may be slower.")

    active = (
        (r.get("util_pct_p95") or 0) >= 10
        or (r.get("util_pct_mean") or 0) >= 5
        or (r.get("gpm_sm_util_mean") or 0) >= 5
        or (r.get("inflight_mean") or 0) > 0
        or (s.get("system_req_s") or 0) > 0
        or (s.get("system_out_tok_s") or 0) > 0
        or (s.get("requests") or 0) > 0
    )
    mem_min = r.get("mem_mhz_min")
    mem_ref = r.get("mem_clock_ref_mhz") or r.get("mem_mhz_max")
    mem_drop = r.get("mem_mhz_drop_share") or 0.0
    if active and mem_min is not None and mem_ref and (mem_drop > 0 or mem_min < 0.90 * mem_ref):
        vals_str = ", ".join(str(v) for v in (r.get("mem_mhz_values") or []))
        f.append(
            f"Memory clock drop during active window: min {mem_min:.0f} MHz vs {mem_ref:.0f} MHz "
            f"({mem_drop:.0%} of samples below 90% of reference; observed: [{vals_str}] MHz). "
            "Transient memory downclocking biases memory-bound measurements even with SM clocks locked (-lgc)."
        )
    pstates = r.get("pstate_values") or []
    non_p0 = r.get("pstate_non_p0_share") or 0.0
    if active and non_p0 > 0:
        ps_str = ", ".join(f"P{p}" for p in pstates)
        n_tr = r.get("pstate_transition_count") or 0
        non_p0_states = [p for p in pstates if p != 0]
        hint = (
            " (P2 is common under default CUDA Force-P2 policy on GeForce GPUs)"
            if non_p0_states == [2]
            else " (transitions to lower P-states such as P5/P8 indicate idle or power-saving dips)"
        )
        f.append(
            f"Non-P0 performance state during active window: {non_p0:.0%} of samples outside P0 "
            f"(observed: [{ps_str}], {n_tr} transition(s)){hint}."
        )
    app_clks = r.get("clk_app_clocks_share") or 0.0
    idle_clk = r.get("clk_idle_share") or 0.0
    idle_with_app = r.get("clk_idle_with_app_clocks_share") or 0.0
    if app_clks > 0 and (idle_with_app > 0 or idle_clk > 0):
        share = idle_with_app if idle_with_app > 0 else idle_clk
        f.append(
            f"Clock-event bit 'idle' (0x1) active in {share:.0%} of samples despite locked clocks "
            f"('app_clocks' 0x2 in {app_clks:.0%}, e.g. nvidia-smi -lgc): indicates host-side launch "
            "gaps or driver idle detection between bursts; locking SM clocks alone does not prevent "
            "memory-clock or P-state drops during gaps."
        )

    idle = r.get("idle_in_flight")
    if idle is not None and idle > 0.25 and (r.get("inflight_mean") or 0) >= 0.5:
        how = "SM activity (GPM)" if r.get("idle_in_flight_source") == "gpm_sm_util" else \
            "NVML utilisation, averaged by the driver over up to 1 s"
        f.append(f"GPU idle in {idle:.0%} of the samples where requests were in flight ({how}): "
                 "time is spent outside the GPU (HTTP, tokenisation, scheduling, CPU sampling).")

    u, smu = r.get("util_pct_mean"), r.get("gpm_sm_util_mean")
    if u is not None and smu is not None and u > 80 and smu < 40:
        f.append(f"NVML reports the GPU busy {u:.0f}% of the time but only {smu:.0f}% of the SMs are "
                 "active: small kernels (decode GEMV, small batches) leave most of the chip unused. "
                 "Utilisation is not efficiency.")
    dram, tens = r.get("gpm_dram_bw_mean"), r.get("gpm_tensor_mean")
    if dram is not None and tens is not None:
        if dram >= 60 and tens < 25:
            f.append(f"Memory-bound: DRAM bandwidth at {dram:.0f}% of peak, tensor cores active {tens:.0f}%.")
        elif tens >= 50:
            f.append(f"Compute-bound: tensor cores active {tens:.0f}%, DRAM bandwidth at {dram:.0f}%.")

    mbu = r.get("mbu")
    n = s.get("concurrency") or 0
    if mbu is not None:
        if mbu > 1.05:
            f.append(f"Weight-read bandwidth above the GPU peak ({mbu:.0%}): the weight size or peak "
                     "bandwidth is wrong (MoE models read only their active experts: give --peak-bw-gbs "
                     "and check the precision).")
        elif mbu >= 0.75:
            f.append(f"Decode reads the weights at {mbu:.0%} of peak memory bandwidth (lower bound, KV cache "
                     "excluded): close to the roofline. Faster per-user decode needs fewer bytes per token "
                     "(quantisation, speculative decoding), not faster kernels.")
        elif mbu < 0.3 and s.get("kind") in ("decode", "closed") and n <= 2:
            f.append(f"Decode at only {mbu:.0%} of the bandwidth roofline with {n} user(s): per-token "
                     "overhead dominates (kernel launches, scheduling, sampling). CUDA graphs or a lighter "
                     "serving path should help more than quantisation.")

    mr = r.get("mem_used_ratio")
    if mr is not None and mr > 0.95:
        note = (" (expected: vLLM and SGLang preallocate the KV cache)" if s.get("engine") in ("vllm", "sglang")
                else ": context or slots cannot grow further")
        f.append(f"VRAM {mr:.0%} full{note}.")
    if r.get("power_spread_ratio", 0) > 0.2 or r.get("util_spread_pct", 0) > 20:
        f.append("Load imbalance between GPUs: power or utilisation differs by more than 20 %.")
    return f


def trend_findings(rows: list[dict]) -> list[str]:
    """Across the levels of one scenario (median rows sorted by concurrency or rate)."""
    f: list[str] = []
    xs = [r for r in rows if r.get("j_per_out_tok")]
    if len(xs) >= 2:
        a, b = xs[0], xs[-1]
        lab = "concurrency" if a.get("concurrency") is not None else "rate"
        if a["j_per_out_tok"] > 1.3 * b["j_per_out_tok"]:
            f.append(f"Energy per output token falls from {a['j_per_out_tok']:.3g} J ({lab} {a.get(lab)}) to "
                     f"{b['j_per_out_tok']:.3g} J ({lab} {b.get(lab)}): batching amortises the weight reads.")
    capped = [r for r in rows if r.get("thr_sw_power_cap", 0) > 0.2]
    if capped and capped[0] is not rows[0]:
        r = capped[0]
        lab = "N" if r.get("concurrency") is not None else "rate"
        f.append(f"The power cap starts to bind at {lab}={r.get('concurrency') or r.get('rate')}: "
                 "beyond it, throughput gains come from efficiency, not clocks.")
    mbus = [r for r in rows if r.get("mbu") is not None]
    if len(mbus) >= 3:
        top = max(mbus, key=lambda r: r["mbu"])
        if top is not mbus[-1] and mbus[-1]["mbu"] < 0.8 * top["mbu"]:
            f.append(f"Weight-read bandwidth peaks at N={top.get('concurrency')} ({top['mbu']:.0%} of peak) and "
                     "falls after: larger batches turn the step compute- or KV-cache-bound.")
    return f


def load_records(path: Path) -> list[dict]:
    import json
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
