"""GPU report for an infer-eval campaign: gpu_levels.csv, gpu-report.md and timelines."""

from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from . import hwmetrics, kernels, ncu, plots
from .analysis import analyze, findings, load_records, model_info, trend_findings
from .trace import load_level

KEY = ("model", "engine", "scenario", "level")
META_KEYS = ("model", "precision", "engine", "scenario", "kind", "level", "prompt_tokens", "output_tokens",
             "concurrency", "rate", "repeat", "duration_s", "warmup_s")


def _n_gpus(manifest: dict) -> int:
    g = manifest.get("gpus")
    return max(1, len([l for l in str(g).splitlines() if l.strip().startswith("GPU")])) if g else 1


def analyze_campaign(root: Path, peak_bw_gbs: float | None = None, peak_tflops: float | None = None,
                     with_plots: bool = True, log=print) -> tuple[list[dict], dict]:
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8")) \
        if (root / "manifest.json").exists() else {}
    n_gpus = _n_gpus(manifest)
    runs, devices = [], None
    infos: dict[tuple[str, str], dict] = {}
    for sp in sorted(root.rglob("summary.json")):
        d = sp.parent
        s = json.loads(sp.read_text(encoding="utf-8"))
        ts = load_level(d, n_gpus)
        if ts is None:
            continue
        if devices is None and ts.meta.get("devices"):
            devices = ts.meta
        key = (s.get("model"), s.get("engine"))
        if key not in infos:
            infos[key] = model_info(manifest, *key)
        recs = load_records(d / "requests.jsonl")
        a = analyze(ts, s, recs, infos[key], peak_bw_gbs, peak_tflops)
        row = {k: s.get(k) for k in META_KEYS}
        row.update({k: s.get(k) for k in ("system_out_tok_s", "system_req_s", "ttft_ms_p50", "itl_ms_p50",
                                          "tpot_ms_p50", "mean_prompt_tokens")})
        row.update({k: v for k, v in a.items() if k != "per_gpu"})
        row["dir"] = str(d.relative_to(root))
        hw = None
        gj = d / "gpu_metrics.json"
        if gj.exists():
            hw = hwmetrics.summarize_capture(d, json.loads(gj.read_text(encoding="utf-8")), log)
            if hw.get("error"):
                row["hw_error"] = hw["error"]
            for k, v in (hw.get("std") or {}).items():
                row[f"hw_{k}"] = v
            if hw.get("sm_idle_share") is not None:
                row["hw_sm_idle_share"] = hw["sm_idle_share"]
            if hw.get("duration_s"):
                row["hw_capture_s"] = hw["duration_s"]
        remote = {}
        for tag, info in hwmetrics.remote_captures(d).items():
            rs = hwmetrics.summarize_capture(d, info, log, tag=tag)
            remote[tag] = {"std": rs.get("std") or {}, "sm_idle_share": rs.get("sm_idle_share"),
                           "duration_s": rs.get("duration_s"), "error": rs.get("error"),
                           "start_s": info.get("start_s"), "overlaps_window": info.get("overlaps_window")}
            for k, v in (rs.get("std") or {}).items():
                row[f"hwr.{tag}.{k}"] = v  # flat copy, for the CSV files
        if remote:
            row["hw_remote"] = remote
        (d / "gpu_analysis.json").write_text(json.dumps(a, indent=2, default=str), encoding="utf-8")
        if with_plots and s.get("repeat") == 1:
            name = "_".join(str(s.get(k)) for k in KEY).replace("/", "-")
            png = plots.timeline(ts, s, recs, root / "gpu_plots" / f"{name}.png",
                                 f"{s.get('model')} · {s.get('engine')} · {s.get('scenario')} · {s.get('level')}",
                                 hw=hw)
            if png:
                row["plot"] = str(png.relative_to(root))
        kj = d / "kernels.json"
        if kj.exists():
            row["kernels"] = kernel_breakdown(d, json.loads(kj.read_text(encoding="utf-8")), log)
        runs.append(row)
    return runs, {"manifest": manifest, "trace_meta": devices or {}}


def kernel_breakdown(d: Path, info: dict, log=print) -> dict | None:
    """Breakdown of a captured level, from its cache or by running `nsys stats` once."""
    cache = d / "kernels_breakdown.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    rep = d / info.get("file", "kernels.nsys-rep")
    if not rep.exists():
        return {"error": info.get("error") or "no .nsys-rep file"}
    if not kernels.available():
        return {"error": "nsys not in PATH: cannot read the capture here"}
    log(f"   nsys stats {rep}")
    kern, mem = kernels.stats(rep)
    b = kernels.breakdown(kern, mem, info.get("capture_s") or info.get("planned_length_s"))
    b["overlaps_window"] = info.get("overlaps_window")
    cache.write_text(json.dumps(b, indent=2), encoding="utf-8")
    return b


def aggregate(runs: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in runs:
        groups[tuple(r.get(k) for k in KEY)].append(r)
    out = []
    for rs in groups.values():
        rs.sort(key=lambda r: r.get("repeat") or 0)
        agg: dict[str, Any] = {k: rs[0].get(k) for k in META_KEYS if k != "repeat"}
        agg["repeats"] = len(rs)
        for k in {k for r in rs for k in r}:
            if k in agg or k in ("repeat", "findings", "kernels", "dir"):
                continue
            vals = [r[k] for r in rs if isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool)]
            if vals:
                agg[k] = statistics.median(vals)
            else:
                agg[k] = next((r[k] for r in rs if r.get(k) is not None), None)
        agg["findings"] = findings(agg, agg, agg.get("trace_source") or "infer-gpu")
        hw_std = {k[3:]: v for k, v in agg.items() if k.startswith("hw_") and isinstance(v, (int, float))}
        if hw_std:
            agg["findings"] += hwmetrics.findings(
                {"std": hw_std, "sm_idle_share": hw_std.get("sm_idle_share")}, agg.get("kind"))
        for tag, rem in (agg.get("hw_remote") or {}).items():
            if rem.get("std"):
                agg["findings"] += [f"[{tag}] {x}" for x in hwmetrics.findings(rem, agg.get("kind"))]
        agg["kernels"] = next((r["kernels"] for r in rs if r.get("kernels")), None)
        out.append(agg)
    return out


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields and k not in ("kernels", "hw_remote"):
                fields.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


def _n(v, fmt="{:.0f}"):
    return "–" if v is None else fmt.format(v)


def _pct(v):
    return "–" if v is None else f"{v:.0%}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _sort_key(r):
    return (r.get("prompt_tokens") or 0, r.get("output_tokens") or 0, r.get("concurrency") or 0, r.get("rate") or 0)


def build(root: Path, peak_bw_gbs: float | None = None, peak_tflops: float | None = None,
          with_plots: bool = True, log=print) -> Path:
    root = Path(root)
    runs, ctx = analyze_campaign(root, peak_bw_gbs, peak_tflops, with_plots, log)
    _write_csv(root / "gpu_runs.csv", runs)
    agg = aggregate(runs)
    _write_csv(root / "gpu_levels.csv", agg)
    md = [f"# GPU behaviour — {root.name}", ""]
    meta = ctx["trace_meta"] or ctx["manifest"].get("gpu_devices") or {}
    if meta.get("devices"):
        sysi = meta.get("system", {})
        md += [f"Driver {sysi.get('driver', '?')}, CUDA {sysi.get('cuda_driver', '?')}. "
               f"Sampling: {meta.get('hz_requested', '?')} Hz requested"
               + (f", {meta['hz_achieved']} Hz achieved" if meta.get("hz_achieved") else "") + ".", ""]
        hosts = any(d.get("host") not in (None, "local") for d in meta["devices"])
        md.append(_table(
            (["Host"] if hosts else []) +
            ["GPU", "Name", "VRAM", "Power limit", "Max SM clock", "Peak memory BW (est.)", "GPM"],
            [([d.get("host", "local")] if hosts else []) +
             [str(d["index"]), d.get("name", "?"),
              _n((d.get("memory_total_mib") or 0) / 1024 if d.get("memory_total_mib") else None, "{:.0f} GiB"),
              _n(d.get("power_limit_w"), "{:.0f} W"), _n(d.get("max_sm_mhz"), "{:.0f} MHz"),
              _n(peak_bw_gbs or d.get("peak_mem_bw_gbs_est"), "{:.0f} GB/s"), "yes" if d.get("gpm") else "no"]
             for d in meta["devices"]]))
        if hosts:
            md += ["", "Remote GPUs are recorded over ssh and placed on this machine's clock through the "
                   "wall clock: keep the nodes NTP-synchronised (`chronyc tracking`). Power and energy are "
                   "summed over all GPUs; the bandwidth roofline uses the sum of the per-GPU peaks."]
        md.append("")
    if not agg:
        md += ["No GPU trace found in this campaign (no NVML recorder and no nvidia-smi during the runs).", ""]
    md += ["Medians over repeats, over the measurement window only (warmup excluded). "
           "*Waiting* = requests waiting for their first token (queue + prefill); *decoding* = only decode "
           "in flight. MBU = weight bytes × decode steps/s ÷ peak bandwidth, a lower bound (KV cache "
           "excluded). NVML utilisation is the share of time *any* kernel ran, not how much of the GPU it "
           "used: SM activity and tensor/DRAM figures need GPM (Hopper or newer).", ""]

    by: dict[tuple, list[dict]] = defaultdict(list)
    for a in agg:
        by[(a["model"], a["engine"], a["scenario"], a["kind"])].append(a)
    order = [sc.get("name") for sc in (ctx["manifest"].get("campaign", {}).get("scenarios") or [])]
    rank = {n: i for i, n in enumerate(order)}
    for (model, engine, scen, kind), rows in sorted(by.items(), key=lambda kv: (
            kv[0][0], kv[0][1], rank.get(kv[0][2], len(rank)), kv[0][2])):
        rows.sort(key=_sort_key)
        prec = rows[0].get("precision")
        md += [f"## {model} · {engine}" + (f" ({prec})" if prec else "") + f" · {scen}", ""]
        energy_col = "J / prompt tok" if kind == "prefill" else "J / output tok"
        md.append(_table(
            ["Level", "Output tok/s", "Power W (p95)", "of limit", "SM clock", "Temp max (°C/min)",
             "Power-capped", "Thermal", energy_col, "Tok/s per W"],
            [[r["level"], _n(r.get("system_out_tok_s"), "{:.1f}"),
              f"{_n(r.get('power_w_mean'))} ({_n(r.get('power_w_p95'))})", _pct(r.get("power_ratio")),
              f"{_n(r.get('sm_mhz_mean'))} ({_pct(r.get('sm_clock_ratio'))})",
              f"{_n(r.get('temp_c_max'))} ({_n(r.get('temp_slope_c_per_min'), '{:+.1f}')})",
              _pct(r.get("thr_sw_power_cap")),
              _pct(None if r.get("thr_sw_thermal") is None else r["thr_sw_thermal"] + r.get("thr_hw_thermal", 0)),
              _n(r.get("j_per_prompt_tok" if kind == "prefill" else "j_per_out_tok"), "{:.3g}"),
              _n(r.get("out_tok_per_s_per_w"), "{:.2f}")] for r in rows]))
        md.append("")
        roof_head = "Prefill TFLOPS (MFU)" if kind == "prefill" else "Weight BW GB/s (MBU)"

        def roof(r):
            if kind == "prefill":
                return f"{_n(r.get('prefill_tflops'), '{:.1f}')} ({_pct(r.get('mfu'))})"
            return f"{_n(r.get('decode_weight_bw_gbs'), '{:.3g}')} ({_pct(r.get('mbu'))})"
        md.append(_table(
            ["Level", "NVML util", "SM active", "Tensor", "DRAM BW", "Idle in flight", "Waiting / decoding",
             "Power waiting / decoding", roof_head, "VRAM peak"],
            [[r["level"], _n(r.get("util_pct_mean"), "{:.0f} %"), _n(r.get("gpm_sm_util_mean"), "{:.0f} %"),
              _n(r.get("gpm_tensor_mean"), "{:.0f} %"), _n(r.get("gpm_dram_bw_mean"), "{:.0f} %"),
              _pct(r.get("idle_in_flight")),
              f"{_pct(r.get('ph_prefill_share'))} / {_pct(r.get('ph_decode_share'))}",
              f"{_n(r.get('ph_prefill_power_w'))} / {_n(r.get('ph_decode_power_w'))} W",
              roof(r), _n((r.get("mem_used_mib_max") or 0) / 1024 if r.get("mem_used_mib_max") else None,
                          "{:.1f} GiB")] for r in rows]))
        md.append("")
        hw_rows = [r for r in rows if any(k.startswith("hw_") for k in r)]
        if hw_rows:
            cap = hw_rows[0].get("hw_capture_s")
            multi = any(r.get("hw_remote") for r in hw_rows)
            md += ["**Hardware units** (Nsight Systems GPU Metrics: % of each unit's peak"
                   + (f", over {cap:.0f} s" if cap else "") + " inside the measurement window"
                   + ("; one line per node" if multi else "") + ")", ""]

            def hw_line(level, host, std, idle):
                return ([level] + ([host] if multi else []) +
                        [_n(std.get("sm_active"), "{:.0f} %"), _n(std.get("sm_issue"), "{:.0f} %"),
                         _n(std.get("tensor_active"), "{:.0f} %"), _n(std.get("dram_read"), "{:.0f} %"),
                         _n(std.get("dram_write"), "{:.0f} %"), _n(std.get("warps_in_flight"), "{:.0f} %"),
                         _pct(idle), f"{_n(std.get('pcie_rx'), '{:.0f}')} / {_n(std.get('pcie_tx'), '{:.0f}')}"])
            lines = []
            for r in hw_rows:
                local = {k[3:]: v for k, v in r.items() if k.startswith("hw_") and isinstance(v, (int, float))}
                if local:
                    lines.append(hw_line(r["level"], "local", local, r.get("hw_sm_idle_share")))
                for tag, rem in (r.get("hw_remote") or {}).items():
                    lines.append(hw_line(r["level"], tag, rem.get("std") or {}, rem.get("sm_idle_share")))
            md.append(_table(
                ["Level"] + (["Host"] if multi else []) +
                ["SM active", "SM issue", "Tensor active", "DRAM read", "DRAM write", "Warps in flight",
                 "SMs idle", "PCIe RX / TX"], lines))
            md.append("")
        for r in rows:
            if r.get("hw_error"):
                md += [f"> GPU metrics `{r['level']}`: {r['hw_error']}", ""]
            for tag, rem in (r.get("hw_remote") or {}).items():
                if rem.get("error"):
                    md += [f"> GPU metrics `{r['level']}` on {tag}: {rem['error']}", ""]
        notes = [(r["level"], f) for r in rows for f in r["findings"]]
        trend = trend_findings(rows) if kind in ("decode", "closed", "open") else []
        if notes or trend:
            md += ["**Diagnosis**", ""]
            md += [f"- {t}" for t in trend]
            md += [f"- `{lvl}` — {f}" for lvl, f in notes]
            md.append("")
        kk = [r for r in rows if r.get("kernels") and not r["kernels"].get("error")]
        if kk:
            md += kernel_tables(kk)
        errs = [r for r in rows if r.get("kernels") and r["kernels"].get("error")]
        for r in errs:
            md += [f"> Kernel capture `{r['level']}`: {r['kernels']['error']}", ""]
        figs = [r for r in rows if r.get("plot")]
        if figs:
            md += ["<details><summary>Timelines (repeat 1)</summary>", ""]
            md += [f"![{r['level']}]({r['plot']})" for r in figs]
            md += ["", "</details>", ""]
    reps = sorted((root / "ncu").glob("*.ncu-rep")) if (root / "ncu").is_dir() else []
    if reps:
        md += ncu_section(reps, log)
    out = root / "gpu-report.md"
    out.write_text("\n".join(md), encoding="utf-8")
    return out


def ncu_section(reps: list[Path], log=print) -> list[str]:
    md = ["## Hardware units per kernel (Nsight Compute)", "",
          "Each kernel replayed under Nsight Compute: % of each unit's peak, time-weighted over the profiled "
          "launches. Verdicts: *occupancy-bound*, no unit above 60 % and fewer than 25 % of the warp slots "
          "used (too few warps to hide latency; the occupancy columns say why); *latency-bound*, no unit above "
          "40 % although warps are there; *memory-* / *compute-bound*, one side clearly ahead. Occupancy: "
          "theoretical (what registers, shared memory and block size allow) / achieved. *Blocks/SM*: the "
          "smallest of the per-resource limits; *grid* when the grid has fewer blocks than the SMs could hold "
          "(waves < 1). Durations are those of the replayed kernels, not of the served load.", ""]
    for rep in reps:
        r = ncu.load_report(rep)
        md += [f"### {rep.stem}", ""]
        if r.get("error"):
            md += [f"> {r['error']}", ""]
            continue
        if r.get("note"):
            md += [f"> {r['note']}", ""]
        md.append(_table(
            ["Kernel", "Category", "Time share", "Launches", "SM", "Memory", "DRAM", "L2", "Tensor",
             "Occupancy (th. / ach.)", "Blocks/SM", "Limited by", "Waves", "Verdict"],
            [[f"`{k['name'][:70]}`", k["category"], _pct(k["share"]), str(k["launches"]),
              _n(k.get("sm_pct"), "{:.0f} %"), _n(k.get("memory_pct"), "{:.0f} %"), _n(k.get("dram_pct"), "{:.0f} %"),
              _n(k.get("l2_pct"), "{:.0f} %"), _n(k.get("tensor_pct"), "{:.0f} %"),
              f"{_n(k.get('occupancy_theoretical_pct'), '{:.0f} %')} / {_n(k.get('occupancy_pct'), '{:.0f} %')}",
              _n(k.get("blocks_per_sm"), "{:.0f}"), ncu.limiter_label(k), _n(k.get("waves"), "{:.2f}"),
              k["bound"]] for k in r["kernels"][:12]]))
        md.append("")
        for k in r["kernels"][:12]:
            if k["share"] < 0.05 and k["bound"] != "occupancy-bound":
                continue
            notes = ncu.occupancy_notes(k)
            if notes:
                md += [f"<details><summary>Occupancy — <code>{k['name'][:80]}</code> "
                       f"({_pct(k['share'])}, {k['bound']})</summary>", ""]
                md += [f"- {n}" for n in notes]
                md += ["", "</details>", ""]
    return md


def kernel_tables(rows: list[dict]) -> list[str]:
    cats: list[str] = []
    for r in rows:
        for c in r["kernels"]["categories"]:
            if c not in cats:
                cats.append(c)
    md = ["**Where GPU time goes** (Nsight Systems capture"
          + (", inside the measurement window" if any(r["kernels"].get("overlaps_window") for r in rows)
             else ", end of warmup") + ")", ""]
    md.append(_table(
        ["Level", "Kernel time / wall", "Launches/s", "Mean kernel", *cats],
        [[r["level"], _pct(r["kernels"].get("kernel_time_per_wall")),
          _n(r["kernels"].get("launches_per_s")), _n(r["kernels"].get("mean_kernel_us"), "{:.0f} µs"),
          *[_pct(r["kernels"]["categories"].get(c, {}).get("share")) for c in cats]] for r in rows]))
    md.append("")
    for r in rows:
        top = r["kernels"].get("top", [])[:5]
        if top:
            md += [f"<details><summary>Top kernels — {r['level']}</summary>", ""]
            md.append(_table(["Kernel", "Category", "Share", "Calls", "Avg"],
                             [[f"`{t['name'][:90]}`", t["category"], _pct(t["share"]), str(t["instances"]),
                               _n(t["avg_us"], "{:.1f} µs")] for t in top]))
            md += ["", "</details>", ""]
    return md
