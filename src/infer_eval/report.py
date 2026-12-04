"""Aggregate run summaries into summary.csv, native.csv and a Markdown report."""

from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from .analysis import predict_closed

KEY = ("model", "engine", "scenario", "level")


def _load(root: Path) -> tuple[list[dict], list[dict], dict]:
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(root.rglob("summary.json"))]
    native = []
    for p in sorted(root.rglob("native.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        for r in d["rows"]:
            native.append({"model": d["model"], "engine": d["engine"], "precision": d.get("precision"), **r})
    manifest = {}
    if (root / "manifest.json").exists():
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    return runs, native, manifest


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


def aggregate(runs: list[dict]) -> list[dict]:
    """Median over repeats for every numeric field of a level."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in runs:
        groups[tuple(r.get(k) for k in KEY)].append(r)
    out = []
    for _, rs in groups.items():
        first = rs[0]
        agg: dict[str, Any] = {k: first.get(k) for k in
                               ("model", "precision", "engine", "scenario", "kind", "level", "prompt_tokens",
                                "output_tokens", "concurrency", "rate")}
        agg["repeats"] = len(rs)
        for k in first:
            if k in agg or k in ("repeat", "started", "campaign", "machine", "t0_perf"):
                continue
            vals = [r[k] for r in rs if isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool)]
            if vals:
                agg[k] = statistics.median(vals)
                if k == "system_out_tok_s" and len(vals) > 1 and agg[k]:
                    agg["system_out_tok_s_spread_pct"] = (max(vals) - min(vals)) / agg[k] * 100
        if any(r.get("output_length_ok") is False for r in rs):
            agg["output_length_ok"] = False
        out.append(agg)
    return out


def _n(v, fmt="{:.0f}"):
    return "–" if v is None else fmt.format(v)


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def build(root: Path, attainment: float | None = None) -> Path:
    root = Path(root)
    runs, native, manifest = _load(root)
    _write_csv(root / "summary.csv", runs)
    _write_csv(root / "native.csv", native)
    agg = aggregate(runs)
    _write_csv(root / "levels.csv", agg)
    if attainment is None:
        attainment = (manifest.get("campaign", {}).get("slo", {}) or {}).get("attainment", 0.95)

    nat = {(r["model"], r["engine"], r["prompt_tokens"], r["output_tokens"], r["batch"]): r for r in native}
    md = [f"# infer-eval report — {root.name}", ""]
    if manifest:
        c = manifest.get("campaign", {})
        slo_cfg = c.get("slo") or {}
        slo_parts = [f"TTFT ≤ {slo_cfg.get('ttft_ms')} ms", f"ITL ≤ {slo_cfg.get('itl_ms')} ms"]
        if slo_cfg.get("ttfo_ms") is not None:
            slo_parts.append(f"TTFO ≤ {slo_cfg.get('ttfo_ms')} ms")
        if slo_cfg.get("itl_p99_ms") is not None:
            slo_parts.append(f"ITL p99 ≤ {slo_cfg.get('itl_p99_ms')} ms")
        slo_parts.append(f"≥ {attainment:.0%} of requests")
        md += [f"Machine: {c.get('machine')} · GPUs: {manifest.get('gpus') or 'n/a'} · "
               f"SLO: {', '.join(slo_parts)}", ""]
    md += ["Medians over repeats. Speeds in tok/s, latencies in ms unless stated.", ""]

    by: dict[tuple, list[dict]] = defaultdict(list)
    for a in agg:
        by[(a["model"], a["engine"], a["scenario"], a["kind"])].append(a)

    order = [sc.get("name") for sc in (manifest.get("campaign", {}).get("scenarios") or [])]
    rank = {n: i for i, n in enumerate(order)}
    for (model, engine, scen, kind), rows in sorted(by.items(), key=lambda kv: (
            kv[0][0], kv[0][1], rank.get(kv[0][2], len(rank)), kv[0][2])):
        prec = rows[0].get("precision")
        md += [f"## {model} · {engine}" + (f" ({prec})" if prec else "") + f" · {scen}", ""]
        warn = [r["level"] for r in rows if r.get("output_length_ok") is False]
        if warn:
            md += [f"> Output shorter than requested at {', '.join(warn)}: the engine ignored "
                   "max_tokens or ignore_eos, so these figures are not comparable.", ""]
        if kind == "prefill":
            rows.sort(key=lambda r: r["prompt_tokens"])
            md.append(_table(
                ["Prompt tokens", "TTFT p50", "TTFT p95", "Prefill, client", "Prefill, server"],
                [[str(r["prompt_tokens"]), _n(r.get("ttft_ms_p50")), _n(r.get("ttft_ms_p95")),
                  _n(r.get("client_prefill_tok_s")),
                  _n(r.get("timings_prefill_tok_s_p50") or r.get("srv_prefill_tok_s"))] for r in rows]))
        elif kind in ("decode", "closed"):
            rows.sort(key=lambda r: (r["prompt_tokens"], r["output_tokens"], r["concurrency"] or 0))
            show_ttfo = any(r.get("ttfo_ms_p50") is not None for r in rows)
            body, cap = [], None
            for r in rows:
                pred, ratio, share = "–", "–", "–"
                n = nat.get((model, engine, r["prompt_tokens"], r["output_tokens"], r["concurrency"]))
                if n:
                    p = predict_closed(r["prompt_tokens"], r["output_tokens"], n["s_pp_tok_s"], n["s_tg_tok_s"])
                    pred = _n(p["pred_out_tok_s"])
                    share = _n(p["pred_prefill_share"] * 100, "{:.0f} %")
                    if r.get("system_out_tok_s"):
                        ratio = _n(r["system_out_tok_s"] / p["pred_out_tok_s"], "{:.2f}")
                att = r.get("slo_attainment")
                if att is not None and att >= attainment:
                    cap = r
                row = [
                    f"P{r['prompt_tokens']}/O{r['output_tokens']}", str(r["concurrency"]),
                    _n(r.get("system_out_tok_s"), "{:.1f}"), _n(r.get("system_req_s"), "{:.2f}"),
                    f"{_n(r.get('ttft_ms_p50'))} / {_n(r.get('ttft_ms_p95'))}",
                ]
                if show_ttfo:
                    row.append(f"{_n(r.get('ttfo_ms_p50'))} / {_n(r.get('ttfo_ms_p95'))}")
                row += [
                    _n(r.get("itl_ms_p50"), "{:.1f}"), _n(r.get("decode_tok_s_per_seq")),
                    _n(None if att is None else att * 100, "{:.0f} %"), pred, ratio, share,
                ]
                body.append(row)
            hdr = ["Shape", "Users", "Output tok/s", "Req/s", "TTFT p50 / p95"]
            if show_ttfo:
                hdr.append("TTFO p50 / p95")
            hdr += ["ITL p50", "Tok/s per user", "In SLO", "Predicted", "Measured / predicted", "Prefill share"]
            md.append(_table(hdr, body))
            if kind == "closed":
                md += ["", f"Capacity within the SLO: "
                           + (f"{cap['concurrency']} users, {cap['system_req_s']:.2f} req/s" if cap
                              else "no level meets it")]
        elif kind == "open":
            rows.sort(key=lambda r: r["rate"])
            show_ttfo = any(r.get("ttfo_ms_p50") is not None for r in rows)
            cap = None
            body = []
            for r in rows:
                att = r.get("slo_attainment")
                if att is not None and att >= attainment:
                    cap = r
                row = [_n(r["rate"], "{:g}"), _n(r.get("offered_req_s"), "{:.2f}"),
                       _n(r.get("system_req_s"), "{:.2f}"),
                       f"{_n(r.get('ttft_ms_p50'))} / {_n(r.get('ttft_ms_p95'))}"]
                if show_ttfo:
                    row.append(f"{_n(r.get('ttfo_ms_p50'))} / {_n(r.get('ttfo_ms_p95'))}")
                row += [f"{_n(r.get('itl_ms_p50'), '{:.1f}')} / {_n(r.get('itl_ms_p95'), '{:.1f}')}",
                        _n(None if att is None else att * 100, "{:.0f} %"), _n(r.get("incomplete"))]
                body.append(row)
            hdr = ["Target req/s", "Real req/s", "Completed req/s", "TTFT p50 / p95"]
            if show_ttfo:
                hdr.append("TTFO p50 / p95")
            hdr += ["ITL p50 / p95", "In SLO", "Unfinished"]
            md.append(_table(hdr, body))
            md += ["", "Capacity within the SLO: "
                       + (f"{cap['offered_req_s']:.2f} req/s" if cap else "no rate meets it")]
        md.append("")

    if native:
        md += ["## Native micro-benchmarks", ""]
        md.append(_table(["Model", "Engine", "Shape", "Batch", "Prefill S_PP", "Decode S_TG (all sequences)"],
                         [[r["model"], r["engine"], f"P{r['prompt_tokens']}/O{r['output_tokens']}",
                           str(r["batch"]), _n(r["s_pp_tok_s"]), _n(r["s_tg_tok_s"])] for r in native]))
        md.append("")
    out = root / "report.md"
    out.write_text("\n".join(md), encoding="utf-8")
    return out
