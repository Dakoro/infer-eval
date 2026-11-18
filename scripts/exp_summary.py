#!/usr/bin/env python3
"""Résumé des expériences clock-sweep.sh et drift.sh.

Pour chaque run de <dossier>/runs.tsv : débit de décodage (S_TG) de chaque répétition de
llama-batched-bench, aligné sur la trace `infer-gpu record` (horloges SM et mémoire, P-state,
raisons de bridage, température, puissance).

Alignement : les répétitions sont replacées à rebours depuis le dernier échantillon actif
(util ≥ 50 %) à l'aide de leurs durées T s. NVML ne rafraîchit qu'à 2 Hz : incertitude ~0,5 s,
chaque fenêtre est rognée de 10 % de chaque côté.

Sorties : tableau par run, élasticité débit / horloge SM par modèle et régime (quand plusieurs
horloges), détail par répétition (--reps) ; écrites aussi dans <dossier>/summary.md et reps.csv.
Bibliothèque standard uniquement.
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics as st
from collections import Counter
from pathlib import Path

PEAK_BW_GBS = 256.0  # RTX 4070 Laptop
REASONS = {0x1: "idle", 0x2: "app-clocks", 0x4: "sw-power", 0x8: "hw-slowdown", 0x10: "sync-boost",
           0x20: "sw-thermal", 0x40: "hw-thermal", 0x80: "hw-power-brake", 0x100: "display"}
FIELDS = ["util_pct", "sm_mhz", "mem_mhz", "pstate", "clk_reasons", "temp_c", "power_w"]


def num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def reasons(v) -> str:
    if v is None:
        return "?"
    names = [n for b, n in REASONS.items() if int(v) & b and n != "app-clocks"]  # app-clocks = notre -lgc
    return "+".join(names) or "aucune"


def parse_bench(log: Path) -> list[dict]:
    """Lignes du tableau final de llama-batched-bench (10 colonnes numériques)."""
    rows = []
    for line in log.read_text(errors="replace").splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 10:
            continue
        vals = [num(c) for c in cells]
        if any(v is None for v in vals):
            continue
        pp, tg, b, nkv, t_pp, s_pp, t_tg, s_tg, t, s = vals
        rows.append(dict(pp=pp, tg=tg, b=b, t_pp=t_pp, s_pp=s_pp, t_tg=t_tg, s_tg=s_tg, t=t))
    return rows


def load_trace(path: Path) -> list[dict]:
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return []
    gpu0 = rows[0].get("gpu")
    out = []
    for r in rows:
        if r.get("gpu") != gpu0:
            continue
        s = {"t": num(r["t"])}
        for k in FIELDS:
            s[k] = num(r.get(k))
        out.append(s)
    return out


def stats(samples: list[dict]) -> dict:
    def med(k):
        v = [s[k] for s in samples if s[k] is not None]
        return st.median(v) if v else None

    def mean(k):
        v = [s[k] for s in samples if s[k] is not None]
        return st.fmean(v) if v else None

    def mode(k):
        v = [s[k] for s in samples if s[k] is not None]
        return Counter(v).most_common(1)[0][0] if v else None

    reason_share = Counter(reasons(s["clk_reasons"]) for s in samples if s["clk_reasons"] is not None)
    n = sum(reason_share.values()) or 1
    return {"n": len(samples), "sm": med("sm_mhz"), "sm_min": min((s["sm_mhz"] for s in samples if s["sm_mhz"]), default=None),
            "mem": med("mem_mhz"), "mem_set": sorted({int(s["mem_mhz"]) for s in samples if s["mem_mhz"]}),
            "pstate": mode("pstate"), "temp": mean("temp_c"), "power": mean("power_w"),
            "reasons": ", ".join(f"{k} {100 * c / n:.0f} %" for k, c in reason_share.most_common(3))}


def align(trace: list[dict], reps: list[dict], util_min: float = 50.0):
    """Fenêtre [début, fin] de chaque répétition sur l'horloge de la trace."""
    active = [s for s in trace if s["util_pct"] is not None and s["util_pct"] >= util_min]
    if not active:
        return None, "aucun échantillon actif"
    end = active[-1]["t"]
    total = sum(r["t"] for r in reps)
    span = end - active[0]["t"]
    note = f"durée bench {total:.1f} s, trace active {span:.1f} s"
    wins = []
    for r in reversed(reps):
        wins.append((end - r["t"], end))
        end -= r["t"]
    wins.reverse()
    return wins, note


def window(trace, a, b, trim=0.10):
    pad = (b - a) * trim
    sel = [s for s in trace if a + pad <= s["t"] <= b - pad]
    return sel


def pearson(x, y):
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    mx, my = st.fmean(x), st.fmean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy)


def fmt(v, d=0, unit=""):
    if v is None:
        return "–"
    return f"{v:,.{d}f}".replace(",", " ").replace(".", ",") + unit


def analyse(d: Path):
    with (d / "runs.tsv").open() as f:
        runs = [r for r in csv.DictReader(f, delimiter="\t") if r["status"] == "ok"]
    results = []
    for r in runs:
        log, tr = d / f"{r['name']}.log", d / f"{r['name']}.csv"
        reps = parse_bench(log) if log.exists() else []
        trace = load_trace(tr) if tr.exists() else []
        if not reps:
            continue
        wins, note = align(trace, reps) if trace else (None, "pas de trace")
        rep_rows = []
        for i, rep in enumerate(reps):
            s = stats(window(trace, *wins[i])) if wins else {}
            metric = rep["s_pp"] if r["regime"].startswith("pp") else rep["s_tg"]  # préremplissage : S_PP
            rep_rows.append({"i": i + 1, "s_tg": metric, "b": rep["b"], **s})
        active = [s for s in trace if s["util_pct"] is not None and s["util_pct"] >= 50]
        results.append({"run": r, "reps": rep_rows, "all": stats(active) if active else {}, "note": note})
    return results


def report(d: Path, results: list[dict], show_reps: bool) -> str:
    out = []
    w = out.append
    w(f"# Résumé — {d}\n")
    w("## Runs\n")
    w("| Run | Horloge dem. | SM méd. (min) | Mém. MHz | P-state | Débit S_TG 1re → dern. (méd.) | Dérive | Temp. moy. | Puiss. | Raisons de bridage | Alignement |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for res in results:
        r, reps, a = res["run"], res["reps"], res["all"]
        s = [x["s_tg"] for x in reps]
        drift = (s[-1] - s[0]) / s[0] * 100 if len(s) > 1 else None
        mem = "/".join(str(m) for m in a.get("mem_set", [])) or "–"
        w(f"| {r['name']} | {r['clock']} | {fmt(a.get('sm'))} ({fmt(a.get('sm_min'))}) | {mem} | "
          f"P{fmt(a.get('pstate'))} | {fmt(s[0], 1)} → {fmt(s[-1], 1)} ({fmt(st.median(s), 1)}) | "
          f"{fmt(drift, 1, ' %')} | {fmt(a.get('temp'))} °C | {fmt(a.get('power'))} W | {a.get('reasons', '–')} | {res['note']} |")

    # Élasticité à l'horloge : pente de ln(débit) en fonction de ln(horloge SM mesurée).
    groups: dict[tuple, list] = {}
    for res in results:
        r = res["run"]
        if r["build"] == "mmq" and r["kv"] == "f16":
            groups.setdefault((r["model"], r["regime"]), []).append(res)
    multi = {k: v for k, v in groups.items() if len({x["run"]["clock"] for x in v}) >= 2}
    if multi:
        w("\n## Sensibilité à l'horloge\n")
        w("Élasticité = pente de ln(débit) / ln(horloge SM mesurée) : 1 = débit proportionnel à l'horloge "
          "(limité par le calcul), 0 = insensible (limité par la mémoire). Bonsai à 1 utilisateur : ~0,45 "
          "d'après le bilan (horloge libre contre 1 305 MHz).\n")
        w("| Modèle | Régime | Taille | Débit par horloge (SM mesurée) | Élasticité | Lecture des poids (GB/s, % de 256) |")
        w("|---|---|---|---|---|---|")
        for (model, regime), lst in sorted(multi.items()):
            lst.sort(key=lambda x: x["all"].get("sm") or 0)
            pts = [(x["all"]["sm"], st.median([y["s_tg"] for y in x["reps"]]), x) for x in lst if x["all"].get("sm")]
            el = None
            if len(pts) >= 2:
                xs = [math.log(p[0]) for p in pts]
                ys = [math.log(p[1]) for p in pts]
                mx, my = st.fmean(xs), st.fmean(ys)
                el = sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / sum((a - mx) ** 2 for a in xs)
            size = int(lst[0]["run"]["bytes"])
            b = lst[0]["reps"][0]["b"]  # utilisateurs simultanés : tokens par pas de décodage
            cells = ", ".join(f"{fmt(p[1], 0)} tok/s @ {fmt(p[0])}" for p in pts)
            bw = ", ".join(f"{fmt(size * p[1] / b / 1e9, 0)} ({fmt(100 * size * p[1] / b / 1e9 / PEAK_BW_GBS, 0)} %)" for p in pts)
            w(f"| {model} | {regime} | {fmt(size / 1e9, 2)} Go | {cells} | **{fmt(el, 2)}** | {bw} |")
        w("\nLecture des poids = taille du fichier × pas de décodage par seconde (cache KV non compté : borne inférieure).")

    # Comparaison entre builds / réglages (même modèle, régime, KV et horloge) : médiane des répétitions
    # de chaque run, puis médiane des runs ; plage = min-max des répétitions (bruit visible).
    cmp: dict[tuple, dict[str, list]] = {}
    for res in results:
        r = res["run"]
        cmp.setdefault((r["model"], r["regime"], r["kv"], r["clock"]), {}).setdefault(r["build"], []).append(res)
    cmp = {k: v for k, v in cmp.items() if len(v) >= 2}
    if cmp:
        w("\n## Comparaison des réglages\n")
        w("Débit = médiane des médianes de runs (S_TG en décodage, S_PP en préremplissage) ; écart rapporté au premier "
          "réglage lancé (A). Bruit de référence sur ce portable : ±3-4 %.\n")
        w("| Modèle | Régime | KV | Horloge | Réglage | Runs | Débit | Plage des répétitions | Écart | Temp. moy. |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for (model, regime, kv, clock), builds in sorted(cmp.items()):
            ref = None
            order = list(builds)  # ordre de passage : la première configuration lancée sert de référence
            for build in order:
                lst = builds[build]
                meds = [st.median([x["s_tg"] for x in res["reps"]]) for res in lst]
                allv = [x["s_tg"] for res in lst for x in res["reps"]]
                v = st.median(meds)
                ref = v if ref is None else ref
                temps = [res["all"].get("temp") for res in lst if res["all"].get("temp") is not None]
                delta = "réf." if build == order[0] else fmt(100 * (v / ref - 1), 1, " %")
                w(f"| {model} | {regime} | {kv} | {clock} | {build} | {len(lst)} | {fmt(v, 1)} | "
                  f"{fmt(min(allv), 1)}–{fmt(max(allv), 1)} | {delta} | {fmt(st.fmean(temps)) if temps else '–'} °C |")

    if show_reps:
        w("\n## Détail par répétition\n")
        w("| Run | Rép. | S_TG | SM méd. | Mém. MHz | P-state | Temp. | Puiss. | Raisons |")
        w("|---|---|---|---|---|---|---|---|---|")
        for res in results:
            for x in res["reps"]:
                mem = "/".join(str(m) for m in x.get("mem_set", [])) or "–"
                w(f"| {res['run']['name']} | {x['i']} | {fmt(x['s_tg'], 1)} | {fmt(x.get('sm'))} | {mem} | "
                  f"P{fmt(x.get('pstate'))} | {fmt(x.get('temp'))} | {fmt(x.get('power'))} | {x.get('reasons', '–')} |")
        w("\n## Corrélations débit / grandeurs NVML, par run (r de Pearson sur les répétitions)\n")
        w("| Run | SM | Mémoire | Température | Puissance |")
        w("|---|---|---|---|---|")
        for res in results:
            reps = res["reps"]
            if len(reps) < 4:
                continue
            y = [x["s_tg"] for x in reps]
            cols = []
            for k in ("sm", "mem", "temp", "power"):
                pairs = [(x.get(k), yy) for x, yy in zip(reps, y) if x.get(k) is not None]
                r = pearson([p[0] for p in pairs], [p[1] for p in pairs]) if pairs else None
                cols.append("constant" if pairs and r is None and len({p[0] for p in pairs}) == 1 else fmt(r, 2))
            w(f"| {res['run']['name']} | " + " | ".join(cols) + " |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dir", type=Path)
    ap.add_argument("--reps", action="store_true", help="détail et corrélations par répétition")
    a = ap.parse_args()
    results = analyse(a.dir)
    text = report(a.dir, results, a.reps)
    print(text)
    (a.dir / "summary.md").write_text(text)
    with (a.dir / "reps.csv").open("w", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(["run", "model", "clock", "regime", "build", "kv", "rep", "s_tg", "sm_mhz", "mem_mhz",
                     "pstate", "temp_c", "power_w", "reasons"])
        for res in results:
            r = res["run"]
            for x in res["reps"]:
                cw.writerow([r["name"], r["model"], r["clock"], r["regime"], r["build"], r["kv"], x["i"], x["s_tg"],
                             x.get("sm"), x.get("mem"), x.get("pstate"), x.get("temp"), x.get("power"), x.get("reasons")])


if __name__ == "__main__":
    main()
