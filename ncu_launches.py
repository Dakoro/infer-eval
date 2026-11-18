#!/usr/bin/env python3
"""ncu_launches.py <launches.csv> : liste lancement par lancement (ncu --page raw --csv) et totaux par noyau.

Bibliothèque standard uniquement. La 2e ligne du CSV contient les unités.
"""
import csv
import re
import sys
from collections import defaultdict

COLS = {"dur": "gpu__time_duration.sum", "grid": "launch__grid_size", "regs": "launch__registers_per_thread",
        "lim": "launch__occupancy_limit_registers", "occ": "sm__warps_active.avg.pct_of_peak_sustained_active"}


def short(name: str) -> str:
    m = re.search(r"(mul_mat_q(?:_stream_k_fixup)?)<([^>]*)>", name)
    if not m:
        return name[:40]
    args = [a.strip() for a in m.group(2).split(",")]
    if m.group(1) == "mul_mat_q":
        return f"mmq J={args[1]}{' fallback' if args[2] in ('1', 'true') else ''}"
    return f"fixup J={args[1]}"


def num(v):
    try:
        return float(v.replace(",", ""))
    except (ValueError, AttributeError):
        return None


def main():
    with open(sys.argv[1], newline="") as f:
        rows = list(csv.reader(f))
    start = next(i for i, r in enumerate(rows) if "Kernel Name" in r)
    head, units, data = rows[start], rows[start + 1], rows[start + 2:]
    idx = {k: head.index(v) for k, v in COLS.items() if v in head}
    kn = head.index("Kernel Name")
    unit_dur = units[idx["dur"]] if "dur" in idx else "?"
    scale = {"nsecond": 1e-3, "usecond": 1.0, "msecond": 1e3}.get(unit_dur, 1.0)
    tot = defaultdict(lambda: [0, 0.0])
    print(f"{'#':>3}  {'noyau':<20} {'grille':>6} {'reg.':>5} {'blocs/SM':>8} {'occ. %':>7} {'durée µs':>9}")
    for i, r in enumerate(data):
        if len(r) <= kn:
            continue
        name = short(r[kn])
        g = lambda k: num(r[idx[k]]) if k in idx else None
        d = (g("dur") or 0) * scale
        tot[name][0] += 1
        tot[name][1] += d
        occ = g("occ")
        print(f"{i:>3}  {name:<20} {g('grid') or 0:>6.0f} {g('regs') or 0:>5.0f} {g('lim') or 0:>8.0f} "
              f"{occ if occ is not None else float('nan'):>7.1f} {d:>9.1f}")
    print("\nTotaux par noyau :")
    alltime = sum(v[1] for v in tot.values()) or 1
    for name, (n, t) in sorted(tot.items(), key=lambda x: -x[1][1]):
        print(f"  {name:<20} {n:>4} lancements  {t:>9.1f} µs  ({100 * t / alltime:.0f} %)  moyenne {t / n:.1f} µs")


if __name__ == "__main__":
    main()
