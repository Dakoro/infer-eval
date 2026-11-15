"""Minimal Prometheus text-format parsing.

Engines label their metrics differently (model name, engine index...). For a
benchmark we only need totals, so every series of a metric is summed across
its labels. Histogram buckets are dropped; `_sum` and `_count` are kept.
"""

from __future__ import annotations

import math
import re

_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{.*\})?\s+([^\s]+)")


def parse(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line)
        if not m:
            continue
        name, _labels, value = m.groups()
        if name.endswith("_bucket") or name.endswith("_created"):
            continue
        try:
            v = float(value)
        except ValueError:
            continue
        if math.isnan(v):
            continue
        out[name] = out.get(name, 0.0) + v
    return out


def delta(before: dict[str, float] | None, after: dict[str, float] | None, name: str) -> float | None:
    """after - before for a counter or histogram _sum/_count; None if absent."""
    if before is None or after is None or name not in after:
        return None
    return after[name] - before.get(name, 0.0)


def hist_mean(before, after, base: str) -> float | None:
    """Mean of a histogram over the interval, from its _sum and _count deltas."""
    s = delta(before, after, base + "_sum")
    c = delta(before, after, base + "_count")
    if s is None or not c:
        return None
    return s / c


def ratio(a: float | None, b: float | None) -> float | None:
    if a is None or not b:
        return None
    return a / b
