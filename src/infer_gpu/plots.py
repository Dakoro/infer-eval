"""Timeline of one level run: requests in flight and GPU metrics on a shared time axis.

Small multiples, one measure per panel (no dual axes). Needs matplotlib
(`uv sync --extra plot`); without it, reports are written without figures.
"""

from __future__ import annotations

from pathlib import Path

from .analysis import Phases
from .trace import TraceSet

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#8a8985"
GRID = "#e6e5e1"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"  # validated categorical slots 1-3


def available() -> bool:
    try:
        import matplotlib  # noqa: F401
        return True
    except ImportError:
        return False


def timeline(ts: TraceSet, summary: dict, records: list[dict] | None, out: Path, title: str,
             hw: dict | None = None) -> Path | None:
    if not available() or not ts.traces:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    warm = summary.get("warmup_s") or 0.0
    dur = summary.get("duration_s") or 0.0
    t0 = summary.get("t0_perf") if ts.aligned and summary.get("t0_perf") is not None else \
        min(tr.t[0] for tr in ts.traces.values() if tr.t)
    tr = ts.traces[min(ts.traces)]  # first GPU; multi-GPU runs plot GPU 0
    x = [t - t0 for t in tr.t]
    dev = ts.device(tr.gpu)

    panels = []
    if records and ts.aligned:
        panels.append("requests")
    hw_tl = (hw or {}).get("timeline") or {}
    hw_t0 = (hw or {}).get("capture_start_s")
    if hw_tl and hw_t0 is not None:
        panels.append("hardware")
    panels += [p for p, c in (("power", "power_w"), ("clock", "sm_mhz"), ("activity", "util_pct"),
                              ("temp", "temp_c")) if tr.has(c)]
    if not panels:
        return None
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 1.9 * len(panels) + 0.8), sharex=True,
                             facecolor=SURFACE)
    axes = [axes] if len(panels) == 1 else list(axes)

    def series(c):
        col = tr.col(c)
        pts = [(xi, v) for xi, v in zip(x, col) if v is not None]
        return [p[0] for p in pts], [p[1] for p in pts]

    for ax, name in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        ax.axvspan(min(x[0], 0), warm, color=GRID, alpha=0.6, lw=0)
        ax.grid(axis="y", color=GRID, lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(MUTED)
        ax.tick_params(colors=INK_2, labelsize=8)
        if name == "requests":
            ph = Phases.from_records(records)
            step = 0.05
            xs = [i * step for i in range(int((warm + dur) / step) + 1)]
            w, d = zip(*(ph.at(t) for t in xs))
            ax.stackplot(xs, d, w, colors=[S1, S2], step="post", lw=0, labels=["decoding", "waiting for 1st token"])
            ax.set_ylabel("requests", color=INK_2, fontsize=8)
            ax.legend(loc="lower right", bbox_to_anchor=(1, 1), fontsize=7, frameon=False, ncol=2,
                      labelcolor=INK_2)
        elif name == "hardware":
            # GPU Metrics: start of the capture placed at the time `nsys start` returned (±0.1-0.5 s).
            dram = {}
            for k in ("dram_read", "dram_write"):
                for tb, v in hw_tl.get(k, []):
                    dram[tb] = dram.get(tb, 0) + v
            lines = [(hw_tl.get("sm_active"), "SMs active", S1), (hw_tl.get("tensor_active"), "tensor active", S2),
                     (sorted(dram.items()) if dram else None, "DRAM read+write", S3)]
            for pts, lab, col in lines:
                if pts:
                    ax.plot([hw_t0 + p[0] for p in pts], [p[1] for p in pts], color=col, lw=1.2, label=lab)
            ax.set_ylim(0, 105)
            ax.set_ylabel("% of peak\n(HW counters)", color=INK_2, fontsize=8)
            ax.legend(loc="lower right", bbox_to_anchor=(1, 1), fontsize=7, frameon=False, ncol=3,
                      labelcolor=INK_2)
        elif name == "power":
            ax.plot(*series("power_w"), color=S1, lw=1.2)
            if dev.get("power_limit_w"):
                ax.axhline(dev["power_limit_w"], color=MUTED, lw=1, ls="--")
                ax.annotate(f"limit {dev['power_limit_w']:.0f} W", (1, dev["power_limit_w"]),
                            xycoords=("axes fraction", "data"), ha="right", va="bottom", fontsize=7, color=INK_2)
            ax.set_ylabel("power (W)", color=INK_2, fontsize=8)
            ax.set_ylim(bottom=0)
        elif name == "clock":
            ax.plot(*series("sm_mhz"), color=S1, lw=1.2)
            ref_clock = dev.get("boost_sm_mhz") or dev.get("max_sm_mhz")
            if ref_clock:
                label = "boost" if dev.get("boost_sm_mhz") else "max"
                ax.axhline(ref_clock, color=MUTED, lw=1, ls="--")
                ax.annotate(f"{label} {ref_clock} MHz", (1, ref_clock),
                            xycoords=("axes fraction", "data"), ha="right", va="bottom", fontsize=7, color=INK_2)
            ax.set_ylabel("SM clock (MHz)", color=INK_2, fontsize=8)
        elif name == "activity":
            lines = [("util_pct", "NVML utilisation", S1), ("gpm_tensor", "tensor active (GPM)", S2),
                     ("gpm_dram_bw", "DRAM bandwidth (GPM)", S3)]
            for c, lab, col in lines:
                if tr.has(c):
                    ax.plot(*series(c), color=col, lw=1.2, label=lab)
            ax.set_ylim(0, 105)
            ax.set_ylabel("% ", color=INK_2, fontsize=8)
            ax.legend(loc="lower right", bbox_to_anchor=(1, 1), fontsize=7, frameon=False, ncol=3,
                      labelcolor=INK_2)
        elif name == "temp":
            ax.plot(*series("temp_c"), color=S1, lw=1.2)
            ax.set_ylabel("temp (°C)", color=INK_2, fontsize=8)
    if warm > 0:
        axes[0].annotate("warmup (excluded)", (warm / 2, 1.02), xycoords=("data", "axes fraction"),
                         ha="center", va="bottom", fontsize=7, color=INK_2)
    axes[-1].set_xlabel("time since level start (s)", color=INK_2, fontsize=8)
    axes[-1].set_xlim(min(x[0], 0), max(x[-1], warm + dur))
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, facecolor=SURFACE)
    plt.close(fig)
    return out
