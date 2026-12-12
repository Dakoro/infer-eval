"""Per-CTA GPU phase-timestamp analyzer and critical-path builder.

Stdlib-only core module (optional ``matplotlib`` only for ``plot_cta_map``).

Reconstructs the execution DAG from GPU ``%globaltimer`` CTA events, computes per-node
duration quantiles and tail imbalance, separates overlapped PDL producer wait from
post-producer handoff and collective waits, detects GPU-wide idle bubbles, and backtracks
the empirical critical path to separate ``removable_critical_us`` from
``hidden_off_critical_us`` (WeaveLayer Table A.1).
"""

from __future__ import annotations

import json
import math
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

EdgeType = Literal["completion", "programmatic", "collective"]
DominantBottleneck = Literal[
    "producer-compute",
    "handoff-overhead",
    "tail-imbalance",
    "idle-bubbles",
    "collective-wait",
]

VALID_EDGE_TYPES = frozenset({"completion", "programmatic", "collective"})
NSYS_HOST_OVERHEAD_NOTE = (
    "Note: do not use nsys to quantify host/launch overhead (nsys inflates host time by 2-3x); "
    "use these GPU %globaltimer handoff and idle-bubble metrics instead."
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pct(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _req_finite_nonneg(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a number (got {val!r})")
    v = float(val)
    if not math.isfinite(v) or v < 0.0:
        raise ValueError(f"{name} must be finite and >= 0 (got {val!r})")
    return v


def _opt_ts(val: Any, name: str, lo: float, hi: float) -> float | None:
    if val is None:
        return None
    v = _req_finite_nonneg(val, name)
    if v == 0.0:
        return None
    if v < lo or v > hi:
        raise ValueError(
            f"{name}={v} falls outside [t_enter_ns={lo}, t_exit_ns={hi}]"
        )
    return v


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class NodeMeta:
    node_id: int
    kernel_name: str
    stream_id: int = 0
    grid_dim: list[int] = field(default_factory=lambda: [1, 1, 1])
    block_dim: list[int] = field(default_factory=lambda: [1, 1, 1])


@dataclass
class EdgeMeta:
    producer_id: int
    consumer_id: int
    edge_type: EdgeType = "completion"


@dataclass
class CtaEvent:
    node_id: int
    cta_id: int
    sm_id: int
    rank: int
    t_enter_ns: float
    t_exit_ns: float
    t_wait_done_ns: float | None = None
    t_load_done_ns: float | None = None
    t_compute_done_ns: float | None = None

    @property
    def t_work_start_ns(self) -> float:
        return self.t_wait_done_ns if self.t_wait_done_ns is not None else self.t_enter_ns


@dataclass
class NodeSummary:
    node_id: int
    kernel_name: str
    stream_id: int
    ranks: list[int]
    cta_count: int
    grid_dim: list[int]
    block_dim: list[int]
    t_start_us: float
    t_work_begin_us: float
    t_end_us: float
    span_us: float
    cta_min_us: float
    cta_p50_us: float
    cta_p90_us: float
    cta_max_us: float
    tail_imbalance_us: float
    compute_us: float
    wait_producer_us: float
    handoff_us: float
    collective_wait_us: float
    on_critical_path: bool
    removable_critical_us: float
    hidden_off_critical_us: float
    slack_to_parallel_us: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CriticalSegment:
    kind: Literal["compute", "handoff", "collective_wait", "sm_contention"]
    start_us: float
    end_us: float
    duration_us: float
    node_id: int | None = None
    kernel_name: str | None = None
    stream_id: int | None = None
    producer_id: int | None = None
    consumer_id: int | None = None
    edge_type: EdgeType | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CtaMapReport:
    meta: dict[str, Any]
    ranks: list[int]
    num_nodes: int
    num_edges: int
    num_events: int
    layer_span_us: float
    critical_path_us: float
    compute_us: float
    sm_contention_us: float
    wait_producer_us: float
    handoff_us: float
    collective_wait_us: float
    idle_gap_us: float
    idle_gap_by_rank_us: dict[int, float]
    tail_imbalance_critical_us: float
    removable_critical_us: float
    hidden_off_critical_us: float
    dominant_bottleneck: DominantBottleneck
    nodes: list[NodeSummary]
    critical_segments: list[CriticalSegment]
    off_critical_warnings: list[str]
    diagnostic: str
    _t0_ns: float = field(default=0.0, repr=False)
    _idle_intervals_us: list[tuple[float, float]] = field(default_factory=list, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "meta": dict(self.meta),
            "ranks": list(self.ranks),
            "num_nodes": self.num_nodes,
            "num_edges": self.num_edges,
            "num_events": self.num_events,
            "layer_span_us": self.layer_span_us,
            "critical_path_us": self.critical_path_us,
            "compute_us": self.compute_us,
            "sm_contention_us": self.sm_contention_us,
            "wait_producer_us": self.wait_producer_us,
            "handoff_us": self.handoff_us,
            "collective_wait_us": self.collective_wait_us,
            "idle_gap_us": self.idle_gap_us,
            "idle_gap_by_rank_us": {str(k): v for k, v in self.idle_gap_by_rank_us.items()},
            "tail_imbalance_critical_us": self.tail_imbalance_critical_us,
            "removable_critical_us": self.removable_critical_us,
            "hidden_off_critical_us": self.hidden_off_critical_us,
            "dominant_bottleneck": self.dominant_bottleneck,
            "nodes": [n.to_dict() for n in self.nodes],
            "critical_segments": [s.to_dict() for s in self.critical_segments],
            "off_critical_warnings": list(self.off_critical_warnings),
            "diagnostic": self.diagnostic,
        }


# ---------------------------------------------------------------------------
# Parsing & anti-vacuous validation
# ---------------------------------------------------------------------------

def load_trace_json(path: str | Path) -> dict[str, Any]:
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Phase trace JSON not found: {p}")
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Phase trace JSON is empty: {p}")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in phase trace {p}: {exc}") from exc
    if not isinstance(data, dict) or not data:
        raise ValueError(f"Phase trace JSON must be a non-empty object: {p}")
    return data


def _validate_and_parse(
    raw: dict[str, Any],
) -> tuple[dict[str, Any], dict[int, NodeMeta], list[EdgeMeta], list[CtaEvent]]:
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Phase trace payload must be a non-empty dict.")

    meta = raw.get("meta") if isinstance(raw.get("meta"), dict) else {}
    raw_nodes = raw.get("nodes")
    raw_edges = raw.get("edges", [])
    raw_events = raw.get("events")

    if not isinstance(raw_nodes, list) or not raw_nodes:
        raise ValueError("Phase trace contains no 'nodes' entries.")
    if not isinstance(raw_events, list) or not raw_events:
        raise ValueError("Phase trace contains no CTA 'events' entries.")
    if not isinstance(raw_edges, list):
        raise ValueError("Phase trace 'edges' must be a list.")

    nodes: dict[int, NodeMeta] = {}
    for idx, nd in enumerate(raw_nodes):
        if not isinstance(nd, dict) or "node_id" not in nd:
            raise ValueError(f"Invalid node entry at index {idx}: missing 'node_id'.")
        nid = int(nd["node_id"])
        if nid in nodes:
            raise ValueError(f"Duplicate node_id {nid} in 'nodes'.")
        name = str(nd.get("kernel_name") or f"node_{nid}")
        stream_id = int(nd.get("stream_id", 0))
        gdim = [int(x) for x in (nd.get("grid_dim") or [1, 1, 1])]
        bdim = [int(x) for x in (nd.get("block_dim") or [1, 1, 1])]
        nodes[nid] = NodeMeta(
            node_id=nid, kernel_name=name, stream_id=stream_id, grid_dim=gdim, block_dim=bdim
        )

    edges: list[EdgeMeta] = []
    adj: dict[int, list[int]] = defaultdict(list)
    indeg: dict[int, int] = {nid: 0 for nid in nodes}
    for idx, ed in enumerate(raw_edges):
        if not isinstance(ed, dict) or "producer_id" not in ed or "consumer_id" not in ed:
            raise ValueError(f"Invalid edge entry at index {idx}: requires producer_id and consumer_id.")
        pid = int(ed["producer_id"])
        cid = int(ed["consumer_id"])
        if pid not in nodes or cid not in nodes:
            raise ValueError(f"Edge {idx} ({pid} -> {cid}) references unknown node_id.")
        if pid == cid:
            raise ValueError(f"Self-loop detected on node_id {pid}.")
        etype = str(ed.get("edge_type", "completion"))
        if etype not in VALID_EDGE_TYPES:
            raise ValueError(
                f"Invalid edge_type {etype!r} on edge ({pid} -> {cid}); expected one of {sorted(VALID_EDGE_TYPES)}."
            )
        edges.append(EdgeMeta(producer_id=pid, consumer_id=cid, edge_type=etype))  # type: ignore[arg-type]
        adj[pid].append(cid)
        indeg[cid] += 1

    # Verify DAG acyclicity via Kahn's algorithm
    q: deque[int] = deque(nid for nid, d in indeg.items() if d == 0)
    visited = 0
    while q:
        u = q.popleft()
        visited += 1
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if visited != len(nodes):
        raise ValueError("Cycle detected in phase trace DAG edges.")

    default_rank = int(meta.get("rank", 0))
    events: list[CtaEvent] = []
    for idx, ev in enumerate(raw_events):
        if not isinstance(ev, dict):
            raise ValueError(f"Event at index {idx} must be an object.")
        if "node_id" not in ev or "t_enter_ns" not in ev or "t_exit_ns" not in ev:
            raise ValueError(
                f"Event at index {idx} missing required fields (node_id, t_enter_ns, t_exit_ns)."
            )
        nid = int(ev["node_id"])
        if nid not in nodes:
            raise ValueError(f"Event at index {idx} references unknown node_id {nid}.")
        t_enter = _req_finite_nonneg(ev["t_enter_ns"], f"events[{idx}].t_enter_ns")
        t_exit = _req_finite_nonneg(ev["t_exit_ns"], f"events[{idx}].t_exit_ns")
        if t_exit < t_enter:
            raise ValueError(
                f"Inconsistent timestamps at events[{idx}] (node {nid}): "
                f"t_exit_ns ({t_exit}) < t_enter_ns ({t_enter})."
            )
        t_wait = _opt_ts(ev.get("t_wait_done_ns"), f"events[{idx}].t_wait_done_ns", t_enter, t_exit)
        t_load = _opt_ts(ev.get("t_load_done_ns"), f"events[{idx}].t_load_done_ns", t_enter, t_exit)
        t_comp = _opt_ts(ev.get("t_compute_done_ns"), f"events[{idx}].t_compute_done_ns", t_enter, t_exit)
        events.append(
            CtaEvent(
                node_id=nid,
                cta_id=int(ev.get("cta_id", 0)),
                sm_id=int(ev.get("sm_id", 0)),
                rank=int(ev.get("rank", default_rank)),
                t_enter_ns=t_enter,
                t_exit_ns=t_exit,
                t_wait_done_ns=t_wait,
                t_load_done_ns=t_load,
                t_compute_done_ns=t_comp,
            )
        )

    return meta, nodes, edges, events


# ---------------------------------------------------------------------------
# Idle bubble computation (interval union)
# ---------------------------------------------------------------------------

def _merge_intervals(intervals: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda iv: (iv[0], iv[1]))
    merged: list[tuple[float, float]] = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            if e > pe:
                merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return merged


def _compute_idle_gaps_ns(
    intervals: Sequence[tuple[float, float]],
) -> tuple[float, list[tuple[float, float]], list[tuple[float, float]]]:
    """Merge active [start, end] intervals and return (total_gap_ns, gap_intervals, merged_busy)."""
    merged = _merge_intervals(intervals)
    gaps: list[tuple[float, float]] = []
    total = 0.0
    for i in range(len(merged) - 1):
        g0, g1 = merged[i][1], merged[i + 1][0]
        if g1 > g0:
            gaps.append((g0, g1))
            total += g1 - g0
    return total, gaps, merged


def _busy_overlap_ns(merged_busy: Sequence[tuple[float, float]], a: float, b: float) -> float:
    """Return total overlap (ns) between [a, b] and disjoint sorted busy intervals."""
    if b <= a or not merged_busy:
        return 0.0
    total = 0.0
    for s, e in merged_busy:
        if e <= a:
            continue
        if s >= b:
            break
        ov = min(b, e) - max(a, s)
        if ov > 0.0:
            total += ov
    return total


# ---------------------------------------------------------------------------
# Core analyzer
# ---------------------------------------------------------------------------

def analyze_cta_map(trace: dict[str, Any] | str | Path) -> CtaMapReport:
    """Analyze a GPU phase-timestamp trace JSON (dict or path) and return ``CtaMapReport``."""
    raw = load_trace_json(trace) if isinstance(trace, (str, Path)) else trace
    meta, nodes, edges, events = _validate_and_parse(raw)

    by_node: dict[int, list[CtaEvent]] = defaultdict(list)
    by_rank_intervals: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for ev in events:
        by_node[ev.node_id].append(ev)
        by_rank_intervals[ev.rank].append((ev.t_work_start_ns, ev.t_exit_ns))

    observed_nodes = {nid for nid, evs in by_node.items() if evs}
    if not observed_nodes:
        raise ValueError("No nodes have recorded CTA events.")

    t0_ns = min(ev.t_enter_ns for ev in events)
    t_max_ns = max(ev.t_exit_ns for ev in events)
    layer_span_us = (t_max_ns - t0_ns) / 1000.0

    # Filter edges to those whose endpoints both have observed events
    in_edges: dict[int, list[EdgeMeta]] = defaultdict(list)
    out_edges: dict[int, list[EdgeMeta]] = defaultdict(list)
    for ed in edges:
        if ed.producer_id in observed_nodes and ed.consumer_id in observed_nodes:
            in_edges[ed.consumer_id].append(ed)
            out_edges[ed.producer_id].append(ed)

    # GPU-wide merged busy intervals and idle bubbles per rank (used to separate true handoff
    # bubbles from SM-contention queuing behind a sibling kernel on multi-stream forks).
    ranks = sorted(by_rank_intervals)
    idle_by_rank_us: dict[int, float] = {}
    merged_busy_by_rank: dict[int, list[tuple[float, float]]] = {}
    all_idle_intervals_us: list[tuple[float, float]] = []
    for r in ranks:
        gap_ns, gaps, merged_busy = _compute_idle_gaps_ns(by_rank_intervals[r])
        idle_by_rank_us[r] = gap_ns / 1000.0
        merged_busy_by_rank[r] = merged_busy
        if r == ranks[0]:
            all_idle_intervals_us = [((a - t0_ns) / 1000.0, (b - t0_ns) / 1000.0) for a, b in gaps]
    idle_gap_us = max(idle_by_rank_us.values()) if idle_by_rank_us else 0.0

    # Per-node raw spans
    t_start: dict[int, float] = {}
    t_work_begin: dict[int, float] = {}
    t_end: dict[int, float] = {}
    primary_rank: dict[int, int] = {}
    for nid in observed_nodes:
        evs = by_node[nid]
        t_start[nid] = min(e.t_enter_ns for e in evs)
        t_work_begin[nid] = min(e.t_work_start_ns for e in evs)
        t_end[nid] = max(e.t_exit_ns for e in evs)
        primary_rank[nid] = evs[0].rank

    # Backtrack empirical critical path from the latest-finishing node to a root
    sink_id = max(observed_nodes, key=lambda nid: (t_end[nid], nid))
    crit_chain: list[int] = [sink_id]
    crit_in_edge: dict[int, EdgeMeta] = {}
    cur = sink_id
    while in_edges.get(cur):
        # The producer that finished latest gated the dependency barrier of `cur`
        best_edge = max(
            in_edges[cur],
            key=lambda ed: (t_end[ed.producer_id], ed.edge_type == "collective", ed.producer_id),
        )
        crit_in_edge[cur] = best_edge
        cur = best_edge.producer_id
        if cur in crit_chain:
            break
        crit_chain.append(cur)
    crit_chain.reverse()
    crit_set = set(crit_chain)

    # Compute exact non-overlapping critical-path segments (zero double-counting on PDL overlap)
    critical_segments: list[CriticalSegment] = []
    removable_by_node: dict[int, float] = {nid: 0.0 for nid in observed_nodes}
    cursor_ns = t_start[crit_chain[0]]

    for idx, nid in enumerate(crit_chain):
        nd = nodes[nid]
        if idx > 0:
            ed = crit_in_edge[nid]
            gap_end = t_work_begin[nid]
            if gap_end > cursor_ns:
                if ed.edge_type == "collective":
                    critical_segments.append(
                        CriticalSegment(
                            kind="collective_wait",
                            start_us=(cursor_ns - t0_ns) / 1000.0,
                            end_us=(gap_end - t0_ns) / 1000.0,
                            duration_us=(gap_end - cursor_ns) / 1000.0,
                            producer_id=ed.producer_id,
                            consumer_id=nid,
                            edge_type=ed.edge_type,
                        )
                    )
                else:
                    busy_ns = _busy_overlap_ns(merged_busy_by_rank[primary_rank[nid]], cursor_ns, gap_end)
                    idle_ns = max(0.0, (gap_end - cursor_ns) - busy_ns)
                    if idle_ns > 0.0:
                        critical_segments.append(
                            CriticalSegment(
                                kind="handoff",
                                start_us=(cursor_ns - t0_ns) / 1000.0,
                                end_us=(cursor_ns + idle_ns - t0_ns) / 1000.0,
                                duration_us=idle_ns / 1000.0,
                                producer_id=ed.producer_id,
                                consumer_id=nid,
                                edge_type=ed.edge_type,
                            )
                        )
                    if busy_ns > 0.0:
                        critical_segments.append(
                            CriticalSegment(
                                kind="sm_contention",
                                start_us=(cursor_ns + idle_ns - t0_ns) / 1000.0,
                                end_us=(gap_end - t0_ns) / 1000.0,
                                duration_us=busy_ns / 1000.0,
                                producer_id=ed.producer_id,
                                consumer_id=nid,
                                edge_type=ed.edge_type,
                            )
                        )
                cursor_ns = gap_end
        eff_start = max(cursor_ns, t_work_begin[nid] if idx > 0 else t_start[nid])
        eff_end = max(eff_start, t_end[nid])
        dur_us = (eff_end - eff_start) / 1000.0
        removable_by_node[nid] = dur_us
        critical_segments.append(
            CriticalSegment(
                kind="compute",
                start_us=(eff_start - t0_ns) / 1000.0,
                end_us=(eff_end - t0_ns) / 1000.0,
                duration_us=dur_us,
                node_id=nid,
                kernel_name=nd.kernel_name,
                stream_id=nd.stream_id,
            )
        )
        cursor_ns = eff_end

    critical_path_us = (t_end[crit_chain[-1]] - t_start[crit_chain[0]]) / 1000.0

    # Slack to runner-up parallel branch for critical join producers
    slack_to_parallel: dict[int, float | None] = {nid: None for nid in observed_nodes}
    for idx in range(1, len(crit_chain)):
        cons = crit_chain[idx]
        prod = crit_chain[idx - 1]
        siblings = [ed.producer_id for ed in in_edges[cons] if ed.producer_id != prod]
        if siblings:
            runner_up_end = max(t_end[s] for s in siblings)
            slack_to_parallel[prod] = max(0.0, (t_end[prod] - runner_up_end) / 1000.0)

    # Per-node detailed metrics
    node_summaries: list[NodeSummary] = []
    off_critical_warnings: list[str] = []

    for nid in sorted(observed_nodes, key=lambda i: (t_start[i], i)):
        nd = nodes[nid]
        evs = by_node[nid]
        cta_durs_us = [(e.t_exit_ns - e.t_enter_ns) / 1000.0 for e in evs]
        cta_min = min(cta_durs_us)
        cta_p50 = _pct(cta_durs_us, 50.0)
        cta_p90 = _pct(cta_durs_us, 90.0)
        cta_max = max(cta_durs_us)
        tail_imb = cta_max - cta_p50

        preds = in_edges.get(nid, [])
        if preds:
            max_prod_ed = max(
                preds,
                key=lambda ed: (t_end[ed.producer_id], ed.edge_type == "collective", ed.producer_id),
            )
            t_prod_end = t_end[max_prod_ed.producer_id]
            wait_per_cta = [
                max(0.0, min(e.t_work_start_ns, t_prod_end) - e.t_enter_ns) / 1000.0
                for e in evs
            ]
            wait_prod_us = _pct(wait_per_cta, 50.0)
            raw_gap_ns = max(0.0, t_work_begin[nid] - t_prod_end)
            if max_prod_ed.edge_type == "collective":
                handoff_us = 0.0
                coll_wait_us = raw_gap_ns / 1000.0
            else:
                busy_ov = _busy_overlap_ns(merged_busy_by_rank[primary_rank[nid]], t_prod_end, t_work_begin[nid])
                handoff_us = max(0.0, raw_gap_ns - busy_ov) / 1000.0
                coll_wait_us = 0.0
        else:
            wait_prod_us = 0.0
            handoff_us = 0.0
            coll_wait_us = 0.0

        compute_us = max(0.0, (t_end[nid] - t_work_begin[nid]) / 1000.0)
        on_crit = nid in crit_set
        rem_us = removable_by_node[nid] if on_crit else 0.0
        hidden_us = 0.0 if on_crit else compute_us

        if not on_crit and hidden_us > 0.0:
            off_critical_warnings.append(
                f"Off-critical node '{nd.kernel_name}' (node {nid}, stream {nd.stream_id}, "
                f"{hidden_us:.2f} us) is masked by the critical branch "
                f"(removable_critical_us=0.0 us): do not spend an optimization iteration on it."
            )

        node_summaries.append(
            NodeSummary(
                node_id=nid,
                kernel_name=nd.kernel_name,
                stream_id=nd.stream_id,
                ranks=sorted({e.rank for e in evs}),
                cta_count=len(evs),
                grid_dim=list(nd.grid_dim),
                block_dim=list(nd.block_dim),
                t_start_us=(t_start[nid] - t0_ns) / 1000.0,
                t_work_begin_us=(t_work_begin[nid] - t0_ns) / 1000.0,
                t_end_us=(t_end[nid] - t0_ns) / 1000.0,
                span_us=(t_end[nid] - t_start[nid]) / 1000.0,
                cta_min_us=cta_min,
                cta_p50_us=cta_p50,
                cta_p90_us=cta_p90,
                cta_max_us=cta_max,
                tail_imbalance_us=tail_imb,
                compute_us=compute_us,
                wait_producer_us=wait_prod_us,
                handoff_us=handoff_us,
                collective_wait_us=coll_wait_us,
                on_critical_path=on_crit,
                removable_critical_us=rem_us,
                hidden_off_critical_us=hidden_us,
                slack_to_parallel_us=slack_to_parallel[nid],
            )
        )

    # Layer-level critical-path aggregates
    crit_compute_us = sum(s.duration_us for s in critical_segments if s.kind == "compute")
    crit_contention_us = sum(s.duration_us for s in critical_segments if s.kind == "sm_contention")
    crit_handoff_us = sum(s.duration_us for s in critical_segments if s.kind == "handoff")
    crit_coll_wait_us = sum(s.duration_us for s in critical_segments if s.kind == "collective_wait")
    total_wait_prod_us = sum(n.wait_producer_us for n in node_summaries)
    tail_imbalance_crit_us = sum(n.tail_imbalance_us for n in node_summaries if n.on_critical_path)
    removable_critical_us = sum(s.duration_us for s in critical_segments)
    hidden_off_critical_us = sum(n.hidden_off_critical_us for n in node_summaries)

    # Dominant bottleneck classification
    denom = max(critical_path_us, 1e-9)
    coll_share = crit_coll_wait_us / denom
    handoff_share = crit_handoff_us / denom
    tail_share = tail_imbalance_crit_us / denom
    idle_share = idle_gap_us / max(layer_span_us, 1e-9)

    if coll_share >= 0.15 and crit_coll_wait_us >= max(crit_handoff_us, tail_imbalance_crit_us):
        dominant: DominantBottleneck = "collective-wait"
    elif handoff_share >= 0.12 and crit_handoff_us >= tail_imbalance_crit_us:
        dominant = "handoff-overhead"
    elif tail_share >= 0.15 and tail_imbalance_crit_us >= crit_handoff_us:
        dominant = "tail-imbalance"
    elif idle_share >= 0.15:
        dominant = "idle-bubbles"
    else:
        dominant = "producer-compute"

    # Build concise diagnostic text (ready for latest_diag.txt)
    top_crit = sorted(
        (n for n in node_summaries if n.on_critical_path),
        key=lambda n: n.removable_critical_us,
        reverse=True,
    )
    worst_tail = max(
        (n for n in node_summaries if n.on_critical_path),
        key=lambda n: n.tail_imbalance_us,
        default=None,
    )
    cont_part = f", sm_contention={crit_contention_us:.2f} us" if crit_contention_us > 0.0 else ""
    diag_lines: list[str] = [
        f"CTA-MAP BOTTLENECK: {dominant}",
        (
            f"Layer span={layer_span_us:.2f} us | critical_path={critical_path_us:.2f} us "
            f"(compute={crit_compute_us:.2f} us{cont_part}, handoff={crit_handoff_us:.2f} us, "
            f"collective_wait={crit_coll_wait_us:.2f} us) | "
            f"idle_bubbles={idle_gap_us:.2f} us | pdl_wait_overlapped={total_wait_prod_us:.2f} us | "
            f"hidden_off_critical={hidden_off_critical_us:.2f} us"
        ),
    ]
    if len(ranks) > 1:
        r_str = ", ".join(f"rank{r}={idle_by_rank_us[r]:.2f}us" for r in ranks)
        diag_lines.append(f"Multi-rank trace ({len(ranks)} ranks: {ranks}; idle bubbles: {r_str})")
    if top_crit:
        top_str = ", ".join(
            f"{n.kernel_name}={n.removable_critical_us:.2f}us" for n in top_crit[:3]
        )
        diag_lines.append(f"Top critical kernels: {top_str}")
    if worst_tail and worst_tail.tail_imbalance_us > 0.5:
        diag_lines.append(
            f"Largest critical CTA tail imbalance: {worst_tail.kernel_name} "
            f"(max-p50={worst_tail.tail_imbalance_us:.2f} us, p50={worst_tail.cta_p50_us:.2f} us, "
            f"max={worst_tail.cta_max_us:.2f} us)"
        )
    for w in off_critical_warnings:
        diag_lines.append(f"WARNING: {w}")
    diag_lines.append(NSYS_HOST_OVERHEAD_NOTE)

    return CtaMapReport(
        meta=meta,
        ranks=ranks,
        num_nodes=len(node_summaries),
        num_edges=len(edges),
        num_events=len(events),
        layer_span_us=layer_span_us,
        critical_path_us=critical_path_us,
        compute_us=crit_compute_us,
        sm_contention_us=crit_contention_us,
        wait_producer_us=total_wait_prod_us,
        handoff_us=crit_handoff_us,
        collective_wait_us=crit_coll_wait_us,
        idle_gap_us=idle_gap_us,
        idle_gap_by_rank_us=idle_by_rank_us,
        tail_imbalance_critical_us=tail_imbalance_crit_us,
        removable_critical_us=removable_critical_us,
        hidden_off_critical_us=hidden_off_critical_us,
        dominant_bottleneck=dominant,
        nodes=node_summaries,
        critical_segments=critical_segments,
        off_critical_warnings=off_critical_warnings,
        diagnostic="\n".join(diag_lines),
        _t0_ns=t0_ns,
        _idle_intervals_us=all_idle_intervals_us,
    )


# ---------------------------------------------------------------------------
# Human-readable formatter & optional timeline plot
# ---------------------------------------------------------------------------

def format_cta_map(report: CtaMapReport, *, top: int | None = None) -> str:
    m = report.meta
    hdr_bits = [
        f"{k}={m[k]}"
        for k in ("arch", "profile", "quant", "regime", "graph_mode", "layer_idx", "pdl_active", "multistream_active")
        if k in m
    ]
    lines: list[str] = []
    if hdr_bits:
        lines.append("Trace: " + "  ".join(hdr_bits))
    lines.append(report.diagnostic)
    lines.append("")
    lines.append(
        f"{'id':>3} {'st':>2} {'crit':>4} {'CTAs':>5} {'span':>8} {'p50':>7} {'p90':>7} {'max':>7} "
        f"{'tail':>7} {'wait':>7} {'hoff':>7} {'rem_us':>8} {'hid_us':>8}  kernel"
    )
    lines.append("-" * 116)
    shown = report.nodes
    if top is not None and top > 0:
        shown = sorted(
            report.nodes,
            key=lambda n: (n.on_critical_path, n.removable_critical_us, n.span_us),
            reverse=True,
        )[:top]
    for n in shown:
        hoff_total = n.handoff_us + n.collective_wait_us
        crit_mark = "YES" if n.on_critical_path else "no"
        lines.append(
            f"{n.node_id:3d} {n.stream_id:2d} {crit_mark:>4} {n.cta_count:5d} "
            f"{n.span_us:8.2f} {n.cta_p50_us:7.2f} {n.cta_p90_us:7.2f} {n.cta_max_us:7.2f} "
            f"{n.tail_imbalance_us:7.2f} {n.wait_producer_us:7.2f} {hoff_total:7.2f} "
            f"{n.removable_critical_us:8.2f} {n.hidden_off_critical_us:8.2f}  {n.kernel_name}"
        )
    return "\n".join(lines)


def plot_cta_map(report: CtaMapReport, out_path: str | Path) -> Path:
    """Render a per-node timeline showing compute, wait, GPU idle bubbles, and critical path."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required for --plot; install optional plotting extras (uv sync --extra plot)."
        ) from exc

    out = Path(out_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)

    ordered = sorted(report.nodes, key=lambda n: (n.t_start_us, n.node_id))
    fig_h = max(3.5, 0.42 * len(ordered) + 1.8)
    fig, ax = plt.subplots(figsize=(11, fig_h))

    # Shade GPU-wide idle bubbles
    for g0, g1 in report._idle_intervals_us:
        ax.axvspan(g0, g1, color="#f8d7da", alpha=0.55, zorder=0)

    ylabels: list[str] = []
    for row, n in enumerate(ordered):
        y = len(ordered) - 1 - row
        ylabels.append(f"[{n.node_id}:s{n.stream_id}] {n.kernel_name}")
        # PDL wait phase (before t_work_begin_us)
        wait_span = max(0.0, n.t_work_begin_us - n.t_start_us)
        if wait_span > 0.0:
            ax.barh(y, wait_span, left=n.t_start_us, height=0.55, color="#f0ad4e", edgecolor="#b07510", zorder=2)
        # Effective compute phase
        comp_span = max(0.0, n.t_end_us - n.t_work_begin_us)
        if n.on_critical_path:
            ax.barh(
                y, comp_span, left=n.t_work_begin_us, height=0.55,
                color="#1f77b4", edgecolor="#0b2e4d", linewidth=1.4, zorder=3,
            )
        else:
            ax.barh(
                y, comp_span, left=n.t_work_begin_us, height=0.55,
                color="#b0bec5", edgecolor="#607d8b", hatch="//", alpha=0.85, zorder=2,
            )

    # Mark critical handoff / collective wait segments
    for seg in report.critical_segments:
        if seg.kind in ("handoff", "collective_wait") and seg.duration_us > 0:
            color = "#d62728" if seg.kind == "collective_wait" else "#ff5722"
            ax.axvspan(seg.start_us, seg.end_us, color=color, alpha=0.22, zorder=1)

    ax.set_yticks(range(len(ordered)))
    ax.set_yticklabels(list(reversed(ylabels)), fontsize=8.5)
    ax.set_xlabel("Time relative to layer start (µs)")
    ax.set_title(
        f"CTA Phase Map — bottleneck: {report.dominant_bottleneck} | "
        f"critical={report.critical_path_us:.1f} µs | hidden={report.hidden_off_critical_us:.1f} µs"
    )
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    legend_handles = [
        Patch(facecolor="#1f77b4", edgecolor="#0b2e4d", label="Compute (critical path)"),
        Patch(facecolor="#b0bec5", edgecolor="#607d8b", hatch="//", label="Compute (hidden off-critical)"),
        Patch(facecolor="#f0ad4e", edgecolor="#b07510", label="PDL producer wait"),
        Patch(facecolor="#f8d7da", label="GPU idle bubble"),
        Patch(facecolor="#ff5722", alpha=0.4, label="Critical handoff / collective wait"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out
