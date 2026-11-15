"""Campaign orchestration: model x engine x scenario x level x repeat."""

from __future__ import annotations

import asyncio
import dataclasses as dc
import datetime as _dt
import json
import platform
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

from . import __version__, analysis, gpu
from .client import LoadSpec, Record, _client, _one, closed_loop, open_loop
from .config import Campaign, EngineSpec, Model, Scenario
from .engines import EngineAdapter, EngineError, make_adapter
from .prompts import FnTokenizer, HFTokenizer, PromptPool, synthetic_corpus


@dc.dataclass
class Level:
    scenario: Scenario
    prompt_tokens: int
    output_tokens: int
    concurrency: int | None = None
    rate: float | None = None

    @property
    def label(self) -> str:
        s = f"P{self.prompt_tokens}-O{self.output_tokens}"
        if self.rate is not None:
            return f"{s}-R{self.rate:g}"
        return f"{s}-N{self.concurrency}"


def levels_of(s: Scenario) -> list[Level]:
    out = []
    if s.kind == "native":
        return [Level(s, p, o) for p in s.prompt_tokens for o in s.output_tokens]
    for p in s.prompt_tokens:
        for o in s.output_tokens:
            if s.kind == "open":
                out += [Level(s, p, o, rate=r) for r in s.rates]
            else:
                out += [Level(s, p, o, concurrency=n) for n in s.concurrency]
    return out


def sizing(spec: EngineSpec, s: Scenario) -> tuple[int, int, str | None]:
    """Server slots and context per slot needed by a scenario."""
    need_ctx = max(p + o for p in s.prompt_tokens for o in s.output_tokens) + 64
    need_ctx = -(-need_ctx // 256) * 256
    warn = None
    ctx = spec.ctx_per_slot or need_ctx
    if ctx < need_ctx:
        warn = f"ctx_per_slot {ctx} < {need_ctx} needed by {s.name}; using {need_ctx}"
        ctx = need_ctx
    if spec.slots:
        slots = spec.slots
    elif s.kind == "open":
        slots = s.slots or 32
    else:
        slots = s.slots or max(s.concurrency or [1])
    return slots, ctx, warn


class Runner:
    def __init__(self, campaign: Campaign, log: Callable[[str], None] = print,
                 models: list[str] | None = None, engines: list[str] | None = None):
        self.c = campaign
        self.log = log
        self.models = [m for m in campaign.models if not models or m.name in models]
        self.engines = [e for e in campaign.engines if not engines or e.name in engines]
        self.root = Path(campaign.output_dir) / campaign.name
        self._pools: dict[tuple[str, str], PromptPool] = {}

    # ------------------------------------------------------------------ plan
    def pairs(self):
        for m in self.models:
            for e in self.engines:
                if e.mode == "launch" and e.name not in m.artifacts:
                    self.log(f"skip {m.name} x {e.name}: no artifact for this engine in the registry")
                    continue
                yield m, e

    def dry_run(self) -> None:
        meas = self.c.measurement
        total = 0
        for m, e in self.pairs():
            a = make_adapter(e, m)
            self.log(f"\n## {m.name} x {e.name} ({e.mode}, {a.base_url})")
            for s in self.c.scenarios:
                lv = levels_of(s)
                reps = s.repeats or meas.repeats
                if s.kind == "native":
                    self.log(f"  [{s.name}] native micro-benchmark, batches {s.batch}")
                    continue
                slots, ctx, warn = sizing(e, s)
                if warn:
                    self.log(f"  ! {warn}")
                if e.mode == "launch":
                    self.log(f"  [{s.name}] $ {shlex.join(a.launch_argv(slots, ctx))}")
                else:
                    self.log(f"  [{s.name}] attach to {a.base_url}")
                secs = len(lv) * reps * ((s.warmup_s or meas.warmup_s) + (s.duration_s or meas.duration_s))
                total += secs
                self.log(f"      {len(lv)} levels x {reps} repeats: {', '.join(l.label for l in lv)}"
                         f"  (~{secs / 60:.0f} min of load)")
        self.log(f"\ntotal load time ~{total / 3600:.1f} h, plus engine start-ups and cooling")

    # ------------------------------------------------------------------- run
    def run(self) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        self._write_manifest()
        for m, e in self.pairs():
            adapter = make_adapter(e, m)
            for s in self.c.scenarios:
                try:
                    if s.kind == "native":
                        self._native(adapter, s)
                    else:
                        self._scenario(adapter, s)
                except EngineError as err:
                    self.log(f"!! {m.name} x {e.name} [{s.name}]: {err}")
                finally:
                    adapter.stop()
        from .report import build
        build(self.root)
        return self.root

    def _scenario(self, a: EngineAdapter, s: Scenario) -> None:
        meas = self.c.measurement
        slots, ctx, warn = sizing(a.spec, s)
        if warn:
            self.log(f"  ! {warn}")
        lv = levels_of(s)
        reps = s.repeats or meas.repeats
        base = self.root / a.model.name / a.spec.name / s.name
        todo = [(l, r) for l in lv for r in range(1, reps + 1)
                if not (base / l.label / f"r{r}" / "summary.json").exists()]
        if not todo:
            self.log(f"= {a.model.name} x {a.spec.name} [{s.name}] already done")
            return
        self.log(f"\n== {a.model.name} x {a.spec.name} [{s.name}] {len(todo)} runs ==")
        if a.launches:
            gpu.wait_cool(meas.cool_below_c, meas.cool_timeout_s, self.log)
            argv = a.start(slots, ctx, base / "server.log")
            self.log(f"   started: {shlex.join(argv or [])}")
        a.wait_ready()
        pool = self._pool(a)
        for level, rep in todo:
            self._level(a, level, rep, base / level.label / f"r{rep}", pool)
        if a.launches:
            a.stop()

    def _pool(self, a: EngineAdapter) -> PromptPool:
        key = (a.model.name, a.spec.name)
        if key not in self._pools:
            if a.model.tokenizer.startswith("hf:"):
                tok = HFTokenizer(a.model.tokenizer[3:])
            else:
                tok = FnTokenizer(a.tokenize, a.detokenize)
            corpus = (Path(self.c.corpus).read_text(encoding="utf-8", errors="replace")
                      if self.c.corpus else synthetic_corpus(seed=self.c.seed))
            self._pools[key] = PromptPool(tok, corpus, seed=self.c.seed)
        return self._pools[key]

    def _level(self, a: EngineAdapter, level: Level, rep: int, d: Path, pool: PromptPool) -> None:
        meas, s = self.c.measurement, level.scenario
        warm = s.warmup_s if s.warmup_s is not None else meas.warmup_s
        dur = s.duration_s if s.duration_s is not None else meas.duration_s
        d.mkdir(parents=True, exist_ok=True)
        gpu.wait_cool(meas.cool_below_c, meas.cool_timeout_s, self.log)

        prompts = pool.get(level.prompt_tokens, self.c.prompt_pool)
        spec = LoadSpec(
            base_url=a.base_url, model=a.model_id(), api=self.c.api, prompts=prompts,
            max_tokens=level.output_tokens, temperature=self.c.temperature,
            extras={**a.request_extras(), **a.spec.extra_body},
            warmup_s=warm, duration_s=dur, drain_s=meas.drain_s,
            request_timeout_s=meas.request_timeout_s, parse_timings=a.parse_timings,
        )
        raw_b, before = a.scrape_metrics()
        thr0 = gpu.throttle_counters()
        t_start = _dt.datetime.now().isoformat(timespec="seconds")
        with gpu.Sampler(d / "gpu.csv") as sampler:
            if level.rate is not None:
                recs = asyncio.run(open_loop(spec, level.rate, seed=self.c.seed + rep))
            else:
                recs = asyncio.run(closed_loop(spec, level.concurrency or 1))
        raw_a, after = a.scrape_metrics()
        thr1 = gpu.throttle_counters()

        if raw_b is not None:
            (d / "server_metrics_before.prom").write_text(raw_b, encoding="utf-8")
        if raw_a is not None:
            (d / "server_metrics_after.prom").write_text(raw_a, encoding="utf-8")
        rows = [json.loads(r.to_json()) for r in recs]
        with open(d / "requests.jsonl", "w", encoding="utf-8") as f:
            for r in recs:
                f.write(r.to_json() + "\n")

        summ: dict[str, Any] = {
            "campaign": self.c.name, "machine": self.c.machine, "model": a.model.name,
            "precision": a.artifact.precision if a.artifact else None,
            "engine": a.spec.name, "scenario": s.name, "kind": s.kind, "level": level.label,
            "repeat": rep, "prompt_tokens": level.prompt_tokens, "output_tokens": level.output_tokens,
            "concurrency": level.concurrency, "rate": level.rate, "warmup_s": warm, "duration_s": dur,
            "started": t_start,
        }
        summ.update(analysis.summarize(rows, warm, dur, self.c.slo, level.output_tokens))
        summ.update(a.server_summary(before, after))
        missing = [m for m in a.expected_metrics() if after is None or m not in after]
        if missing:
            summ["missing_server_metrics"] = missing
        summ.update(sampler.summary())
        for k in thr1:
            if k in thr0:
                summ[k] = round(thr1[k] - thr0[k], 1)
        (d / "summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
        self.log(self._line(summ))

    @staticmethod
    def _line(s: dict) -> str:
        def f(k, fmt="{:.0f}"):
            v = s.get(k)
            return "-" if v is None else fmt.format(v)
        flag = "" if s.get("output_length_ok") in (True, None) else "  ! output shorter than max_tokens"
        return (f"   {s['level']:<18} r{s['repeat']}  ok {s['ok']:>4}  err {s['errors']:>2}  "
                f"TTFT p50/p95 {f('ttft_ms_p50')}/{f('ttft_ms_p95')} ms  "
                f"ITL p50 {f('itl_ms_p50', '{:.1f}')} ms  out {f('system_out_tok_s', '{:.1f}')} tok/s  "
                f"SLO {f('slo_attainment', '{:.0%}')}{flag}")

    def _native(self, a: EngineAdapter, s: Scenario) -> None:
        for p in s.prompt_tokens:
            for o in s.output_tokens:
                d = self.root / a.model.name / a.spec.name / s.name / f"P{p}-O{o}"
                if (d / "native.json").exists():
                    continue
                d.mkdir(parents=True, exist_ok=True)
                gpu.wait_cool(self.c.measurement.cool_below_c, self.c.measurement.cool_timeout_s, self.log)
                self.log(f"\n== {a.model.name} x {a.spec.name} [{s.name}] native P{p} O{o} batches {s.batch}")
                try:
                    rows = a.native_bench(p, o, s.batch, d / "native.log")
                except NotImplementedError as e:
                    self.log(f"   skipped: {e}")
                    return
                payload = {"model": a.model.name, "engine": a.spec.name, "scenario": s.name,
                           "precision": a.artifact.precision if a.artifact else None, "rows": rows}
                (d / "native.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
                for r in rows:
                    self.log(f"   B={r['batch']:>3}  S_PP {r['s_pp_tok_s']:8.1f} tok/s  "
                             f"S_TG {r['s_tg_tok_s']:7.1f} tok/s")

    # ----------------------------------------------------------------- check
    def check(self) -> bool:
        """Start each model x engine, send one request, report what works."""
        all_ok = True
        for m, e in self.pairs():
            a = make_adapter(e, m)
            self.log(f"\n## {m.name} x {e.name}")
            try:
                if a.launches:
                    a.start(1, 2048, self.root / "check" / f"{m.name}-{e.name}.log")
                a.wait_ready()
                self.log(f"   ready, model id: {a.model_id()}")
                try:
                    p = self._pool(a).get(64, 1)
                    self.log(f"   tokenizer ok: prompt of {p[0].tokens} tokens")
                except Exception as err:  # noqa: BLE001
                    self.log(f"   ! tokenizer: {err}")
                    all_ok = False
                    p = [type("P", (), {"text": "Write a long story about a lighthouse.", "tokens": 0})()]
                _, before = a.scrape_metrics()
                spec = LoadSpec(a.base_url, a.model_id(), self.c.api, p, 16, 0.0,
                                {**a.request_extras(), **e.extra_body}, 0, 0, 0, 120, a.parse_timings)
                rec = asyncio.run(_single(spec))
                _, after = a.scrape_metrics()
                if rec.status != "ok":
                    self.log(f"   ! request failed: {rec.error}")
                    all_ok = False
                    continue
                ok_len = rec.completion_tokens == 16
                self.log(f"   request ok: {rec.completion_tokens} tokens generated "
                         f"({'exact' if ok_len else 'EXPECTED 16: ignore_eos / max_tokens not honoured'}), "
                         f"TTFT {(rec.t_first - rec.t_send) * 1000:.0f} ms")
                all_ok &= ok_len
                self.log(f"   per-request server timings: {'yes' if rec.server else 'no'}")
                if after is None:
                    self.log("   ! /metrics not available")
                else:
                    missing = [x for x in a.expected_metrics() if x not in after]
                    self.log("   server metrics: " + ("all expected present" if not missing
                                                       else f"missing {missing}"))
            except EngineError as err:
                self.log(f"   ! {err}")
                all_ok = False
            finally:
                a.stop()
        return all_ok

    def _write_manifest(self) -> None:
        def run(cmd):
            try:
                return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
            except Exception:  # noqa: BLE001
                return None
        manifest = {
            "tool": "infer-eval", "version": __version__,
            "written": _dt.datetime.now().isoformat(timespec="seconds"),
            "host": platform.node(), "platform": platform.platform(),
            "gpus": run(["nvidia-smi", "-L"]) if gpu.available() else None,
            "driver": run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
            if gpu.available() else None,
            "campaign": dc.asdict(self.c),
        }
        (self.root / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")


async def _single(spec: LoadSpec) -> Record:
    t0 = time.perf_counter()
    async with _client(spec, 1) as client:
        rec = Record(id=0, t_send=0.0)
        return await _one(client, spec, rec, spec.prompts[0], t0)
