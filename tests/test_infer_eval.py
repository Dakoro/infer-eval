from __future__ import annotations

import asyncio
import json
import os
import socket
import stat
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import httpx
import pytest

from infer_eval import prom
from infer_eval.analysis import pct, predict_closed
from infer_eval.client import LoadSpec, open_loop
from infer_eval.config import load_campaign
from infer_eval.engines.llamacpp import parse_batched_bench
from infer_eval.prompts import PromptPool
from infer_eval.runner import Runner

HERE = Path(__file__).parent
MOCK = HERE / "mock_engine.py"

BATCHED_BENCH_OUT = """
llama_batched_bench: n_kv_max = 24576, n_batch = 2048, n_ubatch = 512, flash_attn = -1

|    PP |     TG |    B |   N_KV |   T_PP s | S_PP t/s |   T_TG s | S_TG t/s |      T s |    S t/s |
|-------|--------|------|--------|----------|----------|----------|----------|----------|----------|
|   512 |    128 |    1 |    640 |    0.176 |  2903.30 |    0.817 |   156.68 |    0.993 |   644.33 |
|   512 |    128 |    2 |   1280 |    0.316 |  3241.44 |    1.018 |   251.43 |    1.334 |   959.46 |
|   512 |    128 |    4 |   2560 |    0.623 |  3286.89 |    1.691 |   302.76 |    2.314 |  1106.21 |
"""


# ---------------------------------------------------------------- unit tests
def test_prom_parse_sums_labels_and_skips_buckets():
    text = textwrap.dedent("""\
        # HELP x
        vllm:prompt_tokens_total{model_name="a"} 10
        vllm:prompt_tokens_total{model_name="b"} 5
        vllm:ttft_seconds_bucket{le="1"} 3
        vllm:ttft_seconds_sum{model_name="a"} 1.5
        vllm:ttft_seconds_count{model_name="a"} 3
        """)
    d = prom.parse(text)
    assert d["vllm:prompt_tokens_total"] == 15
    assert "vllm:ttft_seconds_bucket" not in d
    assert prom.hist_mean({}, d, "vllm:ttft_seconds") == 0.5


def test_percentile_matches_linear_interpolation():
    assert pct([1, 2, 3, 4], 50) == 2.5
    assert pct([10], 95) == 10
    assert pct([], 50) is None


def test_parse_batched_bench_and_prediction():
    rows = parse_batched_bench(BATCHED_BENCH_OUT)
    assert [r["batch"] for r in rows] == [1, 2, 4]
    assert rows[0]["s_tg_tok_s"] == 156.68
    p = predict_closed(512, 128, rows[0]["s_pp_tok_s"], rows[0]["s_tg_tok_s"])
    # Same figure as the laptop analysis: about 132 output tok/s at N=1.
    assert 125 < p["pred_out_tok_s"] < 135


# ------------------------------------------------------------- mock servers
def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def wait_up(url: str, timeout=15):
    t = time.time()
    while time.time() - t < timeout:
        try:
            if httpx.get(url + "/health", timeout=1).status_code == 200:
                return
        except httpx.HTTPError:
            time.sleep(0.1)
    raise RuntimeError("mock did not start")


@pytest.fixture
def mock():
    procs = []

    def start(flavor: str, **kw) -> str:
        port = free_port()
        args = [sys.executable, str(MOCK), "--flavor", flavor, "--port", str(port)]
        for k, v in kw.items():
            args += [f"--{k.replace('_', '-')}", str(v)]
        procs.append(subprocess.Popen(args))
        url = f"http://127.0.0.1:{port}"
        wait_up(url)
        return url

    yield start
    for p in procs:
        p.terminate()
        p.wait()


class WS:
    """Whitespace tokenizer, matching the mock servers."""

    def __init__(self):
        self.v, self.inv = {}, []

    def encode(self, text):
        out = []
        for w in text.split():
            if w not in self.v:
                self.v[w] = len(self.inv)
                self.inv.append(w)
            out.append(self.v[w])
        return out

    def decode(self, ids):
        return " ".join(self.inv[i] for i in ids)


def test_poisson_rate_is_respected(mock):
    url = mock("vllm", itl_ms=1)
    pool = PromptPool(WS(), "word " * 5000 + " ".join(f"w{i}" for i in range(5000)))
    spec = LoadSpec(url, "m", "completions", pool.get(32, 50), 4, 0.0, {"ignore_eos": True},
                    0.0, 10.0, 5.0, 30.0, lambda c: None)
    recs = asyncio.run(open_loop(spec, rate=20.0, seed=1))
    # 200 expected; a Poisson count has sd ~14, so this bound fails only on a real bias.
    assert 150 < len(recs) < 250
    assert all(r.status == "ok" for r in recs)


# ---------------------------------------------------------------- end to end
def write_campaign(tmp: Path, engines_yaml: str, scenarios_yaml: str, models_yaml: str) -> Path:
    p = tmp / "campaign.yaml"
    head = ("campaign: e2e\nmachine: test\noutput_dir: results\nprompt_pool: 32\n"
            "measurement: {warmup_s: 0.5, duration_s: 2, repeats: 1, drain_s: 5, request_timeout_s: 30}\n"
            "slo: {ttft_ms: 200, itl_ms: 20, attainment: 0.95}\n")
    body = "".join(f"{k}:\n{textwrap.indent(v.strip(), '  ')}\n"
                   for k, v in (("models", models_yaml), ("engines", engines_yaml), ("scenarios", scenarios_yaml)))
    p.write_text(head + body, encoding="utf-8")
    return p


SCENARIOS = """\
- {name: prefill, kind: prefill, prompt_tokens: [64, 256]}
- {name: decode, kind: decode, output_tokens: [32], concurrency: [1, 4]}
- {name: sweep, kind: closed, prompt_tokens: 128, output_tokens: 16, concurrency: [1, 4]}
- {name: poisson, kind: open, prompt_tokens: 128, output_tokens: 16, rates: [5, 20]}
"""


def test_attach_three_engines(mock, tmp_path, monkeypatch):
    urls = {f: mock(f) for f in ("llamacpp", "vllm", "sglang")}
    engines = "\n".join(f"{f}: {{mode: attach, url: '{u}'}}" for f, u in urls.items())
    models = "demo:\n  tokenizer: server\n  artifacts: {llamacpp: {path: x.gguf, precision: q8_0}}\n"
    camp = load_campaign(write_campaign(tmp_path, engines, SCENARIOS, models))
    r = Runner(camp, log=lambda m: None)
    # SGLang has no tokenize endpoint: give every engine the mock's whitespace tokenizer.
    monkeypatch.setattr(r, "_pool", lambda a: r._pools.setdefault(
        (a.model.name, a.spec.name), PromptPool(WS(), " ".join(f"w{i}" for i in range(20000)))))
    root = r.run()

    levels = list(root.rglob("summary.json"))
    assert len(levels) == 3 * (2 + 2 + 2 + 2)
    for p in levels:
        s = json.loads(p.read_text())
        assert s["ok"] > 0 and s["errors"] == 0, p
        assert s["output_length_ok"] is True, p
        assert s["mean_prompt_tokens"] == s["prompt_tokens"], p
        assert not s.get("missing_server_metrics"), (p, s.get("missing_server_metrics"))
        assert s["srv_prefill_tok_s"] and s["srv_prefill_tok_s"] > 0, p
    # llama.cpp per-response timings are read and summarised.
    pre = json.loads(next((root / "demo" / "llamacpp" / "prefill").rglob("summary.json")).read_text())
    assert pre["timings_prefill_tok_s_p50"] > 0
    # vLLM's server-side prefill/decode split is read.
    dec = json.loads(next((root / "demo" / "vllm" / "decode").rglob("summary.json")).read_text())
    assert dec["srv_decode_ms"] > 0 and dec["srv_decode_tok_s_per_seq"] > 100
    report = (root / "report.md").read_text()
    assert "Capacity within the SLO" in report
    assert (root / "levels.csv").exists() and (root / "summary.csv").exists()


def test_launch_llamacpp_with_native(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    server = bindir / "llama-server"
    server.write_text(f"#!/bin/sh\nexec {sys.executable} {MOCK} --flavor llamacpp \"$@\"\n")
    bench = bindir / "llama-batched-bench"
    bench.write_text("#!/bin/sh\ncat <<'EOF'\n" + BATCHED_BENCH_OUT + "\nEOF\n")
    for f in (server, bench):
        f.chmod(f.stat().st_mode | stat.S_IEXEC)
    model = tmp_path / "m.gguf"
    model.write_text("fake")
    port = free_port()
    engines = f"llamacpp: {{mode: launch, port: {port}, binary: '{bindir}', startup_timeout_s: 20}}"
    models = f"demo:\n  artifacts: {{llamacpp: {{path: '{model}', precision: q1_0}}}}\n"
    scen = ("- {name: native, kind: native, prompt_tokens: 512, output_tokens: 128, batch: [1, 2, 4]}\n"
            "- {name: sweep, kind: closed, prompt_tokens: 64, output_tokens: 16, concurrency: [1, 2]}\n")
    camp = load_campaign(write_campaign(tmp_path, engines, scen, models))
    logs: list[str] = []
    r = Runner(camp, log=logs.append)
    r.dry_run()
    assert any("--parallel 2" in l for l in logs)
    root = r.run()
    native = json.loads(next(root.rglob("native.json")).read_text())
    assert [x["batch"] for x in native["rows"]] == [1, 2, 4]
    assert len(list((root / "demo" / "llamacpp" / "sweep").rglob("summary.json"))) == 2
    assert "Native micro-benchmarks" in (root / "report.md").read_text()
    # The server was stopped: the port is free again.
    with pytest.raises(httpx.HTTPError):
        httpx.get(f"http://127.0.0.1:{port}/health", timeout=1)
    # A second run resumes and does nothing.
    logs.clear()
    Runner(camp, log=logs.append).run()
    assert any("already done" in l for l in logs)


def test_reasoning_stream_ttft_vs_ttfo(mock):
    from dataclasses import asdict
    from infer_eval.analysis import summarize
    from infer_eval.client import closed_loop
    from infer_eval.config import SLO

    url = mock("vllm", itl_ms=10, reasoning_tokens=4)
    pool = PromptPool(WS(), " ".join(f"w{i}" for i in range(2000)))
    spec = LoadSpec(url, "m", "chat", pool.get(16, 10), 8, 0.0, {"ignore_eos": True},
                    0.0, 0.3, 2.0, 10.0, lambda c: None)
    recs = asyncio.run(closed_loop(spec, concurrency=1))
    assert recs and all(r.status == "ok" for r in recs)
    for r in recs:
        assert r.reasoning_chunks == 4
        assert r.output_chunks == 4
        assert r.chunks == 8
        assert r.t_first is not None and r.t_first_output is not None
        assert r.t_first_output > r.t_first

    raw = [asdict(r) for r in recs]
    s_default = summarize(raw, 0.0, 0.3, SLO(ttft_ms=500, itl_ms=50), max_tokens=8)
    assert s_default["ttfo_ms_p50"] > s_default["ttft_ms_p50"]
    assert s_default["ttfo_ms_p99"] >= s_default["ttfo_ms_p50"]
    assert s_default["slo_attainment"] == 1.0

    # Strict TTFO target rejects requests whose thinking phase delays first output token
    s_strict = summarize(raw, 0.0, 0.3, SLO(ttft_ms=500, itl_ms=50, ttfo_ms=20), max_tokens=8)
    assert s_strict["slo_attainment"] == 0.0


def test_non_reasoning_and_completions_compat(mock):
    from dataclasses import asdict
    from infer_eval.analysis import summarize
    from infer_eval.client import closed_loop
    from infer_eval.config import SLO

    url = mock("vllm", itl_ms=2)
    pool = PromptPool(WS(), " ".join(f"w{i}" for i in range(2000)))
    for api in ("completions", "chat"):
        spec = LoadSpec(url, "m", api, pool.get(16, 10), 6, 0.0, {"ignore_eos": True},
                        0.0, 0.15, 2.0, 10.0, lambda c: None)
        recs = asyncio.run(closed_loop(spec, concurrency=1))
        assert recs and all(r.status == "ok" for r in recs)
        for r in recs:
            assert r.reasoning_chunks == 0
            assert r.output_chunks == r.chunks == 6
            assert r.t_first_output == r.t_first
        s = summarize([asdict(r) for r in recs], 0.0, 0.15, SLO(ttft_ms=500, itl_ms=50), max_tokens=6)
        assert "ttfo_ms_p50" not in s

    # Legacy record without t_first_output / reasoning_chunks keys
    legacy = [{"t_send": 0.0, "t_first": 0.01, "t_last": 0.05, "t_end": 0.05,
               "gaps_ms": [10.0, 10.0, 10.0, 10.0], "chunks": 5, "completion_tokens": 5, "status": "ok"}]
    s_leg = summarize(legacy, 0.0, 1.0, SLO(ttft_ms=50, itl_ms=20, ttfo_ms=50), max_tokens=5)
    assert s_leg["slo_attainment"] == 1.0
    assert "ttfo_ms_p50" not in s_leg


def test_itl_spike_slo_attainment(mock):
    from dataclasses import asdict
    from infer_eval.analysis import summarize
    from infer_eval.client import closed_loop
    from infer_eval.config import SLO

    url = mock("vllm", itl_ms=5, itl_spike_ms=100, itl_spike_at=4)
    pool = PromptPool(WS(), " ".join(f"w{i}" for i in range(2000)))
    spec = LoadSpec(url, "m", "chat", pool.get(16, 10), 16, 0.0, {"ignore_eos": True},
                    0.0, 0.3, 2.0, 10.0, lambda c: None)
    recs = asyncio.run(closed_loop(spec, concurrency=1))
    assert recs and all(r.status == "ok" for r in recs)
    raw = [asdict(r) for r in recs]

    # Mean TPOT (~12 ms) passes default SLO, but per-request ITL p99 (~105 ms) fails itl_p99_ms=60
    s_mean = summarize(raw, 0.0, 0.3, SLO(ttft_ms=500, itl_ms=50), max_tokens=16)
    s_p99 = summarize(raw, 0.0, 0.3, SLO(ttft_ms=500, itl_ms=50, itl_p99_ms=60), max_tokens=16)
    assert s_mean["slo_attainment"] == 1.0
    assert s_p99["slo_attainment"] == 0.0


def test_report_shows_ttfo_and_extended_slo(tmp_path):
    from infer_eval import report

    manifest = {
        "campaign": {
            "machine": "test",
            "slo": {"ttft_ms": 500, "itl_ms": 50, "ttfo_ms": 1500, "itl_p99_ms": 100, "attainment": 0.95},
            "scenarios": [{"name": "sweep"}],
        },
        "gpus": ["MockGPU"],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    run_dir = tmp_path / "qwen3" / "vllm" / "sweep" / "P64-O16-N1" / "r1"
    run_dir.mkdir(parents=True)
    summary = {
        "model": "qwen3", "precision": "fp8", "engine": "vllm", "scenario": "sweep", "kind": "closed",
        "level": "P64-O16-N1", "prompt_tokens": 64, "output_tokens": 16, "concurrency": 1, "rate": None,
        "system_out_tok_s": 50.0, "system_req_s": 3.0, "ttft_ms_p50": 40.0, "ttft_ms_p95": 60.0,
        "ttfo_ms_p50": 420.0, "ttfo_ms_p95": 510.0, "itl_ms_p50": 15.0, "decode_tok_s_per_seq": 66.0,
        "slo_attainment": 1.0, "output_length_ok": True,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    out = report.build(tmp_path).read_text(encoding="utf-8")
    assert "TTFO ≤ 1500 ms" in out
    assert "ITL p99 ≤ 100 ms" in out
    assert "TTFO p50 / p95" in out
    assert "420 / 510" in out


CUSTOM_SERVER_SCRIPT = r'''
import argparse, json, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path == "/ready":
            b = b'{"ok": true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
            return
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()
    def do_POST(self):
        if self.path != "/generate":
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        n_prompt = len(body["input"].split())
        n_out = int(body["limit"])
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        for i in range(n_out):
            if i:
                time.sleep(0.002)
            ev = {"tok": "w "}
            self.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
            self.wfile.flush()
        end_ev = {"meta": {"in": n_prompt, "out": n_out}}
        self.wfile.write(b"data: " + json.dumps(end_ev).encode() + b"\n\ndata: [DONE]\n\n")
        self.wfile.flush()
        self.close_connection = True

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
a = ap.parse_args()
ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
'''


def test_generic_adapter_attach_and_launch(tmp_path, monkeypatch):
    srv_script = tmp_path / "custom_srv.py"
    srv_script.write_text(CUSTOM_SERVER_SCRIPT, encoding="utf-8")
    models = "custom-m:\n  tokenizer: server\n"
    scen = "- {name: sweep, kind: closed, prompt_tokens: 32, output_tokens: 8, concurrency: [1]}\n"

    # 1) Mode attach sur serveur custom (sans /v1/models, health=/ready, endpoint=/generate)
    attach_dir = tmp_path / "attach"
    attach_dir.mkdir()
    port_attach = free_port()
    proc = subprocess.Popen([sys.executable, str(srv_script), "--port", str(port_attach)])
    try:
        t0 = time.time()
        while time.time() - t0 < 10:
            if proc.poll() is not None:
                raise RuntimeError(f"custom server exited with code {proc.returncode}")
            try:
                if httpx.get(f"http://127.0.0.1:{port_attach}/ready", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.1)
        else:
            raise RuntimeError("custom server did not become ready")
        engines_attach = (
            f"generic:\n"
            f"  mode: attach\n"
            f"  url: http://127.0.0.1:{port_attach}\n"
            f"  health_path: /ready\n"
            f"  endpoint_path: /generate\n"
            f"  model_id: custom-m\n"
            f"  startup_timeout_s: 10\n"
            f"  request_fields: {{prompt: input, max_tokens: limit, stream: stream}}\n"
            f"  response_fields: {{content: tok, prompt_tokens: meta.in, completion_tokens: meta.out}}\n"
        )
        camp = load_campaign(write_campaign(attach_dir, engines_attach, scen, models))
        r = Runner(camp, log=lambda m: None)
        monkeypatch.setattr(r, "_pool", lambda a: r._pools.setdefault(
            (a.model.name, a.spec.name), PromptPool(WS(), " ".join(f"w{i}" for i in range(4000)))))
        root = r.run()
        summ = json.loads(next(root.rglob("summary.json")).read_text())
        assert summ["ok"] > 0 and summ["errors"] == 0
        assert summ["mean_prompt_tokens"] == 32
        assert summ["mean_output_tokens"] == 8
        assert summ["output_length_ok"] is True
    finally:
        proc.terminate()
        proc.wait()

    # 2) Mode launch via argv + placeholder {port} sans artefact dans le registre
    launch_dir = tmp_path / "launch"
    launch_dir.mkdir()
    port_launch = free_port()
    engines_launch = (
        f"generic:\n"
        f"  mode: launch\n"
        f"  port: {port_launch}\n"
        f"  argv: ['{sys.executable}', '{srv_script}', '--port', '{{port}}']\n"
        f"  health_path: /ready\n"
        f"  endpoint_path: /generate\n"
        f"  model_id: custom-m\n"
        f"  startup_timeout_s: 15\n"
        f"  request_fields: {{prompt: input, max_tokens: limit, stream: stream}}\n"
        f"  response_fields: {{content: tok, prompt_tokens: meta.in, completion_tokens: meta.out}}\n"
    )
    camp2 = load_campaign(write_campaign(launch_dir, engines_launch, scen, models))
    r2 = Runner(camp2, log=lambda m: None)
    monkeypatch.setattr(r2, "_pool", lambda a: r2._pools.setdefault(
        (a.model.name, a.spec.name), PromptPool(WS(), " ".join(f"w{i}" for i in range(4000)))))
    root2 = r2.run()
    summ2 = json.loads(next(root2.rglob("summary.json")).read_text())
    assert summ2["ok"] > 0 and summ2["errors"] == 0
    assert summ2["mean_output_tokens"] == 8
    # Le serveur lancé a bien été arrêté
    with pytest.raises(httpx.HTTPError):
        httpx.get(f"http://127.0.0.1:{port_launch}/ready", timeout=1)
