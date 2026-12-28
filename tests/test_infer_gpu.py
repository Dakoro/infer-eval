from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from infer_gpu import hwmetrics, kernels, ncu
from infer_gpu.analysis import Phases, analyze, bits_per_weight, model_info, window_stats
from infer_gpu.report import build
from infer_gpu.trace import Trace, TraceSet, load_infer_gpu, load_nvidia_smi
from infer_eval.config import load_campaign
from infer_eval.runner import Runner

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
FAKE_NVML = HERE / "fake_nvml"
MOCK = HERE / "mock_engine.py"


@pytest.fixture
def fake_nvml(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", f"{FAKE_NVML}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    monkeypatch.setenv("FAKE_NVML_GPM", "1")


# ------------------------------------------------------------------ recorder
def test_recorder_writes_aligned_trace(tmp_path, fake_nvml):
    out = tmp_path / "gpu_trace.csv"
    before = time.perf_counter()
    p = subprocess.run([sys.executable, "-m", "infer_gpu", "record", "-o", str(out), "--hz", "50",
                        "--duration", "1.5"], capture_output=True, text=True, timeout=30)
    after = time.perf_counter()
    assert p.returncode == 0, p.stderr
    ts = load_infer_gpu(out)
    tr = ts.traces[0]
    assert 60 <= len(tr.t) <= 80
    # Same clock as this process: every sample falls between our two readings.
    assert before <= tr.t[0] and tr.t[-1] <= after
    assert tr.has("power_w") and tr.has("energy_j") and tr.has("gpm_tensor") and tr.has("clk_reasons")
    assert ts.meta["hz_achieved"] > 40
    assert ts.meta["devices"][0]["peak_mem_bw_gbs_est"] == pytest.approx(1008, rel=0.01)


def test_recorder_without_nvml_exits_3(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))  # an empty dir: no fake, real pynvml has no driver here
    (tmp_path / "pynvml.py").write_text("def nvmlInit():\n    raise OSError('no driver')\n")
    p = subprocess.run([sys.executable, "-m", "infer_gpu", "record", "-o", str(tmp_path / "t.csv"),
                        "--duration", "1"], capture_output=True, text=True, timeout=30)
    assert p.returncode == 3
    assert not (tmp_path / "t.meta.json").exists()


# ------------------------------------------------------------------ analysis
def _trace(n=200, hz=20.0, util=None) -> Trace:
    t = [100 + i / hz for i in range(n)]
    return Trace(0, t, {
        "power_w": [200.0] * n,
        "energy_j": [1000 + 200 * (x - 100) for x in t],
        "util_pct": util or [90.0] * n,
        "sm_mhz": [2000.0] * n,
        "temp_c": [60 + (x - 100) / 6 for x in t],  # +10 °C/min
        "clk_reasons": [4.0 if i % 2 else 0.0 for i in range(n)],
    })


def test_window_stats_energy_throttle_and_slope():
    st = window_stats(_trace(), 101, 109, {"max_sm_mhz": 2500, "power_limit_w": 250})
    assert st["energy_j"] == pytest.approx(1600, rel=0.01)
    assert st["thr_sw_power_cap"] == pytest.approx(0.5, abs=0.02)
    assert st["temp_slope_c_per_min"] == pytest.approx(10, rel=0.01)
    assert st["sm_clock_ratio"] == pytest.approx(0.8)
    assert st["power_ratio"] == pytest.approx(0.8)


def test_inconsistent_energy_counter_and_slow_refresh():
    # Laptop case: power refreshed every 0.5 s, energy counter running 4x too fast.
    n = 400
    t = [i / 20 for i in range(n)]
    tr = Trace(0, t, {"power_w": [50.0 + (i // 10) % 2 for i in range(n)],
                      "energy_j": [200.0 * x for x in t], "util_pct": [90.0 + (i // 10) % 2 for i in range(n)]})
    st = window_stats(tr, 0, 20, {})
    assert st["energy_source"].startswith("power integral") and st["energy_j"] == pytest.approx(50.5 * 20, rel=0.02)
    assert st["energy_counter_ratio"] == pytest.approx(4, rel=0.05)
    assert st["power_w_refresh_s"] == pytest.approx(0.5)
    from infer_gpu.analysis import findings
    f = findings(st, {}, "infer-gpu")
    assert any("energy counter runs 4.0x" in x for x in f) and any("every 0.5 s" in x for x in f)


def test_phases_and_idle_in_flight():
    # One request: waits 0-1 s (prefill), decodes 1-5 s; nothing after. GPU idle between 3 and 4 s.
    recs = [{"t_send": 0.0, "t_first": 1.0, "t_end": 5.0, "status": "ok"}]
    ph = Phases.from_records(recs)
    assert ph.at(0.5) == (1, 0) and ph.at(2) == (0, 1) and ph.at(6) == (0, 0)
    util = [0.0 if 3 <= i / 20 < 4 else 95.0 for i in range(200)]
    tr = _trace(util=util)
    tr.t = [100 + i / 20 for i in range(200)]
    ts = TraceSet({0: tr}, {"devices": [{"index": 0, "max_sm_mhz": 2500, "power_limit_w": 300}]}, "infer-gpu")
    summ = {"warmup_s": 0.0, "duration_s": 8.0, "t0_perf": 100.0, "kind": "decode", "concurrency": 1,
            "system_out_tok_s": 100.0, "tpot_ms_p50": 10.0}
    info = {"weights_bytes": 8e9, "params_b": 8}
    a = analyze(ts, summ, recs, info, peak_bw_gbs=1000)
    assert a["ph_prefill_share"] == pytest.approx(1 / 8, abs=0.02)
    assert a["ph_decode_share"] == pytest.approx(4 / 8, abs=0.02)
    assert a["idle_in_flight"] == pytest.approx(1 / 5, abs=0.02)
    # 8 GB per step, 100 steps/s -> 800 GB/s, 80 % of a 1000 GB/s GPU.
    assert a["mbu"] == pytest.approx(0.8)
    assert a["j_per_out_tok"] == pytest.approx(200 * 8 / 800, rel=0.02)
    assert any("Power-capped" in f for f in a["findings"])
    assert any("still rising" in f for f in a["findings"])
    assert any("roofline" in f for f in a["findings"])


def test_model_info_from_gguf_file(tmp_path):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 1234)
    man = {"campaign": {"models": [{"name": "m", "params_b": 8, "artifacts": {
        "llamacpp": {"path": str(f), "precision": "q4_k_m"}, "vllm": {"path": "org/none", "precision": "bf16"}}}]}}
    assert model_info(man, "m", "llamacpp")["weights_bytes"] == 1234
    assert model_info(man, "m", "vllm")["weights_bytes"] == pytest.approx(16e9)
    assert bits_per_weight("Q8_0") == 8.5 and bits_per_weight("awq") == 4.25 and bits_per_weight("xyz") is None


def test_split_gguf_counts_every_shard(tmp_path):
    from infer_gpu.analysis import weights_bytes
    for i in (1, 2, 3):
        (tmp_path / f"gpt-oss-120b-mxfp4-0000{i}-of-00003.gguf").write_bytes(b"\0" * (100 * i))
    size, src = weights_bytes(str(tmp_path / "gpt-oss-120b-mxfp4-00001-of-00003.gguf"))
    assert size == 600 and src == "3 GGUF shards"


def test_legacy_nvidia_smi_csv(tmp_path):
    p = tmp_path / "gpu.csv"
    p.write_text(textwrap.dedent("""\
        timestamp, utilization.gpu [%], memory.used [MiB], temperature.gpu, power.draw [W], clocks.sm [MHz], clocks_event_reasons.active
        2026/11/15 14:00:00.000, 90, 1000, 60, 200.5, 2000, 0x0000000000000004
        2026/11/15 14:00:01.000, 95, 1000, 61, 210.5, 2010, 0x0000000000000000
        """))
    ts = load_nvidia_smi(p)
    tr = ts.traces[0]
    assert tr.t == [0.0, 1.0] and tr.cols["power_w"] == [200.5, 210.5] and tr.cols["clk_reasons"] == [4.0, 0.0]
    assert ts.aligned is False


# ------------------------------------------------------------------- kernels
def test_kernel_categories_and_stats_parsing():
    sys.path.insert(0, str(HERE))
    import fake_nsys
    rows = kernels.parse_stats_csv(fake_nsys.KERN)
    mem = kernels.parse_stats_csv(fake_nsys.MEM)
    assert len(rows) == 6 and mem[0]["name"].startswith("[CUDA memcpy")
    b = kernels.breakdown(rows, mem, wall_s=2.0)
    cats = b["categories"]
    assert cats["gemm"]["share"] == pytest.approx(550 / 1010, rel=1e-3)
    assert {"attention", "norm", "rope", "quantization", "elementwise", "memcpy"} <= set(cats)
    assert b["kernel_time_per_wall"] == pytest.approx(1.01 / 2)
    for name, cat in [("fmha_cutlassF_bf16_aligned_64x128", "attention"),
                      ("nvjet_tst_128x64_64x8_2x1_v_bz_TNT", "gemm"),
                      ("void vllm::cross_device_reduce_1stage<__nv_bfloat16, 2>", "communication"),
                      ("BatchDecodeWithPagedKVCacheKernel", "attention"),
                      ("void vllm::act_and_mul_kernel<silu>", "activation"),
                      ("sm90_xmma_gemm_bf16bf16_bf16f32", "gemm"),
                      ("void at::native::vectorized_elementwise_kernel<4, ...>", "elementwise")]:
        assert kernels.category(name) == cat, name


# --------------------------------------------------------- hardware counters
def test_gpu_metrics_sqlite_summary(tmp_path):
    import fake_nsys
    db = tmp_path / "m.sqlite"
    fake_nsys.write_sqlite(db, True)
    s = hwmetrics.summarize_sqlite(db, bin_ms=100)
    std = s["std"]
    assert std["sm_active"] == pytest.approx(90 * 0.9)
    assert std["tensor_active"] == 12 and std["dram_total"] == 75 and std["gr_active"] == 95
    assert std["warps_in_flight"] == 30 and std["gpc_mhz"] == pytest.approx(1305)
    assert s["sm_idle_share"] == pytest.approx(0.1)
    assert s["duration_s"] == pytest.approx(1.999, abs=0.01) and s["hz"] == pytest.approx(1000, rel=0.01)
    assert len(s["timeline"]["sm_active"]) == 20
    f = hwmetrics.findings(s, "decode")
    assert any("Memory-bound (hardware counters)" in x for x in f)
    empty = tmp_path / "e.sqlite"
    fake_nsys.write_sqlite(empty, False)
    assert "error" in hwmetrics.summarize_sqlite(empty)


def test_metric_name_matching():
    for name, key in [("SMs Active [Throughput %]", "sm_active"), ("SM Active", "sm_active"),
                      ("Tensor Active [Throughput %]", "tensor_active"), ("DRAM Read Bandwidth", "dram_read"),
                      ("Compute Warps in Flight [Throughput %]", "warps_in_flight"), ("GR Active", "gr_active"),
                      ("Unallocated Warps in Active SMs [Throughput %]", "unallocated_warps"),
                      ("PCIe TX Throughput [Throughput %]", "pcie_tx"),
                      ("Pixel Warps in Flight [Throughput %]", "pixel_warps"),
                      ("GR Active [Cycles Active]", None), ("Compute Warps in Flight [Avg]", None),
                      ("PCIe Write Requests to BAR1 [Requests]", None)]:
        assert hwmetrics.key_of(name) == key, name
    assert hwmetrics.clock_key("GPC Clock Frequency [MHz]") == "gpc_mhz"
    assert hwmetrics.to_mhz(405452483.0) == pytest.approx(405.45, rel=1e-3)


def test_idle_capture_is_reported_as_idle():
    # Figures of a real capture taken while no inference ran (RTX 4070 Laptop driving the display).
    s = {"std": {"sm_active": 2.9, "tensor_active": 0.0, "dram_total": 11.5, "warps_in_flight": 0.0,
                 "pixel_warps": 2.2, "vertex_warps": 0.0}, "sm_idle_share": 0.97}
    f = hwmetrics.findings(s, None)
    assert len(f) == 1 and "No compute work" in f[0] and "display" in f[0]


def test_ncu_raw_parsing_and_verdicts():
    import fake_ncu
    launches = ncu.parse_raw(fake_ncu.RAW)
    assert len(launches) == 4
    assert launches[0]["duration_us"] == pytest.approx(40)  # 40,000 ns
    rows = {r["name"]: r for r in ncu.summarize(launches)}
    gemv = rows["mul_mat_vec_q"]
    assert gemv["launches"] == 2 and gemv["share"] == pytest.approx(0.8)
    assert gemv["dram_pct"] == pytest.approx(87.1) and gemv["bound"] == "memory-bound"
    assert gemv["category"] == "gemm"
    assert rows["ampere_bf16_s16816gemm"]["bound"] == "compute-bound"
    assert rows["ampere_bf16_s16816gemm"]["tensor_pct"] == 72
    # 35 % SM, 20 % memory, 20 % of the warp slots: nothing saturated, too few warps.
    assert rows["flash_attn_ext_f16"]["bound"] == "occupancy-bound"
    argv = ncu.run_argv(Path("o"), ["llama-batched-bench", "-m", "x"], skip=100, count=5)
    assert argv[:3] == ["ncu", "--target-processes", "all"] and "regex:" in argv[argv.index("--kernel-name") + 1]
    assert argv[-3:] == ["llama-batched-bench", "-m", "x"]


def test_ncu_occupancy_of_mmq_decode(tmp_path, monkeypatch, capsys):
    """Decode at 16 users on the RTX 4070 Laptop: mul_mat_q limited by occupancy, not "balanced"."""
    import fake_ncu
    rows = {r["name"].split("<")[0]: r for r in ncu.summarize(ncu.parse_raw(fake_ncu.RAW_MMQ))}
    mmq = rows["mul_mat_q"]
    assert mmq["bound"] == "occupancy-bound"
    assert mmq["occupancy_theoretical_pct"] == pytest.approx(33.33) and mmq["occupancy_pct"] == pytest.approx(16.67)
    assert mmq["blocks_per_sm"] == 2 and mmq["limiters"] == ["registers", "shared memory"]
    assert mmq["gap"] == "grid" and mmq["waves"] == 0.5
    assert mmq["smem_dynamic_b"] == pytest.approx(42048) and mmq["smem_total_b"] == pytest.approx(43072)
    assert "waves_source" not in mmq  # "0,50" read as 0.5, consistent with 36 / (2 x 36)
    assert ncu.limiter_label(mmq) == "regs+smem / grid"
    notes = " ".join(ncu.occupancy_notes(mmq))
    assert "At most 2 block(s) per SM, limited by registers and shared memory" in notes
    assert "43.1 KB shared memory/block (42.0 KB dynamic)" in notes
    assert rows["mul_mat_q_stream_k_fixup"]["waves"] == pytest.approx(0.33)
    assert rows["mul_mat_q_stream_k_fixup"]["gap"] == "grid"
    assert "needs 72 blocks (2 per SM), the grid has 36" in notes and "capped by registers and shared memory" in notes
    assert rows["flash_attn_ext_f16"]["bound"] == "memory-bound"
    assert rows["quantize_mmq_q8_1"]["bound"] == "latency-bound"  # 30 % of the warps there, still no unit busy

    bindir = tmp_path / "bin"
    bindir.mkdir()
    f = bindir / "ncu"
    f.write_text(f"#!/bin/sh\nexec {sys.executable} {HERE / 'fake_ncu.py'} \"$@\"\n")
    f.chmod(f.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_NCU_RAW", "mmq")
    rep = tmp_path / "decode-n16.ncu-rep"
    rep.write_text("fake")
    # An older cache (no version) next to the report is rebuilt, not trusted.
    rep.with_suffix(".json").write_text(json.dumps({"kernels": [{"name": "x", "bound": "balanced"}]}))
    os.utime(rep, (time.time() - 10, time.time() - 10))
    from infer_gpu.cli import main as gpu_main
    assert gpu_main(["ncu", "show", str(rep)]) == 0
    out = capsys.readouterr().out
    assert "occ th/ach" in out and "33% / 17%" in out and "regs+smem / grid" in out and "0.50" in out
    assert "occupancy-bound" in out and "balanced" not in out and "needs 72 blocks" in out
    assert json.loads(rep.with_suffix(".json").read_text())["version"] == ncu.CACHE_VERSION


def test_ncu_number_formats_and_waves_check():
    # ncu 2025.4 under LANG=fr_FR prints waves with a decimal comma, everything else with a dot.
    for txt, v in [("0,50", 0.5), ("1,19", 1.19), ("40,000", 40000), ("1,234,567.5", 1234567.5),
                   ("33.33", 33.33), ("0", 0), ("12,5", 12.5), ("n/a", None)]:
        assert ncu._float(txt) == (None if v is None else pytest.approx(v)), txt
    assert ncu._byte_scale("Kbyte/block") == 1e3 and ncu._byte_scale("byte/block") == 1
    # A misread waves value is replaced by grid / (blocks per SM x SMs).
    d = {"grid": 36, "sm_count": 36, "limit_registers": 2, "limit_shared_mem": 2, "limit_warps": 6,
         "limit_blocks": 24, "waves": 50.0, "occupancy_theoretical_pct": 33.3, "occupancy_pct": 16.7}
    o = ncu.occupancy(d)
    assert o["waves"] == pytest.approx(0.5) and o["waves_source"] == "computed from the grid" and o["gap"] == "grid"
    # A kernel launched with a different grid each time (quantize_mmq_q8_1): checked launch by launch,
    # the mean of correct values is kept, not replaced by the first launch's grid.
    base = {"name": "quantize_mmq_q8_1", "sm_count": 36, "limit_warps": 12, "limit_registers": 16,
            "occupancy_pct": 30, "occupancy_theoretical_pct": 100, "sm_pct": 10, "memory_pct": 32}
    launches = [dict(base, grid=108, waves=0.25, duration_us=10), dict(base, grid=216, waves=0.5, duration_us=10)]
    row = ncu.summarize(launches)[0]
    assert row["waves"] == pytest.approx(0.375) and "waves_source" not in row and row["grid_range"] == [108, 216]
    assert "108 to 216 blocks depending on the launch" in " ".join(ncu.occupancy_notes(row))
    bad = [dict(launches[0], waves=25.0), launches[1]]
    assert ncu.summarize(bad)[0]["waves"] == pytest.approx(0.375)


def test_intermediate_materialisation_rule():
    """DRAM write close to read: decompress-then-GEMM (cuBLAS forced, RTX 4070), not weight streaming."""
    def f(rd, wr, tens, sm, kind="decode"):
        std = {"dram_read": rd, "dram_write": wr, "dram_total": rd + wr, "tensor_active": tens,
               "sm_active": sm, "warps_in_flight": 15}
        return hwmetrics.findings({"std": std}, kind)
    cublas = f(35, 36, 6, 86)
    assert any(x.startswith("Intermediate materialisation") for x in cublas)
    assert not any("Typical of decode" in x for x in cublas)
    assert any("Memory-bound" in x and "write 36%" in x for x in cublas)
    assert any(x.startswith("Intermediate materialisation") and "activations" in x
               for x in f(26, 26, 47, 93, "prefill"))
    for rd, wr, tens, sm in [(65, 1, 0, 82), (31, 3, 11, 86), (9, 11, 33, 93)]:  # MMQ: N=1, N=16, prefill
        assert not any("materialisation" in x for x in f(rd, wr, tens, sm)), (rd, wr)
    assert any("Typical of decode: weights streamed once per step" in x for x in f(65, 1, 0, 82))


# ---------------------------------------------------------------- end to end
def test_campaign_with_fake_gpu_and_nsys(tmp_path, fake_nvml, monkeypatch, capsys):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    server = bindir / "llama-server"
    server.write_text(f"#!/bin/sh\nexec {sys.executable} {MOCK} --flavor llamacpp \"$@\"\n")
    nsys = bindir / "nsys"
    nsys.write_text(f"#!/bin/sh\nexec {sys.executable} {HERE / 'fake_nsys.py'} \"$@\"\n")
    ncu_bin = bindir / "ncu"
    ncu_bin.write_text(f"#!/bin/sh\nexec {sys.executable} {HERE / 'fake_ncu.py'} \"$@\"\n")
    for f in (server, nsys, ncu_bin):
        f.chmod(f.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_NSYS_STATE", str(tmp_path / "nsys-state"))
    model = tmp_path / "m.gguf"
    model.write_bytes(b"\0" * 4096)

    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    camp = tmp_path / "c.yaml"
    camp.write_text(textwrap.dedent(f"""\
        campaign: gpu-e2e
        machine: test
        output_dir: results
        prompt_pool: 16
        measurement: {{warmup_s: 0.5, duration_s: 2.5, repeats: 1, drain_s: 5, request_timeout_s: 30}}
        slo: {{ttft_ms: 200, itl_ms: 20}}
        gpu: {{hz: 50, kernels: {{scenarios: [decode], capture_s: 1}}, metrics: {{capture_s: 1, hz: 1000}}}}
        models:
          demo:
            params_b: 1
            artifacts: {{llamacpp: {{path: '{model}', precision: q8_0}}}}
        engines:
          llamacpp: {{mode: launch, port: {port}, binary: '{bindir}', startup_timeout_s: 20}}
        scenarios:
          - {{name: prefill, kind: prefill, prompt_tokens: [64]}}
          - {{name: decode, kind: decode, output_tokens: [32], concurrency: [1, 4]}}
        """))
    c = load_campaign(camp)
    assert c.gpu.hz == 50 and c.gpu.kernels and c.gpu.kernel_scenarios == ["decode"]
    assert c.gpu.metrics and c.gpu.metrics_hz == 1000
    r = Runner(c, log=lambda m: None)
    # The mock's vocabulary lives in the server process, which restarts between scenarios:
    # tokenize on the client side instead (real engines have a fixed vocabulary).
    from test_infer_eval import WS
    from infer_eval.prompts import PromptPool
    monkeypatch.setattr(r, "_pool", lambda a: r._pools.setdefault(
        (a.model.name, a.spec.name), PromptPool(WS(), " ".join(f"w{i}" for i in range(20000)))))
    root = r.run()

    sums = {p.parent.relative_to(root).as_posix(): json.loads(p.read_text()) for p in root.rglob("summary.json")}
    assert len(sums) == 3
    for d, s in sums.items():
        assert s["t0_perf"] > 0 and s["gpu_trace"] == "gpu_trace.csv", d
        assert s["gpu_energy_j"] > 0 and s["gpu_j_per_out_tok"] > 0, d
        assert (root / d / "gpu_trace.csv").exists()
    # The server ran under nsys for the decode scenario only, and each decode level was captured.
    calls = (tmp_path / "nsys-state" / "calls.log").read_text().splitlines()
    # One traced server (decode only), one idle metrics session per scenario.
    assert sum(1 for c in calls if c.startswith("launch") and "--trace=none" not in c) == 1
    assert sum(1 for c in calls if c.startswith("launch") and "--trace=none" in c) == 2
    starts = [c for c in calls if c.startswith("start")]
    assert sum(1 for c in starts if "--gpu-metrics-devices=all" in c and "--gpu-metrics-frequency=1000" in c) == 3
    assert sum(1 for c in starts if "gpu-metrics" not in c) == 2
    gm = json.loads(next((root / "demo" / "llamacpp" / "prefill").rglob("gpu_metrics.json")).read_text())
    assert gm["overlaps_window"] is True and gm["start_s"] >= 0.5 and "error" not in gm
    kj = json.loads(next((root / "demo" / "llamacpp" / "decode").rglob("kernels.json")).read_text())
    assert kj["overlaps_window"] is True and "error" not in kj and kj["capture_s"] > 0.5
    assert not list((root / "demo" / "llamacpp" / "prefill").rglob("kernels.json"))

    from infer_gpu.cli import main as gpu_main
    assert gpu_main(["ncu", "run", "-o", str(root / "ncu" / "decode-gemv"), "--skip", "10", "--",
                     "llama-batched-bench", "-m", str(model)]) == 0
    capsys.readouterr()
    assert gpu_main(["counters", "-d", "1", "-o", str(tmp_path / "cnt")]) == 0  # despite nsys exit code 143
    assert "SMs Active" in capsys.readouterr().out
    out = build(root, with_plots=True, log=lambda m: None)
    md = out.read_text()
    assert "GPU behaviour" in md and "Fake RTX 4090" in md
    assert "Where GPU time goes" in md and "gemm" in md
    assert "Diagnosis" in md
    assert "Hardware units** (Nsight Systems GPU Metrics" in md and "Memory-bound (hardware counters)" in md
    assert "Hardware units per kernel (Nsight Compute)" in md and "memory-bound" in md
    assert (root / "gpu_levels.csv").exists()
    lv = (root / "gpu_levels.csv").read_text()
    assert "ph_decode_share" in lv and "mbu" in lv and "hw_sm_active" in lv
    assert len(list((root / "gpu_plots").glob("*.png"))) == 3


# ------------------------------------------------------------- multi-node / MoE
def test_remote_clock_conversion_and_merge():
    from infer_gpu.trace import merge
    local = TraceSet({0: Trace(0, [100.0, 101.0], {"power_w": [50.0, 50.0]})},
                     {"perf_at_start": 100.0, "unix_at_start": 1_000_000.0,
                      "devices": [{"index": 0, "name": "local"}]}, "infer-gpu")
    # Remote monotonic clock is 5000 s ahead, and its wall clock 0.25 s behind the local one.
    remote = TraceSet({0: Trace(0, [5100.0, 5101.0], {"power_w": [80.0, 80.0]})},
                      {"perf_at_start": 5100.0, "unix_at_start": 999_999.75,
                       "devices": [{"index": 0, "name": "remote"}]}, "infer-gpu")
    m = merge(local, {"spark-2": remote})
    assert sorted(m.traces) == [0, 100]
    assert m.traces[100].t == [pytest.approx(99.75), pytest.approx(100.75)]
    assert m.device(100)["host"] == "spark-2" and m.device(0)["host"] == "local"


def test_moe_roofline_uses_active_parameters():
    man = {"campaign": {"models": [{"name": "moe", "params_b": 117, "active_params_b": 5.1, "artifacts": {
        "llamacpp": {"path": "/nonexistent.gguf", "precision": "mxfp4"}}}]}}
    info = model_info(man, "moe", "llamacpp")
    assert info["weights_bytes"] == pytest.approx(117e9 * 4.25 / 8)
    assert info["step_bytes"] == pytest.approx(5.1e9 * 4.25 / 8)
    from infer_gpu.analysis import roofline
    r = roofline({"kind": "decode", "tpot_ms_p50": 20.0}, info, peak_bw_gbs=273, peak_tflops=None)
    # 2.71 GB per step, 50 steps/s -> 135 GB/s, about half of one Spark's 273 GB/s.
    assert r["decode_weight_bw_gbs"] == pytest.approx(135.5, rel=0.01) and r["mbu"] == pytest.approx(0.496, rel=0.01)


def test_campaign_records_a_remote_node(tmp_path, fake_nvml, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name in ("ssh", "scp"):
        f = bindir / name
        f.write_text(f"#!/bin/sh\nFAKE_SSH_PROG={name} exec {sys.executable} {HERE / 'fake_ssh.py'} \"$@\"\n")
        f.chmod(f.stat().st_mode | stat.S_IEXEC)
    server = bindir / "llama-server"
    server.write_text(f"#!/bin/sh\nexec {sys.executable} {MOCK} --flavor llamacpp \"$@\"\n")
    server.chmod(server.stat().st_mode | stat.S_IEXEC)
    nsys = bindir / "nsys"
    nsys.write_text(f"#!/bin/sh\nexec {sys.executable} {HERE / 'fake_nsys.py'} \"$@\"\n")
    nsys.chmod(nsys.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_NSYS_STATE", str(tmp_path / "nsys-state"))
    import socket
    sk = socket.socket()
    sk.bind(("127.0.0.1", 0))
    port = sk.getsockname()[1]
    sk.close()
    model = tmp_path / "m.gguf"
    model.write_bytes(b"\0" * 4096)
    camp = tmp_path / "c.yaml"
    camp.write_text(textwrap.dedent(f"""\
        campaign: two-nodes
        machine: test
        output_dir: results
        prompt_pool: 16
        measurement: {{warmup_s: 0.5, duration_s: 2, repeats: 1, drain_s: 5, request_timeout_s: 30}}
        slo: {{ttft_ms: 200, itl_ms: 20}}
        gpu:
          hz: 20
          remote: [{{host: user@spark-2, workdir: '{tmp_path}', run: '{sys.executable} -m infer_gpu'}}]
          metrics: {{capture_s: 1, hz: 1000}}
        models:
          demo:
            params_b: 1
            artifacts: {{llamacpp: {{path: '{model}', precision: q8_0}}}}
        engines:
          llamacpp: {{mode: launch, port: {port}, binary: '{bindir}', startup_timeout_s: 20}}
        scenarios:
          - {{name: decode, kind: decode, output_tokens: [16], concurrency: [1]}}
        """))
    c = load_campaign(camp)
    assert c.gpu.remote[0].host == "user@spark-2"
    logs = []
    r = Runner(c, log=logs.append)
    from test_infer_eval import WS
    from infer_eval.prompts import PromptPool
    monkeypatch.setattr(r, "_pool", lambda a: r._pools.setdefault(
        (a.model.name, a.spec.name), PromptPool(WS(), " ".join(f"w{i}" for i in range(20000)))))
    root = r.run()
    assert not [m for m in logs if m.lstrip().startswith("!")], logs
    d = next(root.rglob("summary.json")).parent
    assert (d / "gpu_trace.spark-2.csv").exists() and (d / "gpu_trace.spark-2.meta.json").exists()
    s = json.loads((d / "summary.json").read_text())
    assert s["gpu_count"] == 2 and s["gpu_remote_hosts"] == ["user@spark-2"]
    from infer_gpu.trace import load_level
    ts = load_level(d)
    lo, hi = s["t0_perf"], s["t0_perf"] + 2.5
    # Same machine in the test: the remote samples land inside the level on the local clock.
    assert any(lo <= t <= hi for t in ts.traces[100].t)
    # GPU Metrics on the remote node too: summary computed there, copied back, dated on the local clock.
    gi = json.loads((d / "gpu_metrics.spark-2.json").read_text())
    assert "error" not in gi and gi["start_source"] == "nsys session start" and gi["overlaps_window"] is True
    assert 0.5 <= gi["start_s"] <= 2.5 and gi["capture_s"] == pytest.approx(2, abs=0.01)
    assert (d / "gpu_metrics_summary.spark-2.json").exists() and (d / "gpu_metrics.spark-2.nsys-rep").exists()
    assert (d / "gpu_metrics.json").exists()  # the local capture as before
    md = build(root, with_plots=False, log=lambda m: None).read_text()
    assert "| Host |" in md and "spark-2" in md
    assert "one line per node" in md and "| P32-O16-N1 | spark-2 |" in md and "| P32-O16-N1 | local |" in md
    assert "[spark-2] Memory-bound (hardware counters)" in md
    lv = (root / "gpu_levels.csv").read_text()
    assert "hwr.spark-2.sm_active" in lv and "hw_remote" not in lv.splitlines()[0]


# ---------------------------------------------------------------------------
# SOTA load-generator importers (AIPerf, GuideLLM)
# ---------------------------------------------------------------------------

def _write_synthetic_gpu_trace(
    tmp_path: Path,
    *,
    perf_at_start: float = 1000.0,
    unix_at_start: float = 1_760_000_000.0,
    duration_s: float = 12.0,
    hz: int = 10,
    idle_span: tuple[float, float] | None = None,
) -> Path:
    import json as _json
    from infer_gpu.record import meta_path

    trace_csv = tmp_path / "gpu_trace.csv"
    header = "t,gpu,util_pct,mem_util_pct,sm_mhz,mem_mhz,power_w,energy_j,temp_c,mem_used_mib,clk_reasons"
    rows = [header]
    energy_j = 100.0
    for i in range(int(duration_s * hz) + 1):
        dt = i / hz
        t_perf = perf_at_start + dt
        is_idle = idle_span is not None and (idle_span[0] <= dt <= idle_span[1])
        util = 2.0 if is_idle else 88.0
        power = 25.0 if is_idle else 120.0
        energy_j += power / hz
        rows.append(
            f"{t_perf:.4f},0,{util:.1f},{util / 2:.1f},2100,8000,{power:.1f},{energy_j:.3f},62,4096,0"
        )
    trace_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")
    meta = {
        "perf_at_start": perf_at_start,
        "unix_at_start": unix_at_start,
        "hz_requested": hz,
        "hz_achieved": hz,
        "devices": [
            {
                "index": 0,
                "name": "Fake RTX 4090",
                "memory_total_mib": 24576,
                "power_limit_w": 450.0,
                "max_sm_mhz": 2520,
                "boost_sm_mhz": 2520,
                "peak_mem_bw_gbs_est": 1008.0,
            }
        ],
    }
    meta_path(trace_csv).write_text(_json.dumps(meta), encoding="utf-8")
    return trace_csv


def test_aiperf_importer_phase_alignment_and_idle_in_flight(tmp_path):
    import json as _json
    import pytest
    from infer_gpu.analysis import analyze
    from infer_gpu.importers import anchor_from_trace, load_aiperf, model_info_from_args
    from infer_gpu.trace import load_infer_gpu

    perf0, unix0 = 5000.0, 1_760_000_000.0
    # GPU idle gap at dt in [5.5, 7.5] while req-1 is decoding.
    trace_csv = _write_synthetic_gpu_trace(
        tmp_path, perf_at_start=perf0, unix_at_start=unix0, duration_s=12.0, hz=10, idle_span=(5.5, 7.5)
    )

    aiperf_dir = tmp_path / "aiperf"
    aiperf_dir.mkdir()
    # Req 1: prefill [2.0, 4.0] (2s), decode [4.0, 8.0] (4s) -> overlaps idle gap [5.5, 7.5]
    # Req 2: prefill [8.0, 9.0] (1s), decode [9.0, 11.0] (2s)
    recs = [
        {
            "metadata": {
                "x_request_id": "req-1",
                "request_start_ns": int((unix0 + 2.0) * 1e9),
                "request_end_ns": int((unix0 + 8.0) * 1e9),
                "benchmark_phase": "profiling",
            },
            "metrics": {
                "time_to_first_token": {"value": 2000.0, "unit": "ms"},
                "request_latency": {"value": 6000.0, "unit": "ms"},
                "input_sequence_length": {"value": 512, "unit": "tokens"},
                "output_sequence_length": {"value": 128, "unit": "tokens"},
            },
        },
        {
            "metadata": {
                "x_request_id": "req-2",
                "request_start_ns": int((unix0 + 8.0) * 1e9),
                "request_end_ns": int((unix0 + 11.0) * 1e9),
                "benchmark_phase": "profiling",
            },
            "metrics": {
                "time_to_first_token": {"value": 1000.0, "unit": "ms"},
                "request_latency": {"value": 3000.0, "unit": "ms"},
                "input_sequence_length": {"value": 256, "unit": "tokens"},
                "output_sequence_length": {"value": 64, "unit": "tokens"},
            },
        },
    ]
    (aiperf_dir / "profile_export_aiperf.jsonl").write_text(
        "\n".join(_json.dumps(r) for r in recs) + "\n", encoding="utf-8"
    )
    (aiperf_dir / "profile_export.json").write_text(
        _json.dumps({"input_config": {"loadgen": {"concurrency": 1}, "endpoint": {"model_names": ["demo-8b"]}}}),
        encoding="utf-8",
    )

    ts = load_infer_gpu(trace_csv)
    imp = load_aiperf(aiperf_dir, anchor_from_trace(ts))

    assert not imp.warnings
    assert imp.records is not None and len(imp.records) == 2
    assert imp.summary["t0_perf"] == pytest.approx(perf0 + 2.0, abs=1e-3)
    assert imp.summary["duration_s"] == pytest.approx(9.0, abs=1e-3)
    assert imp.summary["system_out_tok_s"] == pytest.approx((128 + 64) / 9.0, rel=1e-3)
    assert imp.summary["ttft_ms_p50"] == pytest.approx(1500.0, rel=1e-3)
    assert imp.summary["tpot_ms_p50"] > 0

    info = model_info_from_args(params_b=8.0, precision="q8_0")
    res = analyze(ts, imp.summary, imp.records, info)
    assert res["ph_prefill_share"] == pytest.approx(3.0 / 9.0, abs=0.05)
    assert res["ph_decode_share"] == pytest.approx(6.0 / 9.0, abs=0.05)
    assert res["idle_in_flight"] > 0.15
    assert res["mbu"] is not None and 0.1 < res["mbu"] < 1.0


def test_guidellm_importer_auto_selects_overlapping_sweep_benchmark(tmp_path):
    import json as _json
    import pytest
    from infer_gpu.analysis import analyze
    from infer_gpu.importers import anchor_from_trace, load_guidellm, model_info_from_args
    from infer_gpu.trace import load_infer_gpu

    perf0, unix0 = 2000.0, 1_760_100_000.0
    trace_csv = _write_synthetic_gpu_trace(
        tmp_path, perf_at_start=perf0, unix_at_start=unix0, duration_s=10.0, hz=10
    )

    # Benchmark 0 is stale; Benchmark 1 overlaps the GPU trace [unix0+1, unix0+9].
    bm_path = tmp_path / "benchmarks.json"
    bm_path.write_text(
        _json.dumps(
            {
                "benchmarks": [
                    {
                        "args": {"strategy": {"type_": "synchronous", "streams": 1}},
                        "run_stats": {"start_time": unix0 - 3600.0, "end_time": unix0 - 3590.0},
                        "requests": {
                            "successful": [
                                {
                                    "start_time": unix0 - 3600.0,
                                    "first_token_time": unix0 - 3599.0,
                                    "end_time": unix0 - 3595.0,
                                    "prompt_tokens": 128,
                                    "output_tokens": 32,
                                }
                            ]
                        },
                    },
                    {
                        "args": {"strategy": {"type_": "concurrent", "streams": 2}, "model": "moe-120b"},
                        "run_stats": {"start_time": unix0 + 1.0, "end_time": unix0 + 9.0},
                        "requests": {
                            "successful": [
                                {
                                    "start_time": unix0 + 1.0,
                                    "time_to_first_token_ms": 1500.0,
                                    "end_time": unix0 + 5.0,
                                    "prompt_tokens": 512,
                                    "output_tokens": 100,
                                },
                                {
                                    "start_time": unix0 + 5.0,
                                    "first_token_time": unix0 + 6.5,
                                    "last_token_time": unix0 + 8.9,
                                    "end_time": unix0 + 9.0,
                                    "prompt_tokens": 512,
                                    "output_tokens": 100,
                                },
                            ],
                            "errored": [
                                {
                                    "start_time": unix0 + 3.0,
                                    "end_time": unix0 + 3.2,
                                    "error": "503 Service Unavailable",
                                }
                            ],
                        },
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    ts = load_infer_gpu(trace_csv)
    imp = load_guidellm(bm_path, anchor_from_trace(ts))

    assert not imp.warnings
    assert imp.summary["source"] == "guidellm"
    assert imp.summary["concurrency"] == 2
    assert imp.summary["ok_requests"] == 2
    assert imp.summary["t0_perf"] == pytest.approx(perf0 + 1.0, abs=1e-3)

    # Check MoE active_params_b step_bytes scaling without manifest.json
    info = model_info_from_args(params_b=120.0, active_params_b=6.0, precision="q4_k_m")
    assert info["step_bytes"] == pytest.approx(info["weights_bytes"] * 6.0 / 120.0)
    res = analyze(ts, imp.summary, imp.records, info)
    assert res["ph_prefill_share"] == pytest.approx(3.0 / 8.0, abs=0.08)
    assert res["ph_decode_share"] == pytest.approx(5.0 / 8.0, abs=0.08)
    assert res["mbu"] is not None and res["mbu"] > 0


def test_cli_analyze_aiperf_plot_and_prefill_mfu(tmp_path, capsys):
    import json as _json
    from infer_gpu.cli import main as gpu_main

    perf0, unix0 = 3000.0, 1_760_200_000.0
    trace_csv = _write_synthetic_gpu_trace(
        tmp_path, perf_at_start=perf0, unix_at_start=unix0, duration_s=8.0, hz=10
    )
    aiperf_jsonl = tmp_path / "profile_export_aiperf.jsonl"
    aiperf_jsonl.write_text(
        _json.dumps(
            {
                "metadata": {
                    "request_start_ns": int((unix0 + 1.0) * 1e9),
                    "request_end_ns": int((unix0 + 7.0) * 1e9),
                },
                "metrics": {
                    "time_to_first_token": {"value": 1500.0, "unit": "ms"},
                    "input_sequence_length": {"value": 256, "unit": "tokens"},
                    "output_sequence_length": {"value": 128, "unit": "tokens"},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    plot_out = tmp_path / "timeline.png"
    rc = gpu_main(
        [
            "analyze",
            str(trace_csv),
            "--from-aiperf",
            str(aiperf_jsonl),
            "--model-params-b",
            "8",
            "--precision",
            "q4_k_m",
            "--plot",
            str(plot_out),
            "--json",
        ]
    )
    assert rc == 0
    out = _json.loads(capsys.readouterr().out)
    assert out["ph_prefill_share"] > 0.2
    assert out["ph_decode_share"] > 0.6
    assert out["mbu"] is not None and out["mbu"] > 0
    assert plot_out.is_file() and plot_out.stat().st_size > 1000

    # Prefill-only run (OSL=1) -> infers kind="prefill" and computes MFU with --peak-tflops
    prefill_jsonl = tmp_path / "prefill.jsonl"
    prefill_jsonl.write_text(
        _json.dumps(
            {
                "metadata": {
                    "request_start_ns": int((unix0 + 1.0) * 1e9),
                    "request_end_ns": int((unix0 + 3.0) * 1e9),
                },
                "metrics": {
                    "time_to_first_token": {"value": 1900.0, "unit": "ms"},
                    "input_sequence_length": {"value": 4096, "unit": "tokens"},
                    "output_sequence_length": {"value": 1, "unit": "tokens"},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    rc2 = gpu_main(
        [
            "analyze",
            str(trace_csv),
            "--aiperf",
            str(prefill_jsonl),
            "--model-params-b",
            "8",
            "--precision",
            "fp8",
            "--peak-tflops",
            "200",
            "--json",
        ]
    )
    assert rc2 == 0
    out2 = _json.loads(capsys.readouterr().out)
    assert out2["prefill_tflops"] > 0
    assert out2["mfu"] > 0


# ---------------------------------------------------------------------------
# infer-gpu doctor & hardened SSH remote recording
# ---------------------------------------------------------------------------

def test_doctor_local_and_json(tmp_path, monkeypatch, capsys):
    import json as _json
    import os as _os
    import stat as _stat
    import sys as _sys
    from infer_gpu import doctor as _doctor
    from infer_gpu.cli import main as gpu_main

    tests_dir = Path(__file__).resolve().parent
    monkeypatch.syspath_prepend(str(tests_dir / "fake_nvml"))
    monkeypatch.delitem(_sys.modules, "pynvml", raising=False)

    # Isolate host /proc so the test is deterministic everywhere
    params = tmp_path / "nvidia_params"
    params.write_text("RmProfilingAdminOnly: 0\n", encoding="utf-8")
    fake_proc = tmp_path / "proc"
    fake_proc.mkdir()
    monkeypatch.setattr(_doctor, "_DEFAULT_PARAMS_PATH", params)
    monkeypatch.setattr(_doctor, "_DEFAULT_PROC_ROOT", fake_proc)

    bindir = tmp_path / "bin"
    bindir.mkdir()
    nsys = bindir / "nsys"
    nsys.write_text(f"#!/bin/sh\nexec {_sys.executable} {tests_dir / 'fake_nsys.py'} \"$@\"\n", encoding="utf-8")
    nsys.chmod(nsys.stat().st_mode | _stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}{_os.pathsep}{_os.environ['PATH']}")

    rc = gpu_main(["doctor", "--probe-s", "0.15", "--json"])
    assert rc == 0
    out = _json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    by_name = {c["name"]: c for c in out["checks"]}
    assert by_name["nvml"]["status"] == "ok"
    assert "nvml_probe" in by_name
    assert "clocks" in by_name
    assert by_name["nsight_perms"]["status"] == "ok"
    assert by_name["profiler_conflicts"]["status"] == "ok"
    assert by_name["nsys"]["details"]["path"] == str(nsys)


def test_doctor_detects_perf_perms_and_dcgm(tmp_path):
    from infer_gpu.doctor import check_conflicting_profilers, check_nsight_and_perms

    params = tmp_path / "params"
    params.write_text("RmProfilingAdminOnly: 1\n", encoding="utf-8")
    res = check_nsight_and_perms(params_path=params, euid=1000)
    perms = next(c for c in res if c.name == "nsight_perms")
    assert perms.status == "fail"
    assert "ERR_NVGPUCTRPERM" in perms.summary

    fake_proc = tmp_path / "proc"
    p1 = fake_proc / "1234"
    p1.mkdir(parents=True)
    (p1 / "comm").write_text("dcgm-exporter\n", encoding="utf-8")
    (p1 / "cmdline").write_text("/usr/bin/dcgm-exporter\x00", encoding="utf-8")
    conflict = check_conflicting_profilers(proc_root=fake_proc)
    assert conflict.status == "warn"
    assert "dcgm-exporter" in conflict.summary


def test_doctor_remote_campaign_and_clock_skew(tmp_path, monkeypatch, capsys):
    import json as _json
    import os as _os
    import stat as _stat
    import sys as _sys
    from infer_gpu import doctor as _doctor
    from infer_gpu.cli import main as gpu_main

    tests_dir = Path(__file__).resolve().parent
    monkeypatch.syspath_prepend(str(tests_dir / "fake_nvml"))
    monkeypatch.delitem(_sys.modules, "pynvml", raising=False)

    params = tmp_path / "nvidia_params"
    params.write_text("RmProfilingAdminOnly: 0\n", encoding="utf-8")
    fake_proc = tmp_path / "proc"
    fake_proc.mkdir()
    monkeypatch.setattr(_doctor, "_DEFAULT_PARAMS_PATH", params)
    monkeypatch.setattr(_doctor, "_DEFAULT_PROC_ROOT", fake_proc)

    bindir = tmp_path / "bin"
    bindir.mkdir()
    ssh = bindir / "ssh"
    ssh.write_text(
        f"#!/bin/sh\nFAKE_SSH_PROG=ssh exec {_sys.executable} {tests_dir / 'fake_ssh.py'} \"$@\"\n",
        encoding="utf-8",
    )
    ssh.chmod(ssh.stat().st_mode | _stat.S_IEXEC)

    # Fake chronyc reporting 75 ms skew (> 50 ms warn threshold, < 200 ms fail threshold)
    chronyc = bindir / "chronyc"
    chronyc.write_text(
        "#!/bin/sh\necho 'System time     : 0.075000000 seconds fast of NTP time'\n",
        encoding="utf-8",
    )
    chronyc.chmod(chronyc.stat().st_mode | _stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}{_os.pathsep}{_os.environ['PATH']}")

    workdir = tmp_path / "work dir"
    workdir.mkdir()
    campaign = tmp_path / "camp.yaml"
    campaign.write_text(
        f"gpu:\n"
        f"  remote:\n"
        f"    - host: user@spark-2\n"
        f"      workdir: \"{workdir}\"\n"
        f"      run: \"{_sys.executable} -m infer_gpu\"\n",
        encoding="utf-8",
    )

    rc = gpu_main(["doctor", "--campaign", str(campaign), "--probe-s", "0.1", "--json"])
    assert rc == 0
    out = _json.loads(capsys.readouterr().out)
    by_name = {c["name"]: c for c in out["checks"]}
    assert by_name["remote:user@spark-2:ssh"]["status"] == "ok"
    assert by_name["remote:user@spark-2:ssh"]["details"]["infer_gpu"] is True
    assert by_name["remote:user@spark-2:clock"]["status"] == "warn"
    assert by_name["remote:user@spark-2:clock"]["details"]["offset_ms"] == 75.0


def test_remote_ssh_quoting_and_error_propagation(tmp_path, monkeypatch):
    import os as _os
    import stat as _stat
    from types import SimpleNamespace
    from infer_eval.gpu import RemoteMetricsCapture, _RemoteRecorder, _quote_run, _quote_workdir

    assert _quote_workdir("~") == "~"
    assert _quote_workdir("~/my dir/infer-eval") == "~/'my dir/infer-eval'"
    assert _quote_workdir("~alice/my dir") == "~alice/'my dir'"
    assert _quote_workdir("/tmp/a; rm -rf /") == "'/tmp/a; rm -rf /'"
    assert _quote_run("'/opt/my py/python' -m infer_gpu") == "'/opt/my py/python' -m infer_gpu"

    # Failing ssh (rc=255, auth failure) -> error must be captured and logged cleanly
    bindir = tmp_path / "bin"
    bindir.mkdir()
    ssh = bindir / "ssh"
    ssh.write_text("#!/bin/sh\necho 'Permission denied (publickey).' >&2\nexit 255\n", encoding="utf-8")
    ssh.chmod(ssh.stat().st_mode | _stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}{_os.pathsep}{_os.environ['PATH']}")

    logs: list[str] = []
    node = SimpleNamespace(host="user@bad-host", workdir="~/my dir", run="uv run infer-gpu", gpus=[0], ssh_args=[])
    rec = _RemoteRecorder(node, tmp_path, 10.0, logs.append)
    assert rec.start() is False
    assert rec.error and "255" in rec.error and "Permission denied" in rec.error
    assert any("Permission denied" in m for m in logs)

    cap = RemoteMetricsCapture(node, tmp_path, 0.0, 0.0, 1.0, True, 1000, None, logs.append)
    cap.finish()
    assert cap.info.get("error") and "255" in cap.info["error"]
    assert (tmp_path / "gpu_metrics.bad-host.json").exists()


def test_ncu_demangled_argv_and_unified_memory_bound(tmp_path):
    from infer_gpu import ncu

    argv = ncu.run_argv(tmp_path / "rep", ["/tmp/test_gemm"])
    i_base = argv.index("--kernel-name-base")
    assert argv[i_base + 1] == "demangled"
    assert i_base < argv.index("--kernel-name")

    # Unified-memory GPU (e.g. GB10): dram_pct is None, memory_pct still classifies memory-bound
    assert ncu.bound({"sm_pct": 25.0, "memory_pct": 72.0, "dram_pct": None, "occupancy_pct": 60.0}) == "memory-bound"
    assert ncu.bound({"sm_pct": 55.0, "memory_pct": 36.0, "dram_pct": None, "occupancy_pct": 17.0}) == "occupancy-bound"


def test_ncu_default_regex_moe_epilogues_and_categories():
    import re

    # Must compile cleanly as case-sensitive ECMAScript regex without PCRE-only syntax.
    for forbidden in ("(?i)", "(?<=", "(?<!"):
        assert forbidden not in ncu.DEFAULT_REGEX
    rx = re.compile(ncu.DEFAULT_REGEX)

    should_match = [
        "void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_nn_align8>(Params)",
        "vllm::moe::topkGatingSoftmaxKernelLauncher",
        "vllm::moe::moe_align_block_size_kernel<int>",
        "fused_moe_kernel",
        "vllm::act_and_mul_kernel<c10::BFloat16, vllm::silu_kernel>",
        "void vllm::fused_add_rms_norm_kernel<__nv_bfloat16>(...)",
        "trtllm::kernels::moeCombineKernel",
        "ggml_cuda_op_mul_mat_q",
        "oracle_moe_router_mma",
        "oracle_moe_gate_up_silu",
        # Explicit case variants handled without (?i)
        "void FusedMoEKernel<__nv_bfloat16>()",
        "void TopKRouterKernel<float>()",
        "void SwiGLUKernel<__nv_bfloat16>()",
        "void SiLUKernel<__nv_bfloat16>()",
        "void RMSNormKernel<__nv_bfloat16>()",
        "void gated_mlp_kernel<__nv_bfloat16>()",
        "void unpermute_tokens_kernel<__nv_bfloat16>()",
    ]
    for name in should_match:
        assert rx.search(name), f"DEFAULT_REGEX should match: {name}"

    should_not_match = [
        "at::native::vectorized_elementwise_kernel<4, FillFunctor<float>>",
        "at::native::elementwise_kernel",
        "void cub::DeviceRadixSortDownsweepKernel<...>",
        "void cudaMemcpyAsync_stub()",
    ]
    for name in should_not_match:
        assert not rx.search(name), f"DEFAULT_REGEX should not match noisy kernel: {name}"

    # Categorization covers MoE/router, fused activations and norms without breaking existing families.
    expected_categories = [
        ("void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_nn_align8>(Params)", "gemm"),
        ("ggml_cuda_op_mul_mat_q", "gemm"),
        ("vllm::moe::topkGatingSoftmaxKernelLauncher", "moe"),
        ("vllm::moe::moe_align_block_size_kernel<int>", "moe"),
        ("fused_moe_kernel", "moe"),
        ("trtllm::kernels::moeCombineKernel", "moe"),
        ("oracle_moe_router_mma", "moe"),
        ("oracle_moe_gate_up_silu", "moe"),
        ("void unpermute_tokens_kernel<__nv_bfloat16>()", "moe"),
        ("vllm::act_and_mul_kernel<c10::BFloat16, vllm::silu_kernel>", "activation"),
        ("void gated_mlp_swiglu_kernel<__nv_bfloat16>()", "activation"),
        ("void vllm::fused_add_rms_norm_kernel<__nv_bfloat16>(...)", "norm"),
        ("void fused_add_rms_kernel<__nv_bfloat16>()", "norm"),
        ("void topk_sampling_kernel<float>()", "sampling"),
    ]
    for name, expected in expected_categories:
        assert ncu.category(name) == expected, name
        assert kernels.category(name) == expected, name
    assert ncu.CACHE_VERSION >= 6


# ---------------------------------------------------------------------------
# Nsight Compute stalls / absolute cycles / diff & NVML mem-clock / pstate alerts
# ---------------------------------------------------------------------------

def test_ncu_stalls_scheduler_instructions_and_abs_cycles():
    import pytest
    from infer_gpu import ncu
    from fake_ncu import RAW_MMQ

    assert ncu.CACHE_VERSION >= 5
    launches = ncu.parse_raw(RAW_MMQ)
    assert len(launches) == 4
    mmq = launches[0]
    assert mmq["inst_executed"] == pytest.approx(2_000_000.0)
    assert mmq["op_global_ld"] == pytest.approx(180_000.0)
    assert mmq["op_shared_ld"] == pytest.approx(320_000.0)
    assert mmq["op_shared_st"] == pytest.approx(64_000.0)
    assert mmq["op_ldsm"] == pytest.approx(128_000.0)
    assert mmq["bank_conflicts"] == pytest.approx(50_000.0)
    assert mmq["sched_warps_eligible"] == pytest.approx(0.85)
    assert mmq["sched_no_eligible_pct"] == pytest.approx(58.0)
    # French decimal comma "3,20" on mio_throttle ratio -> 3.20 * 2_000_000 = 6_400_000 cycles
    assert mmq["stall_ratios"]["mio_throttle"] == pytest.approx(3.20)
    assert mmq["stall_cycles"]["mio_throttle"] == pytest.approx(6_400_000.0)
    assert mmq["stall_cycles"]["long_scoreboard"] == pytest.approx(5_000_000.0)

    # Multi-launch aggregation: instruction-weighted ratio and exact summed absolute cycles
    l1 = dict(mmq, inst_executed=1_000_000.0, stall_ratios={"mio_throttle": 2.0},
              stall_cycles={"mio_throttle": 2_000_000.0})
    l2 = dict(mmq, inst_executed=3_000_000.0, stall_ratios={"mio_throttle": 4.0},
              stall_cycles={"mio_throttle": 12_000_000.0})
    agg = ncu.summarize([l1, l2])[0]
    assert agg["inst_executed"] == pytest.approx(4_000_000.0)
    assert agg["stall_cycles"]["mio_throttle"] == pytest.approx(14_000_000.0)
    assert agg["stall_ratios"]["mio_throttle"] == pytest.approx(3.5)

    notes = ncu.stall_notes(ncu.summarize(launches)[0])
    assert any("bank_conflicts=50.0k" in n for n in notes)
    assert any("mio_throttle 6.40M cyc" in n for n in notes)


def test_ncu_diff_cli_table_and_json(tmp_path, monkeypatch, capsys):
    import json as _json
    import os as _os
    import stat as _stat
    import sys as _sys
    import pytest
    from infer_gpu import ncu
    from infer_gpu.cli import main as gpu_main

    bindir = tmp_path / "bin"
    bindir.mkdir()
    ncu_bin = bindir / "ncu"
    ncu_bin.write_text(
        f"#!/bin/sh\nexec {_sys.executable} {Path(__file__).resolve().parent / 'fake_ncu.py'} \"$@\"\n",
        encoding="utf-8",
    )
    ncu_bin.chmod(ncu_bin.stat().st_mode | _stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}{_os.pathsep}{_os.environ['PATH']}")

    ref_rep = tmp_path / "ref.ncu-rep"
    new_rep = tmp_path / "new.ncu-rep"
    ref_rep.write_text("FAKE_NCU_DATASET:mmq\n", encoding="utf-8")
    new_rep.write_text("FAKE_NCU_DATASET:mmq_new\n", encoding="utf-8")

    # Also verify --stalls adds WarpStateStats, SchedulerStats and InstructionStats to run_argv
    argv_stalls = ncu.run_argv(tmp_path / "out", ["echo"], sections=ncu.SECTIONS + ncu.STALL_SECTIONS)
    for sec in ("WarpStateStats", "SchedulerStats", "InstructionStats"):
        assert sec in argv_stalls

    rc = gpu_main(["ncu", "diff", str(ref_rep), str(new_rep)])
    assert rc == 0
    txt = capsys.readouterr().out
    assert "mul_mat_q<(ggml_type)41, 16, false>" in txt
    assert "96->80" in txt
    assert "50.0k->5.0k" in txt
    assert "mio_throttle -2.20M" in txt
    assert "TOTAL" in txt

    rc_json = gpu_main(["ncu", "diff", str(ref_rep), str(new_rep), "--json"])
    assert rc_json == 0
    payload = _json.loads(capsys.readouterr().out)
    assert payload["ref_total_us"] == pytest.approx(980.0)
    assert payload["new_total_us"] == pytest.approx(810.0)
    assert payload["speedup"] == pytest.approx(980.0 / 810.0)

    mmq_row = next(k for k in payload["kernels"] if k["name"].startswith("mul_mat_q<"))
    assert mmq_row["delta_us_pct"] == pytest.approx((520.0 - 690.0) / 690.0 * 100.0)
    assert mmq_row["delta_inst_pct"] == pytest.approx(-40.0)
    assert mmq_row["ref_regs"] == 96 and mmq_row["new_regs"] == 80
    assert mmq_row["ref_blocks_per_sm"] == 2 and mmq_row["new_blocks_per_sm"] == 3
    assert mmq_row["delta_bank_conflicts_pct"] == pytest.approx(-90.0)

    # mio_throttle ratio increased (3.20 -> 3.50), yet absolute stall cycles dropped (6.4M -> 4.2M)
    mio = mmq_row["top_stall_deltas"][0]
    assert mio["reason"] == "mio_throttle"
    assert mio["ref_ratio"] == pytest.approx(3.20)
    assert mio["new_ratio"] == pytest.approx(3.50)
    assert mio["delta_cycles"] == pytest.approx(-2_200_000.0)
    assert mio["delta_pct"] == pytest.approx(-34.375)
    # "selected" must not crowd out real stall reasons in top_stall_deltas
    assert all(d["reason"] != "selected" for d in mmq_row["top_stall_deltas"])


def _trace_from_samples(samples: list[dict], device: dict | None = None):
    from infer_gpu.trace import Trace, TraceSet

    cols = list(samples[0].keys())
    t = [s["t"] for s in samples]
    data = {c: [s.get(c) for s in samples] for c in cols if c != "t"}
    tr = Trace(gpu=0, t=t, cols=data)
    meta = {"devices": [{"index": 0, **(device or {})}], "hz_requested": 10.0, "hz_achieved": 10.0}
    return TraceSet(traces={0: tr}, meta=meta, source="infer-gpu", aligned=True)


def test_window_stats_and_findings_mem_clock_drop_and_pstate():
    import pytest
    from infer_gpu.analysis import analyze, window_stats

    # Active window with a transient mem_mhz drop (8001 -> 810 MHz) and P0 -> P8 -> P0 transition
    samples = []
    for i in range(20):
        drop = i in (8, 9)
        samples.append({
            "t": 100.0 + i * 0.1,
            "util_pct": 85.0,
            "power_w": 110.0,
            "sm_mhz": 2100.0,
            "mem_mhz": 810.0 if drop else 8001.0,
            "pstate": 8 if drop else 0,
            "temp_c": 62.0,
            "clk_reasons": 0,
        })
    ts = _trace_from_samples(samples, device={"max_sm_mhz": 2520, "max_mem_mhz": 8001, "power_limit_w": 140.0})
    st = window_stats(ts.traces[0], 100.0, 102.0, ts.device(0))
    assert st["mem_mhz_min"] == pytest.approx(810.0)
    assert st["mem_mhz_values"] == [810, 8001]
    assert st["mem_mhz_drop_share"] == pytest.approx(2 / 20)
    assert st["pstate_values"] == [0, 8]
    assert st["pstate_non_p0_share"] == pytest.approx(2 / 20)
    assert st["pstate_transition_count"] == 2
    assert [(tr["from"], tr["to"]) for tr in st["pstate_transitions"]] == [(0, 8), (8, 0)]

    res = analyze(ts, {"warmup_s": 0.0, "duration_s": 2.0, "t0_perf": 100.0}, None)
    assert any("Memory clock drop during active window" in m and "810 MHz" in m for m in res["findings"])
    assert any("Non-P0 performance state during active window" in m and "P0, P8" in m for m in res["findings"])

    # Unified-memory GPU (e.g. GB10: mem_mhz=None) at P0 -> no false positive
    gb10_samples = [
        {"t": 100.0 + i * 0.1, "util_pct": 80.0, "power_w": 55.0, "sm_mhz": 2400.0,
         "mem_mhz": None, "pstate": 0, "temp_c": 60.0, "clk_reasons": 0}
        for i in range(10)
    ]
    ts_gb10 = _trace_from_samples(gb10_samples, device={"max_sm_mhz": 3003, "max_mem_mhz": None})
    res_gb10 = analyze(ts_gb10, {"warmup_s": 0.0, "duration_s": 1.0, "t0_perf": 100.0}, None)
    assert "mem_mhz_min" not in res_gb10
    assert not any("Memory clock drop" in m or "Non-P0" in m for m in res_gb10["findings"])

    # Completely idle window at 810 MHz / P8 -> no active-window false positive
    idle_samples = [
        {"t": 100.0 + i * 0.1, "util_pct": 0.0, "power_w": 10.0, "sm_mhz": 210.0,
         "mem_mhz": 810.0, "pstate": 8, "temp_c": 40.0, "clk_reasons": 0x1}
        for i in range(10)
    ]
    ts_idle = _trace_from_samples(idle_samples, device={"max_sm_mhz": 2520, "max_mem_mhz": 8001})
    res_idle = analyze(ts_idle, {"warmup_s": 0.0, "duration_s": 1.0, "t0_perf": 100.0}, None)
    assert not any("Memory clock drop" in m or "Non-P0" in m or "despite locked clocks" in m
                   for m in res_idle["findings"])


def test_findings_idle_under_locked_clocks():
    import pytest
    from infer_gpu.analysis import analyze

    # Clocks locked (-lgc -> app_clocks 0x2) with idle bit (0x1) firing on 25% of samples (0x3)
    samples = []
    for i in range(12):
        samples.append({
            "t": 200.0 + i * 0.1,
            "util_pct": 60.0,
            "power_w": 90.0,
            "sm_mhz": 2100.0,
            "mem_mhz": 8001.0,
            "pstate": 0,
            "temp_c": 58.0,
            "clk_reasons": 0x3 if i in (3, 4, 5) else 0x2,
        })
    ts = _trace_from_samples(samples, device={"max_sm_mhz": 2520, "max_mem_mhz": 8001})
    res = analyze(ts, {"warmup_s": 0.0, "duration_s": 1.2, "t0_perf": 200.0}, None)
    assert res["clk_app_clocks_share"] == pytest.approx(1.0)
    assert res["clk_idle_with_app_clocks_share"] == pytest.approx(3 / 12)
    assert res["thr_any"] == pytest.approx(0.0)  # idle/app_clocks must not pollute thr_*
    assert any("idle" in m and "0x1" in m and "app_clocks" in m for m in res["findings"])


# ---------------------------------------------------------------------------
# Analytical predictor, Pareto frontier, and empirical calibration
# ---------------------------------------------------------------------------

def _dense_70b(weight_bits: float = 16.0):
    from infer_gpu.predictor import ModelSpec

    return ModelSpec(
        name="llama-3-70b",
        total_params_b=70.0,
        active_params_b=70.0,
        num_layers=80,
        hidden_dim=8192,
        kv_heads=8,
        head_dim=128,
        weight_bits=weight_bits,
        kv_bits=16.0,
    )


def _moe_120b(weight_bits: float = 4.25):
    from infer_gpu.predictor import ModelSpec

    return ModelSpec(
        name="gpt-oss-120b",
        total_params_b=116.83,
        active_params_b=5.1,
        num_layers=36,
        hidden_dim=2880,
        kv_heads=8,
        head_dim=64,
        num_experts=128,
        experts_per_tok=4,
        weight_bits=weight_bits,
        kv_bits=16.0,
    )


def test_predictor_physics_quant_oom_tp_moe_and_overlap():
    from dataclasses import replace
    from infer_gpu.predictor import (
        HARDWARE_PRESETS,
        CalibrationFactors,
        HardwareSpec,
        WorkloadSpec,
        predict_point,
    )

    spark1 = HARDWARE_PRESETS["dgx-spark-gb10"]
    spark2 = HARDWARE_PRESETS["dgx-spark-2x-cx7"]
    laptop = HARDWARE_PRESETS["rtx-4070-laptop"]
    cal = CalibrationFactors()
    w = WorkloadSpec(concurrency=4, prompt_len=4096, gen_len=256)

    # 1. BF16 -> FP8 -> FP4 monotonic speedup & VRAM reduction + OOM on 1x Spark for 70B BF16
    p16 = predict_point(spark1, _dense_70b(16.0), w, cal)
    p8 = predict_point(spark1, _dense_70b(8.0), w, cal)
    p4 = predict_point(spark1, _dense_70b(4.0), w, cal)
    assert not p16.fits_vram and p16.bottleneck == "oom"
    assert p8.fits_vram and p4.fits_vram
    assert p16.weights_ms > p8.weights_ms > p4.weights_ms
    assert p16.tpot_ms > p8.tpot_ms > p4.tpot_ms
    assert p16.total_vram_gb > p8.total_vram_gb > p4.total_vram_gb
    assert p4.interactivity_tok_s > p8.interactivity_tok_s > p16.interactivity_tok_s
    assert p4.tpot_ms_low < p4.tpot_ms < p4.tpot_ms_high

    # 70B BF16 fits when sharded across 2x Spark (TP=2), whereas 8B BF16 OOMs on 8 GB laptop
    p16_tp2 = predict_point(spark2, _dense_70b(16.0), w, cal)
    assert p16_tp2.fits_vram and p16_tp2.comm_ms > 0.0
    p8b_laptop = predict_point(laptop, replace(_dense_70b(16.0), total_params_b=8.0, active_params_b=8.0, num_layers=32, hidden_dim=4096), w, cal)
    assert not p8b_laptop.fits_vram and p8b_laptop.bottleneck == "oom"

    # 2. TP=2 ConnectX-7 communication overhead vs NVLink
    nvlink = HardwareSpec(
        name="nvlink-2x",
        peak_bw_gbs=273.0,
        peak_tflops=165.0,
        vram_gb=128.0,
        unified_memory=True,
        tp_size=2,
        interconnect_bw_gbs=450.0,
        interconnect_lat_us=3.0,
        kernel_launch_overhead_us=450.0,
    )
    p_cx7 = predict_point(spark2, _dense_70b(8.0), WorkloadSpec(concurrency=8, prompt_len=4096), cal)
    p_nvl = predict_point(nvlink, _dense_70b(8.0), WorkloadSpec(concurrency=8, prompt_len=4096), cal)
    assert p_cx7.comm_ms > 5.0 * p_nvl.comm_ms
    assert p_cx7.tpot_ms > p_nvl.tpot_ms

    # 3. MoE probabilistic unique-expert activation as concurrency N grows
    moe = _moe_120b(4.25)
    assert moe.effective_params_b(1) == pytest.approx(moe.active_params_b, rel=1e-9)
    eff_4 = moe.effective_params_b(4)
    eff_16 = moe.effective_params_b(16)
    eff_256 = moe.effective_params_b(256)
    assert moe.active_params_b < eff_4 < eff_16 < eff_256 < moe.total_params_b
    assert eff_256 == pytest.approx(moe.total_params_b, rel=0.01)
    pm1 = predict_point(spark1, moe, WorkloadSpec(concurrency=1, prompt_len=2048), cal)
    pm16 = predict_point(spark1, moe, WorkloadSpec(concurrency=16, prompt_len=2048), cal)
    assert pm16.weights_ms > 5.0 * pm1.weights_ms

    # 4. Critical-path overlap modes: full_overlap <= compute_mem < serial
    w_base = WorkloadSpec(concurrency=16, prompt_len=4096, gen_len=256)
    ps = predict_point(spark2, _dense_70b(8.0), replace(w_base, overlap_mode="serial"), cal)
    pcm = predict_point(spark2, _dense_70b(8.0), replace(w_base, overlap_mode="compute_mem"), cal)
    pfo = predict_point(spark2, _dense_70b(8.0), replace(w_base, overlap_mode="full_overlap"), cal)
    assert pfo.tpot_ms <= pcm.tpot_ms < ps.tpot_ms
    assert ps.tpot_ms == pytest.approx(ps.weights_ms + ps.kv_read_ms + ps.compute_ms + ps.comm_ms + ps.overhead_ms)
    assert pcm.tpot_ms == pytest.approx(max(pcm.weights_ms + pcm.kv_read_ms, pcm.compute_ms) + pcm.comm_ms + pcm.overhead_ms)

    # 5. Prefix cache hit reduces TTFT; sol_memcpy_gbs overrides peak_bw_gbs
    p_cold = predict_point(spark1, _dense_70b(4.0), WorkloadSpec(concurrency=1, prompt_len=8192, prefix_cache_hit_ratio=0.0), cal)
    p_warm = predict_point(spark1, _dense_70b(4.0), WorkloadSpec(concurrency=1, prompt_len=8192, prefix_cache_hit_ratio=0.8), cal)
    assert p_warm.ttft_ms < p_cold.ttft_ms * 0.4
    hw_sol = HardwareSpec.from_dict({**spark1.to_dict(), "sol_memcpy_gbs": 210.0})
    assert hw_sol.effective_bw_gbs == pytest.approx(210.0)
    assert predict_point(hw_sol, _dense_70b(4.0), w, cal).weights_ms > p4.weights_ms


def test_sweep_frontier_asymmetric_weavelayer_classification():
    from infer_gpu.predictor import HARDWARE_PRESETS, SweepGrid, sweep_frontier

    # 70B on DGX Spark: BF16 TP=1 OOMs; FP8/FP4 TP=1,2 produce PARETO_CORE, EXPLORE_BORDERLINE, and DOMINATED
    hw = HARDWARE_PRESETS["dgx-spark-gb10"]
    model = _dense_70b(16.0)
    grid = SweepGrid(
        weight_bits=(16.0, 8.0, 4.0),
        concurrency=(1, 4, 8, 16),
        tp_size=(1, 2),
        prompt_len=4096,
        gen_len=256,
    )
    cands = sweep_frontier(hw, model, grid, slack_pct=15.0)
    # 16-bit TP=1 (4 concurrencies) are OOM and filtered out -> 24 - 4 = 20 feasible
    assert len(cands) == 20
    assert all(c.prediction.fits_vram for c in cands)

    statuses = {c.status for c in cands}
    assert "PARETO_CORE" in statuses
    assert "DOMINATED" in statuses
    assert all(c.distance_to_front_pct == 0.0 for c in cands if c.status == "PARETO_CORE")

    # Verify asymmetric slack_pct threshold cleanly promotes near-front points into EXPLORE_BORDERLINE
    dom_dists = sorted(c.distance_to_front_pct for c in cands if c.status != "PARETO_CORE")
    assert dom_dists and dom_dists[0] > 0.0
    threshold = dom_dists[0] + 1.0
    cands_wide = sweep_frontier(hw, model, grid, slack_pct=threshold)
    assert any(c.status == "EXPLORE_BORDERLINE" for c in cands_wide)
    cands_zero = sweep_frontier(hw, model, grid, slack_pct=0.0)
    assert not any(c.status == "EXPLORE_BORDERLINE" for c in cands_zero)


def test_calibration_convergence_guards_drift_and_stale_commit():
    import random
    from dataclasses import replace
    from infer_gpu.predictor import (
        HARDWARE_PRESETS,
        CalibrationFactors,
        Observation,
        WorkloadSpec,
        calibrate_from_observations,
        predict_point,
    )

    hw = HARDWARE_PRESETS["dgx-spark-gb10"]
    model = _dense_70b(8.0)
    truth = CalibrationFactors(
        bw_eff=0.62,
        compute_eff=0.48,
        comm_eff=0.55,
        fixed_step_overhead_us=2200.0,
    )

    # Generate noisy synthetic observations across weight_bits, concurrency, and TP=1,2
    rng = random.Random(42)
    obs: list[Observation] = []
    for wb, tp, n in [(8.0, 1, 1), (8.0, 1, 8), (4.0, 1, 1), (4.0, 1, 16), (8.0, 2, 1), (8.0, 2, 8), (4.0, 2, 16)]:
        p = predict_point(
            replace(hw, tp_size=tp),
            replace(model, weight_bits=wb),
            WorkloadSpec(concurrency=n, prompt_len=4096, gen_len=256),
            truth,
        )
        noise = 1.0 + rng.uniform(-0.02, 0.02)
        obs.append(
            Observation(
                concurrency=n,
                weight_bits=wb,
                tp_size=tp,
                measured_tpot_ms=p.tpot_ms * noise,
                measured_ttft_ms=p.ttft_ms * noise,
                prompt_len=4096,
                gen_len=256,
            )
        )

    init = CalibrationFactors(bw_eff=0.90, compute_eff=0.80, comm_eff=0.90, fixed_step_overhead_us=0.0, source_commit="old1234")
    cal, rep = calibrate_from_observations(obs, hw, model, init, current_commit="new5678")
    assert rep.mape_after_pct < rep.mape_before_pct
    assert rep.mape_after_pct < 3.0
    assert 0.0 < cal.bw_eff <= 1.05 and 0.0 < cal.compute_eff <= 1.05 and 0.0 < cal.comm_eff <= 1.05
    assert cal.bw_eff == pytest.approx(truth.bw_eff, abs=0.05)
    assert cal.compute_eff == pytest.approx(truth.compute_eff, abs=0.08)
    assert cal.source_commit == "new5678" and cal.n_observations == len(obs)
    assert any("Stale calibration" in w and "old1234" in w and "new5678" in w for w in rep.warnings)

    # Anti-vacuous fit: reject empty list and non-positive values
    with pytest.raises(ValueError, match="No observations"):
        calibrate_from_observations([], hw, model, init)
    with pytest.raises(ValueError, match="measured_tpot_ms"):
        calibrate_from_observations(
            [{"concurrency": 1, "weight_bits": 8, "tp_size": 1, "measured_tpot_ms": -5.0}],
            hw,
            model,
        )

    # Monotonic residual drift correlated with run_order triggers WeaveLayer drift warning
    base_pred = predict_point(hw, replace(model, weight_bits=4.0), WorkloadSpec(concurrency=4, prompt_len=4096), truth)
    drifting = [
        {
            "concurrency": 4,
            "weight_bits": 4.0,
            "tp_size": 1,
            "measured_tpot_ms": base_pred.tpot_ms * (0.90 + 0.05 * i),
            "run_order": i + 1,
        }
        for i in range(6)
    ]
    _, drift_rep = calibrate_from_observations(drifting, hw, model, truth)
    assert drift_rep.drift_spearman_rho is not None and drift_rep.drift_spearman_rho > 0.9
    assert any("Monotonic residual drift" in w for w in drift_rep.warnings)


def test_cli_predict_and_calibrate_end_to_end(tmp_path, capsys):
    from infer_gpu.cli import main as gpu_main
    from infer_gpu.predictor import HARDWARE_PRESETS, CalibrationFactors, WorkloadSpec, predict_point

    model_yaml = tmp_path / "model.yaml"
    model_yaml.write_text(
        textwrap.dedent("""\
            name: llama-3-70b
            total_params_b: 70.0
            active_params_b: 70.0
            num_layers: 80
            hidden_dim: 8192
            kv_heads: 8
            head_dim: 128
            weight_bits: 8
            kv_bits: 16
        """),
        encoding="utf-8",
    )

    # Build a synthetic CSV of observations (simple table format)
    hw = HARDWARE_PRESETS["dgx-spark-gb10"]
    model = _dense_70b(8.0)
    truth = CalibrationFactors(bw_eff=0.68, compute_eff=0.52, comm_eff=0.65, fixed_step_overhead_us=800.0)
    csv_lines = ["concurrency,weight_bits,tp_size,measured_tpot_ms,measured_ttft_ms,run_order"]
    for idx, (wb, n) in enumerate([(8, 1), (8, 8), (4, 1), (4, 8), (4, 16)], start=1):
        p = predict_point(hw, _dense_70b(float(wb)), WorkloadSpec(concurrency=n, prompt_len=4096, gen_len=256), truth)
        csv_lines.append(f"{n},{wb},1,{p.tpot_ms:.3f},{p.ttft_ms:.3f},{idx}")
    obs_csv = tmp_path / "runs.csv"
    obs_csv.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    cal_out = tmp_path / "cal.json"

    rc_cal = gpu_main([
        "calibrate",
        "--hw", "dgx-spark-gb10",
        "--model", str(model_yaml),
        "--observed", str(obs_csv),
        "--out", str(cal_out),
        "--commit", "abc1234",
        "--json",
    ])
    assert rc_cal == 0
    cal_payload = json.loads(capsys.readouterr().out)
    assert cal_out.is_file()
    assert cal_payload["calibration"]["source_commit"] == "abc1234"
    assert cal_payload["report"]["mape_after_pct"] < 1.0

    # Run predict with the saved calibration and a DIFFERENT --commit to verify staleness warning
    rc_pred = gpu_main([
        "predict",
        "--hw", "dgx-spark-gb10",
        "--model", str(model_yaml),
        "--concurrency", "1,4,8,16",
        "--ctx", "4096",
        "--tp", "1,2",
        "--quant-bits", "16,8,4",
        "--cal", str(cal_out),
        "--commit", "def5678",
        "--pareto-only",
        "--json",
    ])
    assert rc_pred == 0
    pred_payload = json.loads(capsys.readouterr().out)
    assert pred_payload["oom_filtered"] == 4  # 16-bit TP=1 filtered as OOM
    assert pred_payload["candidates"]
    assert all(c["status"] != "DOMINATED" for c in pred_payload["candidates"])
    assert any("Stale calibration" in w for w in pred_payload["warnings"])

    # Also verify human-readable table mode works cleanly
    rc_txt = gpu_main([
        "predict",
        "--hw", "dgx-spark-2x-cx7",
        "--model", str(model_yaml),
        "--concurrency", "1,4,8",
        "--ctx", "4096",
        "--quant-bits", "16,8,4",
    ])
    assert rc_txt == 0
    txt = capsys.readouterr().out
    assert "dgx-spark-2x-cx7" in txt and "PARETO_CORE" in txt


# ---------------------------------------------------------------------------
# Per-CTA GPU phase timestamps & critical-path map (cta_map)
# ---------------------------------------------------------------------------

def test_cta_map_sequential_handoff_bubbles():
    from infer_gpu.cta_map import analyze_cta_map

    # 3-node sequential chain with large completion handoff gaps (30 us + 25 us = 55 us out of 105 us)
    trace = {
        "meta": {"arch": "sm_89", "profile": "qwen3-4b", "regime": "n1", "layer_idx": 0, "rank": 0},
        "nodes": [
            {"node_id": 0, "kernel_name": "rmsnorm_1", "stream_id": 0, "grid_dim": [1, 1, 1], "block_dim": [256, 1, 1]},
            {"node_id": 1, "kernel_name": "qkv_proj", "stream_id": 0, "grid_dim": [2, 1, 1], "block_dim": [64, 1, 1]},
            {"node_id": 2, "kernel_name": "rope_kv", "stream_id": 0, "grid_dim": [1, 1, 1], "block_dim": [64, 1, 1]},
        ],
        "edges": [
            {"producer_id": 0, "consumer_id": 1, "edge_type": "completion"},
            {"producer_id": 1, "consumer_id": 2, "edge_type": "completion"},
        ],
        "events": [
            {"node_id": 0, "cta_id": 0, "sm_id": 0, "rank": 0, "t_enter_ns": 1_000_000, "t_exit_ns": 1_010_000},
            # 30 us handoff gap -> [1_040_000, 1_070_000]
            {"node_id": 1, "cta_id": 0, "sm_id": 1, "rank": 0, "t_enter_ns": 1_040_000, "t_exit_ns": 1_068_000},
            {"node_id": 1, "cta_id": 1, "sm_id": 2, "rank": 0, "t_enter_ns": 1_041_000, "t_exit_ns": 1_070_000},
            # 25 us handoff gap -> [1_095_000, 1_105_000]
            {"node_id": 2, "cta_id": 0, "sm_id": 3, "rank": 0, "t_enter_ns": 1_095_000, "t_exit_ns": 1_105_000},
        ],
    }
    rep = analyze_cta_map(trace)
    assert rep.critical_path_us == pytest.approx(105.0)
    assert rep.compute_us == pytest.approx(50.0)
    assert rep.handoff_us == pytest.approx(55.0)
    assert rep.idle_gap_us == pytest.approx(55.0)
    assert rep.hidden_off_critical_us == pytest.approx(0.0)
    assert rep.dominant_bottleneck == "handoff-overhead"
    assert "do not use nsys" in rep.diagnostic


def test_cta_map_pdl_overlap_wait_vs_handoff():
    from infer_gpu.cta_map import analyze_cta_map

    # Producer [0, 100 us]; PDL consumer enters early at 60 us, finishes wait at 102 us, computes until 180 us.
    # Overlapped PDL wait = 40 us (NOT double-counted in critical_path_us), post-producer handoff = 2 us.
    trace = {
        "meta": {"arch": "sm_121", "pdl_active": True, "layer_idx": 0, "rank": 0},
        "nodes": [
            {"node_id": 0, "kernel_name": "rmsnorm_1", "stream_id": 0, "grid_dim": [1, 1, 1], "block_dim": [256, 1, 1]},
            {"node_id": 1, "kernel_name": "qkv_proj", "stream_id": 0, "grid_dim": [2, 1, 1], "block_dim": [64, 1, 1]},
        ],
        "edges": [{"producer_id": 0, "consumer_id": 1, "edge_type": "programmatic"}],
        "events": [
            {"node_id": 0, "cta_id": 0, "sm_id": 0, "rank": 0, "t_enter_ns": 0, "t_exit_ns": 100_000},
            {
                "node_id": 1, "cta_id": 0, "sm_id": 1, "rank": 0,
                "t_enter_ns": 60_000, "t_wait_done_ns": 102_000, "t_compute_done_ns": 175_000, "t_exit_ns": 180_000,
            },
            {
                "node_id": 1, "cta_id": 1, "sm_id": 2, "rank": 0,
                "t_enter_ns": 60_000, "t_wait_done_ns": 102_000, "t_compute_done_ns": 176_000, "t_exit_ns": 180_000,
            },
        ],
    }
    rep = analyze_cta_map(trace)
    assert rep.critical_path_us == pytest.approx(180.0)
    assert rep.compute_us == pytest.approx(178.0)
    assert rep.handoff_us == pytest.approx(2.0)
    assert rep.wait_producer_us == pytest.approx(40.0)
    assert rep.dominant_bottleneck == "producer-compute"
    by_id = {n.node_id: n for n in rep.nodes}
    assert by_id[1].wait_producer_us == pytest.approx(40.0)
    assert by_id[1].handoff_us == pytest.approx(2.0)


def test_cta_map_multistream_hidden_off_critical():
    from infer_gpu.cta_map import analyze_cta_map

    # Fork from rmsnorm_1 (0):
    #   Stream 0 (critical): q_proj (1) [10, 90 us] -> rope_q (3) [91, 100 us]
    #   Stream 1 (hidden):   kv_proj (2) [10, 35 us] -> rope_kv_write (4) [36, 42 us]
    # Join at attn_decode (5) [101, 140 us]
    trace = {
        "meta": {"arch": "sm_89", "multistream_active": True, "layer_idx": 0, "rank": 0},
        "nodes": [
            {"node_id": 0, "kernel_name": "rmsnorm_1", "stream_id": 0},
            {"node_id": 1, "kernel_name": "q_proj", "stream_id": 0},
            {"node_id": 2, "kernel_name": "kv_proj", "stream_id": 1},
            {"node_id": 3, "kernel_name": "rope_q", "stream_id": 0},
            {"node_id": 4, "kernel_name": "rope_kv_write", "stream_id": 1},
            {"node_id": 5, "kernel_name": "attn_decode", "stream_id": 0},
        ],
        "edges": [
            {"producer_id": 0, "consumer_id": 1, "edge_type": "completion"},
            {"producer_id": 0, "consumer_id": 2, "edge_type": "completion"},
            {"producer_id": 1, "consumer_id": 3, "edge_type": "completion"},
            {"producer_id": 2, "consumer_id": 4, "edge_type": "completion"},
            {"producer_id": 3, "consumer_id": 5, "edge_type": "completion"},
            {"producer_id": 4, "consumer_id": 5, "edge_type": "completion"},
        ],
        "events": [
            {"node_id": 0, "cta_id": 0, "sm_id": 0, "rank": 0, "t_enter_ns": 0, "t_exit_ns": 10_000},
            {"node_id": 1, "cta_id": 0, "sm_id": 1, "rank": 0, "t_enter_ns": 10_000, "t_exit_ns": 90_000},
            {"node_id": 2, "cta_id": 0, "sm_id": 2, "rank": 0, "t_enter_ns": 10_000, "t_exit_ns": 35_000},
            {"node_id": 3, "cta_id": 0, "sm_id": 1, "rank": 0, "t_enter_ns": 91_000, "t_exit_ns": 100_000},
            {"node_id": 4, "cta_id": 0, "sm_id": 2, "rank": 0, "t_enter_ns": 36_000, "t_exit_ns": 42_000},
            {"node_id": 5, "cta_id": 0, "sm_id": 0, "rank": 0, "t_enter_ns": 101_000, "t_exit_ns": 140_000},
        ],
    }
    rep = analyze_cta_map(trace)
    by_id = {n.node_id: n for n in rep.nodes}
    assert by_id[1].on_critical_path and by_id[3].on_critical_path
    assert not by_id[2].on_critical_path and not by_id[4].on_critical_path
    assert by_id[2].removable_critical_us == 0.0 and by_id[2].hidden_off_critical_us == pytest.approx(25.0)
    assert by_id[4].removable_critical_us == 0.0 and by_id[4].hidden_off_critical_us == pytest.approx(6.0)
    assert rep.hidden_off_critical_us == pytest.approx(31.0)
    assert rep.critical_path_us == pytest.approx(140.0)
    assert by_id[3].slack_to_parallel_us == pytest.approx(58.0)  # 100 us - 42 us
    assert any("kv_proj" in w and "removable_critical_us=0.0" in w for w in rep.off_critical_warnings)


def test_cta_map_multirank_connectx7_and_tail_imbalance():
    from infer_gpu.cta_map import analyze_cta_map

    # Rank 0 o_proj has CTA tail imbalance (3 CTAs at 20 us, 1 straggler CTA at 50 us -> tail=30 us),
    # followed by a 60 us ConnectX-7 collective AllReduce wait to Rank 1 rmsnorm_2.
    trace = {
        "meta": {"arch": "sm_121", "profile": "deepseek-v4-flash", "layer_idx": 0, "rank": 0},
        "nodes": [
            {"node_id": 0, "kernel_name": "o_proj_r0", "stream_id": 0},
            {"node_id": 1, "kernel_name": "rmsnorm_2_r1", "stream_id": 0},
        ],
        "edges": [
            {"producer_id": 0, "consumer_id": 1, "edge_type": "collective"},
        ],
        "events": [
            {"node_id": 0, "cta_id": 0, "sm_id": 0, "rank": 0, "t_enter_ns": 0, "t_exit_ns": 20_000},
            {"node_id": 0, "cta_id": 1, "sm_id": 1, "rank": 0, "t_enter_ns": 0, "t_exit_ns": 20_000},
            {"node_id": 0, "cta_id": 2, "sm_id": 2, "rank": 0, "t_enter_ns": 0, "t_exit_ns": 20_000},
            {"node_id": 0, "cta_id": 3, "sm_id": 3, "rank": 0, "t_enter_ns": 0, "t_exit_ns": 50_000},
            {"node_id": 1, "cta_id": 0, "sm_id": 0, "rank": 1, "t_enter_ns": 110_000, "t_exit_ns": 130_000},
        ],
    }
    rep = analyze_cta_map(trace)
    assert rep.ranks == [0, 1]
    assert rep.collective_wait_us == pytest.approx(60.0)
    assert rep.dominant_bottleneck == "collective-wait"
    by_id = {n.node_id: n for n in rep.nodes}
    assert by_id[0].cta_p50_us == pytest.approx(20.0)
    assert by_id[0].cta_max_us == pytest.approx(50.0)
    assert by_id[0].tail_imbalance_us == pytest.approx(30.0)

    # Without the collective wait, the 30 us CTA straggler drives tail-imbalance
    trace_tail_only = {
        "meta": {"arch": "sm_121", "layer_idx": 0, "rank": 0},
        "nodes": [{"node_id": 0, "kernel_name": "o_proj", "stream_id": 0}],
        "edges": [],
        "events": [
            {"node_id": 0, "cta_id": 0, "sm_id": 0, "rank": 0, "t_enter_ns": 0, "t_exit_ns": 20_000},
            {"node_id": 0, "cta_id": 1, "sm_id": 1, "rank": 0, "t_enter_ns": 0, "t_exit_ns": 20_000},
            {"node_id": 0, "cta_id": 2, "sm_id": 2, "rank": 0, "t_enter_ns": 0, "t_exit_ns": 20_000},
            {"node_id": 0, "cta_id": 3, "sm_id": 3, "rank": 0, "t_enter_ns": 0, "t_exit_ns": 50_000},
        ],
    }
    rep_tail = analyze_cta_map(trace_tail_only)
    assert rep_tail.dominant_bottleneck == "tail-imbalance"
    assert rep_tail.tail_imbalance_critical_us == pytest.approx(30.0)


def test_cta_map_anti_vacuous_and_cli(tmp_path, capsys):
    from infer_gpu.cli import main as gpu_main
    from infer_gpu.cta_map import analyze_cta_map

    # 1. Anti-vacuous pass: empty payload, zero events, inverted timestamps, and DAG cycles must raise
    with pytest.raises(ValueError):
        analyze_cta_map({})
    with pytest.raises(ValueError, match="no CTA 'events'"):
        analyze_cta_map({"meta": {}, "nodes": [{"node_id": 0, "kernel_name": "k"}], "edges": [], "events": []})
    with pytest.raises(ValueError, match="Inconsistent timestamps"):
        analyze_cta_map({
            "meta": {},
            "nodes": [{"node_id": 0, "kernel_name": "k"}],
            "edges": [],
            "events": [{"node_id": 0, "cta_id": 0, "sm_id": 0, "rank": 0, "t_enter_ns": 500, "t_exit_ns": 100}],
        })
    with pytest.raises(ValueError, match="Cycle detected"):
        analyze_cta_map({
            "meta": {},
            "nodes": [{"node_id": 0, "kernel_name": "a"}, {"node_id": 1, "kernel_name": "b"}],
            "edges": [
                {"producer_id": 0, "consumer_id": 1, "edge_type": "completion"},
                {"producer_id": 1, "consumer_id": 0, "edge_type": "completion"},
            ],
            "events": [
                {"node_id": 0, "cta_id": 0, "sm_id": 0, "rank": 0, "t_enter_ns": 0, "t_exit_ns": 10},
                {"node_id": 1, "cta_id": 0, "sm_id": 0, "rank": 0, "t_enter_ns": 10, "t_exit_ns": 20},
            ],
        })

    # 2. CLI `infer-gpu cta-map` (JSON + text + --top + --plot) and exit code 2 on invalid file
    bad_file = tmp_path / "empty.json"
    bad_file.write_text("", encoding="utf-8")
    assert gpu_main(["cta-map", str(bad_file)]) == 2
    capsys.readouterr()

    valid_file = tmp_path / "trace.json"
    valid_file.write_text(
        json.dumps({
            "meta": {"arch": "sm_89", "profile": "qwen3-4b", "regime": "n1", "layer_idx": 0, "rank": 0},
            "nodes": [
                {"node_id": 0, "kernel_name": "q_proj", "stream_id": 0},
                {"node_id": 1, "kernel_name": "kv_proj", "stream_id": 1},
                {"node_id": 2, "kernel_name": "attn_decode", "stream_id": 0},
            ],
            "edges": [
                {"producer_id": 0, "consumer_id": 2, "edge_type": "completion"},
                {"producer_id": 1, "consumer_id": 2, "edge_type": "completion"},
            ],
            "events": [
                {"node_id": 0, "cta_id": 0, "sm_id": 0, "rank": 0, "t_enter_ns": 0, "t_exit_ns": 80_000},
                {"node_id": 1, "cta_id": 0, "sm_id": 1, "rank": 0, "t_enter_ns": 0, "t_exit_ns": 20_000},
                {"node_id": 2, "cta_id": 0, "sm_id": 0, "rank": 0, "t_enter_ns": 82_000, "t_exit_ns": 110_000},
            ],
        }),
        encoding="utf-8",
    )

    plot_out = tmp_path / "cta_timeline.png"
    assert gpu_main(["cta-map", str(valid_file), "--plot", str(plot_out), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["critical_path_us"] == pytest.approx(110.0)
    assert payload["hidden_off_critical_us"] == pytest.approx(20.0)
    assert plot_out.is_file() and plot_out.stat().st_size > 1000

    assert gpu_main(["cta-map", str(valid_file), "--top", "2"]) == 0
    txt = capsys.readouterr().out
    assert "CTA-MAP BOTTLENECK:" in txt and "q_proj" in txt


# ---------------------------------------------------------------------------
# Static CPU-only SASS auditor (infer-gpu sass show / diff)
# ---------------------------------------------------------------------------

def _sass_hi_word(
    stall: int,
    *,
    yield_flag: bool = False,
    wr: int = 7,
    rd: int = 7,
    wait_mask: int = 0,
) -> str:
    val = (
        ((wait_mask & 0x3F) << 52)
        | ((rd & 0x7) << 49)
        | ((wr & 0x7) << 46)
        | ((0 if yield_flag else 1) << 45)
        | ((stall & 0xF) << 41)
    )
    return f"0x{val:016x}"


def _build_realistic_mojo_sass(
    symbol: str,
    *,
    arch: str = "sm_121a",
    ltc128b: bool = False,
    mov_rr_count: int = 10,
    yield_in_loop: bool = False,
    offset_shift: int = 0,
    include_hi_words: bool = True,
) -> str:
    """Build a realistic cuobjdump --dump-sass excerpt inspired by mojo_bm64 sm_121a."""
    ltc = ".LTC128B" if ltc128b else ""
    lines = [
        f"\tcode for {arch}",
        f"\t.target\t{arch}",
        "",
        f"\t\tFunction : {symbol}",
        '\t.headerflags\t@"EF_CUDA_SM121"',
    ]

    # Prologue (outside hot loop)
    insns: list[tuple[str, str]] = [
        ("LDC R1, c[0x0][0x37c] ;", _sass_hi_word(1, yield_flag=False)),
        ("LDCU.64 UR20, c[0x0][0x358] ;", _sass_hi_word(7, yield_flag=False, wr=1)),
        ("MOV R0, UR6 ;", _sass_hi_word(2, yield_flag=False)),
        ("MOV R3, RZ ;", _sass_hi_word(1, yield_flag=False)),
        ("MOV R4, 0x10 ;", _sass_hi_word(1, yield_flag=False)),
        ("UMOV UR12, 0x400 ;", _sass_hi_word(1, yield_flag=False)),
    ]
    loop_start_idx = len(insns)

    # Hot loop body: LDGSTS + address arithmetic + MOV R,R + HMMA + backward BRA.U
    insns.extend([
        (
            f"@!P2 LDGSTS.E{ltc}.128 [R9], desc[UR20][R60.64] ;",
            _sass_hi_word(4, yield_flag=False, rd=1),
        ),
        (
            f"LDGSTS.E.BYPASS{ltc}.128 [R11], desc[UR20][R62.64] ;",
            _sass_hi_word(4, yield_flag=False, rd=2),
        ),
        ("IMAD.WIDE.U32 R4, R9.reuse, 0x4, R4 ;", _sass_hi_word(2, yield_flag=yield_in_loop)),
        ("UIADD3 UR6, UPT, UPT, UR6, 0x20, URZ ;", _sass_hi_word(1, yield_flag=False)),
        ("LEA R8, R2.reuse, UR8, 0x2 ;", _sass_hi_word(2, yield_flag=yield_in_loop)),
    ])
    for i in range(mov_rr_count):
        insns.append(
            (f"MOV R{20 + i}, R{40 + i} ;", _sass_hi_word(1, yield_flag=False))
        )
    insns.extend([
        (
            "HMMA.16816.F32.BF16 R28, R16.reuse, R8, R28 ;",
            _sass_hi_word(11, yield_flag=yield_in_loop, wr=2, wait_mask=0b000010),
        ),
        (
            "HMMA.16816.F32.BF16 R8, R16, R10, R12 ;",
            _sass_hi_word(8, yield_flag=True, wait_mask=0b000101),
        ),
        ("ISETP.LT.AND P0, PT, R5, R2, PT ;", _sass_hi_word(13, yield_flag=True)),
    ])
    loop_start_off = offset_shift + loop_start_idx * 0x10
    insns.append(
        (f"BRA.U UP2, 0x{loop_start_off:x} ;", _sass_hi_word(6, yield_flag=False))
    )
    # Epilogue + padding self-branch (target == offset, must NOT be treated as a hot loop)
    insns.append(("EXIT ;", _sass_hi_word(5, yield_flag=False)))
    self_bra_off = offset_shift + len(insns) * 0x10
    insns.append((f"BRA 0x{self_bra_off:x};", _sass_hi_word(0, yield_flag=True)))

    for idx, (asm, hi) in enumerate(insns):
        off = offset_shift + idx * 0x10
        lines.append(f"        /*{off:04x}*/                   {asm:<52} /* 0x0000000000000000 */")
        if include_hi_words:
            lines.append(f"                                                                                      /* {hi} */")
    return "\n".join(lines) + "\n"


def test_sass_parser_23bit_ctrl_codes_hot_loops_and_sha_invariance():
    from infer_gpu import sass

    # 1. Exact 23-bit control code decoding (verified against sm_121a encoding layout)
    c1 = sass.decode_control_code(0x000FE20000000800)
    assert c1.stall == 1 and c1.yield_flag is False and c1.wr_barrier is None and c1.rd_barrier is None and c1.wait_mask == 0
    c2 = sass.decode_control_code(0x002EA2000C1E1900)
    assert c2.stall == 1 and c2.yield_flag is False and c2.wr_barrier == 2 and c2.rd_barrier is None and c2.wait_mask == 0b000010 and c2.wait_bits == 1
    c3 = sass.decode_control_code(0x004FDA0003F06270)
    assert c3.stall == 13 and c3.yield_flag is True and c3.wr_barrier is None and c3.rd_barrier is None and c3.wait_mask == 0b000100 and c3.wait_bits == 1

    # 2. Realistic mojo_bm64 sm_121a base (high MOV R,R, no LTC128B) vs cutlass (LTC128B, low MOV R,R)
    base_dump = _build_realistic_mojo_sass(
        "mojo_bm64_kernel", ltc128b=False, mov_rr_count=10, yield_in_loop=False
    )
    rep_base = sass.analyze_sass_text(
        base_dump,
        artifact="mojo_base.cubin",
        resources_by_fn={"mojo_bm64_kernel": {"regs": 68, "smem_bytes": 25088, "stack_bytes": 0}},
        threads_per_block=128,
    )
    assert rep_base.arch == "sm_121a"
    assert len(rep_base.kernels) == 1
    kb = rep_base.kernels[0]

    assert kb.raw_symbol == "mojo_bm64_kernel"
    assert kb.display_name == "mojo_bm64_kernel"
    assert kb.cutlass_name_bias is False
    assert kb.has_spill is False
    assert kb.hot_loop_count == 1
    # 5 + 10 MOV + 3 + BRA = 19 insns in hot loop (self-branch at end excluded)
    assert kb.hot_loop_insns == 19
    assert kb.mov_rr_total == 10 and kb.mov_rr_hot == 10  # excludes MOV R,UR / MOV R,RZ / MOV R,imm / UMOV
    assert kb.compute_insns_hot == 2
    assert kb.addr_insns_hot == 3  # IMAD + UIADD3 + LEA
    assert kb.uniform_insns_total == 3  # LDCU + UMOV + UIADD3
    assert kb.ldgsts_total == 2 and kb.ldgsts_ltc128b == 0
    assert kb.reuse_operands == 3
    assert kb.control_codes_available is True
    assert kb.wr_barriers_hot == 1
    assert kb.rd_barriers_hot == 2
    assert kb.wait_insns_hot == 2
    assert kb.yield_hot == 2 and kb.no_yield_hot == 17
    assert kb.avg_stall_hot is not None and kb.avg_stall_hot > 0

    codes = {f.code for f in kb.findings}
    assert "mov_rr_hot" in codes
    assert "ldgsts_no_ltc128b" in codes
    assert "near_reg_tier" not in codes  # 25088B SMEM caps at 3 blk/SM -> no false positive
    assert kb.occupancy is not None
    assert kb.occupancy.blk_per_sm == 3 and kb.occupancy.blk_per_sm_smem == 3
    assert kb.occupancy.limited_by == "smem" and kb.occupancy.regs_to_next_tier is None
    assert "spill" not in codes and "cutlass_bias" not in codes

    # 3. SHA-256 invariance to symbol name, instruction offsets, and hex encodings
    dump_renamed_no_hi = _build_realistic_mojo_sass(
        "other_symbol_name", ltc128b=False, mov_rr_count=10, yield_in_loop=False, include_hi_words=False
    )
    rep_no_hi = sass.analyze_sass_text(dump_renamed_no_hi, artifact="renamed.cubin")
    k_no_hi = rep_no_hi.kernels[0]
    assert k_no_hi.control_codes_available is False
    assert k_no_hi.avg_stall_total is None and k_no_hi.avg_stall_hot is None
    assert k_no_hi.sass_sha256 == kb.sass_sha256


def test_sass_spill_detection_and_fail_on_spill_cli(tmp_path, monkeypatch, capsys):
    from infer_gpu import sass
    from infer_gpu.cli import main as gpu_main

    # Case A: 0 bytes spill_stores/loads, but 16 bytes stack frame -> has_spill=True + ERROR finding
    sass_clean_ops = (
        "\tcode for sm_89\n\t.target\tsm_89\n\t\tFunction : stack_only_kernel\n"
        "        /*0000*/                   EXIT ; /* 0x0000000000000000 */\n"
    )
    rep_stack = sass.analyze_sass_text(
        sass_clean_ops,
        resources_by_fn={"stack_only_kernel": {"regs": 32, "stack_bytes": 16, "spill_stores": 0, "spill_loads": 0}},
    )
    ks = rep_stack.kernels[0]
    assert ks.has_spill is True
    assert any(f.severity == "ERROR" and f.code == "spill" and "stack=16B" in f.message for f in ks.findings)

    # Case B: 0 stack, 0 reported spill, but LDL.64 / STL present in SASS -> has_spill=True
    sass_ldl_stl = (
        "\tcode for sm_89\n\t.target\tsm_89\n\t\tFunction : ldl_stl_kernel\n"
        "        /*0000*/                   STL.64 [R1+0x8], R4 ; /* 0x0000000000000000 */\n"
        "        /*0010*/                   LDL.64 R4, [R1+0x8] ; /* 0x0000000000000000 */\n"
        "        /*0020*/                   EXIT ; /* 0x0000000000000000 */\n"
    )
    rep_ldl = sass.analyze_sass_text(
        sass_ldl_stl,
        resources_by_fn={"ldl_stl_kernel": {"regs": 40, "stack_bytes": 0, "spill_stores": 0, "spill_loads": 0}},
    )
    kl = rep_ldl.kernels[0]
    assert kl.ldl_count == 1 and kl.stl_count == 1 and kl.has_spill is True
    assert any(f.severity == "ERROR" and f.code == "spill" and "LDL=1/STL=1" in f.message for f in kl.findings)

    # CLI --fail-on-spill must return exit code 2 while still printing report/JSON
    fake_bin = tmp_path / "dummy.cubin"
    fake_bin.write_bytes(b"ELF")
    monkeypatch.setattr(sass, "analyze_artifact", lambda *a, **kw: rep_stack)

    rc = gpu_main(["sass", "show", str(fake_bin), "--fail-on-spill", "--json"])
    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["has_spill"] is True
    assert payload["kernels"][0]["has_spill"] is True


def test_sass_occupancy_tiers_and_null_without_threads():
    from infer_gpu import sass

    # 1. SMEM-capped case (oracle_gemm_q4, sm_89): regs=76, smem=15616, threads=128
    #    eff_smem = 16640 B -> 6 blk/SM; regs=76 -> 6 blk/SM; dropping to 72 regs cannot exceed 6 blk/SM.
    occ_q4 = sass.compute_occupancy(76, 128, "sm_89", smem_bytes=15616)
    assert occ_q4 is not None
    assert occ_q4.blk_per_sm == 6
    assert occ_q4.blk_per_sm_regs == 6
    assert occ_q4.blk_per_sm_smem == 6
    assert "smem" in occ_q4.limited_by
    assert occ_q4.theoretical_occ_pct == pytest.approx(50.0)
    assert occ_q4.next_tier_regs is None
    assert occ_q4.regs_to_next_tier is None

    rep_q4 = sass.analyze_sass_text(
        "\tcode for sm_89\n\t\tFunction : oracle_gemm_q4\n        /*0000*/ EXIT ;\n",
        resources_by_fn={"oracle_gemm_q4": {"regs": 76, "smem_bytes": 15616, "stack_bytes": 0}},
        threads_per_block=128,
    )
    assert all(f.code != "near_reg_tier" for f in rep_q4.kernels[0].findings)
    assert "6b/50%(smem)" in sass.format_report(rep_q4)

    # 2. SMEM-capped case (mojo_bm64, sm_121a): regs=68, smem=25088, threads=256
    #    eff_smem = 26112 B -> 3 blk/SM; no near_reg_tier finding.
    occ_bm64 = sass.compute_occupancy(68, 256, "sm_121a", smem_bytes=25088)
    assert occ_bm64 is not None
    assert occ_bm64.blk_per_sm == 3
    assert occ_bm64.blk_per_sm_smem == 3
    assert "smem" in occ_bm64.limited_by
    assert occ_bm64.theoretical_occ_pct == pytest.approx(50.0)
    assert occ_bm64.next_tier_regs is None
    assert occ_bm64.regs_to_next_tier is None

    rep_bm64 = sass.analyze_sass_text(
        "\tcode for sm_121a\n\t\tFunction : mojo_bm64\n        /*0000*/ EXIT ;\n",
        resources_by_fn={"mojo_bm64": {"regs": 68, "smem_bytes": 25088, "stack_bytes": 0}},
        threads_per_block=256,
    )
    assert all(f.code != "near_reg_tier" for f in rep_bm64.kernels[0].findings)

    # 3. Truly register-limited case (mojo_bm16, sm_121a): regs=52, smem=4224, threads=128
    #    eff_smem = 5248 B -> 19 blk/SM; regs=52 -> 9 blk/SM (75.0%), next tier 48 (-4 -> 10 blk/SM, 83.3%).
    occ_bm16 = sass.compute_occupancy(52, 128, "sm_121a", smem_bytes=4224)
    assert occ_bm16 is not None
    assert occ_bm16.blk_per_sm == 9
    assert occ_bm16.blk_per_sm_regs == 9
    assert occ_bm16.blk_per_sm_smem == 19
    assert occ_bm16.limited_by == "regs"
    assert occ_bm16.theoretical_occ_pct == pytest.approx(75.0)
    assert occ_bm16.next_tier_regs == 48
    assert occ_bm16.regs_to_next_tier == 4
    assert occ_bm16.next_tier_blk_per_sm == 10
    assert occ_bm16.next_tier_occ_pct == pytest.approx(83.3)

    rep_bm16 = sass.analyze_sass_text(
        "\tcode for sm_121a\n\t\tFunction : mojo_bm16\n        /*0000*/ EXIT ;\n",
        resources_by_fn={"mojo_bm16": {"regs": 52, "smem_bytes": 4224, "stack_bytes": 0}},
        threads_per_block=128,
    )
    near_findings = [f for f in rep_bm16.kernels[0].findings if f.code == "near_reg_tier"]
    assert len(near_findings) == 1
    assert "9 -> 10 blk/SM" in near_findings[0].message
    assert "75.0% -> 83.3%" in near_findings[0].message
    assert "9b/75%(-4)" in sass.format_report(rep_bm16)

    # sm_121 normalizes identically to sm_121a (with default smem_bytes=0)
    assert sass.compute_occupancy(52, 128, "sm_121") == sass.compute_occupancy(52, 128, "sm_121a")

    # sm_80 (64 max warps, 32 max blocks): 48 regs, 128 threads -> 40 warps -> 10 blk/SM (62.5%)
    occ_80 = sass.compute_occupancy(48, 128, "sm_80")
    assert occ_80 is not None and occ_80.blk_per_sm == 10 and occ_80.max_warps_per_sm == 64

    # Without threads_per_block -> returns None (never invents an occupancy number)
    assert sass.compute_occupancy(52, None, "sm_121") is None


def test_sass_cutlass_case_sensitive_guardrail():
    from infer_gpu import sass

    sass_body = "        /*0000*/                   EXIT ; /* 0x0000000000000000 */\n"
    cases = [
        ("cutlass_foo", True),
        ("_ZN7cutlass3barEv", True),
        ("CUTLASS_foo", False),
        ("cut_lass", False),
        ("Cutlass_gemm", False),
    ]
    for sym, expected in cases:
        dump = f"\tcode for sm_121a\n\t\tFunction : {sym}\n{sass_body}"
        rep = sass.analyze_sass_text(dump)
        k = rep.kernels[0]
        assert k.cutlass_name_bias is expected, sym
        has_finding = any(f.code == "cutlass_bias" and f.severity == "WARNING" for f in k.findings)
        assert has_finding is expected, sym


def test_sass_anti_vacuous_pass_and_missing_tools(tmp_path, monkeypatch, capsys):
    from infer_gpu import sass
    from infer_gpu.cli import main as gpu_main

    dump = _build_realistic_mojo_sass("real_kernel")
    with pytest.raises(ValueError, match="No kernel matched"):
        sass.analyze_sass_text(dump, kernels_regex="inexistant")

    # Multi-arch fatbin without --arch must error explicitly listing architectures
    multi_arch = (
        "arch = sm_80\n\t\tFunction : k1\n        /*0000*/ EXIT ;\n"
        "arch = sm_89\n\t\tFunction : k1\n        /*0000*/ EXIT ;\n"
    )
    with pytest.raises(ValueError, match="sm_80.*sm_89"):
        sass.analyze_sass_text(multi_arch)

    # CLI returns non-zero (2) on unmatched --kernels
    fake_bin = tmp_path / "k.cubin"
    fake_bin.write_bytes(b"ELF")

    orig_analyze = sass.analyze_artifact

    def _raise_no_match(*a, **kw):
        return sass.analyze_sass_text(dump, kernels_regex=kw.get("kernels_regex"))

    monkeypatch.setattr(sass, "analyze_artifact", _raise_no_match)
    rc = gpu_main(["sass", "show", str(fake_bin), "--kernels", "inexistant"])
    assert rc == 2
    assert "No kernel matched" in capsys.readouterr().err

    # Missing cuobjdump/ptxas in PATH -> exit code 3 with clear error
    monkeypatch.setattr(sass, "analyze_artifact", orig_analyze)
    monkeypatch.setattr(sass.shutil, "which", lambda _name: None)
    rc_missing = gpu_main(["sass", "show", str(fake_bin)])
    assert rc_missing == 3
    assert "cuobjdump not found" in capsys.readouterr().err


def test_sass_diff_json_and_renamed_1v1_cli(tmp_path, monkeypatch, capsys):
    from infer_gpu import sass
    from infer_gpu.cli import main as gpu_main

    ref_dump = _build_realistic_mojo_sass(
        "mojo_bm64_base", ltc128b=False, mov_rr_count=10, yield_in_loop=False
    )
    cand_dump = _build_realistic_mojo_sass(
        "cutlass_mojo_bm64", ltc128b=True, mov_rr_count=2, yield_in_loop=True
    )
    ref_rep = sass.analyze_sass_text(
        ref_dump,
        artifact="base.ptx",
        artifact_kind="ptx",
        resources_by_fn={"mojo_bm64_base": {"regs": 68, "smem_bytes": 25088, "stack_bytes": 0}},
        threads_per_block=128,
    )
    cand_rep = sass.analyze_sass_text(
        cand_dump,
        artifact="cutlass.ptx",
        artifact_kind="ptx",
        resources_by_fn={"cutlass_mojo_bm64": {"regs": 64, "smem_bytes": 25088, "stack_bytes": 0}},
        threads_per_block=128,
    )

    # Export both reports through CLI `sass show --json -o`
    ref_in = tmp_path / "base.cubin"
    cand_in = tmp_path / "cutlass.cubin"
    ref_in.write_bytes(b"A")
    cand_in.write_bytes(b"B")
    ref_json = tmp_path / "ref.json"
    cand_json = tmp_path / "cand.json"

    by_path = {str(ref_in): ref_rep, str(cand_in): cand_rep}
    monkeypatch.setattr(sass, "analyze_artifact", lambda p, **kw: by_path[str(p)])

    assert gpu_main(["sass", "show", str(ref_in), "--json", "-o", str(ref_json)]) == 0
    capsys.readouterr()
    assert gpu_main(["sass", "show", str(cand_in), "--json", "-o", str(cand_json)]) == 0
    capsys.readouterr()
    assert ref_json.is_file() and cand_json.is_file()

    # Run `infer-gpu sass diff ref.json cand.json --json`
    rc_j = gpu_main(["sass", "diff", str(ref_json), str(cand_json), "--json"])
    assert rc_j == 0
    diff_data = json.loads(capsys.readouterr().out)
    assert len(diff_data["kernels"]) == 1
    row = diff_data["kernels"][0]
    assert row["status"] == "common"
    assert row["renamed"] is True
    assert row["sass_identical"] is False
    assert row["delta_regs"] == -4
    assert row["delta_mov_rr_hot"] == -8
    assert row["delta_ldgsts_ltc128b"] == 2
    assert row["delta_yield_hot"] > 0
    resolved_codes = {f["code"] for f in row["findings_resolved"]}
    added_codes = {f["code"] for f in row["findings_added"]}
    assert {"mov_rr_hot", "ldgsts_no_ltc128b"} <= resolved_codes
    assert "cutlass_bias" in added_codes

    # Run text diff and check compact table + findings evolution
    rc_t = gpu_main(["sass", "diff", str(ref_json), str(cand_json)])
    assert rc_t == 0
    txt = capsys.readouterr().out
    assert "68->64" in txt and "10->2" in txt and "0->2" in txt and "DIFF" in txt and "[renamed]" in txt
    assert "Findings evolution:" in txt


def test_sass_ptx_mocked_pipeline_target_maxntid_and_ptxas_verbose(tmp_path, monkeypatch):
    from infer_gpu import sass

    ptx_file = tmp_path / "oracle_q4.ptx"
    ptx_file.write_text(
        textwrap.dedent("""\
            .version 8.8
            .target sm_121a
            .address_size 64

            .visible .entry _Z14oracle_gemm_q4v(
                .param .u64 p0
            )
            .maxntid 128, 1, 1
            {
                ret;
            }
        """),
        encoding="utf-8",
    )

    fake_ptxas_stderr = textwrap.dedent("""\
        ptxas info    : 0 bytes gmem
        ptxas info    : Compiling entry function '_Z14oracle_gemm_q4v' for 'sm_121a'
        ptxas info    : Function properties for _Z14oracle_gemm_q4v
            0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
        ptxas info    : Used 52 registers, used 1 barriers, 4224 bytes smem, 432 bytes cmem[0]
        ptxas info    : Compile time = 12.345 ms
    """)
    fake_sass_stdout = _build_realistic_mojo_sass(
        "_Z14oracle_gemm_q4v", arch="sm_121a", ltc128b=True, mov_rr_count=2
    )

    bindir = tmp_path / "bin"
    bindir.mkdir()
    ptxas_script = bindir / "ptxas"
    ptxas_script.write_text(
        f"#!{sys.executable}\n"
        f"import pathlib, sys\n"
        f"args = sys.argv[1:]\n"
        f"assert '-arch=sm_121a' in args, args\n"
        f"out = args[args.index('-o') + 1]\n"
        f"pathlib.Path(out).write_bytes(b'CUBIN')\n"
        f"sys.stderr.write({fake_ptxas_stderr!r})\n",
        encoding="utf-8",
    )
    ptxas_script.chmod(ptxas_script.stat().st_mode | stat.S_IEXEC)

    cuobjdump_script = bindir / "cuobjdump"
    cuobjdump_script.write_text(
        f"#!{sys.executable}\n"
        f"import sys\n"
        f"sys.stdout.write({fake_sass_stdout!r})\n",
        encoding="utf-8",
    )
    cuobjdump_script.chmod(cuobjdump_script.stat().st_mode | stat.S_IEXEC)

    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")

    rep = sass.analyze_artifact(ptx_file)
    assert rep.artifact_kind == "ptx"
    assert rep.arch == "sm_121a"
    assert len(rep.kernels) == 1
    k = rep.kernels[0]
    assert k.raw_symbol == "_Z14oracle_gemm_q4v"
    assert k.display_name == "oracle_gemm_q4"
    assert k.regs == 52
    assert k.smem_bytes == 4224
    assert k.cmem_bytes == 432
    assert k.barriers == 1
    assert k.stack_bytes == 0 and k.spill_stores == 0 and k.spill_loads == 0
    assert k.threads_per_block == 128
    assert k.occupancy is not None
    assert k.occupancy.blk_per_sm == 9
    assert k.occupancy.blk_per_sm_regs == 9
    assert k.occupancy.blk_per_sm_smem == 19
    assert k.occupancy.limited_by == "regs"
    assert k.occupancy.next_tier_regs == 48
    assert k.occupancy.regs_to_next_tier == 4
    assert any(f.code == "near_reg_tier" for f in k.findings)


def test_sass_cuobjdump_smem_reserve_is_not_double_counted(tmp_path, monkeypatch):
    from infer_gpu import sass

    for arch in ("sm_89", "sm_121"):
        included = sass.compute_occupancy(
            32, 256, arch, smem_bytes=25600, smem_includes_reserved=True
        )
        ptxas_value = sass.compute_occupancy(32, 256, arch, smem_bytes=25600)
        assert included is not None and included.blk_per_sm_smem == 4
        assert included.smem_bytes_per_block == 25600
        assert ptxas_value is not None and ptxas_value.blk_per_sm_smem == 3
        assert ptxas_value.smem_bytes_per_block == 26624

    # End-to-end binary path: cuobjdump's sm_121 SHARED:17408 already includes reserve.
    binary = tmp_path / "mock.cubin"
    binary.write_bytes(b"mock")
    resource_dump = (
        "arch = sm_121\nFunction moe_router_mma_topk:\n"
        " REG:32 STACK:0 SHARED:17408 LOCAL:0 BAR:0 CONSTANT[0]:0\n"
    )
    sass_dump = (
        "arch = sm_121\nFunction : moe_router_mma_topk\n"
        " /*0000*/ EXIT ;\n"
    )

    def fake_run_cmd(argv, **kwargs):
        from subprocess import CompletedProcess

        return CompletedProcess(argv, 0, resource_dump if "--dump-resource-usage" in argv else sass_dump, "")

    monkeypatch.setattr(sass, "_require_tool", lambda _name: "cuobjdump")
    monkeypatch.setattr(sass, "_run_cmd", fake_run_cmd)
    report = sass.analyze_artifact(binary, arch="sm_121", threads_per_block=256)
    kernel = report.kernels[0]
    assert kernel.smem_bytes == 17408
    assert kernel.occupancy is not None
    assert kernel.occupancy.smem_bytes_per_block == 17408
    assert kernel.occupancy.blk_per_sm_smem == 5
    included = sass.compute_occupancy(
        32, 256, "sm_121", smem_bytes=17408, smem_includes_reserved=True
    )
    ptxas_style = sass.compute_occupancy(32, 256, "sm_121", smem_bytes=17408)
    assert included.smem_bytes_per_block == 17408 and included.blk_per_sm_smem == 5
    assert ptxas_style.smem_bytes_per_block == 18432 and ptxas_style.blk_per_sm_smem == 5


def test_sass_mov_rr_hot_context_attribution():
    from infer_gpu import sass

    def report_for(body, arch="sm_121"):
        ops = [*body, *(f"MOV R{i}, R{i + 20} ;" for i in range(10)), "FFMA R1, R2, R3, R4 ;"]
        lines = [f"arch = {arch}", "Function : context_kernel"]
        for idx, op in enumerate(ops):
            lines.append(f" /*{idx * 0x10:04x}*/ {op}")
        lines.append(f" /*{len(ops) * 0x10:04x}*/ BRA 0x0000 ;")
        return sass.analyze_sass_text("\n".join(lines) + "\n").kernels[0]

    collective = report_for([
        "WARPSYNC.COLLECTIVE ;", "SHFL.DOWN R1, R2, 1, 0x1f ;", "ENDCOLLECTIVE ;"
    ])
    collective_finding = next(f for f in collective.findings if f.code == "mov_rr_hot")
    assert collective.mov_rr_hot_cause == "collective_shfl"
    assert collective.mov_rr_hot_breakdown["collective_shfl"] == 10
    assert "WARPSYNC.COLLECTIVE/SHFL" in collective_finding.message
    assert "HMMA accumulator coalescing" not in collective_finding.message

    hmma = report_for(["HMMA.16816.F32.BF16 R1, R2, R3, R4 ;"], "sm_121a")
    hmma_finding = next(f for f in hmma.findings if f.code == "mov_rr_hot")
    assert hmma.mov_rr_hot_cause == "hmma"
    assert "HMMA" in hmma_finding.message

    generic = report_for(["FADD R1, R2, R3 ;"])
    assert generic.mov_rr_hot_cause == "other"
    assert generic.mov_rr_hot_breakdown["other"] == 10

