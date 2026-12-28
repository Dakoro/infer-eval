"""Command line: infer-gpu info | doctor | record | analyze | report | kernels | ncu | sass | predict | calibrate | cta-map."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _gpus(s: str | None) -> list[int] | None:
    return [int(x) for x in s.split(",")] if s else None


def _print_stats(a: dict) -> None:
    def f(k, fmt="{:.1f}"):
        v = a.get(k)
        return "–" if v is None else fmt.format(v)
    print(f"samples {f('samples', '{:.0f}')}  ({f('hz')} Hz)")
    print(f"power   {f('power_w_mean')} W mean, {f('power_w_p95')} W p95, {f('power_ratio', '{:.0%}')} of limit")
    print(f"energy  {f('energy_j')} J ({a.get('energy_source', '–')})")
    print(f"clock   {f('sm_mhz_mean', '{:.0f}')} MHz SM ({f('sm_clock_ratio', '{:.0%}')} of max), "
          f"min {f('sm_mhz_min', '{:.0f}')}")
    if a.get("mem_mhz_min") is not None or a.get("pstate_values"):
        mem_s = f"mem min {f('mem_mhz_min', '{:.0f}')} MHz" if a.get("mem_mhz_min") is not None else "mem –"
        if a.get("mem_mhz_values"):
            mem_s += " (seen: " + ",".join(str(v) for v in a["mem_mhz_values"]) + ")"
        ps_s = ", ".join(f"P{p}" for p in a["pstate_values"]) if a.get("pstate_values") else "–"
        tr_n = a.get("pstate_transition_count")
        ps_tr = f" ({tr_n} transitions)" if tr_n else ""
        print(f"memory  {mem_s};  pstate {ps_s}{ps_tr}")
    print(f"util    {f('util_pct_mean', '{:.0f}')} % NVML;  GPM: SM {f('gpm_sm_util_mean', '{:.0f}')} %, "
          f"tensor {f('gpm_tensor_mean', '{:.0f}')} %, DRAM BW {f('gpm_dram_bw_mean', '{:.0f}')} %")
    print(f"temp    max {f('temp_c_max', '{:.0f}')} °C, slope {f('temp_slope_c_per_min', '{:+.1f}')} °C/min")
    print(f"VRAM    peak {f('mem_used_mib_max', '{:.0f}')} MiB ({f('mem_used_ratio', '{:.0%}')})")
    thr = {k[4:]: v for k, v in a.items() if k.startswith("thr_") and v}
    print("limits  " + (", ".join(f"{k} {v:.0%}" for k, v in thr.items()) if thr else "none active"))
    for k in ("j_per_out_tok", "mbu", "prefill_tflops", "mfu", "idle_in_flight"):
        if a.get(k) is not None:
            print(f"{k:<8}{a[k]:.3g}")
    for x in a.get("findings", []):
        print(f"  - {x}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="infer-gpu", description="GPU behaviour during LLM inference")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("info", help="GPUs, their limits, and which metrics can be measured")
    p.add_argument("--gpus", help="NVML indices, e.g. 0,1 (default: all)")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("doctor", help="check NVML, Nsight permissions, clocks, and remote SSH nodes")
    p.add_argument("--campaign", type=Path, help="campaign YAML to read gpu.remote nodes from")
    p.add_argument("--remote", action="append", default=[], help="remote SSH host to check (repeatable)")
    p.add_argument("--remote-workdir", default=".", help="workdir for --remote hosts (default: .)")
    p.add_argument("--remote-run", default="uv run infer-gpu", help="infer-gpu command for --remote hosts")
    p.add_argument("--probe-s", type=float, default=2.0, help="NVML refresh/energy probe duration in seconds")
    p.add_argument("--skew-warn-ms", type=float, default=50.0, help="clock skew warning threshold (ms)")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("record", help="sample NVML into a CSV until stopped (or around a command)")
    p.add_argument("-o", "--out", default="gpu_trace.csv")
    p.add_argument("--hz", type=float, default=20.0)
    p.add_argument("--gpus")
    p.add_argument("--duration", type=float, help="stop after this many seconds")
    p.add_argument("--no-gpm", action="store_true", help="skip GPM metrics (Hopper+)")
    p.add_argument("--gpm-interval", type=float, default=0.1, help="seconds between GPM snapshots")
    p.add_argument("--no-pcie", action="store_true")
    p.add_argument("--pcie-period", type=float, default=1.0)
    p.add_argument("--until-stdin-eof", action="store_true",
                   help="stop when stdin closes (remote recording over ssh); prints READY once sampling")
    p.add_argument("command", nargs=argparse.REMAINDER, help="-- command to run while recording")

    p = sub.add_parser("analyze", help="analyse one trace, or one infer-eval run directory")
    p.add_argument("path", help="gpu_trace.csv, or results/<campaign>/<model>/<engine>/<scenario>/<level>/r<n>")
    p.add_argument("--from", dest="t_from", type=float, default=None,
                   help="window start, s after trace start (or warmup override with --aiperf/--guidellm)")
    p.add_argument("--to", dest="t_to", type=float, help="window end, s after trace start")
    imp = p.add_mutually_exclusive_group()
    imp.add_argument("--aiperf", "--from-aiperf", dest="aiperf",
                     help="AIPerf export directory, profile_export_aiperf.jsonl, or profile_export.json")
    imp.add_argument("--guidellm", "--from-guidellm", dest="guidellm",
                     help="GuideLLM export directory or benchmarks.json / benchmarks.jsonl")
    p.add_argument("--benchmark-index", type=int, default=None,
                   help="benchmark index inside a multi-run GuideLLM sweep (default: best trace overlap)")
    p.add_argument("--model-params-b", type=float, help="total model parameters in billions (for MBU/MFU)")
    p.add_argument("--active-params-b", type=float, help="active parameters in billions for MoE models")
    p.add_argument("--precision", help="weight precision (e.g. bf16, fp8, q8_0, q4_k_m, q1_0)")
    p.add_argument("--weights", help="path to local GGUF (or shard), safetensors dir, or HF repo")
    p.add_argument("--peak-bw-gbs", type=float)
    p.add_argument("--peak-tflops", type=float, help="dense tensor TFLOPS at the run precision, for MFU")
    p.add_argument("--plot", help="write a timeline PNG here")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("report", help="GPU report for an infer-eval campaign")
    p.add_argument("results", help="results/<campaign> directory")
    p.add_argument("--peak-bw-gbs", type=float, help="GPU memory bandwidth (overrides the NVML estimate)")
    p.add_argument("--peak-tflops", type=float, help="dense tensor TFLOPS at the run precision, for MFU")
    p.add_argument("--no-plots", action="store_true")

    p = sub.add_parser("kernels", help="GPU time by kernel category in an .nsys-rep capture")
    p.add_argument("rep")
    p.add_argument("--wall-s", type=float, help="capture duration, for the busy fraction")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("counters", help="sample GPU hardware counters (Nsight GPU Metrics) for N seconds")
    p.add_argument("-d", "--duration", type=float, default=10.0)
    p.add_argument("-o", "--out", default="gpu_metrics", help="report name (without .nsys-rep)")
    p.add_argument("--gpus", default="all", help="nsys GPU ids (see nsys profile --gpu-metrics-devices=help)")
    p.add_argument("--hz", type=int, default=10000)
    p.add_argument("--set", dest="metric_set", help="metric set alias (nsys profile --gpu-metrics-set=help)")
    p.add_argument("--start-at", type=float, help="wait until this Unix time before sampling (remote captures)")
    p.add_argument("--summary", help="also write the summary as JSON here (remote captures)")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("metrics", help="summarise the GPU Metrics of an .nsys-rep (or its .sqlite export)")
    p.add_argument("rep")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("ncu", help="Nsight Compute: hardware-unit use of the heavy kernels of a command")
    nsub = p.add_subparsers(dest="ncu_cmd", required=True)
    q = nsub.add_parser("run", help="run a command under ncu (slow: never use it for latency figures)")
    q.add_argument("-o", "--out", required=True, help="report path without extension, e.g. results/<c>/ncu/decode")
    q.add_argument("--kernels", default=None, help="kernel-name regex (default: GEMM and attention kernels)")
    q.add_argument("--skip", type=int, default=0, help="matching launches to skip first (warmup, prefill...)")
    q.add_argument("--count", type=int, default=30, help="matching launches to profile")
    q.add_argument("--stalls", action="store_true",
                   help="also collect WarpStateStats, SchedulerStats and InstructionStats")
    q.add_argument("command", nargs=argparse.REMAINDER)
    q = nsub.add_parser("show", help="table of an .ncu-rep, with an occupancy reading of the heavy kernels")
    q.add_argument("rep")
    q.add_argument("--json", action="store_true")
    q.add_argument("--min-share", type=float, default=0.05,
                   help="explain the occupancy of kernels above this share of the time (default 0.05)")
    q.add_argument("--top", type=int, default=6, help="at most this many kernels explained")
    q = nsub.add_parser("diff", help="compare two .ncu-rep reports kernel by kernel (with absolute stall cycles)")
    q.add_argument("ref", help="reference .ncu-rep report (A)")
    q.add_argument("new", help="candidate .ncu-rep report (B)")
    q.add_argument("--top-stalls", type=int, default=3, help="top stall-cycle deltas per kernel (default 3)")
    q.add_argument("--json", action="store_true")

    def _add_hw_override_args(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--peak-bw-gbs", type=float, help="override hardware peak memory BW (GB/s)")
        parser.add_argument("--sol-memcpy-gbs", type=float, help="override measured SOL memcpy BW (GB/s)")
        parser.add_argument("--peak-tflops", type=float, help="override hardware dense tensor TFLOPS")
        parser.add_argument("--vram-gb", type=float, help="override per-GPU memory capacity (GB)")
        parser.add_argument("--interconnect-bw-gbs", type=float, help="override TP interconnect BW (GB/s)")
        parser.add_argument("--interconnect-lat-us", type=float, help="override TP collective base latency (us)")

    p = sub.add_parser("predict", help="predict TPOT/TTFT/throughput and Pareto frontier over a config grid")
    p.add_argument("--hw", required=True, help="hardware preset (dgx-spark-gb10, dgx-spark-2x-cx7, rtx-pro-6000, rtx-4070-laptop) or YAML/JSON file")
    p.add_argument("--model", required=True, help="model specification YAML/JSON file")
    p.add_argument("--model-name", help="model key if --model points to a multi-model registry")
    p.add_argument("--concurrency", default="1,4,8,16", help="comma-separated concurrency values (default: 1,4,8,16)")
    p.add_argument("--ctx", type=int, default=4096, help="prompt context length in tokens (default: 4096)")
    p.add_argument("--gen-len", type=int, default=256, help="generated tokens per request (default: 256)")
    p.add_argument("--tp", help="comma-separated tensor-parallel sizes (default: hardware preset tp_size)")
    p.add_argument("--quant-bits", help="comma-separated weight bit widths or precisions, e.g. 16,8,4 or bf16,fp8,mxfp4")
    p.add_argument("--prefix-cache-hit", type=float, default=0.0, help="prefix cache hit ratio in [0, 1] (default: 0.0)")
    p.add_argument("--overlap-mode", choices=("serial", "compute_mem", "full_overlap"), default="compute_mem",
                   help="critical-path overlap mode (default: compute_mem)")
    p.add_argument("--slack-pct", type=float, default=15.0,
                   help="WeaveLayer borderline margin around the Pareto front in %% (default: 15.0)")
    p.add_argument("--cal", help="calibration JSON/YAML file from `infer-gpu calibrate`")
    p.add_argument("--commit", help="current git commit SHA for calibration freshness check (default: auto)")
    p.add_argument("--pareto-only", action="store_true",
                   help="keep only PARETO_CORE and EXPLORE_BORDERLINE candidates (drop DOMINATED)")
    _add_hw_override_args(p)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("calibrate", help="recalibrate predictor factors from observed benchmark runs")
    p.add_argument("--hw", required=True, help="hardware preset or YAML/JSON file")
    p.add_argument("--model", required=True, help="model specification YAML/JSON file")
    p.add_argument("--model-name", help="model key if --model points to a multi-model registry")
    p.add_argument("--observed", required=True, help="observed runs JSON or CSV file")
    p.add_argument("--out", required=True, help="output path for calibrated factors JSON/YAML")
    p.add_argument("--init-cal", help="optional previous calibration JSON/YAML file")
    p.add_argument("--ctx", type=int, default=4096, help="default prompt length if omitted in observations")
    p.add_argument("--gen-len", type=int, default=256, help="default gen length if omitted in observations")
    p.add_argument("--overlap-mode", choices=("serial", "compute_mem", "full_overlap"), default="compute_mem")
    p.add_argument("--commit", help="git commit SHA to stamp on calibration (default: auto)")
    _add_hw_override_args(p)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("cta-map", help="reconstruct critical path and GPU wait/bubble map from phase timestamps")
    p.add_argument("trace", help="phase-timestamp JSON exported by mini-oracle --trace-phases")
    p.add_argument("--top", type=int, default=None, help="show only top N kernels in table output")
    p.add_argument("--plot", help="write a per-node timeline PNG here (requires matplotlib)")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("sass", help="static CPU-only SASS auditor for CUDA binaries, .cubin, and .ptx")
    ssub = p.add_subparsers(dest="sass_cmd", required=True)
    q = ssub.add_parser("show", help="audit SASS lowering, spills, occupancy tiers, and control codes")
    q.add_argument("artifact", help="path to CUDA binary, fatbin, .cubin, or .ptx")
    q.add_argument("--arch", default=None, help="target SM architecture (e.g. sm_89, sm_121a)")
    q.add_argument("--kernels", default=None, help="regex filter on raw or demangled kernel name")
    q.add_argument("--threads", type=int, default=None, help="threads per block for occupancy tier calculation")
    q.add_argument("--fail-on-spill", action="store_true",
                   help="exit with code 2 if any audited kernel has local-memory spill")
    q.add_argument("--json", action="store_true", help="emit structured JSON on stdout")
    q.add_argument("-o", "--out", default=None, help="also write structured JSON report to this file")

    q = ssub.add_parser("diff", help="compare two SASS reports (.json) or CUDA artifacts (.ptx/.cubin/binary)")
    q.add_argument("ref", help="reference SASS JSON report or CUDA artifact")
    q.add_argument("cand", help="candidate SASS JSON report or CUDA artifact")
    q.add_argument("--arch", default=None, help="target SM architecture (e.g. sm_89, sm_121a)")
    q.add_argument("--kernels", default=None, help="regex filter on raw or demangled kernel name")
    q.add_argument("--threads", type=int, default=None, help="threads per block for occupancy tier calculation")
    q.add_argument("--json", action="store_true", help="emit structured JSON on stdout")

    a = ap.parse_args(argv)

    if a.cmd == "info":
        from .nvml import NvmlUnavailable
        from .record import describe
        try:
            d = describe(_gpus(a.gpus))
        except NvmlUnavailable as e:
            print(f"infer-gpu: {e}")
            return 3
        if a.json:
            print(json.dumps(d, indent=2))
            return 0
        s = d["system"]
        print(f"driver {s['driver']}  CUDA {s['cuda_driver']}  NVML {s['nvml']}")
        for g in d["devices"]:
            print(f"\nGPU {g['index']}: {g['name']}  (sm_{(g['compute_capability'] or '?').replace('.', '')}, "
                  f"{g['pci_bus_id']})")
            print(f"  VRAM {(g['memory_total_mib'] or 0) / 1024:.1f} GiB, power limit {g['power_limit_w']} W, "
                  f"max SM {g['max_sm_mhz']} MHz, max mem {g['max_mem_mhz']} MHz")
            print(f"  peak memory bandwidth ≈ {g['peak_mem_bw_gbs_est']} GB/s "
                  f"({g['memory_bus_width']}-bit bus; check against the datasheet)")
            ok = [k for k, v in g["supported"].items() if v]
            no = [k for k, v in g["supported"].items() if not v]
            print(f"  measurable: {', '.join(ok)}" + (f"; not available: {', '.join(no)}" if no else ""))
            print(f"  GPM (SM / tensor / DRAM activity): {', '.join(g['gpm']) if g['gpm'] else 'not supported'}")
        return 0

    if a.cmd == "doctor":
        from .doctor import load_remotes_from_campaign, run_doctor
        remotes = []
        if a.campaign:
            remotes.extend(load_remotes_from_campaign(a.campaign))
        for h in a.remote:
            remotes.append({"host": h, "workdir": a.remote_workdir, "run": a.remote_run})
        report = run_doctor(remotes=remotes, probe_s=a.probe_s, skew_warn_ms=a.skew_warn_ms)
        if a.json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(report.format_text())
        return report.exit_code

    if a.cmd == "record":
        from .record import record
        cmd = a.command[1:] if a.command and a.command[0] == "--" else a.command
        return record(Path(a.out), a.hz, _gpus(a.gpus), a.duration, gpm=not a.no_gpm,
                      gpm_interval_s=a.gpm_interval, pcie=not a.no_pcie, pcie_period_s=a.pcie_period,
                      command=cmd or None, until_stdin_eof=a.until_stdin_eof,
                      log=lambda m: print(m, file=sys.stderr))

    if a.cmd == "analyze":
        from .analysis import analyze, load_records
        from .importers import anchor_from_trace, load_aiperf, load_guidellm, model_info_from_args
        from .trace import load_infer_gpu, load_level
        path = Path(a.path)
        if path.is_dir():
            ts = load_level(path)
            summary = json.loads((path / "summary.json").read_text(encoding="utf-8")) \
                if (path / "summary.json").exists() else {}
            recs = load_records(path / "requests.jsonl")
        else:
            ts, recs = load_infer_gpu(path), None
            t_from = 0.0 if a.t_from is None else a.t_from
            first = min((tr.t[0] for tr in ts.traces.values() if tr.t), default=0.0)
            summary = {"warmup_s": t_from, "duration_s": None if a.t_to is None else a.t_to - t_from,
                       "t0_perf": first}
        if ts is None or not ts.traces:
            print("no GPU samples found")
            return 1
        if a.aiperf or a.guidellm:
            try:
                anchor = anchor_from_trace(ts)
                dur_override = None if a.t_to is None else a.t_to - (a.t_from or 0.0)
                if a.aiperf:
                    imp = load_aiperf(a.aiperf, anchor, warmup_s=a.t_from, duration_s=dur_override)
                else:
                    imp = load_guidellm(
                        a.guidellm, anchor, benchmark_index=a.benchmark_index,
                        warmup_s=a.t_from, duration_s=dur_override,
                    )
            except (FileNotFoundError, ValueError, IndexError) as e:
                print(f"infer-gpu: {e}", file=sys.stderr)
                return 2
            for w in imp.warnings:
                print(f"warning: {w}", file=sys.stderr)
            summary, recs = imp.summary, imp.records
        info = model_info_from_args(
            params_b=a.model_params_b,
            active_params_b=a.active_params_b,
            precision=a.precision,
            weights=a.weights,
        ) or None
        res = analyze(ts, summary, recs, info, a.peak_bw_gbs, a.peak_tflops)
        if a.plot:
            from .plots import timeline
            timeline(ts, summary, recs, Path(a.plot), str(path))
        if a.json:
            print(json.dumps(res, indent=2, default=str))
        else:
            _print_stats(res)
        return 0

    if a.cmd == "report":
        from .report import build
        out = build(Path(a.results), a.peak_bw_gbs, a.peak_tflops, with_plots=not a.no_plots)
        print(f"wrote {out}")
        return 0

    if a.cmd in ("counters", "metrics"):
        import shutil
        import subprocess
        import time
        from . import hwmetrics
        if a.cmd == "counters":
            if shutil.which("nsys") is None:
                print("nsys not found in PATH")
                return 3
            out = Path(a.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            argv_ = ["nsys", "profile", "--trace=none", "--sample=none", "--cpuctxsw=none",
                     *hwmetrics.start_args(a.gpus, a.hz, a.metric_set), f"--duration={a.duration:g}",
                     f"--output={out}", "--force-overwrite=true", "sleep", f"{a.duration + 2:g}"]
            rep = out.with_name(out.name + ".nsys-rep")
            t_before = rep.stat().st_mtime if rep.exists() else None
            if a.start_at:
                time.sleep(max(0.0, a.start_at - time.time()))
            invoked_unix = time.time()
            pr = subprocess.run(argv_, capture_output=True, text=True)
            # nsys ends the `sleep` when --duration elapses and returns its non-zero exit code:
            # a fresh report, not the exit code, says whether the capture worked.
            if not rep.exists() or rep.stat().st_mtime == t_before:
                print(f"nsys exited with code {pr.returncode} without writing {rep}")
                print((pr.stderr or pr.stdout)[-800:])
                return pr.returncode or 1
        else:
            rep = Path(a.rep)
        try:
            db = rep if rep.suffix == ".sqlite" else hwmetrics.export_sqlite(rep)
            res = hwmetrics.summarize_sqlite(db)
        except RuntimeError as e:
            print(e)
            return 1
        if a.cmd == "counters":
            res["invoked_unix"] = invoked_unix
            # Collection starts after nsys has set up (about a second): keep the stored start if it is
            # plausible, else fall back on the invocation time.
            if not res.get("start_unix") or abs(res["start_unix"] - invoked_unix) > 60:
                res["start_unix"], res["start_source"] = invoked_unix, "invocation time"
            else:
                res["start_source"] = "nsys session start"
            if a.summary:
                Path(a.summary).parent.mkdir(parents=True, exist_ok=True)
                Path(a.summary).write_text(json.dumps(res, indent=2), encoding="utf-8")
        if a.json:
            print(json.dumps({k: v for k, v in res.items() if k != "timeline"}, indent=2))
            return 0
        if res.get("error"):
            print(res["error"])
            return 1
        print(f"{res['duration_s']:.1f} s at {res['hz'] or 0:.0f} Hz on {res['gpus']} GPU(s)")
        for name, v in res["metrics"].items():
            k = hwmetrics.key_of(name) or hwmetrics.clock_key(name)
            if hwmetrics.clock_key(name):
                v = hwmetrics.to_mhz(v)
            print(f"  {v:8.1f}  {name}" + (f"   [{k}]" if k else ""))
        if res.get("sm_idle_share") is not None:
            print(f"  SMs idle in {res['sm_idle_share']:.0%} of the samples")
        for x in hwmetrics.findings(res, None):
            print(f"  - {x}")
        return 0

    if a.cmd == "ncu":
        from . import ncu
        if a.ncu_cmd == "diff":
            ref_res = ncu.load_report(Path(a.ref))
            new_res = ncu.load_report(Path(a.new))
            for label, rep_res in (("ref", ref_res), ("new", new_res)):
                if rep_res.get("error"):
                    print(f"{label}: {rep_res['error']}")
                    return 1
            diff = ncu.diff_reports(ref_res, new_res, top_stalls=a.top_stalls)
            if a.json:
                print(json.dumps(diff, indent=2))
            else:
                print(ncu.format_diff(diff))
            return 0
        if a.ncu_cmd == "run":
            import subprocess
            if not ncu.available():
                print("ncu not found in PATH")
                return 3
            cmd = a.command[1:] if a.command and a.command[0] == "--" else a.command
            if not cmd:
                print("give the command to profile after --")
                return 2
            out = Path(a.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            secs = (ncu.SECTIONS + ncu.STALL_SECTIONS) if a.stalls else None
            argv_ = ncu.run_argv(out, cmd, a.kernels or ncu.DEFAULT_REGEX, a.skip, a.count, sections=secs)
            print("$ " + " ".join(argv_), file=sys.stderr)
            rc = subprocess.run(argv_).returncode
            rep = out.with_name(out.name + ".ncu-rep")
            if not rep.exists():
                print(f"no report written (ncu exit code {rc})")
                return rc or 1
        else:
            rep = Path(a.rep)
        res = ncu.load_report(rep)
        if getattr(a, "json", False):
            print(json.dumps(res, indent=2))
            return 0
        if res.get("error"):
            print(res["error"])
            return 1
        if res.get("note"):
            print(f"note: {res['note']}")
        print(f"{'share':>6} {'SM':>5} {'mem':>5} {'DRAM':>5} {'tensor':>6} {'occ th/ach':>11} {'blk/SM':>6} "
              f"{'limited by':<17} {'waves':>6}  {'verdict':<16} kernel")
        for k in res["kernels"]:
            def g(c, fmt="{:.0f}%"):
                v = k.get(c)
                return "–" if v is None else fmt.format(v)
            occ = f"{g('occupancy_theoretical_pct')} / {g('occupancy_pct')}"
            print(f"{k['share']:6.0%} {g('sm_pct'):>5} {g('memory_pct'):>5} {g('dram_pct'):>5} {g('tensor_pct'):>6} "
                  f"{occ:>11} {g('blocks_per_sm', '{:.0f}'):>6} {ncu.limiter_label(k):<17} "
                  f"{g('waves', '{:.2f}'):>6}  {k['bound']:<16} {k['name'][:60]}")
        min_share, top = getattr(a, "min_share", 0.05), getattr(a, "top", 6)
        detail = [k for k in res["kernels"] if k["share"] >= min_share or k["bound"] == "occupancy-bound"]
        for k in detail[:top]:
            notes = ncu.occupancy_notes(k) + ncu.stall_notes(k)
            if notes:
                print(f"\n{k['name'][:110]}  ({k['share']:.0%} of the time, {k['bound']})")
                for n in notes:
                    print(f"  - {n}")
        return 0

    if a.cmd == "kernels":
        from . import kernels
        if not kernels.available():
            print("nsys not found in PATH")
            return 3
        kern, mem = kernels.stats(Path(a.rep))
        b = kernels.breakdown(kern, mem, a.wall_s)
        if a.json:
            print(json.dumps(b, indent=2))
            return 0
        print(f"{b['kernels']} kernels, {b['launches']} launches, {b['total_gpu_ms']:.1f} ms of GPU time")
        for c, v in b["categories"].items():
            print(f"  {c:<14}{v['share']:6.1%}  {v['time_ns'] / 1e6:10.1f} ms  {v['instances']:>8} calls")
        print("top kernels:")
        for t in b["top"]:
            print(f"  {t['share']:6.1%}  {t['category']:<13} {t['name'][:100]}")
        return 0

    if a.cmd in ("predict", "calibrate"):
        from dataclasses import replace
        from . import predictor as pred_mod

        def _apply_hw_overrides(hw_spec: pred_mod.HardwareSpec) -> pred_mod.HardwareSpec:
            kw = {}
            if a.peak_bw_gbs is not None:
                kw["peak_bw_gbs"] = a.peak_bw_gbs
            if a.sol_memcpy_gbs is not None:
                kw["sol_memcpy_gbs"] = a.sol_memcpy_gbs
            if a.peak_tflops is not None:
                kw["peak_tflops"] = a.peak_tflops
            if a.vram_gb is not None:
                kw["vram_gb"] = a.vram_gb
            if a.interconnect_bw_gbs is not None:
                kw["interconnect_bw_gbs"] = a.interconnect_bw_gbs
            if a.interconnect_lat_us is not None:
                kw["interconnect_lat_us"] = a.interconnect_lat_us
            return replace(hw_spec, **kw) if kw else hw_spec

        try:
            hw = _apply_hw_overrides(pred_mod.load_hardware(a.hw))
            model = pred_mod.load_model(a.model, model_name=a.model_name)
        except (FileNotFoundError, KeyError, ValueError, RuntimeError) as exc:
            print(f"infer-gpu: {exc}", file=sys.stderr)
            return 2

        commit = a.commit if a.commit is not None else pred_mod.current_git_commit()

        if a.cmd == "predict":
            try:
                cal = pred_mod.load_calibration(a.cal) if a.cal else pred_mod.CalibrationFactors()
                concs = [int(x.strip()) for x in a.concurrency.split(",") if x.strip()]
                tps = (
                    [int(x.strip()) for x in a.tp.split(",") if x.strip()]
                    if a.tp
                    else [hw.tp_size]
                )
                qbits = (
                    [pred_mod._parse_bits(x.strip(), model.weight_bits) for x in a.quant_bits.split(",") if x.strip()]
                    if a.quant_bits
                    else [model.weight_bits]
                )
                grid = pred_mod.SweepGrid(
                    weight_bits=qbits,
                    concurrency=concs,
                    tp_size=tps,
                    prompt_len=a.ctx,
                    gen_len=a.gen_len,
                    prefix_cache_hit_ratio=a.prefix_cache_hit,
                    overlap_mode=a.overlap_mode,
                )
                candidates = pred_mod.sweep_frontier(hw, model, grid, cal, slack_pct=a.slack_pct)
            except (FileNotFoundError, ValueError, RuntimeError) as exc:
                print(f"infer-gpu: {exc}", file=sys.stderr)
                return 2

            total_grid = len(qbits) * len(tps) * len(concs)
            oom_count = total_grid - len(candidates)
            warnings = pred_mod.check_calibration_freshness(cal, current_commit=commit)
            shown = (
                [c for c in candidates if c.status != "DOMINATED"]
                if a.pareto_only
                else candidates
            )
            if a.json:
                payload = {
                    "hardware": hw.to_dict(),
                    "model": model.to_dict(),
                    "calibration": cal.to_dict(),
                    "warnings": warnings,
                    "oom_filtered": oom_count,
                    "candidates": [c.to_dict() for c in shown],
                }
                print(json.dumps(payload, indent=2))
            else:
                print(
                    pred_mod.format_prediction_table(
                        hw, model, shown, oom_count=oom_count, warnings=warnings
                    )
                )
            return 0

        # calibrate
        try:
            init_cal = pred_mod.load_calibration(a.init_cal) if a.init_cal else None
            cal, report = pred_mod.calibrate_from_observations(
                Path(a.observed),
                hw,
                model,
                init_cal,
                current_commit=commit,
                default_prompt_len=a.ctx,
                default_gen_len=a.gen_len,
                default_overlap_mode=a.overlap_mode,
            )
            out_path = pred_mod.save_calibration(cal, Path(a.out))
        except (FileNotFoundError, ValueError, TypeError, RuntimeError) as exc:
            print(f"infer-gpu: {exc}", file=sys.stderr)
            return 2

        if a.json:
            print(json.dumps({"out": str(out_path), "calibration": cal.to_dict(), "report": report.to_dict()}, indent=2))
        else:
            print(pred_mod.format_calibration_report(cal, report))
            print(f"\nWrote calibration to {out_path}")
        return 0

    if a.cmd == "cta-map":
        from . import cta_map
        try:
            rep = cta_map.analyze_cta_map(Path(a.trace))
        except (FileNotFoundError, ValueError) as exc:
            print(f"infer-gpu: {exc}", file=sys.stderr)
            return 2
        if a.plot:
            try:
                plot_path = cta_map.plot_cta_map(rep, Path(a.plot))
            except RuntimeError as exc:
                print(f"infer-gpu: {exc}", file=sys.stderr)
                return 2
            if not a.json:
                print(f"wrote plot to {plot_path}", file=sys.stderr)
        if a.json:
            print(json.dumps(rep.to_dict(), indent=2))
        else:
            print(cta_map.format_cta_map(rep, top=a.top))
        return 0

    if a.cmd == "sass":
        from . import sass
        if a.sass_cmd == "show":
            try:
                rep = sass.analyze_artifact(
                    Path(a.artifact),
                    arch=a.arch,
                    kernels_regex=a.kernels,
                    threads_per_block=a.threads,
                )
            except sass.ToolNotFoundError as exc:
                print(f"infer-gpu: {exc}", file=sys.stderr)
                return 3
            except (FileNotFoundError, ValueError) as exc:
                print(f"infer-gpu: {exc}", file=sys.stderr)
                return 2
            except RuntimeError as exc:
                print(f"infer-gpu: {exc}", file=sys.stderr)
                return 1

            payload_json = json.dumps(rep.to_dict(), indent=2)
            if a.out:
                out_path = Path(a.out).expanduser()
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(payload_json + "\n", encoding="utf-8")
            if a.json:
                print(payload_json)
            else:
                print(sass.format_report(rep))
            return 2 if (a.fail_on_spill and rep.has_spill) else 0

        if a.sass_cmd == "diff":
            try:
                ref_rep = sass.load_or_analyze(
                    Path(a.ref),
                    arch=a.arch,
                    kernels_regex=a.kernels,
                    threads_per_block=a.threads,
                )
                cand_rep = sass.load_or_analyze(
                    Path(a.cand),
                    arch=a.arch,
                    kernels_regex=a.kernels,
                    threads_per_block=a.threads,
                )
            except sass.ToolNotFoundError as exc:
                print(f"infer-gpu: {exc}", file=sys.stderr)
                return 3
            except (FileNotFoundError, ValueError) as exc:
                print(f"infer-gpu: {exc}", file=sys.stderr)
                return 2
            except RuntimeError as exc:
                print(f"infer-gpu: {exc}", file=sys.stderr)
                return 1

            diff = sass.diff_reports(ref_rep, cand_rep)
            if a.json:
                print(json.dumps(diff.to_dict(), indent=2))
            else:
                print(sass.format_diff(diff))
            return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
