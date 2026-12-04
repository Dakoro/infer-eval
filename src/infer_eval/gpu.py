"""GPU telemetry: infer-gpu's NVML recorder when available, else nvidia-smi at 1 Hz."""

from __future__ import annotations

import csv
import json
import re
import select
import shlex
import shutil
import signal
import uuid
import subprocess
import sys
import time
from pathlib import Path

QUERY = "timestamp,utilization.gpu,memory.used,temperature.gpu,power.draw,clocks.sm,clocks_event_reasons.active"
COUNTERS = {
    "sw_power_cap_s": "SW Power Capping",
    "sw_thermal_s": "SW Thermal Slowdown",
    "hw_thermal_s": "HW Thermal Slowdown",
    "hw_power_brake_s": "HW Power Braking",
}


def available() -> bool:
    return shutil.which("nvidia-smi") is not None


def temperature() -> float | None:
    if not available():
        return None
    out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True)
    try:
        return float(out.stdout.splitlines()[0])
    except (IndexError, ValueError):
        return None


def throttle_counters() -> dict[str, float]:
    """Cumulative seconds per throttling reason since the driver loaded (missing ones are omitted)."""
    if not available():
        return {}
    out = subprocess.run(["nvidia-smi", "-q", "-d", "PERFORMANCE"], capture_output=True, text=True).stdout
    res = {}
    for key, label in COUNTERS.items():
        m = re.search(re.escape(label) + r"\s*:\s*(\d+)\s*us", out)
        if m:
            res[key] = int(m.group(1)) / 1e6
    return res


def wait_cool(target_c: float | None, timeout_s: float, log=print) -> None:
    if target_c is None or not available():
        return
    start = time.monotonic()
    t = temperature()
    while t is not None and t > target_c:
        if time.monotonic() - start > timeout_s:
            log(f"    still {t:.0f} °C after {timeout_s:.0f} s, continuing")
            return
        time.sleep(5)
        t = temperature()
    if t is not None:
        log(f"    GPU at {t:.0f} °C")


class Sampler:
    """GPU samples for the duration of a level.

    Prefers infer-gpu's recorder (NVML at `hz`, in its own process, timestamps on the
    same monotonic clock as the load client) and writes `gpu_trace.csv`. Falls back to
    `nvidia-smi -l 1` into `gpu.csv` when NVML cannot be loaded.
    """

    def __init__(self, path: Path, opts=None, log=print):
        self.path = path  # legacy gpu.csv
        self.trace = path.with_name("gpu_trace.csv")
        self.opts = opts
        self.log = log
        self.proc = None
        self._f = None
        self.mode: str | None = None
        self.remotes: list[_RemoteRecorder] = []
        self.remote_errors: dict[str, str] = {}

    def _start_recorder(self) -> bool:
        o = self.opts
        argv = [sys.executable, "-m", "infer_gpu", "record", "-o", str(self.trace)]
        if o is not None:
            argv += ["--hz", str(o.hz)]
            if o.gpus:
                argv += ["--gpus", ",".join(str(g) for g in o.gpus)]
            if not o.gpm:
                argv.append("--no-gpm")
            if not o.pcie:
                argv.append("--no-pcie")
        meta = self.trace.with_name(self.trace.stem + ".meta.json")
        meta.unlink(missing_ok=True)  # left by an interrupted run: it would signal readiness too early
        self._f = open(self.trace.with_name("gpu_recorder.log"), "w", encoding="utf-8")
        self.proc = subprocess.Popen(argv, stdout=self._f, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if meta.exists():  # written once NVML is up, before the first sample
                return True
            if self.proc.poll() is not None:
                break
            time.sleep(0.05)
        if self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait()
        self.proc = None
        self._f.close()
        self._f = None
        for p in (self.trace, meta):
            p.unlink(missing_ok=True)
        return False

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if _recorder_importable() and self._start_recorder():
            self.mode = "infer-gpu"
        elif available():
            self._f = open(self.path, "w", encoding="utf-8")
            self.proc = subprocess.Popen(
                ["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,nounits", "-l", "1"],
                stdout=self._f, stderr=subprocess.DEVNULL)
            self.mode = "nvidia-smi"
        # Other nodes of the cluster: only alongside a local infer-gpu trace, whose clock they join.
        if self.mode == "infer-gpu" and self.opts is not None:
            for node in getattr(self.opts, "remote", []) or []:
                r = _RemoteRecorder(node, self.trace.parent, self.opts.hz, self.log)
                if r.start():
                    self.remotes.append(r)
                elif r.error:
                    self.remote_errors[node.host] = r.error
        return self

    def __exit__(self, *exc):
        for r in self.remotes:
            r.stop()
            if r.error:
                self.remote_errors[r.node.host] = r.error
        if self.proc:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if self._f:
            self._f.close()

    def summary(self, t0: float | None = None, warmup_s: float = 0.0, duration_s: float | None = None) -> dict:
        """Figures for summary.json, over the measurement window when it is known."""
        if self.mode == "infer-gpu" and self.trace.exists():
            from infer_gpu.analysis import aggregate_gpus, window_stats
            from infer_gpu.trace import load_level
            ts = load_level(self.trace.parent)  # local GPUs plus those fetched from remote nodes
            if not ts.traces:
                return {}
            lo = (t0 or 0.0) + warmup_s
            hi = lo + duration_s if duration_s is not None else float("inf")
            a = aggregate_gpus([window_stats(tr, lo, hi, ts.device(g)) for g, tr in sorted(ts.traces.items())])
            keys = {"power_w_mean": "gpu_power_w_mean", "temp_c_max": "gpu_temp_c_max",
                    "temp_c_end": "gpu_temp_c_end", "util_pct_mean": "gpu_util_pct_mean",
                    "energy_j": "gpu_energy_j", "sm_mhz_mean": "gpu_sm_mhz_mean",
                    "mem_used_mib_max": "gpu_mem_used_mib_max", "thr_sw_power_cap": "gpu_power_capped_share",
                    "gpm_tensor_mean": "gpu_tensor_pct_mean", "gpm_dram_bw_mean": "gpu_dram_bw_pct_mean"}
            out = {new: a[old] for old, new in keys.items() if a.get(old) is not None}
            out["gpu_trace"] = "gpu_trace.csv"
            out["gpu_count"] = len(ts.traces)
            if self.remotes:
                out["gpu_remote_hosts"] = [r.node.host for r in self.remotes if r.fetched]
            if self.remote_errors:
                out["gpu_remote_errors"] = dict(self.remote_errors)
            return out
        if not self.path.exists():
            return {}
        power, temp, util = [], [], []
        with open(self.path, encoding="utf-8") as f:
            for row in csv.reader(f):
                if not row or row[0].startswith("timestamp"):
                    continue
                try:
                    util.append(float(row[1]))
                    temp.append(float(row[3]))
                    power.append(float(row[4]))
                except (IndexError, ValueError):
                    continue
        if not power:
            return {}
        return {
            "gpu_power_w_mean": sum(power) / len(power),
            "gpu_temp_c_max": max(temp),
            "gpu_temp_c_end": temp[-1],
            "gpu_util_pct_mean": sum(util) / len(util),
        }


def _quote_workdir(path: str) -> str:
    """Escape a remote workdir for POSIX sh while preserving leading `~` / `~user` expansion."""
    if not path or path == "~":
        return path or "."
    if path.startswith("~/"):
        return "~/" + shlex.quote(path[2:])
    if path.startswith("~") and "/" in path:
        user, rest = path.split("/", 1)
        if re.fullmatch(r"~[A-Za-z0-9_.-]+", user):
            return f"{user}/{shlex.quote(rest)}"
    return shlex.quote(path)


def _quote_run(run: str) -> str:
    """Safely quote each token of `node.run` for POSIX sh."""
    tokens = shlex.split(run)
    if not tokens:
        raise ValueError("remote node.run must not be empty")
    return shlex.join(tokens)


def _ssh_opts(ssh_args) -> list[str]:
    extra = list(ssh_args or [])
    joined = " ".join(extra)
    opts: list[str] = []
    if "BatchMode=" not in joined:
        opts += ["-o", "BatchMode=yes"]
    if "ConnectTimeout=" not in joined:
        opts += ["-o", "ConnectTimeout=10"]
    return [*opts, *extra]


class _RemoteRecorder:
    """`infer-gpu record` on another node over ssh; its trace is copied back after the level.

    The remote recorder stops when its stdin closes, so ending the ssh session is enough.
    """

    def __init__(self, node, local_dir: Path, hz: float, log):
        self.node, self.local_dir, self.hz, self.log = node, local_dir, hz, log
        self.tag = re.sub(r"[^A-Za-z0-9_.-]+", "-", node.host.split("@")[-1])
        self.rdir = f"/tmp/infer-gpu/{uuid.uuid4().hex[:12]}"
        self.proc = None
        self.fetched = False
        self.error: str | None = None

    def _ssh(self) -> list[str]:
        return ["ssh", *_ssh_opts(self.node.ssh_args), self.node.host]

    def _scp(self) -> list[str]:
        return ["scp", "-q", *_ssh_opts(self.node.ssh_args)]

    def start(self) -> bool:
        n = self.node
        rdir_q = shlex.quote(self.rdir)
        out_q = shlex.quote(f"{self.rdir}/gpu_trace.csv")
        rec = f"{_quote_run(n.run)} record -o {out_q} --hz {self.hz:g} --until-stdin-eof"
        if n.gpus:
            rec += " --gpus " + shlex.quote(",".join(str(g) for g in n.gpus))
        cmd = f"mkdir -p {rdir_q} && cd {_quote_workdir(n.workdir)} && exec {rec}"
        try:
            self.proc = subprocess.Popen(
                [*self._ssh(), cmd],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        except OSError as exc:
            self.error = f"ssh launch failed: {exc}"
            self.log(f"   ! remote GPU recording on {n.host} not started: {self.error}")
            return False

        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:  # wait for READY: the remote sampler is running
            if self.proc.poll() is not None:
                break
            r, _, _ = select.select([self.proc.stdout], [], [], 0.2)
            if r:
                line = self.proc.stdout.readline()
                if not line:  # EOF before READY
                    break
                if "READY" in line:
                    return True

        if self.proc.poll() is not None:
            rc = self.proc.returncode
            stderr = (self.proc.stderr.read() or "").strip()[-300:]
            self.error = f"exit code {rc}: {stderr}" if stderr else f"exit code {rc}"
        else:
            self.error = "timeout waiting for READY"
        self.log(f"   ! remote GPU recording on {n.host} not started: {self.error}")
        self._kill()
        return False

    def _kill(self):
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()

    def stop(self):
        if not self.proc:
            return
        ssh_rc = None
        ssh_err = ""
        try:
            self.proc.stdin.close()
            ssh_rc = self.proc.wait(timeout=20)
            if self.proc.stderr:
                ssh_err = (self.proc.stderr.read() or "").strip()[-300:]
        except (OSError, subprocess.TimeoutExpired):
            self._kill()
            ssh_err = "timeout stopping remote recorder"

        scp = self._scp()
        ok = True
        scp_errs: list[str] = []
        for name, local in (("gpu_trace.csv", f"gpu_trace.{self.tag}.csv"),
                            ("gpu_trace.meta.json", f"gpu_trace.{self.tag}.meta.json")):
            try:
                p = subprocess.run(
                    [*scp, f"{self.node.host}:{self.rdir}/{name}", str(self.local_dir / local)],
                    capture_output=True, text=True, timeout=30,
                )
                if p.returncode != 0:
                    ok = False
                    detail = (p.stderr or p.stdout).strip()[-200:]
                    scp_errs.append(f"{name}: rc={p.returncode}" + (f" ({detail})" if detail else ""))
            except (OSError, subprocess.TimeoutExpired) as exc:
                ok = False
                scp_errs.append(f"{name}: {exc}")

        if ssh_rc != 255:
            subprocess.run([*self._ssh(), f"rm -rf {shlex.quote(self.rdir)}"], capture_output=True, timeout=15)

        self.fetched = ok
        if not ok:
            parts = []
            if ssh_rc not in (None, 0):
                parts.append(f"ssh rc={ssh_rc}" + (f" ({ssh_err})" if ssh_err else ""))
            elif ssh_err:
                parts.append(ssh_err)
            if scp_errs:
                parts.append("scp " + "; ".join(scp_errs))
            self.error = "; ".join(parts) or "scp failed"
            self.log(f"   ! could not copy the GPU trace back from {self.node.host}: {self.error}")


class RemoteMetricsCapture:
    """Nsight GPU Metrics on another node: `infer-gpu counters` over ssh, timed on the wall clock.

    The remote side waits until the requested Unix time, samples for `length_s`, summarises the
    capture itself (nsys export runs there) and the summary is copied back. Its first sample is
    dated by the nsys session start (UTC), then placed on the local clock like remote NVML traces:
    the nodes must be NTP-synchronised.
    """

    def __init__(self, node, d: Path, t0: float, start_s: float, length_s: float, inside: bool, hz: int,
                 metric_set: str | None, log, fetch_report: bool = True):
        self.node, self.d, self.t0, self.log = node, d, t0, log
        self.tag = re.sub(r"[^A-Za-z0-9_.-]+", "-", node.host.split("@")[-1])
        self.rdir = f"/tmp/infer-gpu/{uuid.uuid4().hex[:12]}"
        self.fetch_report = fetch_report
        # perf_counter -> wall clock on this machine, measured now.
        self.wall_minus_perf = time.time() - time.perf_counter()
        self.info: dict = {"host": node.host, "file": f"gpu_metrics.{self.tag}.nsys-rep",
                           "planned_start_s": start_s, "planned_length_s": length_s, "planned_inside": inside}
        self.window = (start_s, start_s + length_s)
        devices = ",".join(str(g) for g in node.gpus) if node.gpus else "all"
        start_at = t0 + start_s + self.wall_minus_perf
        rdir_q = shlex.quote(self.rdir)
        out_q = shlex.quote(f"{self.rdir}/gpu_metrics")
        sum_q = shlex.quote(f"{self.rdir}/gpu_metrics_summary.json")
        cmd = (
            f"mkdir -p {rdir_q} && cd {_quote_workdir(node.workdir)} && "
            f"exec {_quote_run(node.run)} counters -d {length_s:g} "
            f"-o {out_q} --gpus {shlex.quote(devices)} --hz {hz} --start-at {start_at:.3f} "
            f"--summary {sum_q}"
            + (f" --set {shlex.quote(metric_set)}" if metric_set else "")
        )
        self.timeout = start_s + length_s + 600  # export of a 10 kHz capture takes a while on the node
        self.proc = None
        try:
            self.proc = subprocess.Popen(
                ["ssh", *_ssh_opts(node.ssh_args), node.host, cmd],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
        except OSError as exc:
            self.info["error"] = f"ssh launch failed: {exc}"

    def finish(self):
        out, err = "", ""
        rc = None
        if self.proc is not None:
            try:
                out, err = self.proc.communicate(timeout=max(30.0, self.t0 + self.timeout - time.perf_counter()))
                rc = self.proc.returncode
            except subprocess.TimeoutExpired:
                self.proc.kill()
                out, err = self.proc.communicate()
                rc = self.proc.returncode
                self.info["error"] = "remote capture timed out"

        scp = ["scp", "-q", *_ssh_opts(self.node.ssh_args)]
        summ = self.d / f"gpu_metrics_summary.{self.tag}.json"
        if rc == 255:
            detail = ((err or "") + (out or "")).strip()[-400:]
            self.info.setdefault("error", f"ssh connection to {self.node.host} failed (rc=255): {detail}")
        elif self.proc is not None:
            try:
                p = subprocess.run(
                    [*scp, f"{self.node.host}:{self.rdir}/gpu_metrics_summary.json", str(summ)],
                    capture_output=True, text=True, timeout=30,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                p = None
                self.info.setdefault("error", f"scp summary from {self.node.host} failed: {exc}")

            if p is not None and (p.returncode != 0 or not summ.exists()):
                ssh_detail = ((err or "") + (out or "")).strip()[-300:]
                scp_detail = (p.stderr or p.stdout).strip()[-200:]
                self.info.setdefault(
                    "error",
                    f"no summary from {self.node.host} (ssh rc={rc}, scp rc={p.returncode}): "
                    + (ssh_detail or scp_detail),
                )
            elif summ.exists():
                s = json.loads(summ.read_text(encoding="utf-8"))
                if s.get("start_unix") is not None:
                    self.info["start_s"] = s["start_unix"] - self.wall_minus_perf - self.t0
                    self.info["start_source"] = s.get("start_source")
                    self.info["capture_s"] = s.get("duration_s")
                    lo, hi = self.window
                    end = self.info["start_s"] + (s.get("duration_s") or 0)
                    # Inside the measurement window if it began no earlier than planned and ended before
                    # the planned end plus the nsys start-up delay.
                    self.info["overlaps_window"] = bool(
                        self.info["planned_inside"] and self.info["start_s"] >= lo - 0.5 and end <= hi + 5
                    )
                if s.get("error"):
                    self.info["error"] = s["error"]
                if self.fetch_report:
                    p_rep = subprocess.run(
                        [*scp, f"{self.node.host}:{self.rdir}/gpu_metrics.nsys-rep",
                         str(self.d / self.info["file"])],
                        capture_output=True, text=True, timeout=60,
                    )
                    if p_rep.returncode != 0:
                        self.info["fetch_error"] = (
                            f"scp nsys-rep failed (rc={p_rep.returncode}): {(p_rep.stderr or '').strip()[-200:]}"
                        )
            subprocess.run(
                ["ssh", *_ssh_opts(self.node.ssh_args), self.node.host, f"rm -rf {shlex.quote(self.rdir)}"],
                capture_output=True, timeout=15,
            )

        (self.d / f"gpu_metrics.{self.tag}.json").write_text(json.dumps(self.info, indent=2), encoding="utf-8")
        if self.info.get("error"):
            self.log(f"   ! GPU metrics on {self.node.host}: {self.info['error'].strip()[:200]}")


def _recorder_importable() -> bool:
    try:
        import importlib.util
        return importlib.util.find_spec("infer_gpu") is not None and importlib.util.find_spec("pynvml") is not None
    except Exception:  # noqa: BLE001
        return False
