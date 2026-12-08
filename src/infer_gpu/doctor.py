"""Pre-flight diagnostics for GPU telemetry, Nsight permissions, clocks, and remote SSH nodes.

Strictly decoupled from ``infer_eval``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import time
from typing import Any, Literal

Status = Literal["ok", "warn", "fail", "skip"]

DEFAULT_SKEW_WARN_MS = 50.0
DEFAULT_SKEW_FAIL_MS = 200.0
_DEFAULT_PARAMS_PATH = Path("/proc/driver/nvidia/params")
_DEFAULT_PROC_ROOT = Path("/proc")


@dataclass
class CheckResult:
    name: str
    status: Status
    summary: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class DoctorReport:
    checks: list[CheckResult]

    @property
    def exit_code(self) -> int:
        return 1 if any(c.status == "fail" for c in self.checks) else 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.exit_code == 0,
            "checks": [asdict(c) for c in self.checks],
        }

    def format_text(self) -> str:
        tags = {"ok": "OK  ", "warn": "WARN", "fail": "FAIL", "skip": "SKIP"}
        lines: list[str] = []
        for c in self.checks:
            lines.append(f"[{tags[c.status]}] {c.name}: {c.summary}")
            hint = c.details.get("hint")
            if hint:
                lines.append(f"       -> {hint}")
        return "\n".join(lines)


def _quote_remote_path(path: str) -> str:
    """Escape a remote path for POSIX sh while preserving leading ~ or ~user expansion."""
    if not path or path == "~":
        return path or "."
    if path.startswith("~/"):
        return "~/" + shlex.quote(path[2:])
    if path.startswith("~") and "/" in path:
        user, rest = path.split("/", 1)
        if re.fullmatch(r"~[A-Za-z0-9_.-]+", user):
            return f"{user}/{shlex.quote(rest)}"
    return shlex.quote(path)


def _quote_remote_cmd(cmd: str) -> str:
    tokens = shlex.split(cmd)
    if not tokens:
        raise ValueError("remote run command must not be empty")
    return shlex.join(tokens)


def _ssh_opts(ssh_args: list[str] | None = None, timeout_s: int = 5) -> list[str]:
    extra = list(ssh_args or [])
    joined = " ".join(extra)
    opts: list[str] = []
    if "BatchMode=" not in joined:
        opts += ["-o", "BatchMode=yes"]
    if "ConnectTimeout=" not in joined:
        opts += ["-o", f"ConnectTimeout={timeout_s}"]
    return [*opts, *extra]


def check_nvml(probe_s: float = 2.0, hz: float = 50.0) -> list[CheckResult]:
    """Check NVML availability, GPUs, GPM, clocks/persistence, refresh rate and energy/power."""
    results: list[CheckResult] = []
    try:
        import pynvml  # type: ignore[import-untyped]
    except Exception as exc:  # noqa: BLE001
        return [
            CheckResult(
                "nvml",
                "fail",
                f"pynvml import failed: {exc}",
                {"hint": "Install with `uv sync --extra gpu`."},
            )
        ]

    try:
        pynvml.nvmlInit()
    except Exception as exc:  # noqa: BLE001
        return [CheckResult("nvml", "fail", f"nvmlInit failed: {exc}")]

    try:
        driver = pynvml.nvmlSystemGetDriverVersion()
        if isinstance(driver, bytes):
            driver = driver.decode("utf-8", "replace")
        count = int(pynvml.nvmlDeviceGetCount())
        if count == 0:
            return [CheckResult("nvml", "fail", "No NVIDIA GPU detected")]

        gpus_info: list[dict[str, Any]] = []
        handles = []
        for idx in range(count):
            h = pynvml.nvmlDeviceGetHandleByIndex(idx)
            handles.append(h)
            name = pynvml.nvmlDeviceGetName(h)
            if isinstance(name, bytes):
                name = name.decode("utf-8", "replace")
            try:
                mem_gib = round(pynvml.nvmlDeviceGetMemoryInfo(h).total / (1024**3), 1)
            except Exception:  # noqa: BLE001
                mem_gib = None
            gpm_supported: bool | None = None
            if hasattr(pynvml, "nvmlGpmQueryDeviceSupport"):
                try:
                    sup = pynvml.nvmlGpmQueryDeviceSupport(h)
                    gpm_supported = bool(getattr(sup, "isSupportedDevice", sup))
                except Exception:  # noqa: BLE001
                    gpm_supported = False
            gpus_info.append(
                {"index": idx, "name": name, "mem_gib": mem_gib, "gpm": gpm_supported}
            )

        def _fmt_gpu(g: dict[str, Any]) -> str:
            mem = f"{g['mem_gib']} GiB" if g["mem_gib"] is not None else "mem n/a"
            gpm = "yes" if g["gpm"] else "no"
            return f"GPU{g['index']}:{g['name']} ({mem}, GPM={gpm})"

        gpm_str = ", ".join(_fmt_gpu(g) for g in gpus_info)
        results.append(
            CheckResult(
                "nvml",
                "ok",
                f"Driver {driver}, {count} GPU(s): {gpm_str}",
                {"driver": driver, "gpus": gpus_info},
            )
        )

        # Clocks & persistence mode
        clk_notes: list[str] = []
        clk_status: Status = "ok"
        clk_details: list[dict[str, Any]] = []
        for idx, h in enumerate(handles):
            pm: bool | None = None
            fn_pm = getattr(pynvml, "nvmlDeviceGetPersistenceMode", None)
            if fn_pm is not None:
                try:
                    pm = bool(fn_pm(h))
                except Exception:  # noqa: BLE001
                    pm = None

            reasons = 0
            for fn_name in (
                "nvmlDeviceGetCurrentClocksEventReasons",
                "nvmlDeviceGetCurrentClocksThrottleReasons",
            ):
                fn = getattr(pynvml, fn_name, None)
                if fn is not None:
                    try:
                        reasons = int(fn(h))
                        break
                    except Exception:  # noqa: BLE001
                        pass

            locked = bool(reasons & 0x2)  # ApplicationsClocksSetting
            thermal = bool(reasons & (0x20 | 0x40))  # SwThermal / HwThermal
            clk_details.append(
                {
                    "index": idx,
                    "persistence_mode": pm,
                    "clocks_locked": locked,
                    "thermal_throttle": thermal,
                    "reasons_mask": hex(reasons),
                }
            )
            state = "locked" if locked else "free"
            pm_s = "PM=on" if pm else ("PM=off" if pm is False else "PM=n/a")
            clk_notes.append(f"GPU{idx} clocks={state} ({pm_s})")
            if pm is False or thermal:
                clk_status = "warn"

        clk_extra: dict[str, Any] = {"gpus": clk_details}
        if any(d["persistence_mode"] is False for d in clk_details):
            clk_extra["hint"] = (
                "Enable persistence mode (`sudo nvidia-smi -pm 1`) to avoid cold-start clock jitter."
            )
        results.append(CheckResult("clocks", clk_status, "; ".join(clk_notes), clk_extra))

        # Refresh rate & energy/power consistency probe on GPU 0
        h0 = handles[0]
        dt = 1.0 / max(hz, 1.0)
        t_start = time.perf_counter()
        samples: list[tuple[float, float, int | None, int | None]] = []
        while True:
            now = time.perf_counter()
            try:
                pwr_w = pynvml.nvmlDeviceGetPowerUsage(h0) / 1000.0
            except Exception:  # noqa: BLE001
                pwr_w = float("nan")
            try:
                en_mj: int | None = int(pynvml.nvmlDeviceGetTotalEnergyConsumption(h0))
            except Exception:  # noqa: BLE001
                en_mj = None
            try:
                util: int | None = int(pynvml.nvmlDeviceGetUtilizationRates(h0).gpu)
            except Exception:  # noqa: BLE001
                util = None
            samples.append((now, pwr_w, en_mj, util))
            if now - t_start >= probe_s:
                break
            time.sleep(dt)

        elapsed = max(samples[-1][0] - samples[0][0], 1e-6)
        changes = sum(
            1
            for a, b in zip(samples, samples[1:])
            if (a[1] != b[1]) or (a[2] != b[2]) or (a[3] != b[3])
        )
        eff_hz = changes / elapsed

        pwr_j = 0.0
        for (t0, p0, _, _), (t1, p1, _, _) in zip(samples, samples[1:]):
            if p0 == p0 and p1 == p1:
                pwr_j += 0.5 * (p0 + p1) * (t1 - t0)

        en_first = next((s[2] for s in samples if s[2] is not None), None)
        en_last = next((s[2] for s in reversed(samples) if s[2] is not None), None)
        en_j = (en_last - en_first) / 1000.0 if (en_first is not None and en_last is not None) else None

        probe_status: Status = "ok"
        ratio: float | None = None
        if en_j is not None and pwr_j > 0.5:
            ratio = en_j / pwr_j
            if ratio < 0.7 or ratio > 1.3:
                probe_status = "warn"
        elif en_j is None:
            probe_status = "warn"

        en_msg = (
            f"energy={en_j:.2f} J vs ∫P={pwr_j:.2f} J (ratio={ratio:.2f}x)"
            if (en_j is not None and ratio is not None)
            else f"∫P={pwr_j:.2f} J (energy counter unavailable or idle)"
        )
        probe_details: dict[str, Any] = {
            "elapsed_s": round(elapsed, 3),
            "samples": len(samples),
            "effective_hz": round(eff_hz, 2),
            "power_integral_j": round(pwr_j, 3),
            "energy_counter_j": round(en_j, 3) if en_j is not None else None,
            "energy_power_ratio": round(ratio, 3) if ratio is not None else None,
        }
        if ratio is not None and (ratio < 0.7 or ratio > 1.3):
            probe_details["hint"] = (
                "NVML energy counter diverges from power integral; infer-gpu will fall back to ∫P dt."
            )
        results.append(
            CheckResult(
                "nvml_probe",
                probe_status,
                f"effective refresh ~{eff_hz:.1f} Hz over {elapsed:.2f}s; {en_msg}",
                probe_details,
            )
        )
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:  # noqa: BLE001
            pass

    return results


def check_nsight_and_perms(
    params_path: Path | None = None,
    euid: int | None = None,
) -> list[CheckResult]:
    """Check nsys/ncu presence and NVreg_RestrictProfilingToAdminUsers permission."""
    results: list[CheckResult] = []
    params = params_path if params_path is not None else _DEFAULT_PARAMS_PATH
    euid = os.geteuid() if euid is None and hasattr(os, "geteuid") else (euid or 0)

    for tool in ("nsys", "ncu"):
        path = shutil.which(tool)
        if not path:
            results.append(CheckResult(tool, "warn", f"`{tool}` not found in PATH"))
            continue
        try:
            cp = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=5)
            out = (cp.stdout or cp.stderr).strip()
            ver = out.splitlines()[0] if out else "unknown"
            st: Status = "ok" if cp.returncode == 0 else "warn"
            results.append(
                CheckResult(tool, st, f"{ver} ({path})", {"path": path, "version": ver, "rc": cp.returncode})
            )
        except Exception as exc:  # noqa: BLE001
            results.append(CheckResult(tool, "warn", f"`{tool}` failed --version: {exc}", {"path": path}))

    if params.exists():
        text = params.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"RmProfilingAdminOnly:\s*(\d+)", text)
        restricted = (m.group(1) != "0") if m else None
        if restricted and euid != 0:
            results.append(
                CheckResult(
                    "nsight_perms",
                    "fail",
                    "RmProfilingAdminOnly=1 and current user is not root (ERR_NVGPUCTRPERM)",
                    {
                        "RmProfilingAdminOnly": 1,
                        "euid": euid,
                        "hint": (
                            "Add `options nvidia NVreg_RestrictProfilingToAdminUsers=0` to "
                            "/etc/modprobe.d/nvidia-profiling.conf and reload driver / reboot."
                        ),
                    },
                )
            )
        else:
            val = 0 if restricted is False else 1
            results.append(
                CheckResult(
                    "nsight_perms",
                    "ok",
                    f"RmProfilingAdminOnly={val}, euid={euid}",
                    {"RmProfilingAdminOnly": val, "euid": euid},
                )
            )
    else:
        results.append(
            CheckResult(
                "nsight_perms",
                "skip",
                f"{params} not present (cannot inspect NVreg_RestrictProfilingToAdminUsers)",
            )
        )

    return results


def check_conflicting_profilers(proc_root: Path | None = None) -> CheckResult:
    """Detect dcgm-exporter / nv-hostengine processes that block Nsight GPU metrics."""
    root = proc_root if proc_root is not None else _DEFAULT_PROC_ROOT
    targets = ("dcgm-exporter", "nv-hostengine", "dcgmi")
    found: list[str] = []
    if root.exists():
        for entry in root.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                comm = (entry / "comm").read_text(encoding="utf-8", errors="replace").strip()
                cmdline = (entry / "cmdline").read_text(encoding="utf-8", errors="replace").replace("\x00", " ")
            except OSError:
                continue
            for t in targets:
                if t in comm or t in cmdline:
                    found.append(f"{t} (pid {entry.name})")
                    break
    if found:
        return CheckResult(
            "profiler_conflicts",
            "warn",
            f"Conflicting profiler(s) running: {', '.join(found)}",
            {
                "processes": found,
                "hint": "Stop dcgm-exporter / DCGM during `nsys` / `ncu` captures to avoid 'Already under profiling'.",
            },
        )
    return CheckResult("profiler_conflicts", "ok", "No dcgm-exporter / nv-hostengine process detected")


def _parse_chrony_offset_ms(text: str) -> float | None:
    """Parse `System time : 0.000123456 seconds fast/slow of NTP time` -> signed ms."""
    m = re.search(r"System time\s*:\s*([0-9.]+)\s+seconds\s+(fast|slow)", text)
    if not m:
        return None
    val_ms = float(m.group(1)) * 1000.0
    return val_ms if m.group(2) == "fast" else -val_ms


def _parse_timesync_offset_ms(text: str) -> float | None:
    """Parse `Offset: +1.234ms` / `-450us` / `+0.120s` from `timedatectl timesync-status`."""
    m = re.search(r"Offset\s*:\s*([+-]?[0-9.]+)\s*(us|ms|s)\b", text)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2)
    if unit == "us":
        return val / 1000.0
    if unit == "s":
        return val * 1000.0
    return val


def check_remote_node(
    host: str,
    *,
    workdir: str = ".",
    run_cmd: str = "uv run infer-gpu",
    ssh_args: list[str] | None = None,
    skew_warn_ms: float = DEFAULT_SKEW_WARN_MS,
    skew_fail_ms: float = DEFAULT_SKEW_FAIL_MS,
) -> list[CheckResult]:
    """Verify SSH BatchMode connectivity, remote infer-gpu/nsys, and clock skew."""
    results: list[CheckResult] = []
    base_ssh = ["ssh", *_ssh_opts(ssh_args, timeout_s=5), host]

    remote_script = (
        f"cd {_quote_remote_path(workdir)} 2>/dev/null || echo '__NO_WORKDIR__'; "
        f"({_quote_remote_cmd(run_cmd)} --help >/dev/null 2>&1 && echo '__INFER_GPU__ ok' || echo '__INFER_GPU__ missing'); "
        "(command -v nsys >/dev/null 2>&1 && echo \"__NSYS__ $(nsys --version 2>&1 | head -n 1)\" || echo '__NSYS__ missing'); "
        "(command -v chronyc >/dev/null 2>&1 && chronyc tracking 2>/dev/null | sed 's/^/__CHRONY__ /' || true); "
        "(command -v timedatectl >/dev/null 2>&1 && timedatectl timesync-status 2>/dev/null | sed 's/^/__TIMESYNC__ /' || true)"
    )

    t0 = time.time()
    try:
        cp = subprocess.run([*base_ssh, remote_script], capture_output=True, text=True, timeout=15)
    except Exception as exc:  # noqa: BLE001
        return [CheckResult(f"remote:{host}", "fail", f"SSH invocation failed: {exc}")]
    probe_ms = (time.time() - t0) * 1000.0

    if cp.returncode != 0:
        lines = (cp.stderr or cp.stdout).strip().splitlines()
        err = lines[-1] if lines else "unknown error"
        return [
            CheckResult(
                f"remote:{host}",
                "fail",
                f"SSH failed (rc={cp.returncode}): {err}",
                {"hint": "Ensure passwordless SSH key auth works (`ssh -o BatchMode=yes <host> true`)."},
            )
        ]

    out = cp.stdout
    infer_gpu_ok = False
    nsys_line = "missing"
    chrony_lines: list[str] = []
    timesync_lines: list[str] = []
    no_workdir = "__NO_WORKDIR__" in out

    for line in out.splitlines():
        if line.startswith("__INFER_GPU__ "):
            infer_gpu_ok = line.split()[1] == "ok"
        elif line.startswith("__NSYS__ "):
            nsys_line = line[len("__NSYS__ ") :].strip()
        elif line.startswith("__CHRONY__ "):
            chrony_lines.append(line[len("__CHRONY__ ") :])
        elif line.startswith("__TIMESYNC__ "):
            timesync_lines.append(line[len("__TIMESYNC__ ") :])

    conn_status: Status = "warn" if (no_workdir or not infer_gpu_ok) else "ok"
    ssh_details: dict[str, Any] = {
        "probe_ms": round(probe_ms, 2),
        "workdir_exists": not no_workdir,
        "infer_gpu": infer_gpu_ok,
        "nsys": nsys_line,
    }
    if not infer_gpu_ok:
        ssh_details["hint"] = (
            "Pass --remote-workdir ~/projects/infer-eval (or --campaign <yaml>) and ensure `run` is in "
            "non-interactive SSH PATH (e.g. `.venv/bin/infer-gpu`)."
        )
    results.append(
        CheckResult(
            f"remote:{host}:ssh",
            conn_status,
            f"connected ({probe_ms:.0f} ms), workdir={'MISSING' if no_workdir else workdir}, "
            f"infer-gpu={'ok' if infer_gpu_ok else 'missing'}, nsys={nsys_line}",
            ssh_details,
        )
    )

    chrony_ms = _parse_chrony_offset_ms("\n".join(chrony_lines)) if chrony_lines else None
    timesync_ms = _parse_timesync_offset_ms("\n".join(timesync_lines)) if timesync_lines else None
    ssh_skew_ms: float | None = None
    rtt_ms = probe_ms

    if chrony_ms is not None:
        measured_ms, src = chrony_ms, "chronyc"
    elif timesync_ms is not None:
        measured_ms, src = timesync_ms, "systemd-timesyncd"
    else:
        # Lightweight timestamp-only probe so uv/nsys execution time never biases the midpoint
        ts_cmd = "date +%s.%N 2>/dev/null || python3 -c 'import time; print(f"{time.time():.6f}")'"
        ts_t0 = time.time()
        ts_cp = subprocess.run([*base_ssh, ts_cmd], capture_output=True, text=True, timeout=10)
        ts_t1 = time.time()
        rtt_ms = (ts_t1 - ts_t0) * 1000.0
        remote_ts = None
        if ts_cp.returncode == 0 and ts_cp.stdout.strip():
            try:
                remote_ts = float(ts_cp.stdout.strip().splitlines()[-1])
            except ValueError:
                remote_ts = None
        ssh_skew_ms = (remote_ts - 0.5 * (ts_t0 + ts_t1)) * 1000.0 if remote_ts is not None else None
        measured_ms = ssh_skew_ms
        src = f"ssh-rtt±{rtt_ms / 2:.1f}ms"

    if measured_ms is None:
        results.append(CheckResult(f"remote:{host}:clock", "warn", "Could not measure remote clock skew"))
    else:
        abs_ms = abs(measured_ms)
        if abs_ms > skew_fail_ms:
            st: Status = "fail"
        elif abs_ms > skew_warn_ms:
            st = "warn"
        else:
            st = "ok"
        clk_details: dict[str, Any] = {
            "offset_ms": round(measured_ms, 2),
            "source": src,
            "ssh_skew_ms": round(ssh_skew_ms, 2) if ssh_skew_ms is not None else None,
            "chrony_ms": round(chrony_ms, 2) if chrony_ms is not None else None,
            "timesync_ms": round(timesync_ms, 2) if timesync_ms is not None else None,
        }
        if st != "ok":
            clk_details["hint"] = (
                "Synchronize NTP (`chronyc makestep`) on both nodes for multi-node trace alignment."
            )
        results.append(
            CheckResult(
                f"remote:{host}:clock",
                st,
                f"clock offset {measured_ms:+.1f} ms ({src}, threshold {skew_warn_ms:.0f} ms)",
                clk_details,
            )
        )

    return results


def load_remotes_from_campaign(campaign_yaml: Path) -> list[dict[str, Any]]:
    """Read `gpu.remote` entries from a campaign YAML without importing infer_eval."""
    import yaml  # type: ignore[import-untyped]

    raw = yaml.safe_load(campaign_yaml.read_text(encoding="utf-8")) or {}
    remotes = (raw.get("gpu") or {}).get("remote") or []
    out: list[dict[str, Any]] = []
    for entry in remotes:
        if isinstance(entry, str):
            out.append({"host": entry})
        elif isinstance(entry, dict) and entry.get("host"):
            out.append(entry)
    return out


def run_doctor(
    *,
    remotes: list[dict[str, Any]] | None = None,
    probe_s: float = 2.0,
    skew_warn_ms: float = DEFAULT_SKEW_WARN_MS,
    params_path: Path | None = None,
    proc_root: Path | None = None,
) -> DoctorReport:
    checks: list[CheckResult] = []
    checks.extend(check_nvml(probe_s=probe_s))
    checks.extend(check_nsight_and_perms(params_path=params_path))
    checks.append(check_conflicting_profilers(proc_root=proc_root))
    for r in remotes or []:
        checks.extend(
            check_remote_node(
                r["host"],
                workdir=r.get("workdir", "."),
                run_cmd=r.get("run", "uv run infer-gpu"),
                ssh_args=list(r.get("ssh_args") or []),
                skew_warn_ms=skew_warn_ms,
            )
        )
    return DoctorReport(checks=checks)
