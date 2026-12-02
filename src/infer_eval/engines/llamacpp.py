"""llama.cpp (llama-server) adapter."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import httpx

from .. import prom
from .base import EngineAdapter, EngineError

M = "llamacpp:"


class LlamaCppAdapter(EngineAdapter):
    name = "llamacpp"
    default_port = 8080

    def _bin(self, tool: str) -> str:
        b = (self.artifact and self.artifact.binary) or self.spec.binary
        if b:
            b = os.path.expanduser(b)
            # A directory of binaries (build/bin), whether or not it exists on this machine.
            if os.path.isdir(b) or not os.path.basename(b).startswith("llama-"):
                return os.path.join(b, tool)
            if tool != "llama-server":  # binary points at llama-server: siblings live next to it
                return os.path.join(os.path.dirname(b), tool)
            return b
        return shutil.which(tool) or tool

    def serve_argv(self, slots: int, ctx_per_slot: int) -> list[str]:
        assert self.artifact is not None
        return [
            self._bin("llama-server"),
            "-m", os.path.expanduser(self.artifact.path),
            "--host", "127.0.0.1", "--port", str(self.port),
            "-ngl", "999",
            "--parallel", str(slots),
            "-c", str(slots * ctx_per_slot),
            "--metrics",
            *self.artifact.extra_args,
            *self.spec.extra_args,
        ]

    def request_extras(self):
        return {"ignore_eos": True, "cache_prompt": False}

    def parse_timings(self, chunk):
        t = chunk.get("timings")
        if not isinstance(t, dict):
            return None
        keys = ("prompt_n", "prompt_ms", "predicted_n", "predicted_ms", "cache_n")
        return {k: t[k] for k in keys if k in t}

    def tokenize(self, text):
        r = httpx.post(self.base_url + "/tokenize", json={"content": text, "add_special": False}, timeout=120)
        r.raise_for_status()
        return r.json()["tokens"]

    def detokenize(self, tokens):
        r = httpx.post(self.base_url + "/detokenize", json={"tokens": tokens}, timeout=120)
        r.raise_for_status()
        return r.json()["content"]

    def expected_metrics(self):
        return [M + "prompt_tokens_total", M + "prompt_seconds_total",
                M + "tokens_predicted_total", M + "tokens_predicted_seconds_total"]

    def server_summary(self, before, after):
        pt = prom.delta(before, after, M + "prompt_tokens_total")
        ps = prom.delta(before, after, M + "prompt_seconds_total")
        gt = prom.delta(before, after, M + "tokens_predicted_total")
        gs = prom.delta(before, after, M + "tokens_predicted_seconds_total")
        return {
            # Prompt processing speed as the server measured it, summed over slots.
            "srv_prefill_tok_s": prom.ratio(pt, ps),
            # Generation time is accumulated per slot, so this is the average speed of one sequence.
            "srv_decode_tok_s_per_seq": prom.ratio(gt, gs),
            "srv_prompt_tokens": pt,
            "srv_generated_tokens": gt,
        }

    def native_bench(self, prompt_tokens, output_tokens, batches, log_path: Path):
        assert self.artifact is not None
        exe = self._bin("llama-batched-bench")
        if shutil.which(exe) is None and not os.path.exists(exe):
            raise EngineError(f"llama-batched-bench not found ({exe}); build it with "
                              "cmake --build <build-dir> --target llama-batched-bench")
        ctx = max(batches) * (prompt_tokens + output_tokens) + 256
        argv = [exe, "-m", os.path.expanduser(self.artifact.path), "-ngl", "999", "-c", str(ctx),
                "-npp", str(prompt_tokens), "-ntg", str(output_tokens),
                "-npl", ",".join(str(b) for b in batches), *self.artifact.extra_args]
        log_path.parent.mkdir(parents=True, exist_ok=True)
        out = subprocess.run(argv, capture_output=True, text=True)
        log_path.write_text("$ " + " ".join(argv) + "\n" + out.stdout + out.stderr, encoding="utf-8")
        if out.returncode != 0:
            raise EngineError(f"llama-batched-bench failed (code {out.returncode}), see {log_path}")
        return parse_batched_bench(out.stdout)


_ROW = re.compile(r"^\|\s*\d")


def parse_batched_bench(text: str) -> list[dict]:
    """Parse the markdown table printed by llama-batched-bench."""
    header: list[str] | None = None
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if header is None and "PP" in cells and "B" in cells:
            header = cells
            continue
        if header and _ROW.match(line):
            d = dict(zip(header, cells))
            try:
                rows.append({
                    "prompt_tokens": int(d["PP"]),
                    "output_tokens": int(d["TG"]),
                    "batch": int(d["B"]),
                    "s_pp_tok_s": float(d["S_PP t/s"]),
                    "s_tg_tok_s": float(d["S_TG t/s"]),
                    "t_pp_s": float(d["T_PP s"]),
                    "t_tg_s": float(d["T_TG s"]),
                })
            except (KeyError, ValueError):
                continue
    if not rows:
        raise EngineError("could not parse llama-batched-bench output")
    return rows
