"""Engine adapter interface.

An adapter is the only place that knows anything engine-specific: how to launch
the server, which request fields it needs, how to read its timings and metrics,
and how to run its native micro-benchmark. Everything else (prompts, load,
collection, analysis) is shared.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

from .. import prom
from ..config import Artifact, EngineSpec, Model


class EngineError(RuntimeError):
    pass


class EngineAdapter:
    name = "base"
    default_port = 8000
    health_path = "/health"
    metrics_path = "/metrics"
    requires_artifact = True

    def __init__(self, spec: EngineSpec, model: Model, artifact: Artifact | None):
        self.spec = spec
        self.model = model
        self.artifact = artifact
        self.proc: subprocess.Popen | None = None
        self.container: str | None = None
        self._log = None
        self._model_id: str | None = None
        # Command prefix (e.g. `nsys launch ...`) and the Nsight session it opens, if any.
        self.wrap: list[str] = []
        self.nsys_session: str | None = None
        port = spec.port or self.default_port
        self.base_url = (spec.url or f"http://127.0.0.1:{port}").rstrip("/")
        self.port = httpx.URL(self.base_url).port or port

    # ------------------------------------------------------------------ launch
    @property
    def launches(self) -> bool:
        return self.spec.mode == "launch"

    def serve_argv(self, slots: int, ctx_per_slot: int) -> list[str]:
        """Command that starts the server (binary first), without Docker."""
        raise NotImplementedError

    def launch_argv(self, slots: int, ctx_per_slot: int) -> list[str]:
        argv = self.serve_argv(slots, ctx_per_slot)
        if not self.spec.image:
            return argv
        self.container = self.container or f"infer-eval-{self.name}-{uuid.uuid4().hex[:8]}"
        hf_cache = os.path.expanduser(os.environ.get("HF_HOME", "~/.cache/huggingface"))
        docker = [
            "docker", "run", "--rm", "--name", self.container,
            "--gpus", "all", "--network", "host", "--ipc", "host",
            "-v", f"{hf_cache}:/root/.cache/huggingface",
        ]
        if self.artifact and os.path.exists(os.path.expanduser(self.artifact.path)):
            d = os.path.dirname(os.path.abspath(os.path.expanduser(self.artifact.path)))
            docker += ["-v", f"{d}:{d}:ro"]
        for k, v in self.spec.env.items():
            docker += ["-e", f"{k}={v}"]
        return docker + ["--entrypoint", argv[0], self.spec.image, *argv[1:]]

    def start(self, slots: int, ctx_per_slot: int, log_path: Path) -> list[str] | None:
        if not self.launches:
            return None
        if self.requires_artifact and self.artifact is None:
            raise EngineError(f"model {self.model.name} has no artifact for {self.name}")
        argv = self.launch_argv(slots, ctx_per_slot)
        if self.wrap and not self.spec.image:
            argv = [*self.wrap, *argv]
        if not self.spec.image and shutil.which(argv[0]) is None and not os.path.exists(argv[0]):
            raise EngineError(f"{self.name}: executable not found: {argv[0]}")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(log_path, "w", encoding="utf-8")
        self._log.write("$ " + shlex.join(argv) + "\n")
        self._log.flush()
        env = {**os.environ, **self.spec.env}
        self.proc = subprocess.Popen(argv, stdout=self._log, stderr=subprocess.STDOUT, env=env)
        return argv

    def stop(self) -> None:
        if self.nsys_session:
            from infer_gpu import kernels
            kernels.shutdown(self.nsys_session)
            self.nsys_session = None
            self.wrap = []
        if self.container:
            subprocess.run(["docker", "stop", "-t", "20", self.container],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.proc = None
        self.container = None
        if self._log:
            self._log.close()
            self._log = None
        self._model_id = None

    def wait_ready(self, timeout: float | None = None) -> None:
        timeout = timeout if timeout is not None else self.spec.startup_timeout_s
        deadline = time.monotonic() + timeout
        last = ""
        while time.monotonic() < deadline:
            if self.proc is not None and self.proc.poll() is not None:
                raise EngineError(f"{self.name} exited with code {self.proc.returncode} during startup")
            try:
                r = httpx.get(self.base_url + self.health_path, timeout=5)
                if r.status_code == 200:
                    if self._model_id is not None:
                        return
                    r2 = httpx.get(self.base_url + "/v1/models", timeout=5)
                    if r2.status_code == 200 and r2.json().get("data"):
                        return
                last = f"health {r.status_code}"
            except httpx.HTTPError as e:
                last = type(e).__name__
            time.sleep(2)
        raise EngineError(f"{self.name} not ready after {timeout:.0f} s ({last})")

    # ----------------------------------------------------------------- requests
    def model_id(self) -> str:
        if self._model_id is None:
            r = httpx.get(self.base_url + "/v1/models", timeout=10)
            r.raise_for_status()
            self._model_id = r.json()["data"][0]["id"]
        return self._model_id

    def request_extras(self) -> dict[str, Any]:
        """Fields added to every request so output length is exact and nothing is cached."""
        return {"ignore_eos": True}

    def parse_timings(self, chunk: dict) -> dict | None:
        """Server-side per-request timings found in a response chunk, if the engine sends any."""
        return None

    def endpoint_path(self, api: str) -> str | None:
        """Override the HTTP path used for inference requests (None = OpenAI default)."""
        return None

    def body_builder(self):
        """Optional callable (spec, prompt_text) -> dict replacing the default OpenAI payload."""
        return None

    def chunk_parser(self):
        """Optional callable (chunk, api) -> (content, reasoning, usage_dict) for custom SSE payloads."""
        return None

    # --------------------------------------------------------------- tokenizer
    def tokenize(self, text: str) -> list[int] | None:
        return None

    def detokenize(self, tokens: list[int]) -> str | None:
        return None

    # ------------------------------------------------------------------ metrics
    def scrape_metrics(self) -> tuple[str | None, dict[str, float] | None]:
        try:
            r = httpx.get(self.base_url + self.metrics_path, timeout=10)
            if r.status_code != 200:
                return None, None
            return r.text, prom.parse(r.text)
        except httpx.HTTPError:
            return None, None

    def server_summary(self, before: dict | None, after: dict | None) -> dict[str, Any]:
        """Normalised server-side figures over one measurement interval."""
        return {}

    def expected_metrics(self) -> list[str]:
        return []

    # ------------------------------------------------------------------- native
    def native_bench(self, prompt_tokens: int, output_tokens: int, batches: list[int],
                     log_path: Path) -> list[dict]:
        raise NotImplementedError(
            f"native micro-benchmark is not implemented for {self.name} in this prototype")

    def version(self) -> str | None:
        return None
