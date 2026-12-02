"""SGLang adapter (`python -m sglang.launch_server`)."""

from __future__ import annotations

from .. import prom
from .base import EngineAdapter

M = "sglang:"


class SglangAdapter(EngineAdapter):
    name = "sglang"
    default_port = 30000

    def serve_argv(self, slots, ctx_per_slot):
        assert self.artifact is not None
        return [
            self.spec.binary or "python3", "-m", "sglang.launch_server",
            "--model-path", self.artifact.path,
            "--host", "127.0.0.1", "--port", str(self.port),
            "--context-length", str(ctx_per_slot),
            "--max-running-requests", str(slots),
            "--enable-metrics",
            # The radix cache reuses shared prefixes and would flatter prefill.
            "--disable-radix-cache",
            *self.artifact.extra_args,
            *self.spec.extra_args,
        ]

    def request_extras(self):
        return {"ignore_eos": True}

    def expected_metrics(self):
        return [M + "time_to_first_token_seconds_sum", M + "inter_token_latency_seconds_sum",
                M + "queue_time_seconds_sum", M + "prompt_tokens_total", M + "generation_tokens_total"]

    def server_summary(self, before, after):
        ttft = prom.hist_mean(before, after, M + "time_to_first_token_seconds")
        queue = prom.hist_mean(before, after, M + "queue_time_seconds")
        itl = prom.hist_mean(before, after, M + "inter_token_latency_seconds")
        pt = prom.delta(before, after, M + "prompt_tokens_total")
        n = prom.delta(before, after, M + "time_to_first_token_seconds_count")
        # SGLang has no dedicated prefill histogram: TTFT minus queue time approximates it.
        prefill = (ttft - queue) if (ttft is not None and queue is not None) else None
        if prefill is not None and prefill < 0:
            prefill = None
        return {
            "srv_queue_ms": None if queue is None else queue * 1000,
            "srv_ttft_ms": None if ttft is None else ttft * 1000,
            "srv_prefill_ms": None if prefill is None else prefill * 1000,
            "srv_prefill_tok_s": prom.ratio(pt, prefill * n) if (prefill is not None and prefill > 0 and n) else None,
            "srv_decode_tok_s_per_seq": (1 / itl) if itl else None,
            "srv_prompt_tokens": pt,
            "srv_generated_tokens": prom.delta(before, after, M + "generation_tokens_total"),
        }
