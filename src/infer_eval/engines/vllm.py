"""vLLM adapter (OpenAI-compatible server, `vllm serve`)."""

from __future__ import annotations

import httpx

from .. import prom
from .base import EngineAdapter

M = "vllm:"


class VllmAdapter(EngineAdapter):
    name = "vllm"
    default_port = 8000

    def serve_argv(self, slots, ctx_per_slot):
        assert self.artifact is not None
        return [
            self.spec.binary or "vllm", "serve", self.artifact.path,
            "--host", "127.0.0.1", "--port", str(self.port),
            "--max-model-len", str(ctx_per_slot),
            "--max-num-seqs", str(slots),
            # Prefix caching is on by default in the V1 engine and would flatter prefill.
            "--no-enable-prefix-caching",
            *self.artifact.extra_args,
            *self.spec.extra_args,
        ]

    def request_extras(self):
        return {"ignore_eos": True}

    def tokenize(self, text):
        r = httpx.post(self.base_url + "/tokenize",
                       json={"model": self.model_id(), "prompt": text, "add_special_tokens": False},
                       timeout=120)
        r.raise_for_status()
        return r.json()["tokens"]

    def detokenize(self, tokens):
        r = httpx.post(self.base_url + "/detokenize",
                       json={"model": self.model_id(), "tokens": tokens}, timeout=120)
        r.raise_for_status()
        return r.json()["prompt"]

    def expected_metrics(self):
        return [M + "request_prefill_time_seconds_sum", M + "request_decode_time_seconds_sum",
                M + "request_queue_time_seconds_sum", M + "time_to_first_token_seconds_sum",
                M + "prompt_tokens_total", M + "generation_tokens_total"]

    def server_summary(self, before, after):
        pt = prom.delta(before, after, M + "prompt_tokens_total")
        gt = prom.delta(before, after, M + "generation_tokens_total")
        n = prom.delta(before, after, M + "request_prefill_time_seconds_count")
        pf = prom.delta(before, after, M + "request_prefill_time_seconds_sum")
        dc = prom.delta(before, after, M + "request_decode_time_seconds_sum")
        # The decode interval runs from the first to the last token, so it covers n_tokens - 1.
        gen_after_first = (gt - n) if (gt is not None and n is not None) else None
        return {
            "srv_queue_ms": _ms(prom.hist_mean(before, after, M + "request_queue_time_seconds")),
            "srv_prefill_ms": _ms(prom.hist_mean(before, after, M + "request_prefill_time_seconds")),
            "srv_decode_ms": _ms(prom.hist_mean(before, after, M + "request_decode_time_seconds")),
            "srv_ttft_ms": _ms(prom.hist_mean(before, after, M + "time_to_first_token_seconds")),
            "srv_prefill_tok_s": prom.ratio(pt, pf),
            "srv_decode_tok_s_per_seq": prom.ratio(gen_after_first, dc),
            "srv_prompt_tokens": pt,
            "srv_generated_tokens": gt,
        }

    def version(self):
        try:
            return httpx.get(self.base_url + "/version", timeout=5).json().get("version")
        except Exception:
            return None


def _ms(s):
    return None if s is None else s * 1000.0
