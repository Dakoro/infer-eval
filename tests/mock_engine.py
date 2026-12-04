"""A fake inference server that imitates llama-server, vLLM or SGLang closely enough
to exercise infer-eval end to end: health, models, (de)tokenize, streamed
completions honouring max_tokens / ignore_eos, per-response timings (llama.cpp)
and Prometheus metrics with each engine's names.

Usage: python mock_engine.py --flavor llamacpp|vllm|sglang --port 8080 [--prefill-tps 20000] [--itl-ms 2]
Also accepts and ignores real engine flags, so it can stand in for the binaries.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOCK = threading.Lock()
VOCAB: dict[str, int] = {}
INV: list[str] = []
STATS = {"prompt_tokens": 0, "gen_tokens": 0, "prompt_s": 0.0, "gen_s": 0.0, "requests": 0,
         "queue_s": 0.0, "ttft_s": 0.0, "decode_s": 0.0, "itl_s": 0.0, "itl_n": 0}


def encode(text: str) -> list[int]:
    out = []
    with LOCK:
        for w in text.split():
            if w not in VOCAB:
                VOCAB[w] = len(INV)
                INV.append(w)
            out.append(VOCAB[w])
    return out


def decode(ids: list[int]) -> str:
    return " ".join(INV[i] for i in ids)


def make_handler(flavor: str, model_id: str, prefill_tps: float, itl_ms: float,
                 reasoning_tokens: int = 0, itl_spike_ms: float = 0.0, itl_spike_at: int = 2):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _text(self, text):
            body = text.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                return self._json({"status": "ok"})
            if self.path.startswith("/v1/models"):
                return self._json({"object": "list", "data": [{"id": model_id, "object": "model"}]})
            if self.path == "/version" and flavor == "vllm":
                return self._json({"version": "0.0.mock"})
            if self.path == "/metrics":
                return self._text(metrics(flavor, model_id))
            self._json({"error": "not found"}, 404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if self.path == "/tokenize" and flavor in ("llamacpp", "vllm"):
                text = body.get("content") if flavor == "llamacpp" else body.get("prompt")
                return self._json({"tokens": encode(text or "")})
            if self.path == "/detokenize" and flavor in ("llamacpp", "vllm"):
                text = decode(body.get("tokens", []))
                return self._json({"content": text} if flavor == "llamacpp" else {"prompt": text})
            if self.path in ("/v1/completions", "/v1/chat/completions"):
                return self._complete(body, chat=self.path.endswith("chat/completions"))
            self._json({"error": "not found"}, 404)

        def _complete(self, body, chat):
            t_arrive = time.perf_counter()
            text = body["messages"][-1]["content"] if chat else body["prompt"]
            n_prompt = len(text.split())
            n_out = int(body.get("max_tokens") or 16)
            if not body.get("ignore_eos") and n_out > 8:
                n_out = 8  # pretend the model stops early when EOS is allowed
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            t_prefill = n_prompt / prefill_tps
            time.sleep(t_prefill)
            t_first = time.perf_counter()
            r_toks = int(body.get("mock_reasoning_tokens", reasoning_tokens)) if chat else 0
            spike_ms = float(body.get("mock_itl_spike_ms", itl_spike_ms))
            spike_at = int(body.get("mock_itl_spike_at", itl_spike_at))
            for i in range(n_out):
                if i:
                    delay_ms = itl_ms + (spike_ms if spike_ms > 0 and i == spike_at else 0.0)
                    time.sleep(delay_ms / 1000)
                if chat:
                    field = "reasoning_content" if i < r_toks else "content"
                    piece = {"delta": {field: "think " if field == "reasoning_content" else "tok "}}
                else:
                    piece = {"text": "tok "}
                chunk = {"id": "x", "object": "chunk", "choices": [{"index": 0, **piece, "finish_reason": None}]}
                try:
                    self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return
            t_end = time.perf_counter()
            final = {"id": "x", "object": "chunk", "choices": [],
                     "usage": {"prompt_tokens": n_prompt, "completion_tokens": n_out,
                               "total_tokens": n_prompt + n_out}}
            if flavor == "llamacpp":
                final["timings"] = {"prompt_n": n_prompt, "prompt_ms": t_prefill * 1000, "cache_n": 0,
                                    "predicted_n": n_out, "predicted_ms": (t_end - t_first) * 1000 + itl_ms}
            try:
                self.wfile.write(b"data: " + json.dumps(final).encode() + b"\n\ndata: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return
            self.close_connection = True
            with LOCK:
                STATS["prompt_tokens"] += n_prompt
                STATS["gen_tokens"] += n_out
                STATS["prompt_s"] += t_prefill
                STATS["gen_s"] += (t_end - t_first) + itl_ms / 1000
                STATS["requests"] += 1
                STATS["queue_s"] += 0.0
                STATS["ttft_s"] += t_first - t_arrive
                STATS["decode_s"] += t_end - t_first
                STATS["itl_s"] += t_end - t_first
                STATS["itl_n"] += max(n_out - 1, 0)

    return H


def metrics(flavor: str, model_id: str) -> str:
    s = dict(STATS)
    lab = f'{{model_name="{model_id}"}}'
    if flavor == "llamacpp":
        return "\n".join([
            "# TYPE llamacpp:prompt_tokens_total counter", f"llamacpp:prompt_tokens_total {s['prompt_tokens']}",
            f"llamacpp:prompt_seconds_total {s['prompt_s']}",
            f"llamacpp:tokens_predicted_total {s['gen_tokens']}",
            f"llamacpp:tokens_predicted_seconds_total {s['gen_s']}", ""])
    if flavor == "vllm":
        lines = [f"vllm:prompt_tokens_total{lab} {s['prompt_tokens']}",
                 f"vllm:generation_tokens_total{lab} {s['gen_tokens']}"]
        for name, v in (("request_prefill_time_seconds", s["prompt_s"]),
                        ("request_decode_time_seconds", s["decode_s"]),
                        ("request_queue_time_seconds", s["queue_s"]),
                        ("time_to_first_token_seconds", s["ttft_s"])):
            lines += [f'vllm:{name}_bucket{{le="+Inf",model_name="{model_id}"}} {s["requests"]}',
                      f"vllm:{name}_sum{lab} {v}", f"vllm:{name}_count{lab} {s['requests']}"]
        return "\n".join(lines) + "\n"
    lines = [f"sglang:prompt_tokens_total{lab} {s['prompt_tokens']}",
             f"sglang:generation_tokens_total{lab} {s['gen_tokens']}",
             f"sglang:time_to_first_token_seconds_sum{lab} {s['ttft_s']}",
             f"sglang:time_to_first_token_seconds_count{lab} {s['requests']}",
             f"sglang:queue_time_seconds_sum{lab} {s['queue_s']}",
             f"sglang:queue_time_seconds_count{lab} {s['requests']}",
             f"sglang:inter_token_latency_seconds_sum{lab} {s['itl_s']}",
             f"sglang:inter_token_latency_seconds_count{lab} {s['itl_n']}"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flavor", default="llamacpp")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("-m", "--model", "--model-path", dest="model", default="mock-model")
    ap.add_argument("--prefill-tps", type=float, default=20000)
    ap.add_argument("--itl-ms", type=float, default=2.0)
    ap.add_argument("--reasoning-tokens", type=int, default=0)
    ap.add_argument("--itl-spike-ms", type=float, default=0.0)
    ap.add_argument("--itl-spike-at", type=int, default=2)
    a, _unknown = ap.parse_known_args()
    srv = ThreadingHTTPServer(
        ("127.0.0.1", a.port),
        make_handler(a.flavor, a.model, a.prefill_tps, a.itl_ms, a.reasoning_tokens, a.itl_spike_ms, a.itl_spike_at),
    )
    srv.daemon_threads = True
    srv.serve_forever()


if __name__ == "__main__":
    main()
