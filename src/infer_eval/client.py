"""Streaming load client for OpenAI-compatible servers.

Closed loop: N virtual users, each sends a request, reads the whole streamed
answer, then sends the next.
Open loop: requests arrive on a Poisson schedule drawn from ONE generator
(several generators sharing a seed distort the rate: see GuideLLM 0.8), and are
sent whether or not earlier ones have finished.

Every request is recorded with its timestamps relative to the start of the level.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import httpx


@dataclass
class Record:
    id: int
    t_send: float
    t_first: float | None = None
    t_first_output: float | None = None
    t_last: float | None = None
    t_end: float | None = None
    gaps_ms: list[float] = field(default_factory=list)
    chunks: int = 0
    reasoning_chunks: int = 0
    output_chunks: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    target_prompt_tokens: int | None = None
    target_output_tokens: int | None = None
    server: dict | None = None
    status: str = "pending"  # ok | error | incomplete
    error: str | None = None

    def to_json(self) -> str:
        d = asdict(self)
        for k in ("t_send", "t_first", "t_first_output", "t_last", "t_end"):
            if d[k] is not None:
                d[k] = round(d[k], 5)
        d["gaps_ms"] = [round(g, 3) for g in self.gaps_ms]
        return json.dumps(d)


@dataclass
class LoadSpec:
    base_url: str
    model: str
    api: str  # completions | chat
    prompts: list  # list[Prompt]
    max_tokens: int
    temperature: float
    extras: dict[str, Any]
    warmup_s: float
    duration_s: float
    drain_s: float
    request_timeout_s: float
    parse_timings: Callable[[dict], dict | None]
    endpoint_path: str | None = None
    build_body: Callable[[LoadSpec, str], dict] | None = None
    parse_chunk: Callable[[dict, str], tuple[str | None, str | None, dict | None]] | None = None


def _body(spec: LoadSpec, prompt_text: str) -> dict:
    body: dict[str, Any] = {
        "model": spec.model,
        "max_tokens": spec.max_tokens,
        "temperature": spec.temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if spec.api == "chat":
        body["messages"] = [{"role": "user", "content": prompt_text}]
    else:
        body["prompt"] = prompt_text
    body.update(spec.extras)
    return body


async def _one(client: httpx.AsyncClient, spec: LoadSpec, rec: Record, prompt, t0: float) -> Record:
    path = spec.endpoint_path or ("/v1/chat/completions" if spec.api == "chat" else "/v1/completions")
    payload = spec.build_body(spec, prompt.text) if spec.build_body else _body(spec, prompt.text)
    rec.target_prompt_tokens = prompt.tokens
    rec.target_output_tokens = spec.max_tokens
    last = None
    try:
        async with client.stream("POST", spec.base_url + path, json=payload) as r:
            if r.status_code != 200:
                rec.status, rec.error = "error", f"http {r.status_code}: {(await r.aread())[:200]!r}"
                return rec
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data:
                    continue
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                now = time.perf_counter() - t0
                if spec.parse_chunk is not None:
                    content, reasoning, usage = spec.parse_chunk(chunk, spec.api)
                else:
                    content, reasoning = None, None
                    choices = chunk.get("choices") or []
                    if choices:
                        c = choices[0]
                        if spec.api != "chat":
                            content = c.get("text")
                        else:
                            delta = c.get("delta") or {}
                            content = delta.get("content")
                            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                    usage = chunk.get("usage")
                if content or reasoning:
                    if rec.t_first is None:
                        rec.t_first = now
                    else:
                        rec.gaps_ms.append((now - last) * 1000)
                    if content and rec.t_first_output is None:
                        rec.t_first_output = now
                    if reasoning:
                        rec.reasoning_chunks += 1
                    if content:
                        rec.output_chunks += 1
                    last = now
                    rec.chunks += 1
                if usage:
                    if usage.get("prompt_tokens") is not None:
                        rec.prompt_tokens = usage.get("prompt_tokens")
                    if usage.get("completion_tokens") is not None:
                        rec.completion_tokens = usage.get("completion_tokens")
                t = spec.parse_timings(chunk)
                if t:
                    rec.server = t
        rec.t_last = last
        rec.status = "ok" if rec.t_first is not None else "error"
        if rec.status == "error":
            rec.error = "no content in stream"
    except asyncio.CancelledError:
        rec.status = "incomplete"
        raise
    except Exception as e:  # noqa: BLE001 - any failure is recorded, not raised
        rec.status, rec.error = "error", f"{type(e).__name__}: {e}"
    finally:
        rec.t_end = time.perf_counter() - t0
        if rec.completion_tokens is None and rec.chunks:
            rec.completion_tokens = rec.chunks
    return rec


def _client(spec: LoadSpec, concurrency: int) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=httpx.Timeout(spec.request_timeout_s, connect=10),
        limits=httpx.Limits(max_connections=concurrency + 8, max_keepalive_connections=concurrency + 8),
    )


async def closed_loop(spec: LoadSpec, concurrency: int, t0: float | None = None) -> list[Record]:
    """`t0` (time.perf_counter) is the level start; pass it to align other recordings on it."""
    records: list[Record] = []
    t0 = time.perf_counter() if t0 is None else t0
    stop_at = spec.warmup_s + spec.duration_s
    counter = [0]

    async def user(client):
        while time.perf_counter() - t0 < stop_at:
            i = counter[0]
            counter[0] += 1
            rec = Record(id=i, t_send=time.perf_counter() - t0)
            records.append(rec)
            await _one(client, spec, rec, spec.prompts[i % len(spec.prompts)], t0)

    async with _client(spec, concurrency) as client:
        tasks = [asyncio.create_task(user(client)) for _ in range(concurrency)]
        rem = max(0.0, stop_at - (time.perf_counter() - t0))
        _, still = await asyncio.wait(tasks, timeout=rem + spec.drain_s)
        for t in still:
            t.cancel()
        await asyncio.gather(*still, return_exceptions=True)
    for r in records:
        if r.status == "pending":
            r.status = "incomplete"
    return records


async def open_loop(spec: LoadSpec, rate: float, seed: int, max_in_flight: int = 1024,
                    t0: float | None = None) -> list[Record]:
    rng = random.Random(seed)
    records: list[Record] = []
    tasks: list[asyncio.Task] = []
    t0 = time.perf_counter() if t0 is None else t0
    stop_at = spec.warmup_s + spec.duration_s
    async with _client(spec, max_in_flight) as client:
        t_next, i = rng.expovariate(rate), 0
        while t_next < stop_at:
            delay = t_next - (time.perf_counter() - t0)
            if delay > 0:
                await asyncio.sleep(delay)
            rec = Record(id=i, t_send=time.perf_counter() - t0)
            records.append(rec)
            tasks.append(asyncio.create_task(_one(client, spec, rec, spec.prompts[i % len(spec.prompts)], t0)))
            i += 1
            t_next += rng.expovariate(rate)
        # Let in-flight requests finish, up to drain_s; the rest are recorded as incomplete.
        pending = [t for t in tasks if not t.done()]
        if pending:
            _, still = await asyncio.wait(pending, timeout=spec.drain_s)
            for t in still:
                t.cancel()
            await asyncio.gather(*still, return_exceptions=True)
    for r in records:
        if r.status == "pending":
            r.status = "incomplete"
    return records
