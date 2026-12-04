"""Generic adapter for custom OpenAI-compatible or REST/SSE inference servers."""

from __future__ import annotations

import os
from typing import Any, Callable

from ..config import Artifact, EngineSpec, Model
from .base import EngineAdapter, EngineError


def _dig(obj: Any, dotted: str | None) -> Any:
    """Resolve a dot-separated path (e.g. 'usage.input_tokens') inside nested dicts."""
    if not dotted:
        return None
    cur = obj
    for part in dotted.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


class GenericAdapter(EngineAdapter):
    name = "generic"
    default_port = 8000
    requires_artifact = False

    def __init__(self, spec: EngineSpec, model: Model, artifact: Artifact | None):
        super().__init__(spec, model, artifact)
        if spec.health_path is not None:
            self.health_path = spec.health_path
        if spec.metrics_path is not None:
            self.metrics_path = spec.metrics_path
        if spec.model_id is not None:
            self._model_id = spec.model_id

    def serve_argv(self, slots: int, ctx_per_slot: int) -> list[str]:
        if self.spec.argv:
            raw = [*self.spec.argv, *self.spec.extra_args]
        elif self.spec.binary:
            raw = [self.spec.binary, *self.spec.extra_args]
        else:
            raise EngineError("generic engine in launch mode requires 'argv' or 'binary'")
        model_ref = os.path.expanduser(self.artifact.path) if self.artifact else self.model.name
        mapping = {
            "port": str(self.port),
            "slots": str(slots),
            "ctx": str(ctx_per_slot),
            "model": model_ref,
        }
        return [arg.format_map(mapping) for arg in raw]

    def endpoint_path(self, api: str) -> str | None:
        return self.spec.endpoint_path

    def request_extras(self) -> dict[str, Any]:
        # Custom schemas manage their own fields via request_fields / extra_body.
        return {} if self.spec.request_fields else {"ignore_eos": True}

    def body_builder(self) -> Callable[[Any, str], dict] | None:
        rf = self.spec.request_fields
        if not rf:
            return None

        def _build(spec: Any, prompt_text: str) -> dict:
            body: dict[str, Any] = {}
            prompt_key = rf.get("prompt", "prompt")
            if prompt_key:
                body[prompt_key] = prompt_text
            max_key = rf.get("max_tokens", "max_tokens")
            if max_key:
                body[max_key] = spec.max_tokens
            temp_key = rf.get("temperature")
            if temp_key:
                body[temp_key] = spec.temperature
            model_key = rf.get("model")
            if model_key:
                body[model_key] = spec.model
            stream_key = rf.get("stream", "stream")
            if stream_key:
                body[stream_key] = True
            body.update(spec.extras)
            return body

        return _build

    def chunk_parser(self) -> Callable[[dict, str], tuple[str | None, str | None, dict | None]] | None:
        rf = self.spec.response_fields
        if not rf:
            return None

        content_path = rf.get("content", "text")
        reasoning_path = rf.get("reasoning")
        prompt_tok_path = rf.get("prompt_tokens")
        comp_tok_path = rf.get("completion_tokens")

        def _parse(chunk: dict, _api: str) -> tuple[str | None, str | None, dict | None]:
            content = _dig(chunk, content_path)
            reasoning = _dig(chunk, reasoning_path)
            pt = _dig(chunk, prompt_tok_path)
            ct = _dig(chunk, comp_tok_path)
            usage = None
            if pt is not None or ct is not None:
                usage = {"prompt_tokens": pt, "completion_tokens": ct}
            return (
                str(content) if content else None,
                str(reasoning) if reasoning else None,
                usage,
            )

        return _parse
