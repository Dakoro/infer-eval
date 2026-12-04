from __future__ import annotations

from ..config import EngineSpec, Model
from .base import EngineAdapter, EngineError
from .generic import GenericAdapter
from .llamacpp import LlamaCppAdapter
from .sglang import SglangAdapter
from .vllm import VllmAdapter

ADAPTERS: dict[str, type[EngineAdapter]] = {
    "llamacpp": LlamaCppAdapter,
    "vllm": VllmAdapter,
    "sglang": SglangAdapter,
    "generic": GenericAdapter,
}


def make_adapter(spec: EngineSpec, model: Model) -> EngineAdapter:
    return ADAPTERS[spec.name](spec, model, model.artifacts.get(spec.name))


__all__ = ["ADAPTERS", "EngineAdapter", "EngineError", "make_adapter"]
