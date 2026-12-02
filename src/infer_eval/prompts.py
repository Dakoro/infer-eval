"""Prompts with an exact token length, built with the model's own tokenizer.

Each prompt is a different window of a text corpus, so no two prompts share a
prefix and prefix caching cannot flatter prefill. Lengths are counted with the
engine's tokenizer (server endpoint) or a Hugging Face tokenizer, then checked
again against the `usage` field of every response.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Protocol

_WORDS = (
    "the of and to in is that for it as was with be by on not he this are or his from at which "
    "but have an they you were her she there been one all we their has would when if so no will "
    "more can out other into time only new some could these two may first then do any like my now "
    "over such our man me even most made after also did many before must through back years where "
    "much your way well down should because each just those people how too little state good very "
    "make world still own see men work long get here between both life being under never day same "
    "another know while last might us great old year off come since against go came right used take "
    "three system data model memory cache latency token batch kernel engine request server compute"
).split()


def synthetic_corpus(n_words: int = 200_000, seed: int = 0) -> str:
    rng = random.Random(seed)
    words = []
    for i in range(n_words):
        words.append(rng.choice(_WORDS))
        if i % 17 == 16:
            words[-1] += "."
    return " ".join(words)


class Tokenizer(Protocol):
    def encode(self, text: str) -> list[int]: ...
    def decode(self, tokens: list[int]) -> str: ...


class FnTokenizer:
    def __init__(self, encode: Callable[[str], list[int] | None], decode: Callable[[list[int]], str | None]):
        self._e, self._d = encode, decode

    def encode(self, text):
        t = self._e(text)
        if t is None:
            raise RuntimeError("this engine has no tokenize endpoint; set tokenizer: hf:<repo> for the model")
        return t

    def decode(self, tokens):
        s = self._d(tokens)
        if s is None:
            raise RuntimeError("this engine has no detokenize endpoint; set tokenizer: hf:<repo> for the model")
        return s


class HFTokenizer:
    def __init__(self, repo: str):
        try:
            from transformers import AutoTokenizer
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("tokenizer: hf:<repo> needs the 'hf' extra: uv sync --extra hf") from e
        self.tok = AutoTokenizer.from_pretrained(repo)

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, tokens):
        return self.tok.decode(tokens)


@dataclass
class Prompt:
    text: str
    tokens: int


class PromptPool:
    def __init__(self, tokenizer: Tokenizer, corpus: str, seed: int = 42, chunk_chars: int = 200_000):
        self.tok = tokenizer
        self.rng = random.Random(seed)
        # Encode the corpus in chunks: server endpoints dislike multi-megabyte bodies.
        ids: list[int] = []
        for i in range(0, len(corpus), chunk_chars):
            ids.extend(self.tok.encode(corpus[i:i + chunk_chars]))
        self.ids = ids
        self._cache: dict[tuple[int, int], list[Prompt]] = {}

    def get(self, n_tokens: int, count: int) -> list[Prompt]:
        key = (n_tokens, count)
        if key in self._cache:
            return self._cache[key]
        if len(self.ids) < n_tokens + count:
            raise RuntimeError(f"corpus too short: {len(self.ids)} tokens for prompts of {n_tokens}")
        out = []
        headroom = min(max(16, n_tokens // 10), max(0, len(self.ids) - n_tokens - 1))
        for _ in range(count):
            start = self.rng.randrange(0, len(self.ids) - n_tokens - headroom)
            want = n_tokens
            text, n = "", 0
            for _attempt in range(3):  # decode/encode is not always a round trip; correct the length
                text = self.tok.decode(self.ids[start:start + want])
                n = len(self.tok.encode(text))
                if n == n_tokens:
                    break
                want = max(1, want + (n_tokens - n))
            out.append(Prompt(text=text, tokens=n))
        self._cache[key] = out
        return out
