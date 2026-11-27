"""Pluggable embedding providers."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

from bank_agent.config import Settings


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashEmbedder:
    """Deterministic, offline feature-hashing embedder. Used in tests and CI; not for production."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                h = int(hashlib.md5(token.encode()).hexdigest(), 16)
                vec[h % self.dim] += 1.0 if (h >> 8) % 2 else -1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


class FastEmbedder:
    """Local ONNX embedding model: no data leaves the machine."""

    def __init__(self, model: str):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model)
        self.dim = len(next(iter(self._model.embed(["probe"]))))

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self._model.embed(texts)]


class OpenAICompatibleEmbedder:
    def __init__(self, settings: Settings):
        from langchain_openai import OpenAIEmbeddings

        self._model = OpenAIEmbeddings(
            model=settings.embedding_model,
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            check_embedding_ctx_length=False,
        )
        self.dim = len(self._model.embed_query("probe"))

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._model.embed_documents(texts)


def make_embedder(settings: Settings) -> Embedder:
    match settings.embedding_provider:
        case "hash":
            return HashEmbedder()
        case "openai":
            return OpenAICompatibleEmbedder(settings)
        case "fastembed":
            return FastEmbedder(settings.embedding_model)
        case other:
            raise ValueError(f"unknown EMBEDDING_PROVIDER: {other}")
