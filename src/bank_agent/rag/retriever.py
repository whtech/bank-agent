"""Hybrid retrieval: Qdrant vector search + BM25 keyword search, fused with reciprocal rank fusion.

Why hybrid: policy questions mix meaning ("customer says they never made this purchase") with exact
terms that embeddings handle poorly ("HKD 5,000", "120 calendar days", "status code B").
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass

from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

from bank_agent.config import Settings
from bank_agent.rag.chunking import Chunk, load_corpus
from bank_agent.rag.embeddings import Embedder, make_embedder

COLLECTION = "bank_policies"


# Staff and customers rarely use the policy's own terms. Map common phrasings to them before searching.
GLOSSARY = {
    r"\b(temporary|interim) (credit|refund)\b": "provisional credit",
    r"\b(charged|billed) twice\b|\bdouble charge": "duplicate charge",
    r"\bhow long\b|\bdeadline\b|\btime limit\b|\blate to (dispute|claim)": "time limits filing window calendar days",
    r"\bnever (made|authori[sz]ed)\b|\bdid not (make|authori[sz]e)\b|\bdon'?t recogni[sz]e": "unauthorised transaction",
    r"\bnot (delivered|received|arrived)\b": "goods or services not received",
    r"\bwrong amount\b|\bovercharged\b": "incorrect amount",
    r"\bmanager\b": "supervisor",
}


def expand_query(query: str) -> str:
    extra = [term for pattern, term in GLOSSARY.items() if re.search(pattern, query, re.IGNORECASE)]
    return f"{query} ({'; '.join(extra)})" if extra else query


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    vector_rank: int | None
    keyword_rank: int | None


class PolicyRetriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder, client: QdrantClient, rrf_k: int = 60):
        self.chunks = chunks
        self._by_id = {c.chunk_id: c for c in chunks}
        self._embedder = embedder
        self._client = client
        self._rrf_k = rrf_k
        self._bm25 = BM25Okapi([_tokens(f"{c.heading_path} {c.text}") for c in chunks])
        self._index()

    @classmethod
    def from_settings(cls, settings: Settings, embedder: Embedder | None = None) -> PolicyRetriever:
        if settings.qdrant_url:
            client = QdrantClient(url=settings.qdrant_url)
        elif settings.qdrant_path == ":memory:":
            client = QdrantClient(location=":memory:")
        else:
            client = QdrantClient(path=settings.qdrant_path)
        return cls(load_corpus(settings.policies_dir), embedder or make_embedder(settings), client)

    @staticmethod
    def _point_id(chunk_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))

    def _index(self) -> None:
        # Rebuilt on start-up: the corpus is small, and this keeps the index in step with the documents.
        if self._client.collection_exists(COLLECTION):
            self._client.delete_collection(COLLECTION)
        self._client.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(size=self._embedder.dim, distance=models.Distance.COSINE),
        )
        vectors = self._embedder.embed([f"{c.heading_path}\n{c.text}" for c in self.chunks])
        self._client.upsert(
            COLLECTION,
            points=[
                models.PointStruct(id=self._point_id(c.chunk_id), vector=v, payload={"chunk_id": c.chunk_id})
                for c, v in zip(self.chunks, vectors, strict=True)
            ],
        )

    def search(self, query: str, k: int = 4, candidates: int = 12) -> list[Hit]:
        query = expand_query(query)
        (qvec,) = self._embedder.embed([query])
        vector_hits = self._client.query_points(COLLECTION, query=qvec, limit=candidates).points
        vector_rank = {p.payload["chunk_id"]: i for i, p in enumerate(vector_hits)}

        scores = self._bm25.get_scores(_tokens(query))
        order = sorted(range(len(self.chunks)), key=lambda i: scores[i], reverse=True)[:candidates]
        keyword_rank = {self.chunks[i].chunk_id: r for r, i in enumerate(order) if scores[i] > 0}

        fused: dict[str, float] = {}
        for ranks in (vector_rank, keyword_rank):
            for cid, r in ranks.items():
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (self._rrf_k + r + 1)
        best = sorted(fused, key=fused.get, reverse=True)[:k]
        return [Hit(self._by_id[c], fused[c], vector_rank.get(c), keyword_rank.get(c)) for c in best]
