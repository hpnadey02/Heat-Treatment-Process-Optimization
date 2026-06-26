from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from chunk_optimizer import TextChunk
from error_handler import HEALTH
from vector_store import VECTOR_MANAGER, VectorStoreManager


@dataclass
class RetrievalResult:
    chunk_id: str
    text: str
    score: float
    metadata: dict[str, Any]


class AdaptiveRetriever:
    def __init__(self, vector_manager: VectorStoreManager = VECTOR_MANAGER) -> None:
        self.vector_manager = vector_manager

    def query(
        self,
        question: str,
        metadata_filter: dict[str, Any] | None = None,
        top_k: int | None = None,
        min_confidence: float = 0.18,
    ) -> list[RetrievalResult]:
        k = top_k or self.dynamic_k(question)
        raw = self.vector_manager.search(question, k=max(k * 3, k), metadata_filter=metadata_filter)
        results = self._mmr(question, raw, k)
        if results and max(r.score for r in results) < min_confidence:
            HEALTH.record("retrieval", "warn", "Low retrieval confidence; retrying with broader top-k.", "Increase k and rerank retrieval.")
            raw = self.vector_manager.search(question, k=max(24, k * 4), metadata_filter=metadata_filter)
            results = self._mmr(question, raw, min(24, k * 2))
        return results

    def dynamic_k(self, question: str) -> int:
        lower = question.lower()
        words = re.findall(r"\w+", lower)
        if any(word in lower for word in ("optimize", "energy", "hardness", "strategy", "root cause", "schedule")):
            return 12
        if any(word in lower for word in ("why", "analyze", "compare", "risk", "metallurgy")) or len(words) > 18:
            return 7
        return 3

    def as_citations(self, results: list[RetrievalResult]) -> list[dict[str, Any]]:
        citations = []
        for result in results:
            metadata = result.metadata
            citations.append(
                {
                    "document": metadata.get("document_name", ""),
                    "page": metadata.get("page", ""),
                    "chunk_id": result.chunk_id,
                    "retrieval_score": round(float(result.score), 4),
                    "volume": metadata.get("volume", ""),
                    "chapter": metadata.get("chapter", ""),
                    "section": metadata.get("section", ""),
                }
            )
        return citations

    def _mmr(self, question: str, raw: list[dict[str, Any]], k: int, lambda_mult: float = 0.72) -> list[RetrievalResult]:
        if not raw:
            return []
        selected: list[dict[str, Any]] = []
        candidates = raw[:]
        while candidates and len(selected) < k:
            if not selected:
                selected.append(candidates.pop(0))
                continue
            best_index = 0
            best_score = -1e9
            for idx, candidate in enumerate(candidates):
                diversity = max(self._text_similarity(candidate["chunk"].text, item["chunk"].text) for item in selected)
                mmr = lambda_mult * candidate["score"] - (1.0 - lambda_mult) * diversity
                if mmr > best_score:
                    best_score = mmr
                    best_index = idx
            selected.append(candidates.pop(best_index))
        return [self._to_result(item) for item in selected]

    def _text_similarity(self, left: str, right: str) -> float:
        left_terms = set(re.findall(r"\w+", left.lower()))
        right_terms = set(re.findall(r"\w+", right.lower()))
        if not left_terms or not right_terms:
            return 0.0
        return len(left_terms & right_terms) / len(left_terms | right_terms)

    def _to_result(self, item: dict[str, Any]) -> RetrievalResult:
        chunk: TextChunk = item["chunk"]
        return RetrievalResult(chunk.chunk_id, chunk.text, float(item["score"]), chunk.metadata)


RETRIEVER = AdaptiveRetriever()

