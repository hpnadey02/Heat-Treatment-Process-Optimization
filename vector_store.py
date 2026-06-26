from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from chunk_optimizer import TextChunk
from config import CONFIG
from error_handler import HEALTH
from utils import clean_text, write_json


class EmbeddingEngine:
    def __init__(self, model_name: str = CONFIG.embedding_model, fallback_name: str = CONFIG.embedding_fallback) -> None:
        self.model_name = model_name
        self.fallback_name = fallback_name
        self.model: Any = None
        self.active_model = "not_loaded"
        self.dimension = 384
        self._load_attempted = False

    def _load_model(self) -> None:
        if self._load_attempted:
            return
        self._load_attempted = True
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            try:
                self.model = SentenceTransformer(self.model_name)
                self.active_model = self.model_name
            except Exception:
                self.model = SentenceTransformer(self.fallback_name)
                self.active_model = self.fallback_name
            self.dimension = int(self.model.get_sentence_embedding_dimension())
        except Exception as exc:
            self.model = None
            self.active_model = "deterministic_hashing"
            HEALTH.record("embedding", "warn", f"Using local hashing embeddings: {exc}", "Install sentence-transformers or use configured embedding fallback.")

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        if not self._load_attempted:
            self._load_model()
        if self.model is not None:
            try:
                vectors = self.model.encode(texts, batch_size=CONFIG.embedding_batch_size, normalize_embeddings=True, show_progress_bar=False)
                return np.asarray(vectors, dtype=np.float32)
            except Exception as exc:
                HEALTH.error("embedding", exc)
        return np.vstack([self._hash_embedding(text) for text in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_texts([text])[0]

    def _hash_embedding(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dimension, dtype=np.float32)
        words = clean_text(text).lower().split()
        for idx, word in enumerate(words):
            bucket = hash(word) % self.dimension
            vector[bucket] += 1.0 + (0.2 if idx < 16 else 0.0)
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector /= norm
        return vector


class LocalNumpyVectorStore:
    def __init__(self, directory: Path = CONFIG.vector_dir) -> None:
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.vectors_path = self.directory / "vectors.npy"
        self.chunks_path = self.directory / "chunks.json"
        self.vectors = np.empty((0, 384), dtype=np.float32)
        self.chunks: list[TextChunk] = []
        self.load()

    def load(self) -> None:
        if self.vectors_path.exists() and self.chunks_path.exists():
            try:
                self.vectors = np.load(self.vectors_path)
                raw = json.loads(self.chunks_path.read_text(encoding="utf-8"))
                self.chunks = [TextChunk(**item) for item in raw]
            except Exception as exc:
                HEALTH.error("vector_store", exc)
                self.vectors = np.empty((0, 384), dtype=np.float32)
                self.chunks = []

    def persist(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        np.save(self.vectors_path, self.vectors)
        write_json(self.chunks_path, [asdict(chunk) for chunk in self.chunks])

    def replace(self, chunks: list[TextChunk], vectors: np.ndarray) -> None:
        self.chunks = chunks
        self.vectors = vectors.astype(np.float32)
        self.persist()

    def add(self, chunks: list[TextChunk], vectors: np.ndarray) -> None:
        if not chunks:
            return
        if self.vectors.size == 0:
            self.vectors = vectors.astype(np.float32)
        else:
            if self.vectors.shape[1] != vectors.shape[1]:
                self.vectors = np.empty((0, vectors.shape[1]), dtype=np.float32)
                self.chunks = []
            self.vectors = np.vstack([self.vectors, vectors.astype(np.float32)])
        self.chunks.extend(chunks)
        self.persist()

    def search(self, query_vector: np.ndarray, k: int, metadata_filter: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        if not self.chunks or self.vectors.size == 0:
            return []
        q = query_vector.astype(np.float32)
        q_norm = np.linalg.norm(q)
        if q_norm > 0:
            q = q / q_norm
        vectors = self.vectors
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms != 0)
        scores = vectors @ q
        candidates: list[dict[str, Any]] = []
        for index, score in enumerate(scores):
            chunk = self.chunks[index]
            if metadata_filter and not self._metadata_matches(chunk.metadata, metadata_filter):
                continue
            candidates.append({"chunk": chunk, "score": float(score), "index": index})
        candidates.sort(key=lambda item: item["score"], reverse=True)
        return candidates[: max(1, k)]

    def _metadata_matches(self, metadata: dict[str, Any], filters: dict[str, Any]) -> bool:
        for key, expected in filters.items():
            if expected in ("", None):
                continue
            actual = metadata.get(key)
            if isinstance(expected, (list, tuple, set)):
                if actual not in expected:
                    return False
            elif str(actual).lower() != str(expected).lower():
                return False
        return True


class VectorStoreManager:
    def __init__(self) -> None:
        self.embedding = EmbeddingEngine()
        self.backend_name = "local_numpy"
        self.store = LocalNumpyVectorStore(CONFIG.vector_dir)

    def choose_backend(self, chunks: list[TextChunk]) -> str:
        has_logs = any(chunk.metadata.get("file_type") == "sensor_log" for chunk in chunks)
        metadata_heavy = sum(len(chunk.metadata) for chunk in chunks) / max(1, len(chunks)) > 12
        if has_logs and len(chunks) > 500:
            return "faiss" if self._module_exists("faiss") else "local_numpy"
        if metadata_heavy:
            return "chromadb" if self._module_exists("chromadb") else "local_numpy"
        return "local_numpy"

    def rebuild(self, chunks: list[TextChunk]) -> str:
        self.backend_name = self.choose_backend(chunks)
        vectors = self.embedding.embed_texts([chunk.text for chunk in chunks]) if chunks else np.empty((0, self.embedding.dimension), dtype=np.float32)
        self.store.replace(chunks, vectors)
        write_json(CONFIG.vector_dir / "backend.json", {"backend": self.backend_name, "embedding_model": self.embedding.active_model, "chunks": len(chunks)})
        return self.backend_name

    def add_chunks(self, chunks: list[TextChunk]) -> None:
        vectors = self.embedding.embed_texts([chunk.text for chunk in chunks]) if chunks else np.empty((0, self.embedding.dimension), dtype=np.float32)
        self.store.add(chunks, vectors)

    def search(self, query: str, k: int, metadata_filter: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        if not self.store.chunks:
            return []
        query_vector = self.embedding.embed_query(query)
        if self.store.vectors.size and query_vector.shape[0] != self.store.vectors.shape[1]:
            HEALTH.record(
                "retrieval",
                "warn",
                "Embedding dimension changed; rebuilding local vectors with the active embedding engine.",
                "Keep embedding model settings stable across indexing and retrieval when possible.",
            )
            self.rebuild(self.store.chunks)
            query_vector = self.embedding.embed_query(query)
        return self.store.search(query_vector, k, metadata_filter)

    def stats(self) -> dict[str, Any]:
        return {
            "backend": self.backend_name,
            "embedding_model": self.embedding.active_model,
            "chunks": len(self.store.chunks),
            "vector_dimension": int(self.store.vectors.shape[1]) if self.store.vectors.size else self.embedding.dimension,
        }

    def _module_exists(self, name: str) -> bool:
        try:
            __import__(name)
            return True
        except Exception:
            return False


VECTOR_MANAGER = VectorStoreManager()
