from __future__ import annotations

import hashlib
import math
from collections import Counter

import numpy as np

from lattice.types import Document, Embedder, ScoredDocument


class HashingEmbedder:
    """Signed hashing-trick embedder (character n-grams).

    Deterministic, model-free, and good enough to exercise dense retrieval
    and hybrid fusion without downloading a sentence-transformer.
    Swap in OpenAI / E5 / GTE by implementing the Embedder protocol.
    """

    def __init__(self, dim: int = 256, ngram_min: int = 3, ngram_max: int = 5) -> None:
        if dim < 8:
            raise ValueError("dim must be >= 8")
        if ngram_min < 1 or ngram_max < ngram_min:
            raise ValueError("invalid n-gram range")
        self.dim = dim
        self.ngram_min = ngram_min
        self.ngram_max = ngram_max

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text).tolist() for text in texts]

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float64)
        blob = f" {text.lower()} "
        for n in range(self.ngram_min, self.ngram_max + 1):
            if len(blob) < n:
                continue
            grams = (blob[i : i + n] for i in range(len(blob) - n + 1))
            for gram, count in Counter(grams).items():
                digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
                unsigned = int.from_bytes(digest, "little")
                idx = unsigned % self.dim
                sign = 1.0 if (unsigned >> 63) == 0 else -1.0
                vec[idx] += sign * count
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec


class DenseIndex:
    """In-memory cosine-similarity index over dense embeddings."""

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder
        self._docs: dict[str, Document] = {}
        self._ids: list[str] = []
        self._matrix: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self._docs)

    def add(self, documents: list[Document]) -> None:
        if not documents:
            return
        for doc in documents:
            self._docs[doc.doc_id] = doc
        self._ids = list(self._docs)
        vectors = self._embedder.embed([self._docs[i].text for i in self._ids])
        matrix = np.asarray(vectors, dtype=np.float64)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._matrix = matrix / norms

    def search(self, query: str, k: int = 10) -> list[ScoredDocument]:
        if k < 1:
            raise ValueError("k must be >= 1")
        if self._matrix is None or not self._ids:
            return []
        q = np.asarray(self._embedder.embed([query])[0], dtype=np.float64)
        q_norm = np.linalg.norm(q)
        if q_norm == 0:
            return []
        q = q / q_norm
        scores = self._matrix @ q
        k = min(k, len(self._ids))
        # argpartition then sort the shortlist — O(n) not O(n log n)
        idx = np.argpartition(-scores, kth=k - 1)[:k]
        idx = idx[np.argsort(-scores[idx], kind="stable")]
        results: list[ScoredDocument] = []
        for i in idx:
            score = float(scores[i])
            if not math.isfinite(score):
                continue
            doc_id = self._ids[int(i)]
            doc = self._docs[doc_id]
            results.append(
                ScoredDocument(
                    doc_id=doc_id,
                    score=score,
                    text=doc.text,
                    metadata=doc.metadata,
                )
            )
        return results
