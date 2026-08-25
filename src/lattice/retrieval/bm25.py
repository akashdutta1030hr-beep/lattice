from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from lattice.types import Document, ScoredDocument

_TOKEN = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Index:
    """Okapi BM25 with Lucene-style IDF so rare terms stay positive.

    score(D, q_i) = IDF(q_i) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |D| / avgdl))
    IDF(q_i)      = ln(1 + (N - n(q_i) + 0.5) / (n(q_i) + 0.5))
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0:
            raise ValueError("k1 must be >= 0")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be in [0, 1]")
        self.k1 = k1
        self.b = b
        self._docs: dict[str, Document] = {}
        self._tf: dict[str, Counter[str]] = {}
        self._df: dict[str, int] = defaultdict(int)
        self._dl: dict[str, int] = {}
        self._avgdl = 0.0

    def __len__(self) -> int:
        return len(self._docs)

    def add(self, documents: list[Document]) -> None:
        for doc in documents:
            if doc.doc_id in self._docs:
                self._remove(doc.doc_id)
            tokens = tokenize(doc.text)
            tf = Counter(tokens)
            self._docs[doc.doc_id] = doc
            self._tf[doc.doc_id] = tf
            self._dl[doc.doc_id] = len(tokens)
            for term in tf:
                self._df[term] += 1
        self._recompute_avgdl()

    def search(self, query: str, k: int = 10) -> list[ScoredDocument]:
        if k < 1:
            raise ValueError("k must be >= 1")
        if not self._docs:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        n = len(self._docs)
        scores: dict[str, float] = defaultdict(float)
        for term in dict.fromkeys(q_tokens):
            df = self._df.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            for doc_id, tf_map in self._tf.items():
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                dl = self._dl[doc_id]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self._avgdl)
                scores[doc_id] += idf * (tf * (self.k1 + 1.0) / denom)
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]
        out: list[ScoredDocument] = []
        for doc_id, score in ranked:
            doc = self._docs[doc_id]
            out.append(
                ScoredDocument(
                    doc_id=doc_id,
                    score=score,
                    text=doc.text,
                    metadata=doc.metadata,
                )
            )
        return out

    def _remove(self, doc_id: str) -> None:
        tf = self._tf.pop(doc_id)
        self._docs.pop(doc_id)
        self._dl.pop(doc_id)
        for term in tf:
            self._df[term] -= 1
            if self._df[term] <= 0:
                del self._df[term]

    def _recompute_avgdl(self) -> None:
        if not self._dl:
            self._avgdl = 0.0
            return
        self._avgdl = sum(self._dl.values()) / len(self._dl)
