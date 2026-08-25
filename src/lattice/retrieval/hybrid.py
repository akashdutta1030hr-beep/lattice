from __future__ import annotations

from lattice.retrieval.fusion import reciprocal_rank_fusion
from lattice.types import Retriever, ScoredDocument


class HybridRetriever:
    """Run lexical and dense retrievers in parallel, then fuse with RRF."""

    def __init__(
        self,
        lexical: Retriever,
        dense: Retriever,
        *,
        rrf_k: int = 60,
        candidate_multiplier: int = 3,
    ) -> None:
        if candidate_multiplier < 1:
            raise ValueError("candidate_multiplier must be >= 1")
        self._lexical = lexical
        self._dense = dense
        self._rrf_k = rrf_k
        self._candidate_multiplier = candidate_multiplier

    def search(self, query: str, k: int = 10) -> list[ScoredDocument]:
        pool = max(k * self._candidate_multiplier, k)
        lexical_hits = self._lexical.search(query, k=pool)
        dense_hits = self._dense.search(query, k=pool)
        fused = reciprocal_rank_fusion([lexical_hits, dense_hits], k=self._rrf_k)
        return fused[:k]
