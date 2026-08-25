from __future__ import annotations

import math


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = len(set(retrieved[:k]) & relevant)
    return hits / len(relevant)


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be > 0")
    hits = len(set(retrieved[:k]) & relevant)
    return hits / k


def hit_rate(retrieved: list[str], relevant: set[str], k: int) -> float:
    return 1.0 if set(retrieved[:k]) & relevant else 0.0


def mrr(retrieved: list[str], relevant: set[str], k: int | None = None) -> float:
    cutoff = retrieved if k is None else retrieved[:k]
    for rank, doc_id in enumerate(cutoff, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved: list[str],
    relevant: set[str],
    k: int,
    gains: dict[str, float] | None = None,
) -> float:
    """Binary nDCG by default; pass `gains` for graded relevance."""
    if k <= 0:
        raise ValueError("k must be > 0")

    def gain(doc_id: str) -> float:
        if gains is not None:
            return gains.get(doc_id, 0.0)
        return 1.0 if doc_id in relevant else 0.0

    dcg = 0.0
    for i, doc_id in enumerate(retrieved[:k], start=1):
        rel = gain(doc_id)
        if rel <= 0:
            continue
        dcg += rel / math.log2(i + 1)

    ideal_ids = list(gains) if gains is not None else list(relevant)
    ideal_gains = sorted((gain(doc_id) for doc_id in ideal_ids), reverse=True)[:k]
    idcg = sum(rel / math.log2(i + 1) for i, rel in enumerate(ideal_gains, start=1) if rel > 0)
    if idcg == 0:
        return 0.0
    return dcg / idcg
