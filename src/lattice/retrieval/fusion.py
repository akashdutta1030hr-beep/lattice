from __future__ import annotations

from collections import defaultdict

from lattice.types import ScoredDocument


def reciprocal_rank_fusion(
    rankings: list[list[ScoredDocument]],
    k: int = 60,
    texts: dict[str, str] | None = None,
    metadata: dict[str, dict] | None = None,
) -> list[ScoredDocument]:
    """Fuse heterogeneous rankers with Reciprocal Rank Fusion.

    RRF(d) = sum_i 1 / (k + rank_i(d))

    Independent of raw score scales, which is why it is the default
    fusion method for hybrid lexical + dense retrieval.
    """
    if k <= 0:
        raise ValueError("k must be > 0")
    scores: dict[str, float] = defaultdict(float)
    payload_text: dict[str, str] = dict(texts or {})
    payload_meta: dict[str, dict] = dict(metadata or {})
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.doc_id] += 1.0 / (k + rank)
            if hit.text and hit.doc_id not in payload_text:
                payload_text[hit.doc_id] = hit.text
            if hit.metadata and hit.doc_id not in payload_meta:
                payload_meta[hit.doc_id] = hit.metadata
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [
        ScoredDocument(
            doc_id=doc_id,
            score=score,
            text=payload_text.get(doc_id, ""),
            metadata=payload_meta.get(doc_id, {}),
        )
        for doc_id, score in ordered
    ]
