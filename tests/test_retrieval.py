from lattice.retrieval.bm25 import BM25Index
from lattice.retrieval.dense import DenseIndex, HashingEmbedder
from lattice.retrieval.fusion import reciprocal_rank_fusion
from lattice.retrieval.hybrid import HybridRetriever
from lattice.types import Document, ScoredDocument

CORPUS = [
    Document("alpha", "vector databases store embedding vectors for semantic search"),
    Document("beta", "bm25 is a lexical ranking function used in elasticsearch"),
    Document("gamma", "reciprocal rank fusion combines multiple ranked lists"),
    Document("delta", "python dataclasses keep retrieval APIs explicit and typed"),
]


def test_hashing_embedder_is_deterministic() -> None:
    emb = HashingEmbedder(dim=64)
    a = emb.embed(["hybrid retrieval with bm25"])
    b = emb.embed(["hybrid retrieval with bm25"])
    assert a == b
    assert abs(sum(x * x for x in a[0]) - 1.0) < 1e-6


def test_dense_search_returns_scored_hits() -> None:
    index = DenseIndex(HashingEmbedder(dim=128))
    index.add(CORPUS)
    hits = index.search("semantic embedding search", k=2)
    assert len(hits) == 2
    assert hits[0].score >= hits[1].score


def test_rrf_prefers_consensus() -> None:
    left = [
        ScoredDocument("a", 10),
        ScoredDocument("b", 9),
        ScoredDocument("c", 8),
    ]
    right = [
        ScoredDocument("c", 5),
        ScoredDocument("a", 4),
        ScoredDocument("d", 3),
    ]
    fused = reciprocal_rank_fusion([left, right], k=60)
    assert fused[0].doc_id == "a"


def test_hybrid_returns_k_results() -> None:
    lexical = BM25Index()
    lexical.add(CORPUS)
    dense = DenseIndex(HashingEmbedder(dim=64))
    dense.add(CORPUS)
    hybrid = HybridRetriever(lexical, dense)
    hits = hybrid.search("embedding semantic search", k=3)
    assert len(hits) == 3
    ids = {h.doc_id for h in hits}
    assert "alpha" in ids
