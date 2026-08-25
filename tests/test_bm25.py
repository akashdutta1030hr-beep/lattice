from lattice.retrieval.bm25 import BM25Index
from lattice.types import Document


def _index() -> BM25Index:
    docs = [
        Document("py", "Python is a programming language used for machine learning."),
        Document("go", "Go is a compiled language designed at Google for networked services."),
        Document("rust", "Rust guarantees memory safety without a garbage collector."),
        Document("ml", "Gradient boosting and neural networks are core machine learning methods."),
    ]
    index = BM25Index()
    index.add(docs)
    return index


def test_bm25_ranks_relevant_document_first() -> None:
    hits = _index().search("machine learning python", k=3)
    assert hits[0].doc_id in {"py", "ml"}
    assert all(hits[i].score >= hits[i + 1].score for i in range(len(hits) - 1))


def test_bm25_unknown_query_returns_empty() -> None:
    assert _index().search("zzzznotaterm", k=5) == []


def test_bm25_rejects_bad_hyperparams() -> None:
    try:
        BM25Index(b=1.5)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
