from lattice.eval.runner import EvalRunner, RetrievalCase
from lattice.rag.pipeline import RAGPipeline
from lattice.retrieval.bm25 import BM25Index
from lattice.text.chunking import split_text
from lattice.tracing.tracer import InMemoryTracer
from lattice.types import Document


def test_eval_runner_reports_perfect_retriever() -> None:
    docs = [
        Document("1", "the capital of france is paris"),
        Document("2", "the capital of italy is rome"),
        Document("3", "the capital of japan is tokyo"),
    ]
    index = BM25Index()
    index.add(docs)
    cases = [
        RetrievalCase("q1", "capital of france", frozenset({"1"})),
        RetrievalCase("q2", "capital of italy", frozenset({"2"})),
    ]
    report = EvalRunner(k=1, n_resamples=200, seed=3).run(index, cases)
    assert report.metrics["hit_rate"].mean == 1.0
    assert report.metrics["mrr"].mean == 1.0
    assert "recall@1" in report.to_markdown()


def test_rag_pipeline_grounds_in_retrieved_context() -> None:
    index = BM25Index()
    index.add([Document("doc", "Lattice implements Okapi BM25 and reciprocal rank fusion.")])
    tracer = InMemoryTracer()
    rag = RAGPipeline(index, k=1, tracer=tracer)
    result = rag.ask("What ranking functions does Lattice implement?")
    assert "BM25" in result.answer
    assert result.contexts[0].doc_id == "doc"
    names = [span.name for span in tracer.spans]
    assert names == ["rag.ask", "rag.retrieve", "rag.generate"]


def test_split_text_respects_size_and_overlap() -> None:
    text = "Paragraph one is here.\n\nParagraph two is longer and should split cleanly."
    chunks = split_text(text, chunk_size=40, overlap=8)
    assert chunks
    assert all(len(c) <= 80 for c in chunks)
