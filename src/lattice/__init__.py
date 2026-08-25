"""Lattice: hybrid retrieval, RAG, and evaluation for LLM systems."""

from lattice.eval.metrics import hit_rate, mrr, ndcg_at_k, precision_at_k, recall_at_k
from lattice.eval.runner import EvalRunner, RetrievalCase, RetrievalReport
from lattice.rag.pipeline import RAGPipeline, RAGResult
from lattice.retrieval.bm25 import BM25Index
from lattice.retrieval.dense import DenseIndex, HashingEmbedder
from lattice.retrieval.fusion import reciprocal_rank_fusion
from lattice.retrieval.hybrid import HybridRetriever
from lattice.text.chunking import split_text
from lattice.tracing.tracer import InMemoryTracer, Span

__version__ = "0.1.0"

__all__ = [
    "BM25Index",
    "DenseIndex",
    "EvalRunner",
    "HashingEmbedder",
    "HybridRetriever",
    "InMemoryTracer",
    "RAGPipeline",
    "RAGResult",
    "RetrievalCase",
    "RetrievalReport",
    "Span",
    "hit_rate",
    "mrr",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank_fusion",
    "split_text",
    "__version__",
]
