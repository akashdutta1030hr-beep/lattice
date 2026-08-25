# Lattice

**Hybrid retrieval, RAG, and evaluation — implemented from first principles.**

[![CI](https://github.com/akashdutta1030hr-beep/lattice/actions/workflows/ci.yml/badge.svg)](https://github.com/akashdutta1030hr-beep/lattice/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Lattice is a small, typed Python library for the part of an LLM stack that actually decides quality: **what you retrieve, how you fuse rankers, and how you prove the system got better**.

It does not wrap LangChain. BM25, Reciprocal Rank Fusion, nDCG, and bootstrap confidence intervals are implemented here so you can read every line in an interview — and so tests run with zero API keys.

## Why this exists

Most RAG demos stop at “call an embedding API and stuff the top-k into a prompt.” Production systems fail for different reasons:

- Lexical and dense retrievers miss different documents; you need **hybrid fusion**, not a single index.
- A 0.02 nDCG bump on 40 labeled queries is noise; you need **intervals**, not a leaderboard screenshot.
- Generation quality is downstream of retrieval. Measure the retriever **independently** of the LLM.

## Architecture

```mermaid
flowchart LR
    Q[Query] --> L[BM25]
    Q --> D[Dense cosine index]
    L --> F[Reciprocal Rank Fusion]
    D --> F
    F --> P[Grounded prompt]
    P --> G[Generator protocol]
    F --> E[EvalRunner]
    E --> R["nDCG / MRR / Recall@k + 95% CI"]
```

| Layer | What you get |
|---|---|
| `lattice.retrieval` | Okapi BM25, hashing-trick dense index, RRF hybrid |
| `lattice.eval` | Recall@k, Precision@k, MRR, nDCG, bootstrap CI, paired tests |
| `lattice.rag` | Retrieve → grounded prompt → generator protocol |
| `lattice.tracing` | Nested in-memory spans (swap for OpenTelemetry later) |
| `lattice.text` | Recursive chunker with overlap |

Dense retrieval takes any `Embedder` protocol. The built-in `HashingEmbedder` is for tests and CI. In production, inject E5, GTE, or OpenAI embeddings — the index and eval loop do not change.

## Install

```bash
pip install -e ".[dev]"
```

## 60-second retrieval eval

See **[docs/DEMO.md](docs/DEMO.md)** for a copy-paste terminal walkthrough and interview talking points.

```bash
./scripts/demo.sh
```

Or step by step:
python -m lattice.cli eval \
  --corpus examples/corpus.jsonl \
  --dataset examples/queries.jsonl \
  --retriever hybrid \
  -k 3
```

Or from Python:

```python
from lattice import (
    BM25Index,
    DenseIndex,
    EvalRunner,
    HashingEmbedder,
    HybridRetriever,
    RetrievalCase,
)
from lattice.types import Document

docs = [
    Document("1", "BM25 ranks by tf-idf with length normalization."),
    Document("2", "Dense retrievers use cosine similarity in embedding space."),
]
bm25, dense = BM25Index(), DenseIndex(HashingEmbedder())
bm25.add(docs)
dense.add(docs)

runner = EvalRunner(k=2)
cases = [RetrievalCase("q1", "tf-idf ranking", frozenset({"1"}))]
print(runner.run(HybridRetriever(bm25, dense), cases).to_markdown())
```

Compare two systems on the **same queries** with a paired bootstrap:

```python
cmp = runner.compare(hybrid_report, bm25_report, metric="ndcg")
print(cmp["delta_mean"], cmp["p_left_greater"])
```

## Design notes

- **Lucene-style BM25 IDF** keeps rare terms positive: `ln(1 + (N - df + 0.5) / (df + 0.5))`.
- **RRF** (`1 / (k + rank)`) fuses lexical and dense lists without score calibration.
- **Dense top-k** uses `argpartition` so candidate selection is O(n), not a full sort.
- **Eval reports intervals.** `EvalRunner` bootstrap-resamples per-query metrics.
- **Generator is a protocol.** Tests use the extractive fallback; production plugs in any chat model.

## Project layout

```
src/lattice/
  retrieval/   bm25.py  dense.py  fusion.py  hybrid.py
  eval/        metrics.py  stats.py  runner.py
  rag/         pipeline.py
  tracing/     tracer.py
  text/        chunking.py
  cli.py
```

## Development

```bash
pytest -q
ruff check src tests
python examples/run_eval.py
```

## Roadmap

- [ ] Cross-encoder rerank protocol (score fusion after RRF)
- [ ] JSONL dataset schema versioning
- [ ] OpenTelemetry exporter for `InMemoryTracer`
- [ ] Learned sparse (SPLADE-style) retriever adapter

## License

MIT © 2026 Akash Dutta
