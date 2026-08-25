# Architecture

Lattice splits **retrieval quality** from **generation**. That is the main production lesson this repo encodes.

## Retrieval

### BM25

`BM25Index` is Okapi BM25 with Lucene/Elasticsearch IDF so IDF never goes negative on common terms:

```
IDF(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
score  = Σ IDF(t) · tf · (k1 + 1) / (tf + k1 · (1 - b + b · |D| / avgdl))
```

Defaults: `k1=1.5`, `b=0.75`. Documents can be re-added; df and avgdl are maintained incrementally.

### Dense

`DenseIndex` L2-normalizes embeddings and ranks with cosine similarity (`matrix @ query`). Top-k uses `numpy.argpartition`. The embedder is injected:

- `HashingEmbedder` — signed hashing trick over character n-grams (deterministic, offline)
- any object with `embed(list[str]) -> list[list[float]]` — sentence-transformers, OpenAI, etc.

### Hybrid

`HybridRetriever` over-retrieves from each index (`candidate_multiplier * k`) and fuses with Reciprocal Rank Fusion:

```
RRF(d) = Σ_i 1 / (60 + rank_i(d))
```

RRF is score-scale invariant. That is why it is the default when BM25 scores and cosine similarities are incomparable.

## Evaluation

`EvalRunner` scores each query independently, then:

1. Mean of Recall@k, Precision@k, nDCG@k, MRR, Hit-rate
2. Percentile bootstrap 95% CI (`n_resamples=2000`)
3. Paired bootstrap when comparing two reports on the same query ids

This is the correct shape for a senior IR / LLM-eval discussion: **point estimate + uncertainty + paired test**, not a single accuracy number.

## RAG

`RAGPipeline.ask` is three spans:

1. `rag.retrieve`
2. prompt construction (numbered contexts, “answer only from context”)
3. `rag.generate` via a `Generator` protocol

The default generator is extractive (returns the prompt) so CI never needs an LLM. Token cost accounting lives behind `lattice.generation.estimate_cost` for when a real model is wired in.

## Tracing

`InMemoryTracer` records nested spans with duration and attributes. It is deliberately not tied to a vendor. An OpenTelemetry exporter is the natural next adapter.

## What this is not

Lattice is not a vector database, a serving stack, or an agent framework. Those belong in other repos. This library is the measurable core of a RAG system — the part hiring managers can actually read.
