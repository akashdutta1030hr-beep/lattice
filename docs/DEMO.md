# Demo — Lattice in 60 seconds

Copy-paste terminal session. No API keys, no GPU, no Docker.

## Setup

```bash
git clone https://github.com/akashdutta1030hr-beep/lattice.git
cd lattice
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Run tests (18 cases)

```bash
pytest -q
```

Expected:

```text
..................                                                       [100%]
18 passed
```

## Compare BM25 vs dense vs hybrid

```bash
python examples/run_eval.py
```

Expected output (abbreviated):

```text
## bm25
| metric | mean | 95% CI |
| recall@3 | 0.8000 | [0.4000, 1.0000] |
| ndcg@3   | 0.7262 | [0.3262, 1.0000] |

## hybrid
| ndcg@3   | 0.7262 | [0.3262, 1.0000] |

hybrid vs bm25 nDCG delta=0.0000  P(hybrid>bm25)=0.000
```

On this toy corpus BM25 and hybrid tie — the value is the **harness**: same queries, paired bootstrap, markdown report.

## CLI

```bash
python -m lattice.cli eval \
  --corpus examples/corpus.jsonl \
  --dataset examples/queries.jsonl \
  --retriever hybrid \
  -k 3
```

## What to explain in an interview

1. **Why Lucene-style BM25 IDF?** Rare terms stay positive; classic Robertson IDF can go negative.
2. **Why RRF instead of score normalization?** Lexical scores and cosine similarity are not on the same scale.
3. **Why bootstrap CIs?** Five labeled queries → a 0.02 nDCG bump is meaningless without uncertainty.
4. **Why a Generator protocol?** Retrieval eval must not depend on which LLM you plug in later.
