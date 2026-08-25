"""End-to-end hybrid retrieval eval — no API keys required."""

from pathlib import Path

from lattice.eval import EvalRunner, load_cases
from lattice.retrieval import BM25Index, DenseIndex, HashingEmbedder, HybridRetriever
from lattice.types import Document

ROOT = Path(__file__).parent


def main() -> None:
    docs = []
    for line in (ROOT / "corpus.jsonl").read_text(encoding="utf-8").splitlines():
        row = __import__("json").loads(line)
        docs.append(Document(row["doc_id"], row["text"]))

    bm25 = BM25Index()
    bm25.add(docs)
    dense = DenseIndex(HashingEmbedder(dim=128))
    dense.add(docs)
    hybrid = HybridRetriever(bm25, dense)

    cases = load_cases(ROOT / "queries.jsonl")
    runner = EvalRunner(k=3, n_resamples=500, seed=11)
    reports = {
        "bm25": runner.run(bm25, cases),
        "dense": runner.run(dense, cases),
        "hybrid": runner.run(hybrid, cases),
    }
    for name, report in reports.items():
        print(f"## {name}")
        print(report.to_markdown())
    cmp = runner.compare(reports["hybrid"], reports["bm25"], metric="ndcg")
    print(
        "hybrid vs bm25 nDCG delta="
        f"{cmp['delta_mean']:.4f}  P(hybrid>bm25)={cmp['p_left_greater']:.3f}"
    )


if __name__ == "__main__":
    main()
