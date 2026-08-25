from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from lattice.eval.metrics import hit_rate, mrr, ndcg_at_k, precision_at_k, recall_at_k
from lattice.eval.stats import bootstrap_ci, paired_bootstrap_delta
from lattice.types import Retriever


@dataclass(frozen=True, slots=True)
class RetrievalCase:
    query_id: str
    query: str
    relevant: frozenset[str]


@dataclass(frozen=True, slots=True)
class CaseScore:
    query_id: str
    recall: float
    precision: float
    ndcg: float
    mrr: float
    hit: float
    retrieved: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MetricSummary:
    name: str
    mean: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True, slots=True)
class RetrievalReport:
    k: int
    n_queries: int
    metrics: dict[str, MetricSummary]
    cases: tuple[CaseScore, ...] = field(repr=False)

    def to_markdown(self) -> str:
        lines = [
            f"# Retrieval report (k={self.k}, n={self.n_queries})",
            "",
            "| metric | mean | 95% CI |",
            "|---|---:|---|",
        ]
        for name in ("recall", "precision", "ndcg", "mrr", "hit_rate"):
            m = self.metrics[name]
            lines.append(f"| {name}@{self.k} | {m.mean:.4f} | [{m.ci_low:.4f}, {m.ci_high:.4f}] |")
        return "\n".join(lines) + "\n"

    def to_dict(self) -> dict:
        return {
            "k": self.k,
            "n_queries": self.n_queries,
            "metrics": {
                name: {"mean": m.mean, "ci_low": m.ci_low, "ci_high": m.ci_high}
                for name, m in self.metrics.items()
            },
        }


class EvalRunner:
    """Evaluate a retriever on a labeled query set with bootstrap CIs."""

    def __init__(self, k: int = 10, n_resamples: int = 2000, seed: int = 7) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = k
        self.n_resamples = n_resamples
        self.seed = seed

    def run(self, retriever: Retriever, cases: Sequence[RetrievalCase]) -> RetrievalReport:
        if not cases:
            raise ValueError("need at least one evaluation case")
        scored: list[CaseScore] = []
        for case in cases:
            hits = retriever.search(case.query, k=self.k)
            retrieved = [hit.doc_id for hit in hits]
            relevant = set(case.relevant)
            scored.append(
                CaseScore(
                    query_id=case.query_id,
                    recall=recall_at_k(retrieved, relevant, self.k),
                    precision=precision_at_k(retrieved, relevant, self.k),
                    ndcg=ndcg_at_k(retrieved, relevant, self.k),
                    mrr=mrr(retrieved, relevant, self.k),
                    hit=hit_rate(retrieved, relevant, self.k),
                    retrieved=tuple(retrieved),
                )
            )
        return RetrievalReport(
            k=self.k,
            n_queries=len(scored),
            metrics={
                "recall": self._summary("recall", [c.recall for c in scored]),
                "precision": self._summary("precision", [c.precision for c in scored]),
                "ndcg": self._summary("ndcg", [c.ndcg for c in scored]),
                "mrr": self._summary("mrr", [c.mrr for c in scored]),
                "hit_rate": self._summary("hit_rate", [c.hit for c in scored]),
            },
            cases=tuple(scored),
        )

    def compare(
        self,
        left: RetrievalReport,
        right: RetrievalReport,
        metric: str = "ndcg",
    ) -> dict[str, float]:
        left_vals = [getattr(c, metric if metric != "hit_rate" else "hit") for c in left.cases]
        right_vals = [getattr(c, metric if metric != "hit_rate" else "hit") for c in right.cases]
        p_greater, delta = paired_bootstrap_delta(
            left_vals, right_vals, n_resamples=self.n_resamples, seed=self.seed
        )
        return {
            "metric": metric,
            "delta_mean": delta,
            "p_left_greater": p_greater,
        }

    def _summary(self, name: str, values: list[float]) -> MetricSummary:
        mu, low, high = bootstrap_ci(
            values, n_resamples=self.n_resamples, seed=self.seed
        )
        return MetricSummary(name=name, mean=mu, ci_low=low, ci_high=high)


def load_cases(path: str | Path) -> list[RetrievalCase]:
    """JSONL: {"query_id", "query", "relevant": ["doc_id", ...]}"""
    cases: list[RetrievalCase] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        row = json.loads(raw)
        cases.append(
            RetrievalCase(
                query_id=str(row["query_id"]),
                query=str(row["query"]),
                relevant=frozenset(str(x) for x in row["relevant"]),
            )
        )
    return cases


def load_corpus(path: str | Path) -> Iterable[dict]:
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        if raw.strip():
            yield json.loads(raw)
