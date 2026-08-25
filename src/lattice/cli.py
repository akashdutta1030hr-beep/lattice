from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lattice.eval.runner import EvalRunner, load_cases
from lattice.retrieval.bm25 import BM25Index
from lattice.retrieval.dense import DenseIndex, HashingEmbedder
from lattice.retrieval.hybrid import HybridRetriever
from lattice.types import Document


def _load_docs(path: Path) -> list[Document]:
    docs: list[Document] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        row = json.loads(raw)
        docs.append(
            Document(
                doc_id=str(row["doc_id"]),
                text=str(row["text"]),
                metadata=dict(row.get("metadata") or {}),
            )
        )
    return docs


def _build_retriever(kind: str, docs: list[Document]):
    if kind == "bm25":
        index = BM25Index()
        index.add(docs)
        return index
    if kind == "dense":
        index = DenseIndex(HashingEmbedder())
        index.add(docs)
        return index
    if kind == "hybrid":
        lexical = BM25Index()
        lexical.add(docs)
        dense = DenseIndex(HashingEmbedder())
        dense.add(docs)
        return HybridRetriever(lexical, dense)
    raise ValueError(f"unknown retriever: {kind}")


def cmd_eval(args: argparse.Namespace) -> int:
    docs = _load_docs(Path(args.corpus))
    cases = load_cases(args.dataset)
    retriever = _build_retriever(args.retriever, docs)
    report = EvalRunner(k=args.k, n_resamples=args.bootstraps).run(retriever, cases)
    print(report.to_markdown())
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lattice",
        description="Hybrid retrieval, RAG, and evaluation toolkit",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    eval_p = sub.add_parser("eval", help="run a retrieval evaluation")
    eval_p.add_argument("--corpus", required=True, help="JSONL with doc_id, text")
    eval_p.add_argument("--dataset", required=True, help="JSONL with query_id, query, relevant")
    eval_p.add_argument("--retriever", choices=("bm25", "dense", "hybrid"), default="hybrid")
    eval_p.add_argument("-k", type=int, default=5)
    eval_p.add_argument("--bootstraps", type=int, default=1000)
    eval_p.add_argument("--json-out", default="")
    eval_p.set_defaults(func=cmd_eval)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
