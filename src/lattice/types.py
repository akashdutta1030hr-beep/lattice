from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class Document:
    """A retrievable unit of text with an opaque identifier."""

    doc_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ScoredDocument:
    doc_id: str
    score: float
    text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class Retriever(Protocol):
    def search(self, query: str, k: int = 10) -> list[ScoredDocument]: ...


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...
