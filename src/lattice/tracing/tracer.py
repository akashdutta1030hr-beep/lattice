from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Protocol
from uuid import uuid4


@dataclass
class Span:
    name: str
    span_id: str = field(default_factory=lambda: uuid4().hex[:12])
    parent_id: str | None = None
    started_at: float = field(default_factory=time.perf_counter)
    ended_at: float | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    @property
    def duration_ms(self) -> float:
        end = self.ended_at if self.ended_at is not None else time.perf_counter()
        return (end - self.started_at) * 1000.0

    def set(self, **attrs: Any) -> None:
        self.attributes.update(attrs)

    def close(self) -> None:
        if self.ended_at is None:
            self.ended_at = time.perf_counter()


class Tracer(Protocol):
    def span(self, name: str, **attrs: Any) -> Iterator[Span]: ...


class InMemoryTracer:
    """Nested spans for retrieval / generation, no vendor lock-in."""

    def __init__(self) -> None:
        self.spans: list[Span] = []
        self._stack: list[Span] = []

    @contextmanager
    def span(self, name: str, **attrs: Any) -> Iterator[Span]:
        parent = self._stack[-1] if self._stack else None
        current = Span(
            name=name,
            parent_id=parent.span_id if parent else None,
            attributes=dict(attrs),
        )
        self.spans.append(current)
        self._stack.append(current)
        try:
            yield current
        except Exception as exc:  # noqa: BLE001
            current.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            current.close()
            self._stack.pop()

    def tree(self) -> list[dict[str, Any]]:
        return [
            {
                "name": s.name,
                "span_id": s.span_id,
                "parent_id": s.parent_id,
                "duration_ms": round(s.duration_ms, 3),
                "attributes": s.attributes,
                "error": s.error,
            }
            for s in self.spans
        ]
