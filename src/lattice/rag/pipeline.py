from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from lattice.tracing.tracer import InMemoryTracer, Tracer
from lattice.types import Retriever, ScoredDocument


class Generator(Protocol):
    def generate(self, prompt: str) -> str: ...


class ExtractiveGenerator:
    """No-LLM fallback: stitch the top chunks into a grounded answer."""

    def generate(self, prompt: str) -> str:
        return prompt.strip()


@dataclass(frozen=True, slots=True)
class RAGResult:
    answer: str
    contexts: tuple[ScoredDocument, ...]
    prompt: str
    latency_ms: float = 0.0
    metadata: dict = field(default_factory=dict)


class RAGPipeline:
    """Retrieve → build a grounded prompt → generate.

    The generator is a protocol so tests stay offline. Plug in any chat model
    in production; keep retrieval quality measurable independently of the LLM.
    """

    def __init__(
        self,
        retriever: Retriever,
        generator: Generator | None = None,
        *,
        k: int = 5,
        tracer: Tracer | None = None,
        system_preamble: str = (
            "Answer using only the provided context. If the context is insufficient, say so."
        ),
    ) -> None:
        self._retriever = retriever
        self._generator = generator or ExtractiveGenerator()
        self._k = k
        self._tracer = tracer or InMemoryTracer()
        self._system_preamble = system_preamble

    def ask(self, question: str, k: int | None = None) -> RAGResult:
        top_k = k or self._k
        with self._tracer.span("rag.ask", query=question, k=top_k) as root:
            with self._tracer.span("rag.retrieve"):
                contexts = tuple(self._retriever.search(question, k=top_k))
            prompt = self._build_prompt(question, contexts)
            with self._tracer.span("rag.generate"):
                answer = self._generator.generate(prompt)
            root.set(n_contexts=len(contexts), answer_chars=len(answer))
        return RAGResult(answer=answer, contexts=contexts, prompt=prompt)

    def _build_prompt(self, question: str, contexts: tuple[ScoredDocument, ...]) -> str:
        blocks = []
        for i, ctx in enumerate(contexts, start=1):
            blocks.append(f"[{i}] ({ctx.doc_id})\n{ctx.text.strip()}")
        context_blob = "\n\n".join(blocks) if blocks else "(no context retrieved)"
        return (
            f"{self._system_preamble}\n\n"
            f"Context:\n{context_blob}\n\n"
            f"Question: {question}\nAnswer:"
        )
