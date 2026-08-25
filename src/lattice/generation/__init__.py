"""Optional LLM adapters. Core lattice stays offline; this is the seam."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GenerationUsage:
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float = 0.0


class CallableGenerator:
    """Wrap any `prompt -> str` function (OpenAI, local vLLM, etc.)."""

    def __init__(self, fn: Callable[[str], str]) -> None:
        self._fn = fn

    def generate(self, prompt: str) -> str:
        return self._fn(prompt)


def estimate_cost(prompt_tokens: int, completion_tokens: int, usd_per_1k: float) -> float:
    return (prompt_tokens + completion_tokens) / 1000.0 * usd_per_1k
