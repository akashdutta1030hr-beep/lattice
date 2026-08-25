from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np


def mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 7,
) -> tuple[float, float, float]:
    """Return (mean, low, high) via percentile bootstrap.

    Senior retrieval work reports intervals, not a single leaderboard number.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if n_resamples < 100:
        raise ValueError("n_resamples must be >= 100")
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    samples = rng.choice(arr, size=(n_resamples, arr.size), replace=True).mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(samples, [alpha, 1.0 - alpha])
    return float(arr.mean()), float(low), float(high)


def paired_bootstrap_delta(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 7,
) -> tuple[float, float]:
    """P(A > B) and mean(A - B) via paired bootstrap. Same queries required."""
    if len(a) != len(b):
        raise ValueError("paired comparison requires equal-length metric vectors")
    left = np.asarray(a, dtype=np.float64)
    right = np.asarray(b, dtype=np.float64)
    if left.size == 0:
        return 0.5, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, left.size, size=(n_resamples, left.size))
    deltas = (left[idx] - right[idx]).mean(axis=1)
    p_greater = float((deltas > 0).mean())
    return p_greater, float((left - right).mean())


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a Bernoulli metric such as hit-rate."""
    if n <= 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = (z / denom) * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return max(0.0, center - margin), min(1.0, center + margin)


MetricFn = Callable[[list[str], set[str], int], float]
