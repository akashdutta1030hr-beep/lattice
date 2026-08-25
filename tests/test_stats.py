from lattice.eval.stats import bootstrap_ci, paired_bootstrap_delta, wilson_interval


def test_bootstrap_ci_contains_mean() -> None:
    values = [0.1, 0.2, 0.3, 0.4, 0.5]
    mu, low, high = bootstrap_ci(values, n_resamples=500, seed=1)
    assert low <= mu <= high
    assert abs(mu - 0.3) < 1e-9


def test_paired_bootstrap_detects_improvement() -> None:
    left = [0.9, 0.8, 0.85, 0.95]
    right = [0.2, 0.3, 0.25, 0.1]
    p_greater, delta = paired_bootstrap_delta(left, right, n_resamples=400, seed=2)
    assert delta > 0.5
    assert p_greater > 0.9


def test_wilson_interval_reasonable_for_small_n() -> None:
    low, high = wilson_interval(8, 10)
    assert 0.0 <= low < 0.8 < high <= 1.0
