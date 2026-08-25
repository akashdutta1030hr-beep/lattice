from lattice.eval.metrics import mrr, ndcg_at_k, precision_at_k, recall_at_k


def test_recall_and_precision_known_values() -> None:
    retrieved = ["a", "b", "c", "d"]
    relevant = {"a", "c", "e"}
    assert recall_at_k(retrieved, relevant, 2) == 1 / 3
    assert precision_at_k(retrieved, relevant, 2) == 0.5
    assert recall_at_k(retrieved, relevant, 4) == 2 / 3


def test_mrr_first_relevant_at_rank_two() -> None:
    assert mrr(["x", "gold", "y"], {"gold"}) == 0.5
    assert mrr(["nope"], {"gold"}) == 0.0


def test_ndcg_perfect_ranking_is_one() -> None:
    retrieved = ["r1", "r2", "n"]
    relevant = {"r1", "r2"}
    assert ndcg_at_k(retrieved, relevant, 3) == 1.0


def test_ndcg_worse_ranking_is_lower() -> None:
    relevant = {"r1", "r2"}
    perfect = ndcg_at_k(["r1", "r2", "n"], relevant, 3)
    worse = ndcg_at_k(["n", "r1", "r2"], relevant, 3)
    assert perfect > worse
    assert 0.0 < worse < 1.0


def test_empty_relevant_is_zero() -> None:
    assert recall_at_k(["a"], set(), 1) == 0.0
    assert ndcg_at_k(["a"], set(), 1) == 0.0
