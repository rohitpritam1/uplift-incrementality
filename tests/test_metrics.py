import numpy as np

from uplift.metrics import (cumulative_gain, incremental_per_1000_emails, order_by_score, qini_coefficient,
                            uplift_at_k)


def _synthetic(n=40000, seed=0):
    """Half the customers (group A) are persuadable (+20 points), half are not. Everyone has 10% base rate."""
    rng = np.random.default_rng(seed)
    a = rng.random(n) < 0.5
    t = rng.random(n) < 0.5
    y = (rng.random(n) < 0.10 + 0.20 * (a & t)).astype(int)
    return y, t.astype(int), a.astype(float)


def test_uplift_at_k_exact_small_case():
    y = np.array([1, 0, 1, 0, 1, 0])
    t = np.array([1, 0, 1, 0, 0, 1])
    score = np.array([6, 5, 4, 3, 2, 1])
    # top 4: treated rows 0 and 2 (y=1,1), control rows 1 and 3 (y=0,0) -> 1.0 - 0.0
    assert uplift_at_k(y, t, score, 4 / 6) == 1.0
    assert incremental_per_1000_emails(y, t, score, 4 / 6) == 1000.0


def test_gain_at_full_depth_equals_total_effect():
    y, t, _ = _synthetic()
    f, g = cumulative_gain(y, t, np.random.default_rng(1).random(len(y)))
    ate = y[t == 1].mean() - y[t == 0].mean()
    assert f[-1] == 1.0
    assert abs(g[-1] - ate * len(y)) < 1e-6


def test_good_score_has_large_positive_qini_and_random_is_near_zero():
    y, t, a = _synthetic()
    good = qini_coefficient(y, t, a + np.random.default_rng(2).random(len(y)) * 0.01)
    rand = qini_coefficient(y, t, np.random.default_rng(3).random(len(y)))
    assert good > 10  # about 0.5 * 0.5 * 200 = 25 per 1,000 customers in expectation
    assert abs(rand) < 3


def test_bad_score_has_negative_qini():
    y, t, a = _synthetic()
    assert qini_coefficient(y, t, -a + np.random.default_rng(2).random(len(y)) * 0.01) < -10


def test_top_half_of_persuadables_shows_full_uplift():
    y, t, a = _synthetic()
    up = uplift_at_k(y, t, a + np.random.default_rng(2).random(len(y)) * 0.01, 0.4)
    assert 0.17 < up < 0.23


def test_ties_are_broken_deterministically():
    s = np.zeros(10)
    assert np.array_equal(order_by_score(s, seed=5), order_by_score(s, seed=5))
    assert sorted(order_by_score(s, seed=5)) == list(range(10))


def test_breakeven_cost_matches_hand_calculation():
    from uplift.metrics import breakeven_cost_per_email
    # 10 customers, treated mean 2.0 vs control mean 0 everywhere in the top 5, treated 0 vs control 0 in the bottom 5
    value = np.array([2, 0, 2, 0, 2, 0, 0, 0, 0, 0], float)
    t = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
    score = np.arange(10, 0, -1)
    # G(0.5) = (2.0 - 0.0)*5 / ... : top 5 rows idx 0-4 -> treated rows 0,2,4 mean 2.0, control rows 1,3 mean 0 -> 2.0 * 5 = 10
    # G(1.0) = (6/5 - 0/5) * 10 / ... treated mean = 6/5 = 1.2 , control mean 0 -> 12
    # break-even = (12 - 10) / (10 * 0.5) = 0.4
    assert abs(breakeven_cost_per_email(value, t, score, 0.5) - 0.4) < 1e-9
