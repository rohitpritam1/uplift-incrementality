import numpy as np
import pandas as pd

from uplift.models import ClassTransformation, SLearner, TLearner, XLearner
from uplift.observational import build_observational, ipw_effect, naive_effect, selection_probability


def _frame(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "recency": rng.integers(1, 13, n), "history": rng.gamma(2.0, 100, n),
        "email": (rng.random(n) < 2 / 3).astype(int),
    })


def test_selection_probability_is_higher_for_recent_high_value_customers():
    df = pd.DataFrame({"recency": [1, 12], "history": [500.0, 20.0], "email": [1, 1]})
    # mean/std are taken over the frame itself, so the first row must score higher than the second
    p = selection_probability(df)
    assert p[0] > 0.5 > p[1]


def test_build_observational_shifts_who_got_the_email():
    df = _frame()
    obs = build_observational(df, seed=1)
    treated, control = obs[obs.email == 1], obs[obs.email == 0]
    assert treated["recency"].mean() < control["recency"].mean()  # e-mailed group is more recent
    assert treated["history"].mean() > control["history"].mean()  # and higher value
    assert 0.3 * len(df) < len(obs) < 0.8 * len(df)


def test_naive_is_biased_and_ipw_recovers_in_a_synthetic_confounded_case():
    rng = np.random.default_rng(5)
    n = 60000
    df = _frame(n, seed=5)
    p_y = 0.01 + 0.02 * (df["recency"] <= 4) + 0.01 * (df["history"] > 300)
    df["y"] = (rng.random(n) < p_y + 0.01 * df["email"]).astype(int)  # true effect = +1 point for everyone
    obs = build_observational(df, seed=2, strength=2.0)
    y, t = obs["y"].to_numpy(float), obs["email"].to_numpy(int)
    X = pd.DataFrame({"recency": obs["recency"].astype(float), "log_history": np.log1p(obs["history"])})
    naive = naive_effect(y, t)
    ipw = ipw_effect(y, t, X)
    assert naive - 0.01 > 0.005  # clear overstatement
    assert abs(ipw - 0.01) < 0.004  # weighting gets close


def _uplift_data(n=30000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    t = (rng.random(n) < 2 / 3).astype(int)
    tau = 0.25 * (X[:, 0] > 0)  # only x0 > 0 is persuadable
    y = (rng.random(n) < 0.10 + tau * t).astype(int)
    return X, y, t


def test_learners_rank_persuadable_customers_higher():
    X, y, t = _uplift_data()
    Xte, _, _ = _uplift_data(5000, seed=9)
    for model in [TLearner("gb"), ClassTransformation(), XLearner()]:
        model.fit(X, y, t)
        s = model.score(Xte)
        assert s[Xte[:, 0] > 0].mean() > s[Xte[:, 0] <= 0].mean() + 0.05, model.name


def test_s_learner_and_logistic_t_learner_rank_persuadable_customers_higher():
    # SLearner is the model the pipeline chose, so it needs its own check
    X, y, t = _uplift_data()
    Xte, _, _ = _uplift_data(5000, seed=9)
    for model in [SLearner(), TLearner("logit")]:
        model.fit(X, y, t)
        s = model.score(Xte)
        assert s[Xte[:, 0] > 0].mean() > s[Xte[:, 0] <= 0].mean() + 0.02, model.name


def test_s_learner_score_is_prediction_with_email_minus_without():
    X, y, t = _uplift_data(8000)
    m = SLearner().fit(X, y, t)
    p1 = m.m.predict_proba(SLearner._design(X[:50], 1.0))[:, 1]
    p0 = m.m.predict_proba(SLearner._design(X[:50], 0.0))[:, 1]
    assert np.allclose(m.score(X[:50]), p1 - p0)
