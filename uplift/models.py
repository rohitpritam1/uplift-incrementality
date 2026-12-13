"""Uplift learners written directly on scikit-learn (no extra uplift library needed).

Each learner has fit(X, y, t) and score(X). Higher score = larger expected gain from the e-mail.
Hyperparameters are fixed in eval/PROTOCOL.md and are not tuned.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0


def _gb_clf(shallow: bool = True):
    """Shallow, heavily regularised boosting for uplift learners (few conversions, so keep it simple).
    The response-model baseline uses shallow=False (depth 3, 150 rounds, leaf 200)."""
    d, it, leaf = (2, 60, 1000) if shallow else (3, 150, 200)
    return HistGradientBoostingClassifier(max_depth=d, learning_rate=0.05, max_iter=it,
                                          min_samples_leaf=leaf, l2_regularization=1.0,
                                          early_stopping=False, random_state=SEED)


def _gb_reg():
    return HistGradientBoostingRegressor(max_depth=2, learning_rate=0.05, max_iter=60,
                                         min_samples_leaf=1000, l2_regularization=1.0,
                                         early_stopping=False, random_state=SEED)


def _logit(C: float = 0.01):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))


def _p1(model, X):
    return model.predict_proba(X)[:, 1]


class TLearner:
    """Two separate response models, one on treated and one on control. Uplift = difference of predictions."""

    def __init__(self, base: str = "gb"):
        self.make = _gb_clf if base == "gb" else _logit
        self.name = f"T-learner ({'gradient boosting' if base == 'gb' else 'logistic'})"

    def fit(self, X, y, t):
        self.m1 = self.make().fit(X[t == 1], y[t == 1])
        self.m0 = self.make().fit(X[t == 0], y[t == 0])
        return self

    def score(self, X):
        return _p1(self.m1, X) - _p1(self.m0, X)


class ClassTransformation:
    """Z = y for treated, 1 - y for control, with treated and control reweighted to equal total weight.

    Then P(Z=1 | x) = 0.5 * p1 + 0.5 * (1 - p0), so uplift = p1 - p0 = 2 * P(Z=1 | x) - 1.
    """

    name = "Class transformation (logistic)"

    def fit(self, X, y, t):
        z = np.where(t == 1, y, 1 - y)
        w = np.where(t == 1, 0.5 / (t == 1).mean(), 0.5 / (t == 0).mean())
        self.m = _logit().fit(X, z, logisticregression__sample_weight=w)
        return self

    def score(self, X):
        return 2 * _p1(self.m, X) - 1


class SLearner:
    """One logistic model on [x, t, x * t]. Uplift = prediction with t=1 minus prediction with t=0."""

    name = "S-learner with interactions (logistic)"

    @staticmethod
    def _design(X, tval):
        A = np.asarray(X, float)
        tcol = np.full((len(A), 1), tval, float)
        return np.hstack([A, tcol, A * tval])

    def fit(self, X, y, t):
        A = np.hstack([np.asarray(X, float), t[:, None].astype(float), np.asarray(X, float) * t[:, None]])
        self.m = _logit().fit(A, y)
        return self

    def score(self, X):
        return _p1(self.m, self._design(X, 1.0)) - _p1(self.m, self._design(X, 0.0))


class XLearner:
    """Kunzel et al. X-learner with binary outcomes, blended with the treated share e."""

    name = "X-learner (gradient boosting)"

    def fit(self, X, y, t):
        self.e = float((t == 1).mean())
        X1, X0, y1, y0 = X[t == 1], X[t == 0], y[t == 1], y[t == 0]
        mu1 = _gb_clf().fit(X1, y1)
        mu0 = _gb_clf().fit(X0, y0)
        d1 = y1 - _p1(mu0, X1)  # imputed effect for treated
        d0 = _p1(mu1, X0) - y0  # imputed effect for control
        self.tau1 = _gb_reg().fit(X1, d1)
        self.tau0 = _gb_reg().fit(X0, d0)
        return self

    def score(self, X):
        return self.e * self.tau0.predict(X) + (1 - self.e) * self.tau1.predict(X)


class ResponseModel:
    """The common mistake: predict who buys after the e-mail (trained on treated customers) and target them."""

    name = "Response model (treated only)"

    def fit(self, X, y, t):
        self.m = _gb_clf(shallow=False).fit(X[t == 1], y[t == 1])
        return self

    def score(self, X):
        return _p1(self.m, X)


def rule_of_thumb_score(df) -> np.ndarray:
    """Recent, high-value customers first: equal-weighted ranks of (low recency) and (high history)."""
    r_rec = (-df["recency"]).rank(pct=True).to_numpy()
    r_his = df["history"].rank(pct=True).to_numpy()
    return r_rec + r_his


def candidates():
    return {
        "t_logit": TLearner("logit"),
        "s_logit": SLearner(),
        "class_transform": ClassTransformation(),
        "t_gb": TLearner("gb"),
        "x_learner": XLearner(),
    }
