"""Part 2: what a non-randomised analysis would have concluded, built by subsetting the randomised data."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .data import features

STRENGTH = 1.5


def selection_probability(df: pd.DataFrame, strength: float = STRENGTH) -> np.ndarray:
    """Chance the marketer would have e-mailed this customer: recent and high-value customers first."""
    z = lambda v: (v - v.mean()) / v.std()
    s = z(-df["recency"].astype(float)) + z(np.log1p(df["history"].astype(float)))
    return 1.0 / (1.0 + np.exp(-strength * s.to_numpy()))


def build_observational(df: pd.DataFrame, seed: int = 7, strength: float = STRENGTH) -> pd.DataFrame:
    """Keep e-mailed rows with probability p(x) and No E-Mail rows with probability 1 - p(x).

    Because the real assignment was random, the kept rows are what you would see if the marketer had
    chosen who to e-mail by p(x). Outcomes are the real recorded outcomes.
    """
    rng = np.random.default_rng(seed)
    p = selection_probability(df, strength)
    keep = np.where(df["email"].to_numpy() == 1, rng.random(len(df)) < p, rng.random(len(df)) < 1 - p)
    return df[keep].copy()


def naive_effect(y: np.ndarray, t: np.ndarray) -> float:
    return float(y[t == 1].mean() - y[t == 0].mean())


def propensity(X: pd.DataFrame, t: np.ndarray) -> np.ndarray:
    Xs = StandardScaler().fit_transform(X)
    return LogisticRegression(C=1.0, max_iter=1000).fit(Xs, t).predict_proba(Xs)[:, 1]


def ipw_effect(y: np.ndarray, t: np.ndarray, X: pd.DataFrame, clip_pct: float = 1.0) -> float:
    """Normalised (Hajek) inverse-propensity-weighted difference in means, weights clipped at the 1st/99th percentile."""
    e = propensity(X, t)
    w = np.where(t == 1, 1 / e, 1 / (1 - e))
    lo, hi = np.percentile(w, [clip_pct, 100 - clip_pct])
    w = np.clip(w, lo, hi)
    m1 = (w * y)[t == 1].sum() / w[t == 1].sum()
    m0 = (w * y)[t == 0].sum() / w[t == 0].sum()
    return float(m1 - m0)


def estimates(obs: pd.DataFrame, outcome: str) -> dict:
    """Naive, IPW with all covariates, IPW without history, IPW without recency (hidden confounders)."""
    obs = obs.reset_index(drop=True)  # bootstrap resamples repeat index labels
    y, t = obs[outcome].to_numpy(float), obs["email"].to_numpy(int)
    X = features(obs)
    return {
        "naive": naive_effect(y, t),
        "ipw_observed": ipw_effect(y, t, X),
        "ipw_unclipped": ipw_effect(y, t, X, clip_pct=0.0),
        "ipw_hidden": ipw_effect(y, t, X.drop(columns=["log_history"])),
        "ipw_hidden_recency": ipw_effect(y, t, X.drop(columns=["recency"])),
    }


def bootstrap_estimates(obs: pd.DataFrame, outcome: str, n_boot: int = 300, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in ["naive", "ipw_observed", "ipw_unclipped", "ipw_hidden", "ipw_hidden_recency"]}
    for _ in range(n_boot):
        idx = rng.integers(0, len(obs), len(obs))
        est = estimates(obs.iloc[idx], outcome)
        for k, v in est.items():
            draws[k].append(v)
    return {k: (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))) for k, v in draws.items()}
