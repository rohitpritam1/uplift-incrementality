"""Uplift metrics. y = outcome, t = 1 if treated (e-mailed) else 0, score = higher means target first.

Cumulative gain G(k): if the top k customers by score were e-mailed, how many extra outcomes would we expect?
It is estimated from the randomised holdout as (mean of treated in top k - mean of control in top k) * k.
"""
from __future__ import annotations

import numpy as np


def order_by_score(score: np.ndarray, seed: int = 0) -> np.ndarray:
    """Indices sorted from highest score to lowest. Ties are broken at random with a fixed seed."""
    score = np.asarray(score, float)
    perm = np.random.default_rng(seed).permutation(len(score))
    return perm[np.argsort(-score[perm], kind="stable")]


def _cumulative_counts(y, t, order):
    y = np.asarray(y, float)[order]
    t = np.asarray(t, int)[order]
    return (np.cumsum(t), np.cumsum(1 - t), np.cumsum(y * t), np.cumsum(y * (1 - t)))


def cumulative_gain(y, t, score, fractions: np.ndarray | None = None, seed: int = 0,
                    order: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (fractions, G) where G is expected extra outcomes if that top fraction were treated."""
    n = len(y)
    if fractions is None:
        fractions = np.linspace(0, 1, 101)
    if order is None:
        order = order_by_score(score, seed)
    nt, nc, yt, yc = _cumulative_counts(y, t, order)
    g = np.zeros(len(fractions))
    for i, f in enumerate(fractions):
        k = int(round(f * n))
        if k == 0:
            continue
        a, b = nt[k - 1], nc[k - 1]
        if a == 0 or b == 0:
            g[i] = 0.0  # undefined with no treated or no control in the slice
        else:
            g[i] = (yt[k - 1] / a - yc[k - 1] / b) * k
    return np.asarray(fractions, float), g


def qini_coefficient(y, t, score, seed: int = 0, order: np.ndarray | None = None, per: float = 1000.0) -> float:
    """Area between the cumulative-gain curve and the straight 'treat everyone in random order' line.

    This is the uplift (cumulative gain) curve, difference in means in the top k times k, not Radcliffe's
    original Qini curve, which rescales by the control count. The name "Qini" is used for short.

    Gain is expressed per `per` customers and the area is over depth 0..1, so the unit is
    extra outcomes per 1,000 customers, averaged over depth.
    """
    f, g = cumulative_gain(y, t, score, seed=seed, order=order)
    g = g / len(y) * per
    random_line = f * g[-1]
    return float(np.trapz(g - random_line, f))


def uplift_at_k(y, t, score, k: float, seed: int = 0, order: np.ndarray | None = None) -> float:
    """Treated mean minus control mean among the top k fraction (0 < k <= 1)."""
    if order is None:
        order = order_by_score(score, seed)
    n_top = max(int(np.ceil(k * len(y))), 1)
    idx = order[:n_top]
    yy, tt = np.asarray(y, float)[idx], np.asarray(t, int)[idx]
    if tt.sum() == 0 or (1 - tt).sum() == 0:
        return float("nan")
    return float(yy[tt == 1].mean() - yy[tt == 0].mean())


def incremental_per_1000_emails(y, t, score, k: float, seed: int = 0, order: np.ndarray | None = None) -> float:
    """Extra outcomes per 1,000 e-mails sent when e-mailing the top k fraction."""
    return 1000.0 * uplift_at_k(y, t, score, k, seed=seed, order=order)


def breakeven_cost_per_email(value, t, score, k: float, seed: int = 0, order: np.ndarray | None = None) -> float:
    """Cost per e-mail above which e-mailing only the top k beats e-mailing everyone.

    Net value of a policy = extra value it creates - cost * e-mails sent. Setting the top-k policy equal to
    'e-mail everyone' gives cost = (G(1) - G(k)) / (n - k * n), where G is the cumulative gain in `value` units.
    A value below zero means the top-k policy already creates more value than e-mailing everyone.
    `value` is revenue (spend), so this is a revenue break-even. At a margin m the cost-per-e-mail break-even
    is m times this number, because the formula is linear in value.
    The curve rounds k to the nearest customer and `uplift_at_k` rounds up, so the two can differ by one customer.
    """
    n = len(value)
    f, g = cumulative_gain(value, t, score, fractions=np.array([k, 1.0]), seed=seed, order=order)
    return float((g[1] - g[0]) / (n * (1.0 - k)))
