"""Confidence intervals, power and balance checks for a randomised experiment."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

Z = stats.norm.ppf


def diff_in_proportions(x1: int, n1: int, x0: int, n0: int, alpha: float = 0.05) -> dict:
    """Arm 1 minus arm 0. Unpooled Wald interval, pooled two-sided z-test."""
    p1, p0 = x1 / n1, x0 / n0
    diff = p1 - p0
    se = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    z = Z(1 - alpha / 2)
    pooled = (x1 + x0) / (n1 + n0)
    se_pool = np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n0))
    zstat = diff / se_pool if se_pool > 0 else 0.0
    return {
        "rate_1": p1, "rate_0": p0, "diff": diff,
        "ci_low": diff - z * se, "ci_high": diff + z * se,
        "p_value": float(2 * (1 - stats.norm.cdf(abs(zstat)))),
    }


def diff_in_means(a: np.ndarray, b: np.ndarray, alpha: float = 0.05) -> dict:
    """Mean(a) - mean(b) with a Welch interval and Welch t-test."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    diff = a.mean() - b.mean()
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    t = stats.t.ppf(1 - alpha / 2, df)
    p = float(2 * (1 - stats.t.cdf(abs(diff / se), df))) if se > 0 else 1.0
    return {"mean_1": a.mean(), "mean_0": b.mean(), "diff": diff,
            "ci_low": diff - t * se, "ci_high": diff + t * se, "p_value": p}


def bootstrap_diff_in_means(a, b, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = np.empty(n_boot)
    for i in range(n_boot):
        d[i] = rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean()
    return float(np.quantile(d, alpha / 2)), float(np.quantile(d, 1 - alpha / 2))


def mde_proportion(p0: float, n1: int, n0: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest absolute lift detectable with the given power (iterates because variance depends on p1)."""
    k = Z(1 - alpha / 2) + Z(power)
    delta = k * np.sqrt(p0 * (1 - p0) * (1 / n1 + 1 / n0))
    for _ in range(50):
        p1 = min(p0 + delta, 0.999)
        delta = k * np.sqrt(p0 * (1 - p0) / n0 + p1 * (1 - p1) / n1)
    return float(delta)


def mde_mean(sd: float, n1: int, n0: int, alpha: float = 0.05, power: float = 0.8) -> float:
    return float((Z(1 - alpha / 2) + Z(power)) * sd * np.sqrt(1 / n1 + 1 / n0))


def smd(x_t: np.ndarray, x_c: np.ndarray) -> float:
    """Standardised mean difference: (mean_t - mean_c) / pooled standard deviation."""
    x_t, x_c = np.asarray(x_t, float), np.asarray(x_c, float)
    s = np.sqrt((x_t.var(ddof=1) + x_c.var(ddof=1)) / 2)
    return float((x_t.mean() - x_c.mean()) / s) if s > 0 else 0.0


def balance_table(df: pd.DataFrame, arm_col: str, control: str, numeric: list[str], categorical: list[str]) -> pd.DataFrame:
    """Covariate balance across arms: group means, SMD against control, omnibus p-value per variable."""
    arms = [a for a in df[arm_col].unique() if a != control]
    arms = sorted(arms)
    rows = []
    c = df[df[arm_col] == control]

    def add(label, col_values, p):
        row = {"covariate": label, f"mean_{control}": float(col_values[c.index].mean())}
        for a in arms:
            g = df[df[arm_col] == a]
            row[f"mean_{a}"] = float(col_values[g.index].mean())
            row[f"smd_{a}"] = smd(col_values[g.index], col_values[c.index])
        row["p_omnibus"] = float(p)
        rows.append(row)

    for col in numeric:
        groups = [df.loc[df[arm_col] == a, col] for a in [control] + arms]
        if df[col].nunique() <= 2:  # binary flag: chi-square on the 2 x arms table
            p = stats.chi2_contingency(pd.crosstab(df[arm_col], df[col]))[1]
        else:
            p = stats.f_oneway(*groups)[1]
        add(col, df[col].astype(float), p)
    for col in categorical:
        p = stats.chi2_contingency(pd.crosstab(df[arm_col], df[col]))[1]
        for level in sorted(df[col].unique()):
            add(f"{col} = {level}", (df[col] == level).astype(float), p)
    return pd.DataFrame(rows)
