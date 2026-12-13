import numpy as np
import pandas as pd
from scipy import stats as sps

from uplift.stats import (balance_table, bootstrap_diff_in_means, diff_in_means, diff_in_proportions,
                          mde_mean, mde_proportion, smd)


def test_diff_in_proportions_known_values():
    r = diff_in_proportions(60, 1000, 40, 1000)
    assert abs(r["diff"] - 0.02) < 1e-12
    half = 1.959964 * np.sqrt(0.06 * 0.94 / 1000 + 0.04 * 0.96 / 1000)
    assert abs(r["ci_low"] - (0.02 - half)) < 1e-6
    assert abs(r["ci_high"] - (0.02 + half)) < 1e-6
    assert 0.03 < r["p_value"] < 0.06


def test_proportion_interval_coverage_is_about_95_percent():
    rng = np.random.default_rng(0)
    hits, runs = 0, 1500
    for _ in range(runs):
        x1, x0 = rng.binomial(3000, 0.06), rng.binomial(3000, 0.04)
        r = diff_in_proportions(x1, 3000, x0, 3000)
        hits += r["ci_low"] <= 0.02 <= r["ci_high"]
    assert 0.93 < hits / runs < 0.97


def test_welch_matches_scipy():
    rng = np.random.default_rng(1)
    a, b = rng.exponential(2.0, 500), rng.exponential(1.5, 800)
    r = diff_in_means(a, b)
    t = sps.ttest_ind(a, b, equal_var=False)
    assert abs(r["p_value"] - t.pvalue) < 1e-9
    ci = t.confidence_interval()
    assert abs(r["ci_low"] - ci.low) < 1e-9 and abs(r["ci_high"] - ci.high) < 1e-9


def test_bootstrap_interval_close_to_welch_for_large_samples():
    rng = np.random.default_rng(2)
    a, b = rng.normal(1.0, 3, 2000), rng.normal(0.5, 3, 2000)
    lo, hi = bootstrap_diff_in_means(a, b, n_boot=500)
    w = diff_in_means(a, b)
    assert abs(lo - w["ci_low"]) < 0.08 and abs(hi - w["ci_high"]) < 0.08


def test_mde_proportion_gives_80_percent_power():
    p0, n = 0.005, 20000
    d = mde_proportion(p0, n, n)
    rng = np.random.default_rng(3)
    wins, runs = 0, 2000
    for _ in range(runs):
        r = diff_in_proportions(rng.binomial(n, p0 + d), n, rng.binomial(n, p0), n)
        wins += r["p_value"] < 0.05
    assert 0.76 < wins / runs < 0.84


def test_mde_mean_formula():
    assert abs(mde_mean(10, 100, 100) - (1.959964 + 0.841621) * 10 * np.sqrt(0.02)) < 1e-4


def test_smd():
    assert abs(smd(np.array([1.0, 2, 3]), np.array([1.0, 2, 3]))) < 1e-12
    assert abs(smd(np.array([2.0, 4]), np.array([0.0, 2])) - 2 / np.sqrt(2)) < 1e-9


def test_balance_table_on_random_arms_is_balanced():
    rng = np.random.default_rng(4)
    n = 6000
    df = pd.DataFrame({"arm": rng.choice(["C", "A", "B"], n), "x": rng.normal(size=n),
                       "flag": rng.integers(0, 2, n), "cat": rng.choice(["u", "v", "w"], n)})
    bt = balance_table(df, "arm", "C", ["x", "flag"], ["cat"])
    assert len(bt) == 5
    assert bt[["smd_A", "smd_B"]].abs().to_numpy().max() < 0.1
