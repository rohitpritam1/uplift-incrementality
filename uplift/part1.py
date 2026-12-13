"""Part 1: the honest A/B readout on the randomised data."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .stats import (balance_table, bootstrap_diff_in_means, diff_in_means, diff_in_proportions, mde_mean,
                    mde_proportion)

EMAIL_ARMS = ["Mens E-Mail", "Womens E-Mail"]


def effects(df: pd.DataFrame) -> pd.DataFrame:
    ctrl = df[df.segment == "No E-Mail"]
    rows = []
    for arm in EMAIL_ARMS:
        a = df[df.segment == arm]
        for outcome in ["visit", "conversion"]:
            r = diff_in_proportions(int(a[outcome].sum()), len(a), int(ctrl[outcome].sum()), len(ctrl))
            rows.append({"arm": arm, "outcome": outcome, "rate_arm": r["rate_1"], "rate_control": r["rate_0"],
                          "diff": r["diff"], "ci_low": r["ci_low"], "ci_high": r["ci_high"], "p_value": r["p_value"],
                          "relative_lift": r["diff"] / r["rate_0"]})
        r = diff_in_means(a["spend"], ctrl["spend"])
        blo, bhi = bootstrap_diff_in_means(a["spend"], ctrl["spend"], n_boot=2000, seed=1)
        rows.append({"arm": arm, "outcome": "spend", "rate_arm": r["mean_1"], "rate_control": r["mean_0"],
                      "diff": r["diff"], "ci_low": r["ci_low"], "ci_high": r["ci_high"], "p_value": r["p_value"],
                      "relative_lift": r["diff"] / r["mean_0"], "boot_ci_low": blo, "boot_ci_high": bhi})
    return pd.DataFrame(rows)


def mens_vs_womens(df: pd.DataFrame) -> pd.DataFrame:
    m, w = df[df.segment == "Mens E-Mail"], df[df.segment == "Womens E-Mail"]
    rows = []
    for outcome in ["visit", "conversion"]:
        r = diff_in_proportions(int(m[outcome].sum()), len(m), int(w[outcome].sum()), len(w))
        rows.append({"outcome": outcome, "diff_mens_minus_womens": r["diff"], "ci_low": r["ci_low"],
                     "ci_high": r["ci_high"], "p_value": r["p_value"]})
    r = diff_in_means(m["spend"], w["spend"])
    rows.append({"outcome": "spend", "diff_mens_minus_womens": r["diff"], "ci_low": r["ci_low"],
                 "ci_high": r["ci_high"], "p_value": r["p_value"]})
    return pd.DataFrame(rows)


def pooled_effects(df: pd.DataFrame) -> dict:
    """Any e-mail vs No E-Mail, used as the randomised truth in Part 2."""
    e, c = df[df.email == 1], df[df.email == 0]
    out = {}
    for outcome in ["visit", "conversion"]:
        out[outcome] = diff_in_proportions(int(e[outcome].sum()), len(e), int(c[outcome].sum()), len(c))
    out["spend"] = diff_in_means(e["spend"], c["spend"])
    return out


def mde_table(df: pd.DataFrame) -> pd.DataFrame:
    ctrl = df[df.segment == "No E-Mail"]
    rows = []
    for arm in EMAIL_ARMS:
        a = df[df.segment == arm]
        for outcome in ["visit", "conversion"]:
            p0 = ctrl[outcome].mean()
            d = mde_proportion(p0, len(a), len(ctrl))
            rows.append({"arm": arm, "outcome": outcome, "control_rate": p0, "mde_abs": d, "mde_relative": d / p0})
        sd = np.sqrt((a["spend"].var() + ctrl["spend"].var()) / 2)
        d = mde_mean(sd, len(a), len(ctrl))
        rows.append({"arm": arm, "outcome": "spend", "control_rate": ctrl["spend"].mean(), "mde_abs": d,
                     "mde_relative": d / ctrl["spend"].mean()})
    return pd.DataFrame(rows)


def naive_vs_incremental(df: pd.DataFrame) -> pd.DataFrame:
    """What 'recipients bought / spent X' claims, against what the control group says."""
    ctrl = df[df.segment == "No E-Mail"]
    rows = []
    for arm in EMAIL_ARMS:
        a = df[df.segment == arm]
        buyers_a, buyers_c = a[a.conversion == 1], ctrl[ctrl.conversion == 1]
        rows.append({
            "arm": arm,
            "spend_per_recipient": a["spend"].mean(),
            "spend_per_control_customer": ctrl["spend"].mean(),
            "incremental_spend_per_recipient": a["spend"].mean() - ctrl["spend"].mean(),
            "share_of_recipient_spend_that_is_incremental": 1 - ctrl["spend"].mean() / a["spend"].mean(),
            "conversions_per_1000_recipients": 1000 * a["conversion"].mean(),
            "conversions_per_1000_control": 1000 * ctrl["conversion"].mean(),
            "share_of_recipient_conversions_that_are_incremental": 1 - ctrl["conversion"].mean() / a["conversion"].mean(),
            "avg_order_value_recipient_buyers": buyers_a["spend"].mean(),
            "avg_order_value_control_buyers": buyers_c["spend"].mean(),
            "n_buyers_arm": len(buyers_a), "n_buyers_control": len(buyers_c),
        })
    return pd.DataFrame(rows)


def balance(df: pd.DataFrame) -> pd.DataFrame:
    return balance_table(df, "segment", "No E-Mail", ["recency", "history", "mens", "womens", "newbie"],
                         ["zip_code", "channel"])


def heterogeneity(df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive, full data: pooled e-mail lift in conversions per 1,000 customers, by customer group."""
    d = df.copy()
    d["buys_for"] = np.select([(d.mens == 1) & (d.womens == 0), (d.mens == 0) & (d.womens == 1), (d.mens == 1) & (d.womens == 1)],
                              ["mens only", "womens only", "both"], "neither")
    d["recency_band"] = pd.cut(d.recency, [0, 3, 6, 9, 12], labels=["1-3", "4-6", "7-9", "10-12"])
    rows = []
    for col in ["buys_for", "newbie", "channel", "zip_code", "recency_band", "history_segment"]:
        for level, g in d.groupby(col, observed=True):
            e, c = g[g.email == 1], g[g.email == 0]
            r = diff_in_proportions(int(e.conversion.sum()), len(e), int(c.conversion.sum()), len(c))
            row = {"variable": col, "level": str(level), "n": len(g), "control_conversion_pct": 100 * r["rate_0"],
                   "lift_per_1000": 1000 * r["diff"], "ci_low": 1000 * r["ci_low"], "ci_high": 1000 * r["ci_high"]}
            m, w = g[g.segment == "Mens E-Mail"], g[g.segment == "Womens E-Mail"]
            row["mens_email_conv_pct"] = 100 * m.conversion.mean()
            row["womens_email_conv_pct"] = 100 * w.conversion.mean()
            rows.append(row)
    return pd.DataFrame(rows)
