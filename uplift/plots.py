"""The three charts in docs/."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, GREY, GREEN, RED = "#1f6fb4", "#d9822b", "#7a7a7a", "#3a8f5c", "#c0392b"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25})


def effect_sizes(eff, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    spec = [("visit", "Visit rate", 100, "percentage points"), ("conversion", "Conversion rate", 100, "percentage points"),
            ("spend", "Spend per customer", 1, "dollars")]
    colors = {"Mens E-Mail": BLUE, "Womens E-Mail": ORANGE}
    for ax, (outcome, title, scale, unit) in zip(axes, spec):
        sub = eff[eff.outcome == outcome]
        for i, (_, r) in enumerate(sub.iterrows()):
            d, lo, hi = r["diff"] * scale, r["ci_low"] * scale, r["ci_high"] * scale
            ax.errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="o", color=colors[r["arm"]], capsize=4, lw=2)
            ax.text(d, i + 0.22, f"{d:.2f}  [{lo:.2f}, {hi:.2f}]", ha="center", fontsize=8.5)
        ax.axvline(0, color="black", lw=1)
        ax.set_yticks(range(len(sub)))
        ax.set_yticklabels([a.replace(" E-Mail", "'s e-mail") for a in sub.arm])
        ax.set_ylim(-0.6, len(sub) - 0.3)
        ax.set_title(title)
        ax.set_xlabel(f"Lift vs no e-mail ({unit}), 95% CI")
        lo_all = min(sub.ci_low) * scale
        hi_all = max(sub.ci_high) * scale
        pad = (hi_all - lo_all) * 0.35
        ax.set_xlim(min(0, lo_all) - pad * 0.3, hi_all + pad)
    fig.suptitle("Effect of each e-mail against the randomised no-e-mail group (64,000 customers)", y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


def bias_chart(part2: dict, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    labels = ["Randomised\ntruth", "Naive\ncomparison", "Weighted\nclipped",
              "Weighted\nnot clipped", "Weighted,\nhistory\nhidden", "Weighted,\nrecency\nhidden"]
    colors = [GREEN, RED, BLUE, "#5aa9e0", ORANGE, "#8e5ea2"]
    for ax, outcome, scale, unit in [(axes[0], "conversion", 100, "Conversion lift (percentage points)"),
                                     (axes[1], "spend", 1, "Spend lift per customer (dollars)")]:
        p = part2[outcome]
        keys = ["naive", "ipw_observed", "ipw_unclipped", "ipw_hidden", "ipw_hidden_recency"]
        pts = [p["truth"]] + [p[k] for k in keys]
        cis = [p["truth_ci"]] + [p[k + "_ci"] for k in keys]
        for i, (v, ci, c) in enumerate(zip(pts, cis, colors)):
            ax.bar(i, v * scale, color=c, alpha=0.85, width=0.6)
            ax.errorbar(i, v * scale, yerr=[[(v - ci[0]) * scale], [(ci[1] - v) * scale]], color="black", capsize=4)
            ax.text(i, ci[1] * scale + 0.01 * abs(pts[1] * scale), f"{v * scale:.2f}", ha="center", va="bottom", fontsize=9)
        rng = np.random.default_rng(0)
        for i, key in enumerate(keys, start=1):
            vals = np.array(p["seed_spread"][key]) * scale
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(vals)), vals, s=6, color="black", alpha=0.35, zorder=3)
        ax.set_xticks(range(6))
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylim(*((-0.3, 1.35) if outcome == "conversion" else (-0.4, 1.8)))
        ax.set_ylabel(unit)
        ax.axhline(0, color="black", lw=1)
    axes[0].set_title("Conversion: the e-mail looks far better than it was")
    axes[1].set_title("Spend: same story")
    fig.suptitle("Recent, high-value customers e-mailed first (built by subsetting the randomised data). "
                 "Bars: main run with 95% CI. Dots: 100 other random subsets (a few fall outside the axes).", y=1.03, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


def qini_chart(res: dict, labels: dict, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ho = res["holdout"]
    chosen = res["chosen"]
    style = {chosen: (BLUE, 2.6, "-"), "response_model": (ORANGE, 2.0, "-"), "rule_of_thumb": (GREEN, 2.0, "-")}
    ax = axes[0]
    first = ho[chosen]
    all_line = first["curve_gain_per_1000"][-1] * first["curve_x"]
    ax.plot(first["curve_x"] * 100, all_line, color="black", ls="--", lw=1.6, label="E-mail everyone (random order)")
    for name, s in ho.items():
        if name in style:
            c, lw, ls = style[name]
            ax.plot(s["curve_x"] * 100, s["curve_gain_per_1000"], color=c, lw=lw, ls=ls, label=labels[name])
        else:
            ax.plot(s["curve_x"] * 100, s["curve_gain_per_1000"], color=GREY, lw=0.8, alpha=0.6,
                    label="Other uplift models" if name == [n for n in ho if n not in style][0] else None)
    ax.axvline(res["depth"] * 100, color=BLUE, ls=":", lw=1.2, label=f"Chosen depth ({res['depth'] * 100:.0f}%)")
    ax.set_xlabel("Share of customers e-mailed (ranked by score), %")
    ax.set_ylabel("Extra conversions per 1,000 customers")
    ax.set_title("Qini curves on the held-out half")
    ax.legend(fontsize=8, loc="lower right")
    ax = axes[1]
    depths = [d for d in res["depths"]]
    for name in [chosen, "response_model", "rule_of_thumb"]:
        c, lw, ls = style[name]
        ys = [ho[name]["uplift_per_1000_emails"][d] for d in depths]
        ax.plot(np.array(depths) * 100, ys, marker="o", color=c, lw=lw, label=labels[name])
    ax.axhline(res["holdout_overall_uplift_per_1000"], color="black", ls="--", lw=1.6, label="E-mail everyone")
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(res["depth"] * 100, color=BLUE, ls=":", lw=1.2)
    ax.set_xlabel("Share of customers e-mailed, %")
    ax.set_ylabel("Extra conversions per 1,000 e-mails sent")
    ax.set_title("Return per e-mail by targeting depth")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
