"""One command: python -m uplift.run   (fetches data, runs Parts 1-3, writes results/run_<time>/ and docs/ charts)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd

from . import observational as obs_mod
from . import part1, plots
from .data import features, load
from .fetch import SHA256 as DATA_SHA256
from .metrics import breakeven_cost_per_email, cumulative_gain, order_by_score
from .pipeline import holdout_summary, run_split

ROOT = Path(__file__).resolve().parent.parent
LABELS = {"t_logit": "T-learner (logistic)", "t_gb": "T-learner (gradient boosting)", "s_logit": "S-learner (logistic)",
          "class_transform": "Class transformation (logistic)", "x_learner": "X-learner (gradient boosting)",
          "response_model": "Response model (the common mistake)", "rule_of_thumb": "Rule of thumb (recent, high-value first)"}


def spend_uplift_per_1000(spend, t, score, depth: float) -> float:
    """Extra spend per 1,000 e-mails when the top `depth` share by score is e-mailed."""
    top = order_by_score(score, 0)[: int(np.ceil(depth * len(spend)))]
    s_top, t_top = spend[top], t[top]
    return 1000 * (s_top[t_top == 1].mean() - s_top[t_top == 0].mean())


def environment() -> dict:
    import platform
    import scipy, sklearn
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "scikit_learn": sklearn.__version__, "data_sha256": DATA_SHA256,
            "llm_models": "none (no LLM calls)"}


def clean(o):
    if isinstance(o, pd.DataFrame):
        return clean(o.to_dict(orient="records"))
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def part2(df: pd.DataFrame, truth: dict) -> dict:
    out = {}
    obs = obs_mod.build_observational(df, seed=7)
    X = features(obs)
    t = obs["email"].to_numpy()
    info = {
        "n_kept": len(obs), "share_emailed": float(t.mean()), "share_emailed_full_data": float(df["email"].mean()),
        "mean_recency_emailed": float(obs.loc[t == 1, "recency"].mean()),
        "mean_recency_not_emailed": float(obs.loc[t == 0, "recency"].mean()),
        "mean_history_emailed": float(obs.loc[t == 1, "history"].mean()),
        "mean_history_not_emailed": float(obs.loc[t == 0, "history"].mean()),
    }
    out["info"] = info
    for outcome in ["conversion", "spend"]:
        est = obs_mod.estimates(obs, outcome)
        ci = obs_mod.bootstrap_estimates(obs, outcome, n_boot=300, seed=0)
        tr = truth[outcome]
        spread = {k: [] for k in est}
        for s in range(100):
            o = obs_mod.build_observational(df, seed=1000 + s)
            for k, v in obs_mod.estimates(o, outcome).items():
                spread[k].append(v)
        out[outcome] = {
            "truth": tr["diff"], "truth_ci": [tr["ci_low"], tr["ci_high"]],
            "naive": est["naive"], "naive_ci": ci["naive"],
            "ipw_observed": est["ipw_observed"], "ipw_observed_ci": ci["ipw_observed"],
            "ipw_unclipped": est["ipw_unclipped"], "ipw_unclipped_ci": ci["ipw_unclipped"],
            "ipw_unclipped_overstatement_x": est["ipw_unclipped"] / tr["diff"],
            "ipw_hidden": est["ipw_hidden"], "ipw_hidden_ci": ci["ipw_hidden"],
            "ipw_hidden_recency": est["ipw_hidden_recency"], "ipw_hidden_recency_ci": ci["ipw_hidden_recency"],
            "ipw_hidden_recency_overstatement_x": est["ipw_hidden_recency"] / tr["diff"],
            "naive_overstatement_x": est["naive"] / tr["diff"],
            "ipw_observed_overstatement_x": est["ipw_observed"] / tr["diff"],
            "ipw_hidden_overstatement_x": est["ipw_hidden"] / tr["diff"],
            "seed_spread": spread,
            "seed_spread_summary": {k: {"mean": float(np.mean(v)), "p5": float(np.quantile(v, .05)),
                                        "p95": float(np.quantile(v, .95))} for k, v in spread.items()},
        }
        print(f"  part2 {outcome}: truth {tr['diff']:.5f} naive {est['naive']:.5f} ipw {est['ipw_observed']:.5f} "
              f"hidden-hist {est['ipw_hidden']:.5f} hidden-rec {est['ipw_hidden_recency']:.5f}", flush=True)
    return out


def bootstrap_part3(res: dict, n_boot: int = 500, seed: int = 0) -> dict:
    ho = res["holdout_df"]
    y, t, spend = ho["conversion"].to_numpy(), ho["email"].to_numpy(), ho["spend"].to_numpy()
    scores, depths, d = res["scores"], res["depths"], res["depth"]
    chosen = res["chosen"]
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in ["qini_" + n for n in scores] + ["all_per_1000", "spend_all_per_1000"]}
    be_depths = sorted({0.3, 0.5, d} - {1.0})
    for bd in be_depths:
        draws[f"breakeven_{bd}"] = []
    for n in scores:
        for dd in depths:
            draws[f"up_{n}_{dd}"] = []
        draws[f"spend_up_{n}_{d}"] = []
        draws[f"share_{n}"] = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        yb, tb, sb = y[idx], t[idx], spend[idx]
        draws["all_per_1000"].append(1000 * (yb[tb == 1].mean() - yb[tb == 0].mean()))
        draws["spend_all_per_1000"].append(1000 * (sb[tb == 1].mean() - sb[tb == 0].mean()))
        for n, s in scores.items():
            sc = s[idx]
            summ = holdout_summary(yb, tb, sc, depths)
            draws["qini_" + n].append(summ["qini"])
            for dd in depths:
                draws[f"up_{n}_{dd}"].append(summ["uplift_per_1000_emails"][dd])
            draws[f"spend_up_{n}_{d}"].append(spend_uplift_per_1000(sb, tb, sc, d))
            f, g = cumulative_gain(yb, tb, sc, fractions=np.array([d, 1.0]))
            draws[f"share_{n}"].append(g[0] / g[1] if g[1] != 0 else np.nan)
            if n == chosen:
                for bd in be_depths:
                    draws[f"breakeven_{bd}"].append(breakeven_cost_per_email(sb, tb, sc, bd))
    q = lambda v: [float(np.nanquantile(v, 0.025)), float(np.nanquantile(v, 0.975))]
    out = {k: q(v) for k, v in draws.items()}
    diff = lambda a, b: q(np.array(a) - np.array(b))
    out["diff_qini_chosen_minus_response"] = diff(draws[f"qini_{chosen}"], draws["qini_response_model"])
    out["diff_qini_chosen_minus_rule"] = diff(draws[f"qini_{chosen}"], draws["qini_rule_of_thumb"])
    out["diff_up_chosen_minus_all"] = diff(draws[f"up_{chosen}_{d}"], draws["all_per_1000"])
    out["diff_up_chosen_minus_response"] = diff(draws[f"up_{chosen}_{d}"], draws[f"up_response_model_{d}"])
    out["diff_up_chosen_minus_rule"] = diff(draws[f"up_{chosen}_{d}"], draws[f"up_rule_of_thumb_{d}"])
    out["diff_spend_up_chosen_minus_all"] = diff(draws[f"spend_up_{chosen}_{d}"], draws["spend_all_per_1000"])
    out["prob_chosen_beats_all"] = float(np.mean(np.array(draws[f"up_{chosen}_{d}"]) > np.array(draws["all_per_1000"])))
    out["prob_chosen_beats_response"] = float(np.mean(np.array(draws[f"up_{chosen}_{d}"]) > np.array(draws[f"up_response_model_{d}"])))
    out["prob_qini_chosen_gt_zero"] = float(np.mean(np.array(draws[f"qini_{chosen}"]) > 0))
    return out


def compact_split(res: dict) -> dict:
    """Drop the big arrays so the robustness splits stay small in the JSON."""
    return {"seed": res["seed"], "chosen": res["chosen"], "depth": res["depth"], "oof_qini": res["oof_qini"],
            "holdout_overall_uplift_per_1000": res["holdout_overall_uplift_per_1000"],
            "holdout": {n: {"qini": s["qini"], "uplift_per_1000_emails": s["uplift_per_1000_emails"]}
                        for n, s in res["holdout"].items()}}


def write_summary(path: Path, r: dict):
    p1, p2, p3 = r["part1"], r["part2"], r["part3"]
    L = ["# Run summary", "", f"Run id: {r['run_id']}", f"Protocol SHA-256: {r['protocol_sha256']}", ""]
    L += ["## Part 1: effects vs No E-Mail", "", pd.DataFrame(p1["effects"]).round(5).to_markdown(index=False), "",
          "Mens vs Womens e-mail", "", pd.DataFrame(p1["mens_vs_womens"]).round(5).to_markdown(index=False), "",
          "Minimum detectable effect (80% power, alpha 0.05)", "", pd.DataFrame(p1["mde"]).round(5).to_markdown(index=False), "",
          "Naive vs incremental", "", pd.DataFrame(p1["naive_vs_incremental"]).round(4).T.to_markdown(), "",
          "Balance", "", pd.DataFrame(p1["balance"]).round(4).to_markdown(index=False), ""]
    L += ["## Part 2", "", json.dumps({k: v for k, v in p2.items() if k == "info"}, indent=1)]
    for o in ["conversion", "spend"]:
        d = {k: v for k, v in p2[o].items() if k != "seed_spread"}
        L += ["", o, "", "```", json.dumps(d, indent=1), "```"]
    L += ["", "## Part 3", "", f"Chosen model: {p3['chosen']}  depth: {p3['depth']}", "", "OOF qini (train)", "",
          json.dumps(p3["oof_qini"], indent=1), "", "Holdout", ""]
    rows = []
    for n, s in p3["holdout"].items():
        row = {"scorer": n, "qini": s["qini"]}
        for d, v in s["uplift_per_1000_emails"].items():
            row[f"per1000@{d}"] = v
        rows.append(row)
    L += [pd.DataFrame(rows).round(3).to_markdown(index=False), "", "Bootstrap (95% intervals)", "", "```",
          json.dumps(p3["bootstrap"], indent=1), "```", "", "Robustness splits", "", "```",
          json.dumps(r["robustness"], indent=1), "```"]
    path.write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-robustness", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    df = load()
    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    out_dir = ROOT / "results" / run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    (ROOT / "docs").mkdir(exist_ok=True)
    proto = (ROOT / "eval" / "PROTOCOL.md").read_bytes()
    print(f"{run_id}: {len(df)} rows", flush=True)

    print("Part 1", flush=True)
    eff = part1.effects(df)
    p1 = {"effects": eff, "mens_vs_womens": part1.mens_vs_womens(df), "mde": part1.mde_table(df),
          "naive_vs_incremental": part1.naive_vs_incremental(df), "balance": part1.balance(df),
          "arm_sizes": df["segment"].value_counts().to_dict(), "pooled": part1.pooled_effects(df),
          "heterogeneity": part1.heterogeneity(df)}
    truth = p1["pooled"]

    print("Part 2", flush=True)
    p2 = part2(df, truth)

    print("Part 3", flush=True)
    res = run_split(df, seed=42)
    boot = bootstrap_part3(res)
    p3 = {k: res[k] for k in ["chosen", "depth", "depth_info", "oof_qini", "holdout_overall_uplift_per_1000", "n_train", "n_holdout"]}
    p3["holdout"] = {n: {"qini": s["qini"], "uplift_per_1000_emails": s["uplift_per_1000_emails"],
                         "curve_x": s["curve_x"], "curve_gain_per_1000": s["curve_gain_per_1000"]}
                     for n, s in res["holdout"].items()}
    p3["bootstrap"] = boot
    chosen = res["chosen"]
    ho = res["holdout_df"]
    p3["holdout_arm_sizes"] = ho["segment"].value_counts().to_dict()
    p3["holdout_conversions"] = {"emailed": int(ho.loc[ho.email == 1, "conversion"].sum()),
                                 "control": int(ho.loc[ho.email == 0, "conversion"].sum())}

    # secondary outcome: spend per 1,000 e-mails at the chosen depth, same scores
    ys, ts = ho["spend"].to_numpy(), ho["email"].to_numpy()
    sec = {}
    for n in ["response_model", "rule_of_thumb", chosen]:
        sec[n] = spend_uplift_per_1000(ys, ts, res["scores"][n], res["depth"])
    sec["all"] = 1000 * (ys[ts == 1].mean() - ys[ts == 0].mean())
    p3["spend_per_1000_emails_at_depth"] = sec
    p3["breakeven_cost_per_email"] = {str(bd): breakeven_cost_per_email(ys, ts, res["scores"][chosen], bd)
                                      for bd in sorted({0.3, 0.5, res["depth"]} - {1.0})}

    robustness = {}
    if not args.skip_robustness:
        for s in range(1, 6):
            print(f"Robustness split {s}", flush=True)
            robustness[str(s)] = compact_split(run_split(df, seed=s, verbose=False))

    tally = {"splits": 1 + len(robustness), "chosen_beats_response_qini": 0, "chosen_beats_rule_qini": 0,
             "chosen_beats_all_by_0.2": 0, "chosen_qini_negative": 0}
    for v in [compact_split(res)] + list(robustness.values()):
        c, h, dd = v["chosen"], v["holdout"], v["depth"]
        tally["chosen_beats_response_qini"] += h[c]["qini"] > h["response_model"]["qini"]
        tally["chosen_beats_rule_qini"] += h[c]["qini"] > h["rule_of_thumb"]["qini"]
        tally["chosen_beats_all_by_0.2"] += h[c]["uplift_per_1000_emails"][dd] - v["holdout_overall_uplift_per_1000"] > 0.2
        tally["chosen_qini_negative"] += h[c]["qini"] < 0
    p3["split_tally"] = tally
    result = {"run_id": run_id, "protocol_sha256": hashlib.sha256(proto).hexdigest(), "part1": p1, "part2": p2,
              "part3": p3, "robustness": robustness, "environment": environment(), "runtime_seconds": None}
    plots.effect_sizes(eff, ROOT / "docs" / "effect_sizes.png")
    plots.bias_chart(p2, ROOT / "docs" / "bias_observational_vs_randomised.png")
    plots.qini_chart(res, LABELS, ROOT / "docs" / "qini_curves.png")
    result["runtime_seconds"] = round(time.time() - t0, 1)
    result = clean(result)
    (out_dir / "results.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    write_summary(out_dir / "summary.md", result)
    for png in (ROOT / "docs").glob("*.png"):
        (out_dir / png.name).write_bytes(png.read_bytes())
    print(f"done in {result['runtime_seconds']}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
