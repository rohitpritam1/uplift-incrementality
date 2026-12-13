"""Part 3 pipeline: fit uplift models on train, choose on train only, score the holdout once."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .data import features, train_holdout_split
from .metrics import cumulative_gain, order_by_score, qini_coefficient, uplift_at_k
from .models import ResponseModel, candidates, rule_of_thumb_score

DEPTH_GRID = np.round(np.arange(0.05, 1.0001, 0.05), 2)
REPORT_DEPTHS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
COVERAGE = 0.90


def oof_scores(model_name: str, X: pd.DataFrame, y: np.ndarray, t: np.ndarray, seed: int = 42,
               repeats: int = 3) -> np.ndarray:
    """5-fold out-of-fold uplift scores on the training half, averaged over 3 repeated fold assignments."""
    out = np.zeros(len(X))
    strat = t * 2 + y
    for r in range(repeats):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed + r).split(X, strat):
            m = candidates()[model_name].fit(X.iloc[tr], y[tr], t[tr])
            out[te] += m.score(X.iloc[te]) / repeats
    return out


def choose_depth(y, t, oof) -> tuple[float, dict]:
    """Smallest depth on the 5% grid whose cumulative gain reaches COVERAGE of the peak over the grid."""
    f, g = cumulative_gain(y, t, oof, fractions=DEPTH_GRID)
    peak = g.max()
    depth = float(f[np.argmax(g >= COVERAGE * peak)])
    return depth, {"grid": f.tolist(), "gain": g.tolist(), "peak": float(peak)}


def holdout_summary(y, t, score, depths, seed: int = 0) -> dict:
    """All holdout metrics for one scorer, computed from a single ordering."""
    order = order_by_score(score, seed)
    f, g = cumulative_gain(y, t, score, order=order)
    return {
        "qini": qini_coefficient(y, t, score, order=order),
        "curve_x": f, "curve_gain_per_1000": g / len(y) * 1000,
        "uplift_per_1000_emails": {d: 1000 * uplift_at_k(y, t, score, d, order=order) for d in depths},
    }


def run_split(df: pd.DataFrame, seed: int = 42, verbose: bool = True) -> dict:
    tr, ho = train_holdout_split(df, seed)
    X = features(df)
    tr_df, ho_df = df.loc[tr], df.loc[ho]
    Xtr, Xho = X.loc[tr], X.loc[ho]
    ytr, ttr = tr_df["conversion"].to_numpy(), tr_df["email"].to_numpy()
    yho, tho = ho_df["conversion"].to_numpy(), ho_df["email"].to_numpy()

    # 1. choose model and depth on train out-of-fold scores only
    oof, oof_qini = {}, {}
    for name in candidates():
        oof[name] = oof_scores(name, Xtr, ytr, ttr, seed)
        oof_qini[name] = qini_coefficient(ytr, ttr, oof[name])
        if verbose:
            print(f"  [seed {seed}] OOF qini {name}: {oof_qini[name]:.3f}", flush=True)
    chosen = max(oof_qini, key=oof_qini.get)
    depth, depth_info = choose_depth(ytr, ttr, oof[chosen])

    # 2. fit on all of train, score holdout once
    scores = {}
    models = {}
    for name in candidates():
        models[name] = candidates()[name].fit(Xtr, ytr, ttr)
        scores[name] = models[name].score(Xho)
    resp = ResponseModel().fit(Xtr, ytr, ttr)
    scores["response_model"] = resp.score(Xho)
    scores["rule_of_thumb"] = rule_of_thumb_score(ho_df)

    depths = sorted(set(REPORT_DEPTHS + [depth]))
    summaries = {name: holdout_summary(yho, tho, s, depths) for name, s in scores.items()}
    return {
        "seed": seed, "n_train": len(tr), "n_holdout": len(ho), "chosen": chosen, "depth": depth,
        "depth_info": depth_info, "oof_qini": oof_qini, "depths": depths,
        "holdout": summaries, "scores": scores,
        "holdout_df": ho_df[["conversion", "spend", "email", "segment"]].reset_index(drop=True),
        "holdout_overall_uplift_per_1000": 1000 * (yho[tho == 1].mean() - yho[tho == 0].mean()),
    }
