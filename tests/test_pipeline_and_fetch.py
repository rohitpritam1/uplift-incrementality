import numpy as np
import pandas as pd
import pytest

from uplift import fetch
from uplift.pipeline import COVERAGE, DEPTH_GRID, choose_depth, run_split
from uplift.metrics import cumulative_gain


def _toy(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    t = (rng.random(n) < 2 / 3).astype(int)
    score = rng.normal(size=n)
    y = (rng.random(n) < 0.05 + 0.10 * t * (score > 0)).astype(int)
    return y, t, score


def test_choose_depth_is_smallest_grid_point_reaching_90_percent_of_peak():
    y, t, score = _toy()
    depth, info = choose_depth(y, t, score)
    f, g = cumulative_gain(y, t, score, fractions=DEPTH_GRID)
    ok = f[g >= COVERAGE * g.max()]
    assert depth == ok.min()
    assert depth in DEPTH_GRID
    assert info["peak"] == pytest.approx(g.max())


def _fake_frame(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    seg = rng.choice(["No E-Mail", "Mens E-Mail", "Womens E-Mail"], n)
    df = pd.DataFrame({
        "recency": rng.integers(1, 13, n), "history": rng.gamma(2.0, 100, n),
        "mens": rng.integers(0, 2, n), "womens": rng.integers(0, 2, n), "newbie": rng.integers(0, 2, n),
        "zip_code": rng.choice(["Urban", "Rural", "Surburban"], n),
        "channel": rng.choice(["Web", "Phone", "Multichannel"], n),
        "segment": seg, "email": (seg != "No E-Mail").astype(int),
    })
    df["conversion"] = (rng.random(n) < 0.02 + 0.02 * df["email"]).astype(int)
    df["spend"] = df["conversion"] * rng.gamma(2.0, 50, n)
    df["visit"] = df["conversion"]
    return df


def test_model_and_depth_choice_do_not_depend_on_holdout_outcomes():
    """The main rigour claim: permuting holdout outcomes must not change the chosen model, depth or train scores."""
    from uplift.data import train_holdout_split
    df = _fake_frame()
    a = run_split(df, seed=3, verbose=False)
    _, ho = train_holdout_split(df, 3)
    df2 = df.copy()
    rng = np.random.default_rng(1)
    for col in ["conversion", "spend"]:
        df2.loc[ho, col] = rng.permutation(df2.loc[ho, col].to_numpy())
    b = run_split(df2, seed=3, verbose=False)
    assert a["chosen"] == b["chosen"]
    assert a["depth"] == b["depth"]
    assert a["oof_qini"] == b["oof_qini"]
    # the holdout scores themselves come from models fitted on train only, so they are identical too
    for name in a["scores"]:
        assert np.allclose(a["scores"][name], b["scores"][name]), name


def test_verify_accepts_matching_and_rejects_changed_data():
    data = b"a,b\n1,2\n"
    fetch.verify(data, fetch.sha256_of(data))
    with pytest.raises(ValueError):
        fetch.verify(data + b"x", fetch.sha256_of(data))


def test_local_copy_matches_pinned_sha_when_present():
    if fetch.RAW.exists():
        fetch.verify(fetch.RAW.read_bytes())
