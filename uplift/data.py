"""Load the Hillstrom data and build model features."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .fetch import RAW, fetch

ARMS = ["No E-Mail", "Mens E-Mail", "Womens E-Mail"]
OUTCOMES = ["visit", "conversion", "spend"]


def load() -> pd.DataFrame:
    path = fetch() if not RAW.exists() else RAW
    df = pd.read_csv(path)
    df["email"] = (df["segment"] != "No E-Mail").astype(int)
    return df


def features(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric feature matrix. history_segment is dropped (it is a bucket of history)."""
    out = pd.DataFrame(
        {
            "recency": df["recency"].astype(float),
            "log_history": np.log1p(df["history"].astype(float)),
            "mens": df["mens"].astype(float),
            "womens": df["womens"].astype(float),
            "newbie": df["newbie"].astype(float),
        },
        index=df.index,
    )
    for col in ["zip_code", "channel"]:
        dummies = pd.get_dummies(df[col], prefix=col, dtype=float)
        # Fixed column order so models see the same layout on any subset
        out = out.join(dummies[sorted(dummies.columns)])
    return out


def train_holdout_split(df: pd.DataFrame, seed: int = 42):
    """50/50 split stratified on the three arms. Returns (train_index, holdout_index)."""
    tr, ho = train_test_split(df.index.to_numpy(), test_size=0.5, stratify=df["segment"], random_state=seed)
    return np.sort(tr), np.sort(ho)
