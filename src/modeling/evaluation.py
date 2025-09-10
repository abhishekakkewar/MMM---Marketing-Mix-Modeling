from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd


def decompose_contributions(X: pd.DataFrame, coefs: pd.Series, intercept: float) -> pd.DataFrame:
    common_cols = [c for c in X.columns if c in coefs.index]
    beta = coefs[common_cols].values
    contrib = X[common_cols].values * beta
    contrib_df = pd.DataFrame(contrib, columns=common_cols, index=X.index)
    contrib_df["intercept"] = intercept
    contrib_df["predicted"] = contrib_df.sum(axis=1)
    return contrib_df


def summarize_channel_contributions(contrib_df: pd.DataFrame) -> pd.Series:
    # Sum across time then group media vs controls by prefix
    total = contrib_df.drop(columns=[c for c in ["predicted"] if c in contrib_df], errors="ignore").sum(axis=0)
    summary = {}
    for col, val in total.items():
        if col == "intercept":
            summary[col] = float(val)
        elif col.endswith("_adstock") or col.endswith("_sat"):
            ch = col.split("_")[0]
            summary[ch] = summary.get(ch, 0.0) + float(val)
        else:
            summary[col] = float(val)
    return pd.Series(summary).sort_values(ascending=False)

