from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def build_feature_matrix(df: pd.DataFrame, channels: List[Dict]) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    feature_cols: List[str] = []
    for ch in channels:
        name = ch["name"]
        for suffix in ["adstock", "sat"]:
            col = f"{name}_{suffix}"
            if col in df:
                feature_cols.append(col)

    # Controls
    for ctl in ["price_discount", "distribution", "competitor_index"]:
        if ctl in df:
            feature_cols.append(ctl)

    X = df[feature_cols].copy()
    y = df["sales"].copy()
    return X, y, feature_cols


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), index=X_train.index, columns=X_train.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), index=X_test.index, columns=X_test.columns)
    return X_train_scaled, X_test_scaled, scaler

