from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import r2_score, mean_absolute_percentage_error


@dataclass
class RidgeMMMResult:
    model: Ridge
    alpha: float
    coefs: pd.Series
    intercept: float
    pred_train: np.ndarray
    pred_test: np.ndarray
    metrics: Dict[str, float]


def time_series_ridge_cv(X: pd.DataFrame, y: pd.Series, alpha_grid: List[float], n_splits: int) -> float:
    tss = TimeSeriesSplit(n_splits=n_splits)
    mean_scores = {}
    for alpha in alpha_grid:
        scores = []
        for train_idx, val_idx in tss.split(X):
            X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
            mdl = Ridge(alpha=alpha, random_state=0)
            mdl.fit(X_tr, y_tr)
            y_hat = mdl.predict(X_val)
            score = r2_score(y_val, y_hat)
            scores.append(score)
        mean_scores[alpha] = float(np.nanmean(scores))
    best_alpha = max(mean_scores, key=mean_scores.get)
    return float(best_alpha)


def fit_ridge_mmm(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series, alpha_grid: List[float], n_splits: int) -> RidgeMMMResult:
    best_alpha = time_series_ridge_cv(X_train, y_train, alpha_grid=alpha_grid, n_splits=n_splits)
    model = Ridge(alpha=best_alpha, random_state=0)
    model.fit(X_train, y_train)

    pred_train = model.predict(X_train)
    pred_test = model.predict(X_test)

    metrics = {
        "train_r2": float(r2_score(y_train, pred_train)),
        "test_r2": float(r2_score(y_test, pred_test)),
        "test_mape": float(mean_absolute_percentage_error(y_test, pred_test)),
    }

    coefs = pd.Series(model.coef_, index=X_train.columns).sort_values(ascending=False)

    return RidgeMMMResult(
        model=model,
        alpha=float(best_alpha),
        coefs=coefs,
        intercept=float(model.intercept_),
        pred_train=pred_train,
        pred_test=pred_test,
        metrics=metrics,
    )

