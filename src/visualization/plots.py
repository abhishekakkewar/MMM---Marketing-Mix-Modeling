from __future__ import annotations

from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_actual_vs_pred(df: pd.DataFrame, y: pd.Series, yhat: np.ndarray, title: str, path: str) -> None:
    plt.figure(figsize=(12, 4))
    plt.plot(df.index, y.values, label="Actual", lw=2)
    plt.plot(df.index, yhat, label="Predicted", lw=2)
    plt.title(title)
    plt.xlabel("Week")
    plt.ylabel("Sales")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_contributions(contrib_df: pd.DataFrame, title: str, path: str, top_n: int = 10) -> None:
    total = contrib_df.drop(columns=[c for c in ["predicted"] if c in contrib_df], errors="ignore").sum().sort_values(ascending=False)
    plt.figure(figsize=(10, 5))
    sns.barplot(x=total.head(top_n).values, y=total.head(top_n).index, orient="h")
    plt.title(title)
    plt.xlabel("Total contribution")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_feature_importance(coefs: pd.Series, title: str, path: str, top_n: int = 15) -> None:
    coef_sorted = coefs.sort_values()
    plt.figure(figsize=(10, 6))
    coef_sorted.tail(top_n).plot(kind="barh")
    plt.title(title)
    plt.xlabel("Coefficient")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

