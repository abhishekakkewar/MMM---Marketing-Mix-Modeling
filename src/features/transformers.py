from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd


def adstock_geometric(x: np.ndarray, alpha: float) -> np.ndarray:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0,1]")
    result = np.zeros_like(x, dtype=float)
    carry = 0.0
    for i, v in enumerate(x):
        carry = v + alpha * carry
        result[i] = carry
    return result


def hill_saturation(x: np.ndarray, alpha: float, gamma: float) -> np.ndarray:
    # Hill function: y = x^gamma / (alpha^gamma + x^gamma)
    x = np.clip(x, a_min=0.0, a_max=None)
    denom = (alpha ** gamma) + (np.power(x, gamma))
    # avoid division by zero
    denom = np.where(denom == 0, 1.0, denom)
    return np.power(x, gamma) / denom


def apply_channel_transforms(df: pd.DataFrame, channels: List[Dict]) -> pd.DataFrame:
    result = df.copy()
    for ch in channels:
        name = ch["name"]
        alpha = float(ch.get("adstock_alpha", 0.5))
        sat_alpha = float(ch.get("saturation_alpha", 1.0))
        sat_gamma = float(ch.get("saturation_gamma", 1.0))
        spend_col = f"spend_{name}"
        if spend_col not in result:
            continue
        ad = adstock_geometric(result[spend_col].values.astype(float), alpha=alpha)
        sat = hill_saturation(ad, alpha=sat_alpha, gamma=sat_gamma)
        result[f"{name}_adstock"] = ad
        result[f"{name}_sat"] = sat
    return result

