from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass
class SyntheticConfig:
    start_date: str
    periods: int
    freq: str
    channels: List[Dict[str, float]]
    include_price_discount: bool
    include_distribution: bool
    include_competitor_activity: bool
    random_seed: int = 42


def _seasonality(num_weeks: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    weeks = np.arange(num_weeks)
    annual = 0.15 * np.sin(2 * np.pi * weeks / 52)
    quarterly = 0.05 * np.sin(2 * np.pi * weeks / 13 + 1.2)
    noise = rng.normal(0, 0.01, size=num_weeks)
    return annual + quarterly + noise


def _generate_media_spend(num_weeks: int, rng: np.random.Generator, level: float) -> np.ndarray:
    trend = np.linspace(0.8, 1.2, num_weeks)
    weekly = rng.gamma(shape=2.0, scale=level, size=num_weeks) * trend
    return weekly


def _generate_trade_promo(num_weeks: int, rng: np.random.Generator) -> np.ndarray:
    # Pulsed promotions with some clustering
    prob = 0.20
    active = rng.random(num_weeks) < prob
    # increase clustering by making active weeks bleed into neighbors
    for i in range(2, num_weeks - 2):
        if active[i] and rng.random() < 0.5:
            active[i - 1] = True
            active[i + 1] = True
    return active.astype(float) * rng.uniform(0.7, 1.3, size=num_weeks)


def _generate_controls(num_weeks: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    price_discount = rng.uniform(0.05, 0.25, size=num_weeks)
    distribution = rng.normal(0.92, 0.03, size=num_weeks).clip(0.85, 0.99)
    competitor = rng.normal(0.0, 1.0, size=num_weeks)
    # add some weekly persistence to competitor index
    for i in range(1, num_weeks):
        competitor[i] = 0.7 * competitor[i - 1] + 0.3 * competitor[i]
    return price_discount, distribution, competitor


def generate_synthetic_dataframe(cfg: SyntheticConfig) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.random_seed)
    index = pd.date_range(start=cfg.start_date, periods=cfg.periods, freq=cfg.freq)
    n = cfg.periods

    season = _seasonality(n, seed=cfg.random_seed + 1)
    base_demand = 10000 * (1.0 + season)

    data = {
        "week": index,
    }

    # Media channels synthetic spends
    for ch in cfg.channels:
        name = ch["name"]
        level = {"tv": 12000, "digital": 9000, "search": 4000, "social": 6000, "ooh": 3000, "trade": 2000}.get(name, 3000)
        spend = _generate_media_spend(n, rng, level=level)
        data[f"spend_{name}"] = spend

    # Trade promos are more pulsed
    if any(ch["name"] == "trade" for ch in cfg.channels):
        data["spend_trade"] = _generate_trade_promo(n, rng) * 8000

    if cfg.include_price_discount:
        price_discount, distribution, competitor = _generate_controls(n, rng)
        data["price_discount"] = price_discount
        if cfg.include_distribution:
            data["distribution"] = distribution
        if cfg.include_competitor_activity:
            data["competitor_index"] = competitor

    df = pd.DataFrame(data)

    # Construct sales response with latent true coefficients
    true_coefs = {
        "tv": 0.005,
        "digital": 0.006,
        "search": 0.012,
        "social": 0.007,
        "ooh": 0.004,
        "trade": 0.020,
    }

    media_effect = np.zeros(n)
    for ch in cfg.channels:
        name = ch["name"]
        spend_col = f"spend_{name}"
        if spend_col in df:
            media_effect += true_coefs.get(name, 0.005) * np.sqrt(df[spend_col].values)

    controls_effect = 0.0
    if cfg.include_price_discount:
        controls_effect += 3000 * df["price_discount"].values
    if cfg.include_distribution and "distribution" in df:
        controls_effect += 8000 * (df["distribution"].values - 0.9)
    if cfg.include_competitor_activity and "competitor_index" in df:
        controls_effect += -200 * df["competitor_index"].values

    noise = rng.normal(0, 800, size=n)
    df["sales"] = (base_demand + media_effect + controls_effect + noise).clip(1000)

    return df


def save_dataframe(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)

