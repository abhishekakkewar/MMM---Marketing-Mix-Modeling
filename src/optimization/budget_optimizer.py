from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass
class ChannelTransformParams:
    name: str
    adstock_alpha: float
    saturation_alpha: float
    saturation_gamma: float


def hill_response(spend: np.ndarray, alpha: float, gamma: float) -> np.ndarray:
    spend = np.clip(spend, 0.0, None)
    return np.power(spend, gamma) / (np.power(alpha, gamma) + np.power(spend, gamma))


def optimize_budget(total_budget: float, channel_params: List[ChannelTransformParams], coefficients: Dict[str, float], min_share: float, max_share: float, num_grid: int = 50) -> Dict[str, float]:
    # Simple grid-search allocation under share constraints maximizing predicted incremental sales
    shares = np.linspace(min_share, max_share, num_grid)
    # Ensure feasibility
    if min_share * len(channel_params) > 1.0:
        raise ValueError("Infeasible min_share across channels")

    best_score = -np.inf
    best_alloc: Dict[str, float] = {}

    # For small number of channels, grid over equal shares respecting constraints by normalizing vector
    # Sample random share vectors within bounds
    rng = np.random.default_rng(123)
    for _ in range(5000):
        vec = rng.uniform(min_share, max_share, size=len(channel_params))
        vec = vec / vec.sum()
        # rescale to exactly sum to 1 while staying within bounds
        if (vec < min_share - 1e-6).any() or (vec > max_share + 1e-6).any():
            continue
        alloc = {cp.name: total_budget * s for cp, s in zip(channel_params, vec)}
        # score via hill response scaled by coefficient of "{name}_sat" if available, else "{name}_adstock"
        score = 0.0
        for cp in channel_params:
            coef = coefficients.get(f"{cp.name}_sat", coefficients.get(f"{cp.name}_adstock", 0.0))
            resp = hill_response(np.array([alloc[cp.name]]), alpha=cp.saturation_alpha, gamma=cp.saturation_gamma)[0]
            score += coef * resp
        if score > best_score:
            best_score = score
            best_alloc = alloc

    return best_alloc

