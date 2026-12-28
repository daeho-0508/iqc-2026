"""Dollar-neutral evaluation of a signal, before trading costs."""
from dataclasses import dataclass

import numpy as np

from .operators import standardize


@dataclass
class Score:
    sharpe: float
    turnover: float
    daily: np.ndarray


def evaluate(signal, returns):
    weights = standardize(signal)
    gross = np.abs(weights).sum(axis=1, keepdims=True)
    weights = weights / np.where(gross > 0, gross, 1.0)
    daily = (weights * returns).sum(axis=1)
    std = daily.std()
    sharpe = float(daily.mean() / std * np.sqrt(252)) if std > 0 else 0.0
    turnover = float(np.abs(np.diff(weights, axis=0)).sum(axis=1).mean())
    return Score(sharpe, turnover, daily)


def orthogonalize(signal, accepted):
    """Remove the part of `signal` that already accepted signals explain, day by day."""
    y = standardize(signal)
    if not accepted:
        return y
    out = np.zeros_like(y)
    basis = np.stack([standardize(a) for a in accepted], axis=2)
    for t in range(len(y)):
        coef, *_ = np.linalg.lstsq(basis[t], y[t], rcond=None)
        out[t] = y[t] - basis[t] @ coef
    return out
