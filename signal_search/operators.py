"""Panel operators and the five idea directions.

Every operator uses only data up to and including day t.
Arrays have shape (days, stocks).
"""
import numpy as np


def standardize(x):
    """Cross-sectional z-score; days without data become zero."""
    x = np.where(np.isfinite(x), x, np.nan)
    empty = np.isnan(x).all(axis=1)
    x = np.where(empty[:, None], 0.0, x)
    centered = x - np.nanmean(x, axis=1, keepdims=True)
    scale = np.nanstd(centered, axis=1, keepdims=True)
    return np.nan_to_num(centered / np.where(scale > 1e-12, scale, 1.0))


def rolling_mean(x, window):
    total = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), x]), axis=0)
    out = np.full_like(x, np.nan)
    out[window - 1:] = (total[window:] - total[:-window]) / window
    return out


def group_mean(x, groups):
    out = np.empty_like(x)
    for g in np.unique(groups):
        out[:, groups == g] = x[:, groups == g].mean(axis=1, keepdims=True)
    return out


def own_level(x, groups, window=60):
    """Is it above or below its own normal?"""
    mean = rolling_mean(x, window)
    var = rolling_mean(x**2, window) - mean**2
    return (x - mean) / np.sqrt(np.maximum(var, 1e-12))


def peer_level(x, groups, window=1):
    """Is it above or below its peers?"""
    return rolling_mean(x - group_mean(x, groups), window)


def own_change(x, groups, window=10):
    """Is it speeding up or slowing down?"""
    out = np.full_like(x, np.nan)
    out[window:] = x[window:] - x[:-window]
    return out


def own_past(x, groups, window=60):
    """What is left after its own past explains it? (rolling AR(1) residual)"""
    lag = np.vstack([x[:1], x[:-1]])
    mx, ml = rolling_mean(x, window), rolling_mean(lag, window)
    cov = rolling_mean(x * lag, window) - mx * ml
    var = rolling_mean(lag**2, window) - ml**2
    return x - mx - cov / np.maximum(var, 1e-12) * (lag - ml)


def peer_relation(x, groups, window=60):
    """What is left after its peers explain it? (rolling beta to the peer mean)"""
    peers = group_mean(x, groups)
    mx, mp = rolling_mean(x, window), rolling_mean(peers, window)
    cov = rolling_mean(x * peers, window) - mx * mp
    var = rolling_mean(peers**2, window) - mp**2
    return x - mx - cov / np.maximum(var, 1e-12) * (peers - mp)


DIRECTIONS = {
    "own_level": own_level,
    "peer_level": peer_level,
    "own_change": own_change,
    "own_past": own_past,
    "peer_relation": peer_relation,
}
