"""Synthetic market panel with a few planted signals.

No real market or competition data is used. Because we know which signals were
planted, we can check whether a search procedure finds them or just fits noise.
"""
from dataclasses import dataclass

import numpy as np

from . import operators as op

# (field index, idea direction) pairs that truly predict next-day returns.
PLANTED = ((2, "own_level"), (7, "peer_level"), (11, "own_change"), (16, "own_past"))
# Field 3 is a noisy copy of field 2: it looks like a new signal but is not one.
TWIN = (3, 2)


@dataclass
class Panel:
    fields: np.ndarray   # (n_fields, days, stocks)
    returns: np.ndarray  # (days, stocks); returns[t] is earned after the signal at t
    groups: np.ndarray   # (stocks,) industry labels

    def split(self, day):
        """Return (search period, hold-out period)."""
        return (Panel(self.fields[:, :day], self.returns[:day], self.groups),
                Panel(self.fields[:, day:], self.returns[day:], self.groups))


def make_panel(seed=0, days=1500, stocks=200, n_fields=24, n_groups=10,
               strength=0.035, planted=PLANTED):
    rng = np.random.default_rng(seed)
    groups = np.arange(stocks) % n_groups
    shocks = rng.standard_normal((n_fields, days, stocks))
    shocks += 0.7 * rng.standard_normal((n_fields, days, n_groups))[:, :, groups]
    fields = np.empty_like(shocks)
    fields[:, 0] = shocks[:, 0]
    for t in range(1, days):
        fields[:, t] = 0.95 * fields[:, t - 1] + shocks[:, t]
    fields += 2.0 * rng.standard_normal((n_fields, 1, stocks))  # stock-specific level
    copy, source = TWIN
    fields[copy] = fields[source] + 1.0 * rng.standard_normal((days, stocks))

    returns = rng.standard_normal((days, stocks))
    returns += 0.5 * rng.standard_normal((days, n_groups))[:, groups]
    for index, direction in planted:
        signal = op.DIRECTIONS[direction](fields[index], groups)
        returns += strength * op.standardize(signal)
    return Panel(fields, 0.02 * returns, groups)
