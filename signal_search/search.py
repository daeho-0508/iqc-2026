"""Two search procedures that share one evaluation budget.

direction_search: visit every (field, idea direction) cell once.
recycle_search:   keep the best candidates and mutate them (a genetic search).
"""
from dataclasses import dataclass

import numpy as np

from .evaluate import evaluate, orthogonalize
from .operators import DIRECTIONS, standardize

WINDOWS = {"own_level": (40, 60, 90), "peer_level": (1, 3, 5), "own_change": (5, 10, 15),
           "own_past": (40, 60, 90), "peer_relation": (40, 60, 90)}


@dataclass(frozen=True)
class Candidate:
    field: int
    direction: str
    window: int
    sign: int = 1

    @property
    def cell(self):
        """Same field and same direction means same idea, whatever the window is."""
        return self.field, self.direction

    def signal(self, panel):
        return self.sign * DIRECTIONS[self.direction](panel.fields[self.field], panel.groups, self.window)


def _probe(candidate, panel):
    """Evaluate once and keep the sign that worked in the search period."""
    sharpe = evaluate(candidate.signal(panel), panel.returns).sharpe
    if sharpe < 0:
        candidate = Candidate(candidate.field, candidate.direction, candidate.window, -candidate.sign)
    return candidate, abs(sharpe)


def direction_search(panel):
    return [_probe(Candidate(f, d, WINDOWS[d][1]), panel)
            for f in range(len(panel.fields)) for d in DIRECTIONS]


def recycle_search(panel, budget, seed=0, population=12, elites=4, fresh=2):
    rng = np.random.default_rng(seed)

    def random_candidate():
        d = str(rng.choice(list(DIRECTIONS)))
        return Candidate(int(rng.integers(len(panel.fields))), d, int(rng.choice(WINDOWS[d])))

    def mutate(c):
        kind = rng.integers(3)
        field, d = c.field, c.direction
        if kind == 0:
            field = int(rng.integers(len(panel.fields)))
        elif kind == 1:
            d = str(rng.choice(list(DIRECTIONS)))
        return Candidate(field, d, int(rng.choice(WINDOWS[d])))

    results = [_probe(random_candidate(), panel) for _ in range(population)]
    while len(results) < budget:
        best = sorted(results, key=lambda r: -r[1])[:elites]
        batch = [mutate(best[int(rng.integers(len(best)))][0]) for _ in range(population - fresh)]
        batch += [random_candidate() for _ in range(fresh)]
        results += [_probe(c, panel) for c in batch[: budget - len(results)]]
    return results


def select(results, panel, k=4, min_sharpe=1.0, diversify=True):
    """Pick up to k signals by search-period Sharpe.

    With diversify=True, a candidate must still work after everything already
    accepted has been removed from it.
    """
    accepted, signals = [], []
    for candidate, _ in sorted(results, key=lambda r: -r[1]):
        if len(accepted) == k:
            break
        if candidate in accepted:
            continue
        signal = standardize(candidate.signal(panel))
        tested = orthogonalize(signal, signals) if diversify else signal
        if evaluate(tested, panel.returns).sharpe < min_sharpe:
            continue
        accepted.append(candidate)
        signals.append(signal)
    return accepted
