import numpy as np
import pytest

from signal_search.data import PLANTED, make_panel
from signal_search.evaluate import evaluate, orthogonalize
from signal_search.operators import DIRECTIONS, standardize
from signal_search.search import Candidate, direction_search, recycle_search, select


@pytest.fixture(scope="module")
def panel():
    return make_panel(seed=1, days=400, stocks=60, n_fields=18)


@pytest.mark.parametrize("name", DIRECTIONS)
def test_operators_do_not_look_ahead(panel, name):
    """Changing the future must not change today's signal."""
    x = panel.fields[0]
    changed = x.copy()
    changed[300:] += 100.0
    before = DIRECTIONS[name](x, panel.groups)[:300]
    after = DIRECTIONS[name](changed, panel.groups)[:300]
    np.testing.assert_allclose(before, after, equal_nan=True)


def test_own_past_matches_a_direct_regression(panel):
    x, t, w = panel.fields[0], 200, 60
    y, lag = x[t - w + 1:t + 1, 0], x[t - w:t, 0]
    slope, intercept = np.polyfit(lag, y, 1)
    expected = y[-1] - (slope * lag[-1] + intercept)
    got = DIRECTIONS["own_past"](x, panel.groups, w)[t, 0]
    assert got == pytest.approx(expected, abs=1e-6)


def test_evaluation_is_dollar_neutral_and_sign_symmetric(panel):
    signal = panel.fields[0]
    assert np.abs(standardize(signal).sum(axis=1)).max() < 1e-9
    assert evaluate(signal, panel.returns).sharpe == pytest.approx(-evaluate(-signal, panel.returns).sharpe)


def test_orthogonalize_removes_what_is_already_accepted(panel):
    a, b = panel.fields[0], panel.fields[0] + panel.fields[1]
    residual = orthogonalize(b, [a])
    assert np.abs((residual * standardize(a)).mean(axis=1)).max() < 1e-9


def test_direction_search_visits_every_cell_once(panel):
    cells = [c.cell for c, _ in direction_search(panel)]
    assert len(cells) == len(set(cells)) == len(panel.fields) * len(DIRECTIONS)


def test_recycle_search_respects_the_budget(panel):
    assert len(recycle_search(panel, budget=30)) == 30


def test_a_repeated_signal_is_rejected(panel):
    field, direction = PLANTED[0]
    first, second = Candidate(field, direction, 60), Candidate(field, direction, 60, -1)
    chosen = select([(first, 3.0), (second, 2.9)], panel, min_sharpe=0.1)
    assert len(chosen) <= 1


def test_strong_planted_signal_is_found():
    strong = make_panel(seed=2, days=500, stocks=80, n_fields=18, strength=0.15)
    best = max(direction_search(strong), key=lambda r: r[1])[0]
    assert best.cell in set(PLANTED)
