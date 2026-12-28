"""Export one synthetic field and its five signals for the website figure.

    python docs/export_directions.py path/to/directions.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from signal_search.data import make_panel  # noqa: E402
from signal_search.operators import DIRECTIONS  # noqa: E402

FIELD, STOCK, START, DAYS = 0, 0, 300, 120

panel = make_panel(seed=0)
x = panel.fields[FIELD]
days = slice(START, START + DAYS)
peers = np.flatnonzero((panel.groups == panel.groups[STOCK]) & (np.arange(x.shape[1]) != STOCK))
signals = {}
for name, direction in DIRECTIONS.items():
    values = direction(x, panel.groups)[days, STOCK]
    assert np.isfinite(values).all(), name
    signals[name] = {"question": direction.__doc__.split("?")[0] + "?",
                     "values": np.round(values, 3).tolist()}
out = {"seed": 0, "field": FIELD, "stock": STOCK, "start_day": START, "days": DAYS,
       "target": np.round(x[days, STOCK], 3).tolist(),
       "peers": np.round(x[days][:, peers].T, 2).tolist(),
       "signals": signals}
Path(sys.argv[1]).write_text(json.dumps(out, separators=(",", ":")) + "\n", encoding="utf-8")
print(len(peers), "peers;", {k: (min(v["values"]), max(v["values"])) for k, v in signals.items()})
