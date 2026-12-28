"""Compare search procedures on synthetic data. Writes results.json and docs/results.png."""
import argparse
import json

import numpy as np

from signal_search.data import PLANTED, make_panel
from signal_search.evaluate import evaluate
from signal_search.operators import standardize
from signal_search.search import direction_search, recycle_search, select


def summarize(chosen, train, test, planted):
    if not chosen:
        return dict(n=0, found=0, train=0.0, test=0.0)
    def combo(panel):
        return evaluate(sum(standardize(c.signal(panel)) for c in chosen), panel.returns).sharpe
    return dict(n=len(chosen), found=len({c.cell for c in chosen} & set(planted)),
                train=combo(train), test=combo(test))


def run(seed, planted=PLANTED):
    train, test = make_panel(seed, planted=planted).split(1000)
    grid = direction_search(train)
    recycled = recycle_search(train, budget=len(grid), seed=seed)
    return {
        "Recycle winners": summarize(select(recycled, train, diversify=False), train, test, planted),
        "Recycle + orthogonalize": summarize(select(recycled, train), train, test, planted),
        "Idea directions": summarize(select(grid, train, diversify=False), train, test, planted),
        "Idea directions + orthogonalize": summarize(select(grid, train), train, test, planted),
    }


def plot(table, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(table)[::-1]
    y = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.9), sharey=True)
    axes[0].barh(y, [table[n]["found"] for n in names], color="#4a4a4a", height=0.55)
    axes[0].set(xlim=(0, len(PLANTED)), xlabel=f"planted signals found (of {len(PLANTED)})", yticks=y, yticklabels=names)
    axes[1].barh(y + 0.18, [table[n]["train"] for n in names], color="#c4c4c4", height=0.32, label="search period")
    axes[1].barh(y - 0.18, [table[n]["test"] for n in names], color="#1f5a94", height=0.32, label="hold-out")
    axes[1].set_xlabel("Sharpe of the combined signal")
    axes[1].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=2)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()
    out = {}
    for label, planted in (("planted", PLANTED), ("noise only", ())):
        runs = [run(s, planted) for s in range(args.seeds)]
        out[label] = {m: {k: round(float(np.mean([r[m][k] for r in runs])), 2) for k in runs[0][m]} for m in runs[0]}
        print(f"\n{label} ({args.seeds} seeds)\n{'method':34}{'chosen':>8}{'found':>8}{'search':>8}{'hold-out':>10}")
        for m, v in out[label].items():
            print(f"{m:34}{v['n']:8.2f}{v['found']:8.2f}{v['train']:8.2f}{v['test']:10.2f}")
    with open("results.json", "w") as f:
        json.dump({"seeds": args.seeds, **out}, f, indent=2)
    plot(out["planted"], "docs/results.png")
