# International Quant Championship 2026

Our Hanyang University team won the Korean national round and was one of 13 teams in the Global Finals of WorldQuant's IQC 2026 ([finalist announcement](https://finance.yahoo.com/technology/ai/articles/13-teams-advance-global-finals-120000781.html)). This repository explains how we searched for signals and tests that idea on synthetic data.

## Problem

Participants write formulas that rank stocks each day, and the platform scores them. We first asked a language model for new formulas. It kept returning to popular ideas, and building on past winners made our signals more alike.

We could not change how the model thinks, so we changed where it looks.

## Approach

For each data field, the agent answers five separate questions instead of one open one.

| Idea direction | Question |
|:--|:--|
| Own level | Is it above or below its own normal? |
| Peer level | Is it above or below its peers? |
| Own change | Is it speeding up or slowing down? |
| Own past | What is left after its own past explains it? |
| Peer relation | What is left after its peers explain it? |

1. **Explore (agent).** Try every direction for a field and keep the one that shows a signal.
2. **Sharpen (people).** Explain why the signal should exist, and add the condition under which it should hold.
3. **Check.** Change the stock universe, parameters, and operators. A signal that breaks easily is dropped.
4. **Remove overlap.** If an earlier signal uses the same data and the same direction, keep only the part it does not explain.

## Does splitting the search help?

The competition could not answer this, because our process, data, and experience all changed at the same time. So I built a small synthetic market with four planted signals and gave each search the same 120 evaluations.

![Planted signals found, and Sharpe in the search and hold-out periods](docs/results.png)

| Search | Planted signals found (of 4) | Hold-out Sharpe |
|:--|--:|--:|
| Recycle winners | 0.80 | 7.19 |
| Recycle winners, remove overlap | 1.50 | 8.11 |
| Idea directions | 2.00 | 9.44 |
| Idea directions, remove overlap | **2.75** | **9.82** |

*Mean of 20 random markets. The planted signals are much stronger than real ones, so only the comparison between rows is meaningful.*

With no planted signals, all four searches still reached a Sharpe of 1.7 to 2.2 in the search period. In the hold-out period it fell to between 0.0 and 0.2. A good score on the data used for searching is weak evidence.

## Limits

- The planted signals follow the same five directions that the search uses, which favors the split search. Real signals need not fit this grid.
- The recycling search is a simple genetic search, not a language model.
- Trading costs are ignored.
- During the competition we also tried a genetic search on real data. Its first run of 24 simulations found nothing better than its starting point.

## What I learned

- Where a model searches can matter as much as how good it is.
- Similar signals add little. Removing the overlap first shows what a new one is worth.
- A result chosen from many trials needs data that the search never saw.

## Run

```bash
pip install -r requirements.txt
python -m pytest
python run_experiment.py --seeds 20   # about 10 minutes on one core
```

| File | Contents |
|:--|:--|
| `signal_search/operators.py` | The five idea directions |
| `signal_search/search.py` | Both searches and the selection step |
| `signal_search/evaluate.py` | Scoring and overlap removal |
| `signal_search/data.py` | Synthetic market |

## About this code

This is a new, small implementation written after the competition with Claude. It is not the code we used in the competition. Our submitted formulas, the platform's data, and individual results are not included.
