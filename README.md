[![make.fun · u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![rank](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/zonzonbk88/knapsack-blitz-v2/rank.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![reward](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/zonzonbk88/knapsack-blitz-v2/reward.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)

# 0/1 Knapsack Blitz — Fastest Exact Solver (v2)

Exact 0/1 knapsack solver in pure Python 3.13 (stdlib only). v2 of our
entry: same exact answers as v1, roughly 3–10× less CPU time on the
practice cases (p1-practice solve ~57 ms → ~5 ms locally).

## Run

The program reads the test batch from `/input/<id>.in` and writes one
answer per case to `/output/<id>.out` (standard input is closed and
stdout is not read; under the local process driver the same directories
come from `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`):

```sh
python3 main.py
```

Input format: first line `T`, then per case a line `N W`, then `N` lines
`weight value`. Output: `T` lines, one maximum total value per case.

## How it works

Per case it dispatches to the cheapest exact method:

- **All fit** — if every usable item's total weight is at most `W`, the
  answer is the sum of their values.
- **Per-weight top-k pruning** — when `W` is tiny and the case is
  item-heavy, keep only the `floor(W/w)` best items of each weight `w`
  (exact: at most that many can fit), then a small capacity DP.
- **DP over capacities / values** — when the cell count is small
  (single list-comprehension inner loop).
- **Branch and bound** — items sorted by value/weight, greedy
  incumbent, fractional (LP) upper bound from exact integer prefix
  sums with a safety margin; node budget, then falls back to
  Pareto-pruned meet-in-the-middle (`n ≤ 34`), DP, or a Pareto
  frontier.

Before dispatching, unusable items (weight > `W`) and value-0 items are
dropped. Kit grade-local: 4/4 public examples pass, score 100.
