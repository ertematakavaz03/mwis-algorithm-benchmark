# CS301 Project — Maximum Weight Independent Set

Group 21 — Ertem Ata Kavaz (32790)

Source code, tests and experiments for the semester project. Everything in the
report is produced by the three commands below.

## Problem

Given an undirected graph `G = (V, E)` and a positive weight `w(v)` for every
vertex, find an independent set `S` (no two vertices of `S` adjacent) with the
largest possible total weight. Setting `w = 1` gives the unweighted Maximum
Independent Set problem, which is NP-complete, so MWIS is NP-hard.

## Files

```
mwis/generator.py     random instance generator and fixed test graphs
mwis/brute_force.py   exact solvers: 2^n enumeration and branch and bound
mwis/heuristic.py     greedy heuristic and the weight-only baseline
mwis/verify.py        solution validators used by the tests and experiments
mwis/stats.py         confidence intervals and curve fitting
test_mwis.py          functional test suite (26 cases)
run_experiments.py    experiments -> results/*.csv and results/summary.json
make_figures.py       figures -> figures/*.png
report/               script that builds the report document
```

## Running

```bash
python -m unittest -v test_mwis    # tests, about 0.3 s
python run_experiments.py          # experiments, about 5 minutes
python make_figures.py             # figures
```

`--quick` runs the experiments with smaller sweeps. Every instance is generated
from a recorded seed, so a rerun gives the same instances.

## Algorithms

**Exact.** Backtracking over take/skip decisions with bitmask adjacency. A
branch is cut when the total weight of the vertices still available cannot beat
the best solution found so far. Worst case `O(2^n)` time and `O(n)` space.

**Heuristic.** Repeatedly take the remaining vertex with the largest
`w(v) / (1 + deg(v))`, then delete it and its neighbours. A lazy binary heap
gives `O((n + m) log n)` time and `O(n + m)` space. `solve_by_weight` uses the
simpler "take the heaviest vertex" rule and is kept for comparison.

MWIS has no constant-factor approximation on general graphs, so no ratio bound
is claimed. `test_ratio_greedy_can_also_be_fooled` gives an instance where the
greedy rule misses the optimum.

## Results

Fitted constants depend on the machine; the exponents and growth bases are the
part that carries over.

| Experiment | Result |
|---|---|
| Heuristic, sparse (average degree 10) | `T = 1.46e-06 * n^1.259`, R² = 0.998, up to n = 40 000 |
| Heuristic, denser (p = 0.1) | `T = 3.29e-08 * n^2.201`, R² = 0.990 |
| Subset enumeration | `T = c * 2.033^n` (theory: base 2) |
| Branch and bound, p = 0.5 | `T = c * 1.132^n` |
| Quality at n = 24 | ALG/OPT = 0.986 at p = 0.1, 0.933 at p = 0.7 |

All 21 timing points satisfy `b/a < 0.1` at the 95% confidence level.

## Tests

26 cases covering hand-computed optima, boundary values (`n = 0, 1, 2`,
`p = 0, 1`), sparse/dense/disconnected graphs and both weight models,
metamorphic properties (weight scaling, relabelling, edge addition, the
unit-weight reduction to MIS), differential testing of the two exact solvers,
and invariant checks over hundreds of random instances. The experiment driver
checks the same invariants on every instance it solves.
