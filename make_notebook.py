"""
Builds CS301_Project_Report_Group_21.ipynb from the source files.

The submission asks for a notebook containing the source code, so this script
copies the modules into notebook cells in dependency order and adds cells that
run the tests and reproduce the main results.  Generating the notebook instead
of maintaining it by hand keeps it identical to the code that produced the
numbers in the report.
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "CS301_Project_Report_Group_21.ipynb")


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.rstrip().splitlines(keepends=True)}


def module(name, rename=None):
    """
    Read a module and strip the imports the notebook does not need.

    Both brute_force.py and heuristic.py define a function called solve(), so in
    a flat notebook one of them has to be renamed; the heuristic becomes
    greedy_solve().
    """
    src = open(os.path.join(HERE, "mwis", name), encoding="utf-8").read()
    lines = [l for l in src.splitlines()
             if not l.startswith("from __future__")
             and not l.startswith("from .generator import")]
    out = "\n".join(lines).strip()
    for old, new in (rename or {}).items():
        out = out.replace(old, new)
    return out


cells = [
    md("""# CS301 Project — Maximum Weight Independent Set

**Group 21 — Ertem Ata Kavaz (32790)**

This notebook contains the source code for the project. The cells are in
dependency order: the instance generator first, then the exact solvers, the
heuristic, the validators and the statistics helpers, followed by the tests and
a short reproduction of the main results.

The same code is also provided as a package in `mwis/`, with `test_mwis.py`,
`run_experiments.py` and `make_figures.py` as separate scripts.
"""),

    md("## 1. Random instance generator (Section 4 of the report)"),
    code("import heapq, math, random, statistics, time\n"
         "from dataclasses import dataclass, field, asdict\n"
         "from itertools import combinations\n"),
    code(module("generator.py")),

    md("## 2. Exact solvers (Section 2.1)"),
    code(module("brute_force.py")),

    md("## 3. Greedy heuristic (Section 2.2)"),
    code(module("heuristic.py", {"def solve(": "def greedy_solve("})),

    md("## 4. Solution validators (Section 8)"),
    code(module("verify.py")),

    md("## 5. Statistics helpers (Section 6.1)"),
    code(module("stats.py")),

    md("""## 6. A quick check

A few small instances with known answers, to show that the solvers behave as
expected before any measurement is taken."""),
    code('''# Edgeless graph: every vertex belongs to the optimum.
inst = empty_graph(5, weights=[4, 1, 9, 2, 6])
print("edgeless :", solve(inst))

# Complete graph: only the heaviest vertex can be chosen.
inst = complete_graph(5, weights=[4, 11, 9, 2, 6])
print("complete :", solve(inst))

# Star where taking the heaviest vertex is the wrong move.
inst = star_graph(5, weights=[9, 5, 5, 5, 5])
print("star, exact         :", solve(inst))
print("star, ratio greedy  :", greedy_solve(inst))
print("star, weight greedy :", solve_by_weight(inst))
'''),

    md("""## 7. Running the test suite

The full suite has 26 cases and lives in `test_mwis.py`."""),
    code("import subprocess, sys\n"
         "print(subprocess.run([sys.executable, '-m', 'unittest', '-v', 'test_mwis'],\n"
         "                     capture_output=True, text=True).stderr[-800:])"),

    md("""## 8. Reproducing the experiments and figures

`run_experiments.py` writes `results/*.csv` and `results/summary.json`, and
`make_figures.py` draws the figures used in the report. The full sweep takes a
few minutes."""),
    code("# !python run_experiments.py\n"
         "# !python make_figures.py\n"),

    md("""## 9. A small experiment, run inline

This repeats the quality comparison of Section 7 on a smaller scale, so the
notebook can be run end to end without waiting for the full sweep."""),
    code('''results = []
for p in [0.1, 0.3, 0.5, 0.7]:
    ratios = []
    for t in range(40):
        inst = generate_instance(16, p, wmax=100, seed=1000 + t)
        _, opt = solve(inst)                  # exact
        chosen, alg = greedy_solve(inst)      # heuristic
        assert is_independent(inst, chosen)
        assert alg <= opt + 1e-9
        ratios.append(alg / opt)
    results.append((p, statistics.fmean(ratios), min(ratios)))

print(f"{'p':>5} {'mean ALG/OPT':>14} {'worst':>8}")
for p, mean, worst in results:
    print(f"{p:>5} {mean:>14.4f} {worst:>8.4f}")
'''),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("wrote", OUT)
