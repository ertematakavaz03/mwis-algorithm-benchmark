"""
CS301 Project - Maximum Weight Independent Set (MWIS).

Modules
-------
generator    : random instance generator plus fixed test graphs
brute_force  : exact solvers (subset enumeration, branch and bound)
heuristic    : greedy heuristic and the weight-only baseline
verify       : solution validators used by the tests
"""

from . import brute_force, generator, heuristic, verify  # noqa: F401

__all__ = ["generator", "brute_force", "heuristic", "verify"]
