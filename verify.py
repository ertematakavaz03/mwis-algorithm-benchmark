"""
Solution validators.

Section 8 of the report.  These checks are the invariants asserted by every
test and by every experiment run.  Section 3.2.1 proves that the heuristic
always returns an independent set; is_independent() checks that the code
actually does.
"""

from __future__ import annotations

from .generator import Instance


def is_independent(inst: Instance, vertices) -> bool:
    """True iff no two vertices in `vertices` are adjacent in `inst`."""
    chosen = set(vertices)
    if len(chosen) != len(list(vertices)):
        return False  # duplicates are not a valid set
    for v in chosen:
        if not (0 <= v < inst.n):
            return False
        if inst.adj[v] & chosen:
            return False
    return True


def is_maximal(inst: Instance, vertices) -> bool:
    """
    True iff no vertex outside `vertices` can be added while staying independent.

    Because all weights are positive, an optimal solution is always maximal,
    and the greedy heuristic is maximal by construction, so this is a useful
    extra check.
    """
    chosen = set(vertices)
    for v in range(inst.n):
        if v in chosen:
            continue
        if not (inst.adj[v] & chosen):
            return False
    return True


def weight_of(inst: Instance, vertices) -> float:
    return sum(inst.weights[v] for v in vertices)


def check_solution(inst: Instance, vertices, reported_weight: float,
                   require_maximal: bool = False, tol: float = 1e-9) -> None:
    """
    Raise AssertionError if a returned solution violates any invariant.

    Checks: (1) the set is independent, (2) the reported weight matches the
    actual weight of the returned set, (3) optionally that it is maximal.
    """
    assert is_independent(inst, vertices), f"returned set is not independent: {sorted(vertices)}"
    actual = weight_of(inst, vertices)
    assert abs(actual - reported_weight) <= tol, (
        f"reported weight {reported_weight} != actual weight {actual}"
    )
    if require_maximal:
        assert is_maximal(inst, vertices), "returned set is not maximal"
