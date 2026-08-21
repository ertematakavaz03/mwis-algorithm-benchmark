"""
Exact (brute-force) algorithms for Maximum Weight Independent Set.

Section 2.1 / 3.1 of the report.

Two exact solvers are provided:

    solve_enumeration : the plain 2^n subset enumeration.  Too slow beyond about
                        n = 22, so it is used only as a second opinion when
                        checking the other solver (Section 8).

    solve             : backtracking with bitmask adjacency and an upper bound
                        used for pruning.  Same O(2^n) worst case but much
                        faster in practice; this is the solver used in the
                        quality experiments.

Both are exhaustive searches.  solve() is backtracking, not dynamic
programming: it walks a binary take/skip decision tree and never reuses
sub-solutions.  Pruning only removes branches that cannot contain an optimum,
so the answer is still exact.
"""

from __future__ import annotations

from itertools import combinations

from .generator import Instance


# --------------------------------------------------------------------------- #
# Reference implementation: enumerate all 2^n subsets
# --------------------------------------------------------------------------- #

def solve_enumeration(inst: Instance) -> tuple[list[int], float]:
    """
    Try every subset S of V, keep the heaviest independent one.

    Time  : Theta(2^n * (n + m))
    Space : Theta(n)
    """
    n = inst.n
    best_set: list[int] = []
    best_weight = 0.0

    for size in range(n + 1):
        for subset in combinations(range(n), size):
            chosen = set(subset)
            independent = True
            for u in subset:
                if inst.adj[u] & chosen:
                    independent = False
                    break
            if independent:
                weight = sum(inst.weights[v] for v in subset)
                if weight > best_weight:
                    best_weight = weight
                    best_set = list(subset)

    return best_set, best_weight


# --------------------------------------------------------------------------- #
# Branch and bound (the exact solver used in the experiments)
# --------------------------------------------------------------------------- #

def solve(inst: Instance) -> tuple[list[int], float]:
    """
    Exact MWIS via backtracking over "take / skip" decisions, with bitmask
    adjacency and a remaining-weight upper bound for pruning.

    Every vertex is either taken or skipped on some branch, so the search tree
    covers all 2^n subsets.  A branch is cut only when the total weight of the
    vertices still available cannot beat the best solution found so far, which
    is a valid upper bound, so no optimum is lost.

    Time  : O(2^n) worst case (on an edgeless graph nothing can be pruned)
    Space : O(n) for the recursion stack and the bitmasks
    """
    n = inst.n
    if n == 0:
        return [], 0.0

    # Bitmask adjacency: bit v of nbr[u] is 1 iff (u, v) in E.
    nbr = [0] * n
    for u in range(n):
        mask = 0
        for v in inst.adj[u]:
            mask |= 1 << v
        nbr[u] = mask

    w = inst.weights
    # Sorting by descending weight/(1+degree) finds a good solution early,
    # which makes the bound prune more.
    order = sorted(range(n), key=lambda v: -w[v] / (1.0 + len(inst.adj[v])))
    pos_weight = [w[v] for v in order]
    pos_nbr_in_order = [0] * n
    index_of = {v: i for i, v in enumerate(order)}
    for i, v in enumerate(order):
        mask = 0
        for u in inst.adj[v]:
            mask |= 1 << index_of[u]
        pos_nbr_in_order[i] = mask

    # suffix_weight[i] = total weight of positions i..n-1 (an upper bound on
    # what the rest of the search can still add).
    suffix_weight = [0.0] * (n + 1)
    for i in range(n - 1, -1, -1):
        suffix_weight[i] = suffix_weight[i + 1] + pos_weight[i]

    best_weight = 0.0
    best_mask = 0

    def backtrack(i: int, available: int, current_mask: int, current_weight: float) -> None:
        nonlocal best_weight, best_mask

        if current_weight > best_weight:
            best_weight = current_weight
            best_mask = current_mask

        if i >= n:
            return
        # Bound: even taking every remaining position cannot beat the incumbent.
        if current_weight + suffix_weight[i] <= best_weight:
            return

        for j in range(i, n):
            if not (available >> j) & 1:
                continue
            # Bound again inside the loop: positions before j are now excluded.
            if current_weight + suffix_weight[j] <= best_weight:
                return
            # Branch: take position j, then recurse on what remains compatible.
            backtrack(
                j + 1,
                available & ~pos_nbr_in_order[j] & ~(1 << j),
                current_mask | (1 << j),
                current_weight + pos_weight[j],
            )

    backtrack(0, (1 << n) - 1, 0, 0.0)

    chosen = [order[i] for i in range(n) if (best_mask >> i) & 1]
    return sorted(chosen), best_weight
