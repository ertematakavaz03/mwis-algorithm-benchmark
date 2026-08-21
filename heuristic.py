"""
Greedy heuristic for the Maximum Weight Independent Set problem.

Section 2.2 of the report.

GREEDY-MWIS repeatedly picks the remaining vertex with the largest value of
w(v) / (1 + deg(v)), adds it to the solution, and deletes it together with all
of its neighbours.  Deleting the neighbours is what keeps the partial solution
independent.  Dividing by 1 + deg(v) charges a vertex for the vertices it
destroys, which works better than simply taking the heaviest vertex.

The selection is done with a binary heap.  Instead of a decrease-key operation,
a vertex is pushed again whenever its degree changes, and an entry is thrown
away when the degree recorded in it no longer matches the current degree.  Each
edge deletion causes at most one push, so O(n + m) entries are pushed in total
and the running time is O((n + m) log n).

solve_by_weight implements the simpler "always take the heaviest vertex" rule.
It is kept as a baseline so the two selection rules can be compared.
"""

from __future__ import annotations

import heapq

from .generator import Instance


def solve(inst: Instance) -> tuple[list[int], float]:
    """Greedy on w(v)/(1+deg(v)) using a heap.  Runs in O((n + m) log n)."""
    n = inst.n
    if n == 0:
        return [], 0.0

    w = inst.weights
    remaining = [set(a) for a in inst.adj]   # working copy, edges get deleted
    alive = [True] * n

    heap = [(-w[v] / (1.0 + len(remaining[v])), v, len(remaining[v])) for v in range(n)]
    heapq.heapify(heap)

    chosen: list[int] = []
    total = 0.0

    while heap:
        _, v, deg_at_push = heapq.heappop(heap)
        if not alive[v]:
            continue
        if deg_at_push != len(remaining[v]):
            # Stale entry: v lost neighbours after this entry was pushed.
            heapq.heappush(heap, (-w[v] / (1.0 + len(remaining[v])), v, len(remaining[v])))
            continue

        # v currently has the best ratio, so take it.
        chosen.append(v)
        total += w[v]
        alive[v] = False

        # Delete every neighbour of v from the graph.
        for u in list(remaining[v]):
            alive[u] = False
            for x in remaining[u]:
                if x != v:
                    remaining[x].discard(u)
                    if alive[x]:
                        heapq.heappush(
                            heap, (-w[x] / (1.0 + len(remaining[x])), x, len(remaining[x]))
                        )
            remaining[u].clear()
        remaining[v].clear()

    return sorted(chosen), total


def solve_by_weight(inst: Instance) -> tuple[list[int], float]:
    """
    Baseline rule: always take the heaviest remaining vertex.

    It ignores how many other vertices a choice destroys, which is why it is
    usually worse than solve().  Used only for the comparison in Section 7.2.
    """
    n = inst.n
    w = inst.weights
    remaining = [set(a) for a in inst.adj]
    alive = [True] * n

    heap = [(-w[v], v) for v in range(n)]
    heapq.heapify(heap)

    chosen: list[int] = []
    total = 0.0

    while heap:
        _, v = heapq.heappop(heap)
        if not alive[v]:
            continue
        chosen.append(v)
        total += w[v]
        alive[v] = False
        for u in list(remaining[v]):
            alive[u] = False
            for x in remaining[u]:
                if x != v:
                    remaining[x].discard(u)
            remaining[u].clear()
        remaining[v].clear()

    return sorted(chosen), total
