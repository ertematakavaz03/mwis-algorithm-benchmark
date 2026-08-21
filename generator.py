"""
Random instance generator for the Maximum Weight Independent Set (MWIS) problem.

Section 4 of the report: "Sample Generation (Random Instance Generator)".

An MWIS instance is a pair (G, w) where G = (V, E) is an undirected graph and
w : V -> R+ assigns a positive weight to every vertex.  This module produces
such instances at random, parameterised by:

    n     : number of vertices        (problem size)
    p     : edge probability          (density knob, Erdos-Renyi G(n, p))
    wmax  : maximum vertex weight     (weight scale)
    seed  : PRNG seed                 (reproducibility)

Graph model
-----------
Erdos-Renyi G(n, p): every one of the C(n, 2) possible edges is included
independently with probability p.  Tossing a coin for each pair would cost
O(n^2) even when the graph is sparse, which would be slower than the algorithm
being measured, so the generator uses the geometric-skipping method of Batagelj
and Brandes (2005) and runs in O(n + m) expected time.

Weight models
-------------
    "uniform" : w(v) drawn uniformly from {1, ..., wmax}   (default)
    "unit"    : w(v) = 1 for all v, which turns MWIS into MIS
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


@dataclass
class Instance:
    """An MWIS instance: a graph in adjacency-list form plus vertex weights."""

    n: int
    adj: list[set[int]]
    weights: list[float]
    # Bookkeeping, useful for reporting experiment tables.
    p: float = 0.0
    seed: int | None = None
    weight_model: str = "uniform"
    meta: dict = field(default_factory=dict)

    @property
    def m(self) -> int:
        """Number of edges |E|."""
        return sum(len(a) for a in self.adj) // 2

    @property
    def density(self) -> float:
        """Realised edge density 2m / (n(n-1)); 0 for n < 2."""
        if self.n < 2:
            return 0.0
        return 2.0 * self.m / (self.n * (self.n - 1))

    @property
    def avg_degree(self) -> float:
        return 0.0 if self.n == 0 else 2.0 * self.m / self.n

    def edges(self):
        """Iterate over each edge exactly once as (u, v) with u < v."""
        for u in range(self.n):
            for v in self.adj[u]:
                if u < v:
                    yield (u, v)

    def total_weight(self, vertices) -> float:
        return sum(self.weights[v] for v in vertices)


# --------------------------------------------------------------------------- #
# Weight models
# --------------------------------------------------------------------------- #

def _draw_weights(n: int, wmax: int, model: str, rng: random.Random) -> list[float]:
    if model == "unit":
        return [1.0] * n
    if model == "uniform":
        return [float(rng.randint(1, wmax)) for _ in range(n)]
    raise ValueError(f"unknown weight model: {model!r}")


# --------------------------------------------------------------------------- #
# Graph generation
# --------------------------------------------------------------------------- #

def generate_instance(
    n: int,
    p: float = 0.5,
    wmax: int = 100,
    seed: int | None = None,
    weight_model: str = "uniform",
) -> Instance:
    """
    Generate a random MWIS instance with n vertices and edge probability p.

    Runs in Theta(n + m) expected time via geometric skipping.
    """
    if n < 0:
        raise ValueError("n must be non-negative")
    if not (0.0 <= p <= 1.0):
        raise ValueError("p must lie in [0, 1]")

    rng = random.Random(seed)
    adj: list[set[int]] = [set() for _ in range(n)]

    if n > 1 and p > 0.0:
        if p >= 1.0:
            for u in range(n):
                for v in range(u + 1, n):
                    adj[u].add(v)
                    adj[v].add(u)
        else:
            # Walk the upper-triangular list of pairs, skipping a
            # geometrically distributed number of pairs at each step.
            log1mp = math.log(1.0 - p)
            v, w = 1, -1
            while v < n:
                w += 1 + int(math.log(1.0 - rng.random()) / log1mp)
                while w >= v and v < n:
                    w -= v
                    v += 1
                if v < n:
                    adj[v].add(w)
                    adj[w].add(v)

    weights = _draw_weights(n, wmax, weight_model, rng)
    return Instance(n=n, adj=adj, weights=weights, p=p, seed=seed,
                    weight_model=weight_model)


def generate_with_avg_degree(
    n: int,
    avg_degree: float,
    wmax: int = 100,
    seed: int | None = None,
    weight_model: str = "uniform",
) -> Instance:
    """
    Generate a *sparse* instance whose expected average degree is fixed.

    Setting p = d / (n - 1) keeps the expected number of edges at d*n/2, so m
    grows linearly in n.  In this regime the O((n + m) log n) bound becomes
    O(n log n), which is what Section 6 measures.
    """
    p = 0.0 if n <= 1 else min(1.0, avg_degree / (n - 1))
    inst = generate_instance(n, p, wmax=wmax, seed=seed, weight_model=weight_model)
    inst.meta["target_avg_degree"] = avg_degree
    return inst


# --------------------------------------------------------------------------- #
# Fixed structured instances used by the functional tests (Section 8)
# --------------------------------------------------------------------------- #

def make_graph(n: int, edge_list, weights=None) -> Instance:
    """Build an Instance from an explicit edge list (for hand-checked tests)."""
    adj: list[set[int]] = [set() for _ in range(n)]
    for u, v in edge_list:
        if u == v:
            raise ValueError("self-loops are not allowed in a simple graph")
        adj[u].add(v)
        adj[v].add(u)
    if weights is None:
        weights = [1.0] * n
    if len(weights) != n:
        raise ValueError("weights length must equal n")
    return Instance(n=n, adj=adj, weights=[float(x) for x in weights])


def empty_graph(n: int, weights=None) -> Instance:
    """Edgeless graph: the whole vertex set is independent."""
    return make_graph(n, [], weights)


def complete_graph(n: int, weights=None) -> Instance:
    """K_n: every independent set has size at most 1."""
    edges = [(u, v) for u in range(n) for v in range(u + 1, n)]
    return make_graph(n, edges, weights)


def star_graph(n: int, weights=None) -> Instance:
    """Star with vertex 0 at the centre and 1..n-1 as leaves."""
    return make_graph(n, [(0, v) for v in range(1, n)], weights)


def cycle_graph(n: int, weights=None) -> Instance:
    """Cycle C_n (n >= 3)."""
    return make_graph(n, [(i, (i + 1) % n) for i in range(n)], weights)


def path_graph(n: int, weights=None) -> Instance:
    """Path P_n."""
    return make_graph(n, [(i, i + 1) for i in range(n - 1)], weights)


def disjoint_union(*instances: Instance) -> Instance:
    """Disconnected instance formed by placing several instances side by side."""
    n = sum(i.n for i in instances)
    edges, weights, offset = [], [], 0
    for inst in instances:
        edges.extend((u + offset, v + offset) for u, v in inst.edges())
        weights.extend(inst.weights)
        offset += inst.n
    return make_graph(n, edges, weights)
