"""
Functional testing of the implementations (Section 8 of the report).

Testing methods used:

  * Black-box testing        - hand-computed answers on graphs whose optimum is
                               known (edgeless, complete, star, path, cycle).
  * Boundary value analysis  - n = 0, n = 1, n = 2, p = 0, p = 1.
  * Equivalence partitioning - sparse / dense / disconnected graphs and the two
                               weight models.
  * Metamorphic testing      - properties that must hold between related
                               inputs: scaling all weights by c scales OPT by c,
                               relabelling vertices does not change OPT.
  * Differential testing     - the two exact solvers must agree on every input.
  * Property-based testing   - on random instances the invariants "independent",
                               "maximal", "reported weight matches" and
                               "ALG <= OPT" must never fail.

Run with:  python -m unittest -v test_mwis
"""

from __future__ import annotations

import random
import unittest

from mwis import brute_force, generator as gen, heuristic, verify

HEURISTICS = {
    "greedy_ratio": heuristic.solve,
    "greedy_weight": heuristic.solve_by_weight,
}


class TestGenerator(unittest.TestCase):
    """The instance generator itself must be correct before anything else."""

    def test_vertex_count_and_seed_reproducibility(self):
        a = gen.generate_instance(50, 0.3, seed=7)
        b = gen.generate_instance(50, 0.3, seed=7)
        self.assertEqual(a.n, 50)
        self.assertEqual(a.m, b.m)
        self.assertEqual(a.weights, b.weights)
        self.assertEqual([sorted(s) for s in a.adj], [sorted(s) for s in b.adj])

    def test_different_seeds_differ(self):
        a = gen.generate_instance(80, 0.3, seed=1)
        b = gen.generate_instance(80, 0.3, seed=2)
        self.assertNotEqual([sorted(s) for s in a.adj], [sorted(s) for s in b.adj])

    def test_graph_is_simple_and_symmetric(self):
        inst = gen.generate_instance(60, 0.25, seed=3)
        for u in range(inst.n):
            self.assertNotIn(u, inst.adj[u], "self-loop found")
            for v in inst.adj[u]:
                self.assertIn(u, inst.adj[v], "adjacency is not symmetric")

    def test_boundary_p_values(self):
        self.assertEqual(gen.generate_instance(30, 0.0, seed=1).m, 0)
        self.assertEqual(gen.generate_instance(30, 1.0, seed=1).m, 30 * 29 // 2)

    def test_density_close_to_p(self):
        # With n = 400 the realised density concentrates tightly around p.
        inst = gen.generate_instance(400, 0.20, seed=11)
        self.assertAlmostEqual(inst.density, 0.20, delta=0.02)

    def test_weights_positive_and_in_range(self):
        inst = gen.generate_instance(200, 0.1, wmax=50, seed=5)
        self.assertTrue(all(1 <= w <= 50 for w in inst.weights))
        self.assertTrue(all(w == 1 for w in gen.generate_instance(
            50, 0.1, seed=5, weight_model="unit").weights))

    def test_avg_degree_generator(self):
        inst = gen.generate_with_avg_degree(2000, 6.0, seed=4)
        self.assertAlmostEqual(inst.avg_degree, 6.0, delta=1.0)


class TestEdgeCases(unittest.TestCase):
    """Boundary value analysis: the smallest and most degenerate inputs."""

    def _all_solvers(self, inst):
        out = {"brute_force": brute_force.solve(inst)}
        if inst.n <= 14:
            out["enumeration"] = brute_force.solve_enumeration(inst)
        for name, fn in HEURISTICS.items():
            out[name] = fn(inst)
        return out

    def test_empty_graph_n0(self):
        inst = gen.empty_graph(0)
        for name, (s, wt) in self._all_solvers(inst).items():
            self.assertEqual(list(s), [], name)
            self.assertEqual(wt, 0.0, name)

    def test_single_vertex(self):
        inst = gen.empty_graph(1, weights=[7])
        for name, (s, wt) in self._all_solvers(inst).items():
            self.assertEqual(list(s), [0], name)
            self.assertEqual(wt, 7.0, name)

    def test_two_vertices_one_edge(self):
        inst = gen.make_graph(2, [(0, 1)], weights=[3, 9])
        for name, (s, wt) in self._all_solvers(inst).items():
            self.assertEqual(list(s), [1], name)   # must pick the heavier one
            self.assertEqual(wt, 9.0, name)

    def test_edgeless_graph_takes_everything(self):
        weights = [4, 1, 9, 2, 6]
        inst = gen.empty_graph(5, weights=weights)
        for name, (s, wt) in self._all_solvers(inst).items():
            self.assertEqual(list(s), [0, 1, 2, 3, 4], name)
            self.assertEqual(wt, float(sum(weights)), name)

    def test_complete_graph_takes_single_heaviest(self):
        weights = [4, 11, 9, 2, 6]
        inst = gen.complete_graph(5, weights=weights)
        for name, (s, wt) in self._all_solvers(inst).items():
            self.assertEqual(len(s), 1, name)
            self.assertEqual(wt, 11.0, name)
            self.assertEqual(list(s), [1], name)

    def test_star_centre_wins_when_heavy(self):
        # centre weight 100 > sum of leaves (3 * 5) -> optimum is the centre
        inst = gen.star_graph(4, weights=[100, 5, 5, 5])
        s, wt = brute_force.solve(inst)
        self.assertEqual(list(s), [0])
        self.assertEqual(wt, 100.0)

    def test_star_leaves_win_when_heavy(self):
        # leaves total 30 > centre 10 -> optimum is all leaves
        inst = gen.star_graph(4, weights=[10, 10, 10, 10])
        s, wt = brute_force.solve(inst)
        self.assertEqual(list(s), [1, 2, 3])
        self.assertEqual(wt, 30.0)

    def test_disconnected_components_are_solved_independently(self):
        left = gen.complete_graph(3, weights=[5, 1, 1])     # best = 5
        right = gen.empty_graph(2, weights=[2, 4])          # best = 6
        inst = gen.disjoint_union(left, right)
        s, wt = brute_force.solve(inst)
        self.assertEqual(wt, 11.0)
        self.assertTrue(verify.is_independent(inst, s))

    def test_path_and_cycle_known_optima(self):
        # P4 with unit weights: {0,2} or {0,3} or {1,3} -> OPT = 2
        self.assertEqual(brute_force.solve(gen.path_graph(4))[1], 2.0)
        # C5 with unit weights: OPT = floor(5/2) = 2
        self.assertEqual(brute_force.solve(gen.cycle_graph(5))[1], 2.0)
        # C6 with unit weights: OPT = 3
        self.assertEqual(brute_force.solve(gen.cycle_graph(6))[1], 3.0)

    def test_greedy_trap_instance(self):
        """
        A hand-built instance where taking the heaviest vertex is wrong.

        Star with centre 0 of weight 9 and four leaves of weight 5 (total 20).

          * weight-only greedy : takes the centre (9 > 5) and stops -> 9
          * ratio greedy       : leaf ratio 5/(1+1) = 2.5 beats centre ratio
                                 9/(1+4) = 1.8, so it takes the leaves -> 20
          * optimum            : all four leaves -> 20

        This is the example used in Section 1.4 of the report.
        """
        inst = gen.star_graph(5, weights=[9, 5, 5, 5, 5])
        self.assertEqual(brute_force.solve(inst)[1], 20.0)
        self.assertEqual(heuristic.solve_by_weight(inst)[1], 9.0)    # suboptimal
        self.assertEqual(heuristic.solve(inst)[1], 20.0)             # optimal here

    def test_ratio_greedy_can_also_be_fooled(self):
        """
        The ratio rule is not optimal either - an honest report must show this.

        Star with centre 0 of weight 10 and three leaves of weight 4 each.

          * centre ratio = 10/(1+3) = 2.5  >  leaf ratio = 4/(1+1) = 2.0,
            so the ratio greedy takes the centre and stops -> 10
          * optimum      = the three leaves               -> 12

        MWIS has no constant-factor approximation on general graphs, so
        counterexamples like this exist for any polynomial selection rule.
        """
        inst = gen.star_graph(4, weights=[10, 4, 4, 4])
        self.assertEqual(brute_force.solve(inst)[1], 12.0)      # optimum
        self.assertEqual(heuristic.solve(inst)[1], 10.0)        # greedy misses it


class TestInvariants(unittest.TestCase):
    """Property-based tests over many random instances."""

    def test_heuristic_always_returns_independent_maximal_set(self):
        rng = random.Random(0)
        for trial in range(300):
            n = rng.randint(1, 60)
            p = rng.choice([0.0, 0.05, 0.2, 0.5, 0.8, 1.0])
            model = rng.choice(["uniform", "unit"])
            inst = gen.generate_instance(n, p, seed=trial, weight_model=model)
            for name, fn in HEURISTICS.items():
                s, wt = fn(inst)
                with self.subTest(trial=trial, n=n, p=p, algo=name):
                    verify.check_solution(inst, s, wt, require_maximal=True)

    def test_brute_force_returns_valid_and_maximal_set(self):
        for trial in range(120):
            inst = gen.generate_instance(12, 0.3, seed=1000 + trial)
            s, wt = brute_force.solve(inst)
            with self.subTest(trial=trial):
                verify.check_solution(inst, s, wt, require_maximal=True)

    def test_heuristic_never_beats_the_optimum(self):
        for trial in range(150):
            inst = gen.generate_instance(14, 0.25, seed=2000 + trial)
            _, opt = brute_force.solve(inst)
            for name, fn in HEURISTICS.items():
                _, alg = fn(inst)
                with self.subTest(trial=trial, algo=name):
                    self.assertLessEqual(alg, opt + 1e-9)
                    self.assertGreater(alg, 0.0)


class TestDifferential(unittest.TestCase):
    """The two exact solvers must agree on every input."""

    def test_bnb_matches_full_enumeration(self):
        for trial in range(120):
            n = 2 + trial % 11               # n from 2 to 12
            p = [0.1, 0.3, 0.5, 0.7, 0.9][trial % 5]
            inst = gen.generate_instance(n, p, seed=3000 + trial)
            _, w_bnb = brute_force.solve(inst)
            _, w_enum = brute_force.solve_enumeration(inst)
            with self.subTest(trial=trial, n=n, p=p):
                self.assertAlmostEqual(w_bnb, w_enum, places=9)


class TestMetamorphic(unittest.TestCase):
    """Transformations under which the answer must change predictably."""

    def test_scaling_weights_scales_the_optimum(self):
        for trial in range(40):
            inst = gen.generate_instance(12, 0.3, seed=5000 + trial)
            _, opt = brute_force.solve(inst)
            c = 3.5
            scaled = gen.make_graph(inst.n, list(inst.edges()),
                                    [w * c for w in inst.weights])
            _, opt_scaled = brute_force.solve(scaled)
            self.assertAlmostEqual(opt_scaled, opt * c, places=6)

    def test_relabelling_vertices_preserves_the_optimum(self):
        rng = random.Random(99)
        for trial in range(40):
            inst = gen.generate_instance(12, 0.3, seed=6000 + trial)
            _, opt = brute_force.solve(inst)
            perm = list(range(inst.n))
            rng.shuffle(perm)
            edges = [(perm[u], perm[v]) for u, v in inst.edges()]
            weights = [0.0] * inst.n
            for v in range(inst.n):
                weights[perm[v]] = inst.weights[v]
            _, opt_perm = brute_force.solve(gen.make_graph(inst.n, edges, weights))
            self.assertAlmostEqual(opt_perm, opt, places=9)

    def test_unit_weights_reduce_mwis_to_mis(self):
        """With w = 1 the optimum equals the cardinality of a maximum independent set."""
        for trial in range(40):
            inst = gen.generate_instance(12, 0.3, seed=7000 + trial,
                                         weight_model="unit")
            s, opt = brute_force.solve(inst)
            self.assertEqual(opt, float(len(s)))
            self.assertEqual(opt, float(int(opt)))

    def test_adding_an_edge_cannot_increase_the_optimum(self):
        for trial in range(40):
            inst = gen.generate_instance(11, 0.2, seed=8000 + trial)
            _, opt = brute_force.solve(inst)
            missing = [(u, v) for u in range(inst.n) for v in range(u + 1, inst.n)
                       if v not in inst.adj[u]]
            if not missing:
                continue
            u, v = missing[trial % len(missing)]
            denser = gen.make_graph(inst.n, list(inst.edges()) + [(u, v)], inst.weights)
            _, opt2 = brute_force.solve(denser)
            self.assertLessEqual(opt2, opt + 1e-9)



if __name__ == "__main__":
    unittest.main(verbosity=2)
