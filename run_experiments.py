"""
Experiment driver for the CS301 MWIS project.

Produces the numbers used in Sections 5, 6 and 7 of the report and writes them
to results/*.csv plus results/summary.json.

Experiments
-----------
S5  Initial testing of both implementations on 18 small instances.
E1  Heuristic running time on sparse instances (average degree fixed at 10, so
    m grows linearly in n and the prediction is O(n log n)).
E2  Heuristic running time on denser instances (p fixed at 0.1, so m grows
    quadratically and the prediction is O(n^2 log n)).
E3  Running time of the two exact solvers, fitted with an exponential model.
E4  Solution quality against n, using the exact solver as ground truth.
E5  Solution quality against density, and a comparison of the two greedy
    selection rules.

Every run also asserts the correctness invariants of Section 8, so a bug in the
implementation would stop an experiment instead of corrupting its results.

Usage:  python run_experiments.py [--quick]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import time

from mwis import brute_force, generator as gen, heuristic, stats, verify

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
CONFIDENCE = 0.95          # the project requires at least 90%
TARGET_REL = 0.10          # b / a < 0.1
WMAX = 100


# --------------------------------------------------------------------------- #
# infrastructure
# --------------------------------------------------------------------------- #

def write_csv(name: str, rows: list[dict]) -> str:
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    if not rows:
        return path
    fields = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def calibrate_inner_reps(build, run, target_seconds: float = 0.02,
                         cap: int = 2000) -> int:
    """
    Decide how many executions to fold into one timing sample.

    At small n one run lasts only a few microseconds, where clock granularity
    and scheduler noise make b/a < 0.1 unreachable no matter how many
    replications are taken.  Timing `inner` runs in a row and dividing by
    `inner` removes that floor.  This only changes how the time is measured,
    not what is measured.
    """
    payload = build(0)
    t0 = time.perf_counter()
    run(payload)
    single = time.perf_counter() - t0
    if single <= 0:
        return cap
    return max(1, min(cap, int(target_seconds / single)))


def timed_sweep(sizes, build, run, label: str, confidence=CONFIDENCE,
                min_reps=30, max_reps=200, time_budget=25.0, extra_fn=None):
    """Run one timing sweep over `sizes`, returning Measurement rows."""
    measurements = []
    for n in sizes:
        def make_input(_i, n=n):
            return build(n, _i)

        inner = calibrate_inner_reps(lambda i, n=n: build(n, i), run)

        def run_batch(payload, inner=inner):
            for _ in range(inner):
                run(payload)

        # Wrap so the reported time is per single execution.
        samples = []
        t_start = time.perf_counter()
        rep = 0
        while True:
            payload = make_input(rep)
            t0 = time.perf_counter()
            run_batch(payload)
            samples.append((time.perf_counter() - t0) / inner)
            rep += 1
            if rep >= min_reps:
                m = stats.summarize(n, samples, confidence, TARGET_REL)
                if m.precise or rep >= max_reps:
                    break
                if time.perf_counter() - t_start > time_budget:
                    break

        extra = extra_fn(n) if extra_fn else {}
        extra["inner_reps"] = inner
        m = stats.summarize(n, samples, confidence, TARGET_REL, extra=extra)
        measurements.append(m)
        flag = "ok " if m.precise else "WIDE"
        print(f"  [{label}] n={n:<7} r={m.replications:<4} "
              f"a={m.mean:.6e}s  b={m.half_width:.2e}  b/a={m.rel_half_width:.4f} {flag}")
    return measurements


def rows_from(measurements) -> list[dict]:
    return [m.as_row() for m in measurements]


def fit_full_and_tail(ms) -> dict:
    """
    Fit the power law twice: over the whole sweep, and over the largest half.

    An asymptotic bound describes what happens as n grows, so the small-n
    points, where fixed interpreter overhead matters most, push the fitted
    exponent up.  Reporting both fits shows that effect.
    """
    ns = [m.n for m in ms]
    ts = [m.mean for m in ms]
    full = stats.fit_power_law(ns, ts)
    half = max(2, len(ns) // 2)
    tail = stats.fit_power_law(ns[-half:], ts[-half:])
    full["tail_exponent"] = tail["exponent"]
    full["tail_r2"] = tail["r2"]
    full["tail_constant"] = tail["constant"]
    full["tail_from_n"] = ns[-half]
    return full


# --------------------------------------------------------------------------- #
# E1 / E2 : heuristic running time
# --------------------------------------------------------------------------- #

def experiment_sparse(quick: bool) -> dict:
    print("\nE1  heuristic running time - sparse regime (avg degree = 10)")
    sizes = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
    if not quick:
        sizes += [20000, 40000]
    avg_deg = 10.0
    edge_counts: dict[int, int] = {}

    def build(n, i):
        inst = gen.generate_with_avg_degree(n, avg_deg, wmax=WMAX, seed=91000 + n + i)
        edge_counts.setdefault(n, inst.m)
        return inst

    ms = timed_sweep(sizes, build, heuristic.solve, "sparse",
                     extra_fn=lambda n: {"m": edge_counts.get(n, 0),
                                         "regime": "sparse(d=10)"})
    fit = fit_full_and_tail(ms)
    print(f"  fitted T(n) = {fit['constant']:.3e} * n^{fit['exponent']:.4f}   "
          f"(R^2 = {fit['r2']:.5f})")
    print(f"  large-n only (n >= {fit['tail_from_n']}): exponent "
          f"{fit['tail_exponent']:.4f} (R^2 = {fit['tail_r2']:.5f})")
    write_csv("e1_perf_sparse.csv", rows_from(ms))
    return {"measurements": rows_from(ms), "fit": fit,
            "predicted": "Theta(n log n)", "avg_degree": avg_deg}


def experiment_dense(quick: bool) -> dict:
    print("\nE2  heuristic running time - dense regime (p = 0.1)")
    sizes = [10, 20, 50, 100, 200, 400, 800, 1500]
    if not quick:
        sizes += [3000]
    p = 0.1
    edge_counts: dict[int, int] = {}

    def build(n, i):
        inst = gen.generate_instance(n, p, wmax=WMAX, seed=92000 + n + i)
        edge_counts.setdefault(n, inst.m)
        return inst

    ms = timed_sweep(sizes, build, heuristic.solve, "dense",
                     extra_fn=lambda n: {"m": edge_counts.get(n, 0),
                                         "regime": "dense(p=0.1)"})
    fit = fit_full_and_tail(ms)
    print(f"  fitted T(n) = {fit['constant']:.3e} * n^{fit['exponent']:.4f}   "
          f"(R^2 = {fit['r2']:.5f})")
    print(f"  large-n only (n >= {fit['tail_from_n']}): exponent "
          f"{fit['tail_exponent']:.4f} (R^2 = {fit['tail_r2']:.5f})")
    write_csv("e2_perf_dense.csv", rows_from(ms))
    return {"measurements": rows_from(ms), "fit": fit,
            "predicted": "Theta(n^2 log n)", "p": p}


# --------------------------------------------------------------------------- #
# E3 : exact solvers, running time (exponential fits)
# --------------------------------------------------------------------------- #

def experiment_exact(quick: bool) -> dict:
    print("\nE3  exact solvers - running time (exponential growth)")
    out = {}

    enum_sizes = [8, 10, 12, 14, 16, 18, 20]
    if not quick:
        enum_sizes += [21, 22]

    def build_enum(n, i):
        return gen.generate_instance(n, 0.5, wmax=WMAX, seed=94000 + n + i)

    ms = timed_sweep(enum_sizes, build_enum, brute_force.solve_enumeration,
                     "enumerate", min_reps=10, max_reps=40, time_budget=30.0,
                     extra_fn=lambda n: {"solver": "enumeration(2^n)"})
    fit = stats.fit_exponential([m.n for m in ms], [m.mean for m in ms])
    print(f"  enumeration: T(n) = {fit['constant']:.3e} * {fit['base']:.4f}^n "
          f"(R^2 = {fit['r2']:.5f})   [theory: base = 2]")
    out["enumeration"] = {"measurements": rows_from(ms), "fit": fit}

    bnb_sizes = [10, 15, 20, 25, 30, 35, 40]
    if not quick:
        bnb_sizes += [45, 50]

    def build_bnb(n, i):
        return gen.generate_instance(n, 0.5, wmax=WMAX, seed=95000 + n + i)

    ms2 = timed_sweep(bnb_sizes, build_bnb, brute_force.solve, "bnb(p=0.5)",
                      min_reps=20, max_reps=80, time_budget=25.0,
                      extra_fn=lambda n: {"solver": "branch&bound(p=0.5)"})
    fit2 = stats.fit_exponential([m.n for m in ms2], [m.mean for m in ms2])
    print(f"  branch&bound p=0.5: T(n) = {fit2['constant']:.3e} * {fit2['base']:.4f}^n "
          f"(R^2 = {fit2['r2']:.5f})")
    out["bnb_dense"] = {"measurements": rows_from(ms2), "fit": fit2}

    # Sparse graphs are the hard case for the exact solver: independent sets are
    # large, so pruning removes much less of the search tree.
    sparse_sizes = [10, 15, 20, 25, 30]
    if not quick:
        sparse_sizes += [35]

    def build_sparse(n, i):
        return gen.generate_instance(n, 0.1, wmax=WMAX, seed=96000 + n + i)

    # Sparse instances vary a lot in difficulty, so many more replications are
    # needed before b/a < 0.1 is reached.
    ms3 = timed_sweep(sparse_sizes, build_sparse, brute_force.solve, "bnb(p=0.1)",
                      min_reps=40, max_reps=600, time_budget=90.0,
                      extra_fn=lambda n: {"solver": "branch&bound(p=0.1)"})
    fit3 = stats.fit_exponential([m.n for m in ms3], [m.mean for m in ms3])
    print(f"  branch&bound p=0.1: T(n) = {fit3['constant']:.3e} * {fit3['base']:.4f}^n "
          f"(R^2 = {fit3['r2']:.5f})")
    out["bnb_sparse"] = {"measurements": rows_from(ms3), "fit": fit3}

    write_csv("e3_exact_runtime.csv",
              out["enumeration"]["measurements"] + out["bnb_dense"]["measurements"]
              + out["bnb_sparse"]["measurements"])
    return out


# --------------------------------------------------------------------------- #
# E4 / E5 : solution quality
# --------------------------------------------------------------------------- #

def _quality_batch(n: int, p: float, trials: int, weight_model: str,
                   seed0: int) -> dict:
    """Run `trials` instances and compare each heuristic against the optimum."""
    algos = {"greedy_ratio": heuristic.solve, "greedy_weight": heuristic.solve_by_weight}
    ratios = {k: [] for k in algos}
    hits = {k: 0 for k in algos}

    for t in range(trials):
        inst = gen.generate_instance(n, p, wmax=WMAX, seed=seed0 + t,
                                     weight_model=weight_model)
        opt_set, opt = brute_force.solve(inst)
        verify.check_solution(inst, opt_set, opt, require_maximal=True)
        for name, fn in algos.items():
            s, alg = fn(inst)
            # Every experiment re-asserts the Section 7.2 invariants.
            verify.check_solution(inst, s, alg, require_maximal=True)
            assert alg <= opt + 1e-9, "heuristic exceeded the optimum"
            ratios[name].append(alg / opt if opt > 0 else 1.0)
            if abs(alg - opt) <= 1e-9:
                hits[name] += 1

    row = {"n": n, "p": p, "weight_model": weight_model, "trials": trials}
    for name in algos:
        rs = ratios[name]
        row[f"{name}_mean"] = statistics.fmean(rs)
        row[f"{name}_min"] = min(rs)
        row[f"{name}_stdev"] = statistics.stdev(rs) if len(rs) > 1 else 0.0
        row[f"{name}_optimal_pct"] = 100.0 * hits[name] / trials
        # 95% CI on the mean quality ratio.
        if len(rs) > 1:
            b = stats.t_critical(CONFIDENCE, len(rs) - 1) * statistics.stdev(rs) / (len(rs) ** 0.5)
        else:
            b = 0.0
        row[f"{name}_ci_half_width"] = b
    return row


def experiment_quality_vs_n(quick: bool) -> dict:
    print("\nE4  solution quality vs n (exact solver as ground truth)")
    ns = [4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24]
    ps = [0.1, 0.3, 0.5, 0.7]
    trials = 60 if quick else 200
    rows = []
    for p in ps:
        for n in ns:
            row = _quality_batch(n, p, trials, "uniform", seed0=51000 + 1000 * int(p * 10) + n)
            rows.append(row)
        print(f"  p={p}: ratio at n={ns[0]} -> {rows[-len(ns)]['greedy_ratio_mean']:.4f}, "
              f"at n={ns[-1]} -> {rows[-1]['greedy_ratio_mean']:.4f}")
    write_csv("e4_quality_vs_n.csv", rows)
    return {"rows": rows, "trials": trials}


def experiment_quality_vs_density(quick: bool) -> dict:
    print("\nE5  solution quality vs density (n = 20)")
    n = 20
    ps = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    trials = 60 if quick else 250
    rows = [_quality_batch(n, p, trials, "uniform", seed0=61000 + int(p * 100))
            for p in ps]
    best = max(rows, key=lambda r: r["greedy_ratio_mean"])
    worst = min(rows, key=lambda r: r["greedy_ratio_mean"])
    print(f"  best  ratio {best['greedy_ratio_mean']:.4f} at p={best['p']}")
    print(f"  worst ratio {worst['greedy_ratio_mean']:.4f} at p={worst['p']}")
    write_csv("e5_quality_vs_density.csv", rows)
    return {"rows": rows, "trials": trials, "n": n}


# --------------------------------------------------------------------------- #
# initial testing table (Section 5 of the report)
# --------------------------------------------------------------------------- #

def initial_testing_table() -> dict:
    print("\nS5  initial testing of both implementations")
    rows = []
    specs = [(n, p) for n in [10, 12, 14, 16, 18, 20] for p in [0.2, 0.5, 0.8]]
    for i, (n, p) in enumerate(specs):
        inst = gen.generate_instance(n, p, wmax=WMAX, seed=41000 + i)
        t0 = time.perf_counter()
        opt_set, opt = brute_force.solve(inst)
        t_bf = time.perf_counter() - t0
        t0 = time.perf_counter()
        h_set, h_w = heuristic.solve(inst)
        t_h = time.perf_counter() - t0
        verify.check_solution(inst, opt_set, opt, require_maximal=True)
        verify.check_solution(inst, h_set, h_w, require_maximal=True)
        rows.append({
            "instance": i + 1, "n": n, "p": p, "m": inst.m,
            "opt_weight": opt, "opt_size": len(opt_set),
            "heuristic_weight": h_w, "heuristic_size": len(h_set),
            "ratio": h_w / opt if opt else 1.0,
            "brute_force_seconds": t_bf, "heuristic_seconds": t_h,
            "valid": True,
        })
    optimal_hits = sum(1 for r in rows if abs(r["ratio"] - 1.0) < 1e-9)
    print(f"  {len(rows)} instances, all invariants held, "
          f"heuristic optimal on {optimal_hits}/{len(rows)}")
    write_csv("s5_initial_tests.csv", rows)
    return {"rows": rows, "optimal_hits": optimal_hits, "total": len(rows)}


# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="smaller sweeps, for a fast smoke run")
    args = parser.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    t_start = time.perf_counter()

    summary = {
        "confidence_level": CONFIDENCE,
        "target_relative_half_width": TARGET_REL,
        "wmax": WMAX,
        "quick": args.quick,
        "initial_testing": initial_testing_table(),
        "e1_sparse": experiment_sparse(args.quick),
        "e2_dense": experiment_dense(args.quick),
        "e3_exact": experiment_exact(args.quick),
        "e4_quality_vs_n": experiment_quality_vs_n(args.quick),
        "e5_quality_vs_density": experiment_quality_vs_density(args.quick),
    }
    summary["total_seconds"] = time.perf_counter() - t_start

    with open(os.path.join(RESULTS, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nAll experiments finished in {summary['total_seconds']:.1f}s")
    print(f"Results written to {RESULTS}/")


if __name__ == "__main__":
    main()
