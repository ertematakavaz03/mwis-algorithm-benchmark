"""
Statistical helpers for the performance experiments (Section 6 of the report).

A single timing measurement is not reliable, because the operating system
scheduler, the cache state and interpreter warm-up all add noise.  For each
input size the driver takes many measurements and reports a confidence interval
instead of a single number.

Confidence interval
-------------------
For r measurements x_1..x_r with sample mean a = xbar and sample standard
deviation s, the two-sided (1 - alpha) confidence interval for the mean is

    [a - b, a + b],     b = t_{alpha/2, r-1} * s / sqrt(r)

using the Student-t distribution, because the sample is finite and the
population variance is unknown.  The project requires a confidence level of at
least 90% and an interval narrow enough that b/a < 0.1, so the experiment
driver keeps adding replications until that holds.
"""

from __future__ import annotations

import math
import statistics
import time
from dataclasses import dataclass, asdict


# Student-t critical values t_{alpha/2, df} read from a standard table (df = r-1).
_T_TABLE = {
    0.90: {1: 6.314, 2: 2.920, 3: 2.353, 4: 2.132, 5: 2.015, 6: 1.943, 7: 1.895,
           8: 1.860, 9: 1.833, 10: 1.812, 12: 1.782, 15: 1.753, 20: 1.725,
           24: 1.711, 29: 1.699, 30: 1.697, 40: 1.684, 60: 1.671, 120: 1.658},
    0.95: {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
           8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086,
           24: 2.064, 29: 2.045, 30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980},
}
_Z_INFINITY = {0.90: 1.645, 0.95: 1.960}


def t_critical(confidence: float, df: int) -> float:
    """Two-sided Student-t critical value, interpolated conservatively."""
    if confidence not in _T_TABLE:
        raise ValueError(f"unsupported confidence level {confidence}")
    table = _T_TABLE[confidence]
    if df <= 0:
        return float("inf")
    if df in table:
        return table[df]
    keys = sorted(table)
    if df > keys[-1]:
        return _Z_INFINITY[confidence]
    # Use the next smaller df -> a slightly larger (more conservative) t value.
    lower = max(k for k in keys if k < df)
    return table[lower]


@dataclass
class Measurement:
    """Summary statistics for one input size."""

    n: int
    replications: int
    mean: float                 # a
    stdev: float                # s
    half_width: float           # b
    ci_low: float               # a - b
    ci_high: float              # a + b
    rel_half_width: float       # b / a  (must be < 0.1)
    confidence: float
    precise: bool               # did b/a < 0.1 hold?
    extra: dict

    def as_row(self) -> dict:
        row = asdict(self)
        row.pop("extra")
        row.update(self.extra)
        return row


def summarize(n: int, samples: list[float], confidence: float = 0.95,
              target_rel: float = 0.10, extra: dict | None = None) -> Measurement:
    """Turn a list of timings into a Measurement with a t-based CI."""
    r = len(samples)
    if r < 2:
        raise ValueError("need at least 2 replications for a confidence interval")
    a = statistics.fmean(samples)
    s = statistics.stdev(samples)
    b = t_critical(confidence, r - 1) * s / math.sqrt(r)
    rel = b / a if a > 0 else float("inf")
    return Measurement(
        n=n, replications=r, mean=a, stdev=s, half_width=b,
        ci_low=a - b, ci_high=a + b, rel_half_width=rel,
        confidence=confidence, precise=rel < target_rel, extra=extra or {},
    )


def measure_until_precise(
    make_input,
    run,
    n: int,
    confidence: float = 0.95,
    target_rel: float = 0.10,
    min_reps: int = 30,
    max_reps: int = 400,
    batch: int = 10,
    extra: dict | None = None,
    time_budget: float | None = None,
) -> Measurement:
    """
    Time `run` on inputs from `make_input` until the CI is narrow enough.

    make_input(i) returns a fresh random instance, so the average is taken over
    instances as well as over run-to-run noise; building the instance is not
    timed.  Replications are added in batches until b/a < target_rel, with a cap
    so the loop cannot run forever.
    """
    samples: list[float] = []
    start_wall = time.perf_counter()

    while True:
        for _ in range(batch if samples else min_reps):
            payload = make_input(len(samples))
            t0 = time.perf_counter()
            run(payload)
            samples.append(time.perf_counter() - t0)

        m = summarize(n, samples, confidence, target_rel, extra)
        if m.precise and len(samples) >= min_reps:
            return m
        if len(samples) >= max_reps:
            return m
        if time_budget is not None and time.perf_counter() - start_wall > time_budget:
            return m


def fit_power_law(ns: list[float], times: list[float]) -> dict:
    """
    Least-squares fit of log T = k * log n + log c, i.e. T = c * n^k.

    Returns the exponent k, the constant c, and the coefficient of
    determination R^2 of the fit in log-log space.
    """
    xs = [math.log(n) for n in ns]
    ys = [math.log(t) for t in times]
    k, intercept, r2 = _linear_fit(xs, ys)
    return {"exponent": k, "constant": math.exp(intercept), "r2": r2,
            "intercept": intercept}


def fit_exponential(ns: list[float], times: list[float]) -> dict:
    """
    Least-squares fit of ln T = n * ln(base) + ln c, i.e. T = c * base^n.

    Used for the exact solver, whose growth is exponential rather than
    polynomial, so log-log axes would not straighten it.
    """
    xs = [float(n) for n in ns]
    ys = [math.log(t) for t in times]
    slope, intercept, r2 = _linear_fit(xs, ys)
    return {"base": math.exp(slope), "constant": math.exp(intercept), "r2": r2,
            "slope": slope, "intercept": intercept}


def _linear_fit(xs: list[float], ys: list[float]) -> tuple[float, float, float]:
    """Ordinary least squares y = slope*x + intercept; also returns R^2."""
    n = len(xs)
    if n < 2:
        raise ValueError("need at least two points to fit a line")
    mx = statistics.fmean(xs)
    my = statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 if ss_tot == 0 else 1.0 - ss_res / ss_tot
    return slope, intercept, r2
