"""STL quantitative robustness evaluator over discrete time grids.

Computes rho(phi, t) for each time index t, where:
  - rho > 0 implies boolean satisfaction
  - rho <= 0 implies boolean violation
  - magnitude indicates "how much" the formula is satisfied/violated

Robustness semantics (discrete-time):
  NumericAtom(signal >= c):  rho(t) = signal(t) - c
  NumericAtom(signal <= c):  rho(t) = c - signal(t)
  NumericAtom(signal > c):   rho(t) = signal(t) - c
  NumericAtom(signal < c):   rho(t) = c - signal(t)
  Not(phi):                  rho(t) = -rho(phi, t)
  And(items):                rho(t) = min_i rho(items[i], t)
  Or(items):                 rho(t) = max_i rho(items[i], t)
  Eventually[a,b](phi):     rho(t) = max_{t' in [t+a, t+b]} rho(phi, t')
  Always[a,b](phi):          rho(t) = min_{t' in [t+a, t+b]} rho(phi, t')
  Until[a,b](left, right):  rho(t) = max_{t' in [t+max(a,1),t+b]}
                                          min(rho(right,t'),
                                              min_{t'' in [t,t')} rho(left,t''))
                             (the left operand must hold for at least one sample before the
                             right one, so "(not A) U A" describes a real transition)
"""

from __future__ import annotations

from collections import deque
from typing import Any, Optional

import numpy as np

from intent2query.dsl.ast import (
    Always,
    And,
    Eventually,
    EventAtom,
    Formula,
    MapAtom,
    Not,
    NumericAtom,
    Or,
    RelationalAtom,
    Until,
)
from intent2query.dsl.macros import expand
from intent2query.execution.map_predicates import ZoneData, evaluate_map_predicate
from intent2query.execution.relations import KAPPA, evaluate_relational
from intent2query.execution.signals import SignalCache
from intent2query.world.schemas import AgentTrack


class EvalContext:
    """Evaluation context carrying bindings, signals, zones, and diagnostics."""

    def __init__(
        self,
        binding: dict[str, AgentTrack],
        dt: float,
        zones: Optional[ZoneData] = None,
        horizon: float = 30.0,
    ) -> None:
        self.binding = binding
        self.dt = dt  # time step in seconds
        self.signals = SignalCache(binding)
        self.zones = zones
        self.horizon = horizon
        self.warnings: list[str] = []
        self.evidence: list[dict[str, Any]] = []
        # Track length (all tracks should be same length after resampling)
        self.T = next(iter(binding.values())).num_samples

    def time_offset(self, seconds: float) -> int:
        """Convert seconds to time index offset."""
        return max(0, int(round(seconds / self.dt)))


def compute_robustness(formula: Formula, ctx: EvalContext) -> np.ndarray:
    """Compute robustness trace rho(t) for all time indices.

    Returns array of shape (T,) with robustness values.
    """
    T = ctx.T

    # --- Atomic formulas ---
    if isinstance(formula, NumericAtom):
        signal = ctx.signals.get(formula.signal, formula.args)
        rho = _numeric_robustness(signal, formula.op, formula.value)
        # Record evidence
        ctx.evidence.append({
            "kind": "NumericAtom",
            "signal": formula.signal,
            "args": formula.args,
            "op": formula.op,
            "threshold": formula.value,
            "max_robustness": float(np.max(rho)),
            "min_robustness": float(np.min(rho)),
        })
        return rho

    if isinstance(formula, RelationalAtom):
        tracks = [ctx.binding[a] for a in formula.args]
        bool_arr, warns = evaluate_relational(formula.predicate, tracks, formula.params)
        ctx.warnings.extend(warns)
        rho = np.where(bool_arr, KAPPA, -KAPPA)
        ctx.evidence.append({
            "kind": "RelationalAtom",
            "predicate": formula.predicate,
            "args": formula.args,
            "fraction_true": float(np.mean(bool_arr)),
        })
        return rho

    if isinstance(formula, MapAtom):
        track = ctx.binding[formula.args[0]]
        bool_arr, warns = evaluate_map_predicate(
            formula.predicate, track, ctx.zones, formula.params
        )
        ctx.warnings.extend(warns)
        if bool_arr is None:
            # Map data unavailable — return -KAPPA everywhere
            return np.full(T, -KAPPA)
        rho = np.where(bool_arr, KAPPA, -KAPPA)
        ctx.evidence.append({
            "kind": "MapAtom",
            "predicate": formula.predicate,
            "args": formula.args,
            "fraction_true": float(np.mean(bool_arr)),
        })
        return rho

    if isinstance(formula, EventAtom):
        # Lazy expansion: expand macro, then evaluate the expansion
        expanded = expand(formula, horizon=ctx.horizon)
        rho = compute_robustness(expanded, ctx)
        ctx.evidence.append({
            "kind": "EventAtom",
            "name": formula.name,
            "args": formula.args,
            "max_robustness": float(np.max(rho)),
        })
        return rho

    # --- Boolean combinators ---
    if isinstance(formula, Not):
        return -compute_robustness(formula.child, ctx)

    if isinstance(formula, And):
        if not formula.items:
            return np.full(T, KAPPA)
        rho = compute_robustness(formula.items[0], ctx)
        for item in formula.items[1:]:
            rho = np.minimum(rho, compute_robustness(item, ctx))
        return rho

    if isinstance(formula, Or):
        if not formula.items:
            return np.full(T, -KAPPA)
        rho = compute_robustness(formula.items[0], ctx)
        for item in formula.items[1:]:
            rho = np.maximum(rho, compute_robustness(item, ctx))
        return rho

    # --- Temporal operators ---
    if isinstance(formula, Eventually):
        child_rho = compute_robustness(formula.child, ctx)
        return _eventually(child_rho, formula.interval, ctx)

    if isinstance(formula, Always):
        child_rho = compute_robustness(formula.child, ctx)
        return _always(child_rho, formula.interval, ctx)

    if isinstance(formula, Until):
        left_rho = compute_robustness(formula.left, ctx)
        right_rho = compute_robustness(formula.right, ctx)
        return _until(left_rho, right_rho, formula.interval, ctx)

    raise TypeError(f"Unknown formula type: {type(formula)}")


# ---------------------------------------------------------------------------
# Robustness helpers
# ---------------------------------------------------------------------------

def _numeric_robustness(signal: np.ndarray, op: str, value: float) -> np.ndarray:
    """Compute robustness for a numeric comparison."""
    if op in (">", ">="):
        return signal - value
    if op in ("<", "<="):
        return value - signal
    if op == "==":
        return -np.abs(signal - value)
    if op == "!=":
        return np.abs(signal - value)
    raise ValueError(f"Unknown comparator: {op}")


def _forward_sliding_max(arr: np.ndarray, W: int) -> np.ndarray:
    """result[i] = max(arr[i : min(i+W, n)]) in O(n) using monotonic deque."""
    n = len(arr)
    if n == 0:
        return arr.copy()
    if W <= 1:
        return arr.copy()
    if W >= n:
        m = np.max(arr)
        result = np.empty(n, dtype=float)
        running = arr[-1]
        for i in range(n - 1, -1, -1):
            running = max(running, arr[i])
            result[i] = running
        return result
    rev = arr[::-1].copy()
    out = np.empty(n, dtype=float)
    dq: deque[int] = deque()
    for i in range(n):
        while dq and rev[dq[-1]] <= rev[i]:
            dq.pop()
        dq.append(i)
        if dq[0] <= i - W:
            dq.popleft()
        out[i] = rev[dq[0]]
    return out[::-1]


def _forward_sliding_min(arr: np.ndarray, W: int) -> np.ndarray:
    """result[i] = min(arr[i : min(i+W, n)]) in O(n) using monotonic deque."""
    n = len(arr)
    if n == 0:
        return arr.copy()
    if W <= 1:
        return arr.copy()
    if W >= n:
        result = np.empty(n, dtype=float)
        running = arr[-1]
        for i in range(n - 1, -1, -1):
            running = min(running, arr[i])
            result[i] = running
        return result
    rev = arr[::-1].copy()
    out = np.empty(n, dtype=float)
    dq: deque[int] = deque()
    for i in range(n):
        while dq and rev[dq[-1]] >= rev[i]:
            dq.pop()
        dq.append(i)
        if dq[0] <= i - W:
            dq.popleft()
        out[i] = rev[dq[0]]
    return out[::-1]


def _eventually(
    child_rho: np.ndarray, interval: list[float], ctx: EvalContext
) -> np.ndarray:
    """F_[a,b](phi): rho(t) = max_{t' in [t+a, t+b]} rho(phi, t'). O(T) via sliding window."""
    T = len(child_rho)
    a_idx = ctx.time_offset(interval[0])
    b_idx = ctx.time_offset(interval[1])
    W = b_idx - a_idx + 1

    if W <= 0 or a_idx >= T:
        return np.full(T, -np.inf)

    smax = _forward_sliding_max(child_rho, W)
    result = np.full(T, -np.inf)
    n_valid = T - a_idx
    if n_valid > 0:
        result[:n_valid] = smax[a_idx : a_idx + n_valid]
    return result


def _always(
    child_rho: np.ndarray, interval: list[float], ctx: EvalContext
) -> np.ndarray:
    """G_[a,b](phi): rho(t) = min_{t' in [t+a, t+b]} rho(phi, t'). O(T) via sliding window."""
    T = len(child_rho)
    a_idx = ctx.time_offset(interval[0])
    b_idx = ctx.time_offset(interval[1])
    W = b_idx - a_idx + 1

    if W <= 0 or a_idx >= T:
        return np.full(T, np.inf)

    smin = _forward_sliding_min(child_rho, W)
    result = np.full(T, np.inf)
    n_valid = T - a_idx
    if n_valid > 0:
        result[:n_valid] = smin[a_idx : a_idx + n_valid]
    return result


def _until(
    left_rho: np.ndarray,
    right_rho: np.ndarray,
    interval: list[float],
    ctx: EvalContext,
) -> np.ndarray:
    """phi_L U_[a,b] phi_R, vectorized over t (one NumPy pass per offset).

    rho(t) = max over t' in [t + max(a, 1), t + b] of min(rho_R(t'), min_{t <= t'' < t'} rho_L(t'')).
    The offset starts at one sample, so the left operand must hold before the right one does;
    with a zero offset the left operand's window would be empty and L U R would reduce to F R.
    """
    left = np.asarray(left_rho, float)
    right = np.asarray(right_rho, float)
    a_idx = ctx.time_offset(interval[0])
    b_idx = ctx.time_offset(interval[1])
    T = len(left)
    best = np.full(T, -np.inf)
    running_min = np.full(T, np.inf)  # running_min[t] = min(left[t .. t+d-1])
    for d in range(1, min(b_idx, T - 1) + 1):
        running_min[: T - d + 1] = np.minimum(running_min[: T - d + 1], left[d - 1:])
        if d >= max(a_idx, 1):
            cand = np.minimum(right[d:], running_min[: T - d])
            best[: T - d] = np.maximum(best[: T - d], cand)
    return best
