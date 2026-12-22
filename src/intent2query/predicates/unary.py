"""Single-track (unary) predicates.

All thresholds are explicit defaults you can override per-call. None of these
require map data; they operate purely on the kinematic fields populated by
:mod:`intent2query.world.normalize`.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from intent2query.predicates.result import PredicateResult
from intent2query.world.kinematics import unwrap_heading_deg
from intent2query.world.schemas import AgentTrack

STOP_SPEED_THRESH = 0.5  # m/s
MOVING_SPEED_THRESH = 1.0  # m/s
BRAKE_HARD_THRESH = -2.5  # m/s^2
ACCELERATE_THRESH = 2.0  # m/s^2
TURN_DEG_THRESH = 25.0  # degrees of net heading change


def _require_speed(track: AgentTrack) -> tuple[Optional[np.ndarray], list[str]]:
    warnings: list[str] = []
    if track.speed is None or track.speed.size == 0:
        warnings.append("track has no speed signal")
        return None, warnings
    return track.speed, warnings


def stop(
    track: AgentTrack,
    *,
    speed_thresh: float = STOP_SPEED_THRESH,
    min_fraction: float = 0.6,
) -> PredicateResult:
    """True when the agent is below ``speed_thresh`` for ≥ ``min_fraction`` of the window.

    Heuristic: pure speed gating with a fractional dwell requirement. Cannot
    distinguish a parked vehicle from a stopped-at-light vehicle without
    map / signal data.
    """
    speed, warnings = _require_speed(track)
    if speed is None:
        return PredicateResult(False, warnings=warnings)
    below = speed <= speed_thresh
    frac = float(np.mean(below)) if below.size else 0.0
    holds = frac >= min_fraction
    return PredicateResult(
        holds=holds,
        score=frac,
        evidence={
            "speed_thresh": speed_thresh,
            "fraction_below": frac,
            "min_speed": float(speed.min()) if speed.size else None,
            "mean_speed": float(speed.mean()) if speed.size else None,
        },
        warnings=warnings,
    )


def moving(
    track: AgentTrack,
    *,
    speed_thresh: float = MOVING_SPEED_THRESH,
    min_fraction: float = 0.5,
) -> PredicateResult:
    """True when the agent exceeds ``speed_thresh`` for ≥ ``min_fraction`` of the window."""
    speed, warnings = _require_speed(track)
    if speed is None:
        return PredicateResult(False, warnings=warnings)
    above = speed >= speed_thresh
    frac = float(np.mean(above)) if above.size else 0.0
    return PredicateResult(
        holds=frac >= min_fraction,
        score=frac,
        evidence={
            "speed_thresh": speed_thresh,
            "fraction_above": frac,
            "max_speed": float(speed.max()) if speed.size else None,
        },
        warnings=warnings,
    )


def brake_hard(
    track: AgentTrack,
    *,
    accel_thresh: float = BRAKE_HARD_THRESH,
) -> PredicateResult:
    """True if any longitudinal-accel sample is below ``accel_thresh`` (i.e. very negative).

    Heuristic: uses ``track.accel`` (signed d|v|/dt). This is a longitudinal
    proxy and does not separate true braking from speed loss caused by sharp
    turns.
    """
    warnings: list[str] = []
    if track.accel is None or track.accel.size == 0:
        warnings.append("track has no accel signal")
        return PredicateResult(False, warnings=warnings)
    a = track.accel
    min_a = float(a.min())
    holds = min_a <= accel_thresh
    idx = int(np.argmin(a))
    return PredicateResult(
        holds=holds,
        score=float(min(1.0, max(0.0, (accel_thresh - min_a) / abs(accel_thresh)))),
        evidence={
            "accel_thresh": accel_thresh,
            "min_accel": min_a,
            "min_accel_index": idx,
            "min_accel_t": (
                track.timestamps[idx].isoformat() if idx < len(track.timestamps) else None
            ),
        },
        warnings=warnings + ["accel is a |v|-derivative proxy, not true longitudinal accel"],
    )


def accelerate(
    track: AgentTrack,
    *,
    accel_thresh: float = ACCELERATE_THRESH,
) -> PredicateResult:
    """True if any sample's signed accel exceeds ``accel_thresh``."""
    warnings: list[str] = []
    if track.accel is None or track.accel.size == 0:
        warnings.append("track has no accel signal")
        return PredicateResult(False, warnings=warnings)
    a = track.accel
    max_a = float(a.max())
    holds = max_a >= accel_thresh
    idx = int(np.argmax(a))
    return PredicateResult(
        holds=holds,
        score=float(min(1.0, max(0.0, (max_a - accel_thresh) / max(accel_thresh, 1e-6)))),
        evidence={
            "accel_thresh": accel_thresh,
            "max_accel": max_a,
            "max_accel_index": idx,
        },
        warnings=warnings,
    )


def _net_heading_change_deg(track: AgentTrack) -> Optional[float]:
    if track.heading_deg is None or track.heading_deg.size < 2:
        return None
    unwrapped = unwrap_heading_deg(track.heading_deg)
    return float(unwrapped[-1] - unwrapped[0])


def turn_left(
    track: AgentTrack,
    *,
    turn_deg_thresh: float = TURN_DEG_THRESH,
) -> PredicateResult:
    """True if net heading rotates counter-clockwise (left) by ≥ ``turn_deg_thresh``.

    Heading is degrees-clockwise-from-north, so a *left* turn corresponds to
    a *negative* delta after unwrapping.
    """
    delta = _net_heading_change_deg(track)
    warnings: list[str] = []
    if delta is None:
        warnings.append("track has insufficient heading samples")
        return PredicateResult(False, warnings=warnings)
    holds = delta <= -turn_deg_thresh
    return PredicateResult(
        holds=holds,
        score=float(max(0.0, -delta) / max(turn_deg_thresh, 1e-6)),
        evidence={"net_heading_delta_deg": delta, "thresh_deg": turn_deg_thresh},
        warnings=warnings,
    )


def turn_right(
    track: AgentTrack,
    *,
    turn_deg_thresh: float = TURN_DEG_THRESH,
) -> PredicateResult:
    """True if net heading rotates clockwise (right) by ≥ ``turn_deg_thresh``."""
    delta = _net_heading_change_deg(track)
    warnings: list[str] = []
    if delta is None:
        warnings.append("track has insufficient heading samples")
        return PredicateResult(False, warnings=warnings)
    holds = delta >= turn_deg_thresh
    return PredicateResult(
        holds=holds,
        score=float(max(0.0, delta) / max(turn_deg_thresh, 1e-6)),
        evidence={"net_heading_delta_deg": delta, "thresh_deg": turn_deg_thresh},
        warnings=warnings,
    )
