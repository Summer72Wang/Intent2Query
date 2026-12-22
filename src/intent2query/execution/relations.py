"""Geometric relational predicate evaluation.

Evaluates relational predicates from the DSL registry over bound agent tracks.
Returns boolean arrays of shape (T,) for pointwise robustness.

For predicates like ahead_of, behind, follow that produce a single boolean
over the entire overlap window, we broadcast the result to a constant array.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from intent2query.execution.signals import (
    compute_closing_speed,
    compute_distance,
    compute_ttc,
)
from intent2query.predicates.pairwise import ahead_of, behind, follow
from intent2query.world.schemas import AgentTrack


# Robustness constant for boolean-valued predicates
KAPPA: float = 1.0


def evaluate_relational(
    predicate: str,
    tracks: list[AgentTrack],
    params: dict[str, Any],
) -> tuple[np.ndarray, list[str]]:
    """Evaluate a relational predicate, returning a per-timestep boolean array.

    Returns:
        (bool_array of shape (T,), warnings)
    """
    warnings: list[str] = []
    T = tracks[0].num_samples

    if predicate == "near":
        threshold = params.get("threshold_m", 5.0)
        dist = compute_distance(tracks[0], tracks[1])
        return dist <= threshold, warnings

    if predicate == "approaching":
        threshold = params.get("threshold_mps", 1.0)
        cs = compute_closing_speed(tracks[0], tracks[1])
        return cs >= threshold, warnings

    if predicate == "conflict_proximity":
        d_thresh = params.get("distance_m", 3.0)
        t_thresh = params.get("ttc_s", 1.5)
        dist = compute_distance(tracks[0], tracks[1])
        ttc = compute_ttc(tracks[0], tracks[1])
        return (dist <= d_thresh) & (ttc <= t_thresh), warnings

    # Approximate predicates: delegate to existing implementations,
    # broadcast single boolean to full array
    # ahead_of(A, B) reads "A is ahead of B" (A lies in B's forward half-plane) and behind(A, B)
    # reads "A is behind B". The pairwise helpers take the reference agent first, so the
    # arguments are passed as (B, A).
    if predicate == "ahead_of":
        result = ahead_of(tracks[1], tracks[0], **params)
        warnings.extend(result.warnings)
        if result.warnings and "no temporal overlap" in result.warnings[0]:
            return np.zeros(T, dtype=bool), warnings
        return np.full(T, result.holds, dtype=bool), warnings

    if predicate == "behind":
        result = behind(tracks[1], tracks[0], **params)
        warnings.extend(result.warnings)
        if result.warnings and "no temporal overlap" in result.warnings[0]:
            return np.zeros(T, dtype=bool), warnings
        return np.full(T, result.holds, dtype=bool), warnings

    if predicate == "follow":
        result = follow(tracks[0], tracks[1], **params)
        warnings.extend(result.warnings)
        if result.warnings and "no temporal overlap" in result.warnings[0]:
            return np.zeros(T, dtype=bool), warnings
        return np.full(T, result.holds, dtype=bool), warnings

    raise ValueError(f"Unknown relational predicate: '{predicate}'")
