"""Pairwise predicates over two ``AgentTrack`` objects.

All predicates here align the two tracks onto a shared time grid via
:func:`intent2query.predicates.align.align_pair` and operate on the resulting
arrays. Heading-relative geometry is used when at least one heading signal
is available; otherwise we fall back to velocity-direction or warn.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from intent2query.predicates.align import AlignedPair, align_pair
from intent2query.predicates.result import PredicateResult
from intent2query.world.schemas import AgentTrack

DISTANCE_LT_DEFAULT = 5.0  # m
FOLLOW_DISTANCE_MAX = 25.0  # m
FOLLOW_HEADING_TOL_DEG = 45.0
FOLLOW_SPEED_REL_TOL = 0.8  # |va-vb|/max(va,vb) ≤ this


def _heading_unit(heading_deg: Optional[np.ndarray], vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    """Forward unit vector per sample.

    Prefers ``heading_deg`` (CW from north → fx=sin(h), fy=cos(h)). Falls
    back to the normalized velocity vector when heading is missing.
    """
    if heading_deg is not None and heading_deg.size:
        rad = np.deg2rad(heading_deg)
        return np.stack([np.sin(rad), np.cos(rad)], axis=-1)
    speed = np.hypot(vx, vy)
    speed = np.where(speed < 1e-6, 1.0, speed)
    return np.stack([vx / speed, vy / speed], axis=-1)


def _no_overlap_result(name: str) -> PredicateResult:
    return PredicateResult(False, warnings=[f"{name}: tracks do not temporally overlap"])


def distance_lt(
    a: AgentTrack,
    b: AgentTrack,
    *,
    threshold_m: float = DISTANCE_LT_DEFAULT,
) -> PredicateResult:
    """True if the minimum centroid distance over the overlap is < ``threshold_m``."""
    ap = align_pair(a, b)
    if ap is None:
        return _no_overlap_result("distance_lt")
    d = np.hypot(ap.b_x - ap.a_x, ap.b_y - ap.a_y)
    min_d = float(d.min())
    idx = int(np.argmin(d))
    return PredicateResult(
        holds=min_d < threshold_m,
        score=float(min_d),
        evidence={
            "threshold_m": threshold_m,
            "min_distance_m": min_d,
            "min_distance_t_s": float(ap.t[idx]),
            "mean_distance_m": float(d.mean()),
        },
    )


def _ahead_metric(ap: AlignedPair) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample (forward_proj, lateral_proj) of B in A's frame."""
    fwd = _heading_unit(ap.a_heading, ap.a_vx, ap.a_vy)  # (N,2)
    rel = np.stack([ap.b_x - ap.a_x, ap.b_y - ap.a_y], axis=-1)  # (N,2)
    fwd_proj = np.einsum("ij,ij->i", rel, fwd)
    # left-perpendicular for lateral component
    left = np.stack([-fwd[:, 1], fwd[:, 0]], axis=-1)
    lat_proj = np.einsum("ij,ij->i", rel, left)
    return fwd_proj, lat_proj


def ahead_of(
    a: AgentTrack,
    b: AgentTrack,
    *,
    min_fraction: float = 0.6,
) -> PredicateResult:
    """True if B lies in A's forward half-plane for ≥ ``min_fraction`` of overlap."""
    ap = align_pair(a, b)
    if ap is None:
        return _no_overlap_result("ahead_of")
    fwd_proj, _ = _ahead_metric(ap)
    frac = float(np.mean(fwd_proj > 0)) if fwd_proj.size else 0.0
    warnings = []
    if a.heading_deg is None:
        warnings.append("ahead_of: A heading missing, used velocity direction")
    return PredicateResult(
        holds=frac >= min_fraction,
        score=frac,
        evidence={
            "fraction_ahead": frac,
            "mean_forward_projection_m": float(fwd_proj.mean()) if fwd_proj.size else 0.0,
        },
        warnings=warnings,
    )


def behind(
    a: AgentTrack,
    b: AgentTrack,
    *,
    min_fraction: float = 0.6,
) -> PredicateResult:
    """True if B lies in A's rear half-plane for ≥ ``min_fraction`` of overlap."""
    ap = align_pair(a, b)
    if ap is None:
        return _no_overlap_result("behind")
    fwd_proj, _ = _ahead_metric(ap)
    frac = float(np.mean(fwd_proj < 0)) if fwd_proj.size else 0.0
    return PredicateResult(
        holds=frac >= min_fraction,
        score=frac,
        evidence={
            "fraction_behind": frac,
            "mean_forward_projection_m": float(fwd_proj.mean()) if fwd_proj.size else 0.0,
        },
    )


def follow(
    a: AgentTrack,
    b: AgentTrack,
    *,
    max_distance_m: float = FOLLOW_DISTANCE_MAX,
    heading_tol_deg: float = FOLLOW_HEADING_TOL_DEG,
    speed_rel_tol: float = FOLLOW_SPEED_REL_TOL,
    min_fraction: float = 0.4,
) -> PredicateResult:
    """True if A is following B: A behind B, similar heading, similar speed, close enough.

    Heuristic without lane info: heading similarity is taken as a proxy for
    "same lane / same direction of travel".
    """
    ap = align_pair(a, b)
    if ap is None:
        return _no_overlap_result("follow")

    # B in A's forward half-plane (so A is behind B).
    fwd_proj, lat_proj = _ahead_metric(ap)
    distance = np.hypot(ap.b_x - ap.a_x, ap.b_y - ap.a_y)

    # Heading agreement (or velocity direction agreement as fallback).
    fa = _heading_unit(ap.a_heading, ap.a_vx, ap.a_vy)
    fb = _heading_unit(ap.b_heading, ap.b_vx, ap.b_vy)
    cos_sim = np.einsum("ij,ij->i", fa, fb)
    heading_ok = cos_sim >= np.cos(np.deg2rad(heading_tol_deg))

    denom = np.maximum(np.maximum(ap.a_speed, ap.b_speed), 1e-3)
    speed_rel = np.abs(ap.a_speed - ap.b_speed) / denom
    speed_ok = speed_rel <= speed_rel_tol

    cond = (fwd_proj > 0) & (distance <= max_distance_m) & heading_ok & speed_ok
    frac = float(np.mean(cond)) if cond.size else 0.0
    return PredicateResult(
        holds=frac >= min_fraction,
        score=frac,
        evidence={
            "fraction_following": frac,
            "min_distance_m": float(distance.min()) if distance.size else None,
            "mean_cos_heading": float(cos_sim.mean()) if cos_sim.size else None,
            "mean_speed_rel_diff": float(speed_rel.mean()) if speed_rel.size else None,
            "thresholds": {
                "max_distance_m": max_distance_m,
                "heading_tol_deg": heading_tol_deg,
                "speed_rel_tol": speed_rel_tol,
            },
        },
        warnings=(
            ["follow: A heading missing, used velocity direction"]
            if a.heading_deg is None
            else []
        ),
    )
