"""Safety predicates: time-to-closest-approach (TTC) and near-miss detection.

These use the closing-speed formulation, which is robust to missing
heading: at each aligned sample compute the relative position vector
``r = b - a`` and relative velocity ``v_rel = vb - va``. The instantaneous
closing speed is ``-d|r|/dt = -(r · v_rel)/|r|``. When that is positive,
TTC = ``|r| / closing_speed``.
"""

from __future__ import annotations

import numpy as np

from intent2query.predicates.align import align_pair
from intent2query.predicates.result import PredicateResult
from intent2query.world.schemas import AgentTrack

NEAR_MISS_TTC_THRESH = 1.5  # s
NEAR_MISS_DIST_THRESH = 3.0  # m


def _ttc_series(
    ax: np.ndarray,
    ay: np.ndarray,
    avx: np.ndarray,
    avy: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
    bvx: np.ndarray,
    bvy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (distance, ttc) per sample. ttc is +inf when not approaching."""
    rx = bx - ax
    ry = by - ay
    dist = np.hypot(rx, ry)
    vrx = bvx - avx
    vry = bvy - avy
    safe_dist = np.where(dist < 1e-6, 1e-6, dist)
    closing = -(rx * vrx + ry * vry) / safe_dist  # m/s
    safe_closing = np.where(closing > 1e-6, closing, 1.0)
    ttc = np.where(closing > 1e-6, dist / safe_closing, np.inf)
    return dist, ttc


def min_ttc(a: AgentTrack, b: AgentTrack) -> PredicateResult:
    """Compute the minimum time-to-collision over the overlap window.

    ``holds`` is true whenever a finite TTC was observed (i.e. the agents
    were approaching at some point). The minimum value lives in ``score``
    and ``evidence['min_ttc_s']``.
    """
    ap = align_pair(a, b)
    if ap is None:
        return PredicateResult(False, warnings=["min_ttc: tracks do not temporally overlap"])
    dist, ttc = _ttc_series(
        ap.a_x, ap.a_y, ap.a_vx, ap.a_vy, ap.b_x, ap.b_y, ap.b_vx, ap.b_vy
    )
    if not np.isfinite(ttc).any():
        return PredicateResult(
            holds=False,
            score=None,
            evidence={
                "min_distance_m": float(dist.min()),
                "approaching_samples": 0,
            },
            warnings=["min_ttc: agents never approaching during overlap"],
        )
    finite = np.isfinite(ttc)
    idx = int(np.argmin(np.where(finite, ttc, np.inf)))
    min_val = float(ttc[idx])
    return PredicateResult(
        holds=True,
        score=min_val,
        evidence={
            "min_ttc_s": min_val,
            "min_ttc_t_s": float(ap.t[idx]),
            "distance_at_min_ttc_m": float(dist[idx]),
            "min_distance_m": float(dist.min()),
            "approaching_samples": int(finite.sum()),
        },
    )


def near_miss(
    a: AgentTrack,
    b: AgentTrack,
    *,
    ttc_thresh_s: float = NEAR_MISS_TTC_THRESH,
    distance_thresh_m: float = NEAR_MISS_DIST_THRESH,
) -> PredicateResult:
    """True if there exists a sample with both TTC ≤ threshold AND distance ≤ threshold.

    Both conditions must hold at the *same* sample. The TTC threshold is the
    primary criterion; the distance gate filters out far-field "approach but
    will-never-be-close" situations.
    """
    ap = align_pair(a, b)
    if ap is None:
        return PredicateResult(False, warnings=["near_miss: tracks do not temporally overlap"])
    dist, ttc = _ttc_series(
        ap.a_x, ap.a_y, ap.a_vx, ap.a_vy, ap.b_x, ap.b_y, ap.b_vx, ap.b_vy
    )
    cond = (ttc <= ttc_thresh_s) & (dist <= distance_thresh_m)
    holds = bool(cond.any())
    if holds:
        idx = int(np.argmax(cond))
        evidence = {
            "trigger_t_s": float(ap.t[idx]),
            "trigger_distance_m": float(dist[idx]),
            "trigger_ttc_s": float(ttc[idx]),
            "ttc_thresh_s": ttc_thresh_s,
            "distance_thresh_m": distance_thresh_m,
        }
    else:
        finite_ttc = ttc[np.isfinite(ttc)]
        evidence = {
            "min_distance_m": float(dist.min()),
            "min_ttc_s": float(finite_ttc.min()) if finite_ttc.size else None,
            "ttc_thresh_s": ttc_thresh_s,
            "distance_thresh_m": distance_thresh_m,
        }
    return PredicateResult(
        holds=holds,
        score=float(dist.min()),
        evidence=evidence,
        warnings=["near_miss is centroid-based; ignores object footprint"],
    )
