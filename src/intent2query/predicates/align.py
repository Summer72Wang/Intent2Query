"""Time alignment helpers for predicates over uneven timestamp grids.

Intent2Query tracks may share a sensor frame but not a uniform sampling grid
(e.g. an object enters/leaves the ROI mid-window, or the LiDAR drops a
frame). Pairwise predicates need a common time base. We provide:

- ``track_seconds``: convert a track's ``datetime`` list into seconds since
  a shared epoch (the earlier of the two start times).
- ``overlap_window``: the (t0, t1) interval where both tracks have samples.
- ``align_pair``: linearly interpolate both tracks onto a common dense grid
  spanning the overlap window. Returns common timestamps (seconds since
  epoch) and per-track aligned arrays for x, y, vx, vy, speed, heading.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import numpy as np

from intent2query.world.schemas import AgentTrack


def track_seconds(track: AgentTrack, epoch: datetime) -> np.ndarray:
    if not track.timestamps:
        return np.array([], dtype=np.float64)
    return np.asarray(
        [(t - epoch).total_seconds() for t in track.timestamps], dtype=np.float64
    )


def overlap_window(a: AgentTrack, b: AgentTrack) -> Optional[tuple[datetime, datetime]]:
    if not a.timestamps or not b.timestamps:
        return None
    t0 = max(a.timestamps[0], b.timestamps[0])
    t1 = min(a.timestamps[-1], b.timestamps[-1])
    if t1 <= t0:
        return None
    return t0, t1


@dataclass(slots=True)
class AlignedPair:
    """Two tracks resampled onto a common time base."""

    t: np.ndarray  # seconds since epoch, shape (N,)
    epoch: datetime
    a_x: np.ndarray
    a_y: np.ndarray
    a_vx: np.ndarray
    a_vy: np.ndarray
    a_speed: np.ndarray
    a_heading: Optional[np.ndarray]
    b_x: np.ndarray
    b_y: np.ndarray
    b_vx: np.ndarray
    b_vy: np.ndarray
    b_speed: np.ndarray
    b_heading: Optional[np.ndarray]

    @property
    def num_samples(self) -> int:
        return int(self.t.size)


def _interp(target: np.ndarray, src_t: np.ndarray, src_v: Optional[np.ndarray]) -> np.ndarray:
    if src_v is None or src_v.size == 0:
        return np.zeros_like(target)
    return np.interp(target, src_t, src_v)


def _interp_optional(
    target: np.ndarray, src_t: np.ndarray, src_v: Optional[np.ndarray]
) -> Optional[np.ndarray]:
    if src_v is None:
        return None
    return _interp(target, src_t, src_v)


def _velocities(track: AgentTrack, src_t: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return interpolated (vx, vy). Falls back to finite-difference of x/y."""
    if track.vx is not None and track.vy is not None:
        return _interp(target, src_t, track.vx), _interp(target, src_t, track.vy)
    if src_t.size < 2:
        return np.zeros_like(target), np.zeros_like(target)
    dt = np.diff(src_t)
    dt[dt == 0] = np.nan
    vx_src = np.concatenate([[0.0], np.diff(track.x) / dt])
    vy_src = np.concatenate([[0.0], np.diff(track.y) / dt])
    vx_src = np.nan_to_num(vx_src)
    vy_src = np.nan_to_num(vy_src)
    return _interp(target, src_t, vx_src), _interp(target, src_t, vy_src)


def align_pair(
    a: AgentTrack,
    b: AgentTrack,
    *,
    sample_hz: float = 10.0,
) -> Optional[AlignedPair]:
    """Linearly resample both tracks onto a common dense grid over their overlap.

    Returns ``None`` if the tracks do not temporally overlap.
    """
    win = overlap_window(a, b)
    if win is None:
        return None
    epoch = min(a.timestamps[0], b.timestamps[0])

    a_t = track_seconds(a, epoch)
    b_t = track_seconds(b, epoch)

    t0_s = (win[0] - epoch).total_seconds()
    t1_s = (win[1] - epoch).total_seconds()
    n = max(2, int(round((t1_s - t0_s) * sample_hz)) + 1)
    target = np.linspace(t0_s, t1_s, n)

    a_x = _interp(target, a_t, a.x)
    a_y = _interp(target, a_t, a.y)
    b_x = _interp(target, b_t, b.x)
    b_y = _interp(target, b_t, b.y)

    a_vx, a_vy = _velocities(a, a_t, target)
    b_vx, b_vy = _velocities(b, b_t, target)

    a_speed = (
        _interp(target, a_t, a.speed)
        if a.speed is not None
        else np.hypot(a_vx, a_vy)
    )
    b_speed = (
        _interp(target, b_t, b.speed)
        if b.speed is not None
        else np.hypot(b_vx, b_vy)
    )

    a_heading = _interp_optional(target, a_t, a.heading_deg)
    b_heading = _interp_optional(target, b_t, b.heading_deg)

    return AlignedPair(
        t=target,
        epoch=epoch,
        a_x=a_x,
        a_y=a_y,
        a_vx=a_vx,
        a_vy=a_vy,
        a_speed=a_speed,
        a_heading=a_heading,
        b_x=b_x,
        b_y=b_y,
        b_vx=b_vx,
        b_vy=b_vy,
        b_speed=b_speed,
        b_heading=b_heading,
    )
