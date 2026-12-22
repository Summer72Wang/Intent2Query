"""Derived kinematic helpers: speed, signed acceleration, heading unwrap."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

import numpy as np


def _dt_seconds(ts: list[datetime]) -> np.ndarray:
    if len(ts) == 0:
        return np.array([], dtype=np.float64)
    t0 = ts[0]
    return np.asarray([(t - t0).total_seconds() for t in ts], dtype=np.float64)


def derive_speed(
    x: np.ndarray,
    y: np.ndarray,
    ts: list[datetime],
    vx: Optional[np.ndarray] = None,
    vy: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Speed magnitude in m/s. Prefers (vx, vy) when both are available."""
    if vx is not None and vy is not None:
        return np.hypot(vx, vy)
    n = len(x)
    if n == 0:
        return np.array([], dtype=np.float64)
    if n == 1:
        return np.zeros(1, dtype=np.float64)
    t = _dt_seconds(ts)
    dt = np.diff(t)
    dt[dt == 0] = np.nan
    dx = np.diff(x) / dt
    dy = np.diff(y) / dt
    sp = np.hypot(dx, dy)
    sp = np.concatenate([[sp[0]], sp])
    return np.nan_to_num(sp, nan=0.0)


def derive_signed_accel(speed: np.ndarray, ts: list[datetime]) -> np.ndarray:
    """Signed longitudinal accel proxy: d|v|/dt."""
    n = len(speed)
    if n < 2:
        return np.zeros(n, dtype=np.float64)
    t = _dt_seconds(ts)
    dt = np.diff(t)
    dt[dt == 0] = np.nan
    a = np.diff(speed) / dt
    a = np.concatenate([[0.0], a])
    return np.nan_to_num(a, nan=0.0)


def derive_heading_from_xy(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Heading in degrees clockwise from north, derived from finite differences.

    For a 2D ground plane with +x = east, +y = north, the compass bearing is
    ``atan2(dx, dy)`` (note the order). Edges duplicate the nearest sample.
    """
    n = len(x)
    if n == 0:
        return np.array([], dtype=np.float64)
    if n == 1:
        return np.zeros(1, dtype=np.float64)
    dx = np.diff(x)
    dy = np.diff(y)
    bearings = np.degrees(np.arctan2(dx, dy)) % 360.0
    return np.concatenate([[bearings[0]], bearings])


def unwrap_heading_deg(heading_deg: np.ndarray) -> np.ndarray:
    """Unwrap a degree-valued heading series to remove 360° jumps."""
    if len(heading_deg) == 0:
        return heading_deg
    rad = np.deg2rad(heading_deg)
    return np.rad2deg(np.unwrap(rad))
