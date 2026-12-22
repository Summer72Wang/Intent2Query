"""Continuous signal computation over resampled scene traces.

Computes all base signals S from the DSL signal algebra on a shared
discrete time grid. These are consumed by the robustness evaluator.

Signals are lazily cached per (agent_id) or (agent_id_a, agent_id_b) pair.
"""

from __future__ import annotations

import numpy as np
from datetime import datetime
from typing import Optional

from intent2query.world.schemas import AgentTrack


def compute_speed(track: AgentTrack) -> np.ndarray:
    """speed(x,t) = sqrt(vx^2 + vy^2). Returns array of shape (T,)."""
    if track.speed is not None:
        return track.speed
    if track.vx is not None and track.vy is not None:
        return np.sqrt(track.vx ** 2 + track.vy ** 2)
    # Fallback: finite difference of position
    dt = _dt_array(track.timestamps)
    dx = np.diff(track.x)
    dy = np.diff(track.y)
    speed = np.sqrt(dx ** 2 + dy ** 2) / np.maximum(dt, 1e-9)
    return np.concatenate([[speed[0]], speed])


def compute_accel(track: AgentTrack) -> np.ndarray:
    """accel(x,t) = d|v|/dt. Longitudinal acceleration proxy."""
    if track.accel is not None:
        return track.accel
    speed = compute_speed(track)
    dt = _dt_array(track.timestamps)
    dv = np.diff(speed)
    accel = dv / np.maximum(dt, 1e-9)
    return np.concatenate([[accel[0]], accel])


def compute_heading(track: AgentTrack) -> np.ndarray:
    """heading(x,t) in degrees. Uses heading_deg if available, else from velocity."""
    if track.heading_deg is not None:
        return track.heading_deg
    if track.vx is not None and track.vy is not None:
        # heading = atan2(vx, vy) CW from north, in degrees
        return np.degrees(np.arctan2(track.vx, track.vy)) % 360.0
    return np.zeros(track.num_samples)


def compute_yaw_rate(track: AgentTrack) -> np.ndarray:
    """yaw_rate(x,t) in deg/s, positive for left (counter-clockwise) turns.

    Headings are degrees clockwise from north (the AgentTrack convention), so the yaw rate is the
    negated derivative of the unwrapped heading.
    """
    heading = compute_heading(track)
    # Unwrap to continuous
    unwrapped = np.unwrap(np.radians(heading))
    dt = _dt_array(track.timestamps)
    d_heading = np.diff(unwrapped)
    yaw_rate_rad = d_heading / np.maximum(dt, 1e-9)
    yaw_rate = -np.degrees(yaw_rate_rad)
    return np.concatenate([[yaw_rate[0]], yaw_rate])


def compute_distance(track_a: AgentTrack, track_b: AgentTrack) -> np.ndarray:
    """distance(x,y,t) = centroid-to-centroid Euclidean distance."""
    dx = track_a.x - track_b.x
    dy = track_a.y - track_b.y
    return np.sqrt(dx ** 2 + dy ** 2)


def compute_closing_speed(track_a: AgentTrack, track_b: AgentTrack) -> np.ndarray:
    """closing_speed(x,y,t) = rate of distance decrease. Positive = approaching."""
    dist = compute_distance(track_a, track_b)
    dt = _dt_array(track_a.timestamps)
    d_dist = np.diff(dist)
    # Closing speed = -d(distance)/dt
    cs = -d_dist / np.maximum(dt, 1e-9)
    return np.concatenate([[cs[0]], cs])


def compute_ttc(track_a: AgentTrack, track_b: AgentTrack) -> np.ndarray:
    """ttc(x,y,t) = distance / closing_speed. +inf when not approaching."""
    dist = compute_distance(track_a, track_b)
    cs = compute_closing_speed(track_a, track_b)
    ttc = np.full_like(dist, np.inf)
    approaching = cs > 0
    ttc[approaching] = dist[approaching] / cs[approaching]
    return ttc


class SignalCache:
    """Lazily computes and caches signals for bound agent tracks.

    The cache operates on the resampled tracks (already aligned to the scene
    time grid), so all arrays have the same length T.
    """

    def __init__(self, binding: dict[str, AgentTrack]) -> None:
        self._binding = binding
        self._cache: dict[str, np.ndarray] = {}

    def get_unary(self, signal_name: str, agent_var: str) -> np.ndarray:
        """Get a unary signal for a bound agent."""
        key = f"{signal_name}:{agent_var}"
        if key not in self._cache:
            track = self._binding[agent_var]
            self._cache[key] = _compute_unary(signal_name, track)
        return self._cache[key]

    def get_pairwise(self, signal_name: str, var_a: str, var_b: str) -> np.ndarray:
        """Get a pairwise signal for two bound agents."""
        key = f"{signal_name}:{var_a},{var_b}"
        if key not in self._cache:
            ta = self._binding[var_a]
            tb = self._binding[var_b]
            self._cache[key] = _compute_pairwise(signal_name, ta, tb)
        return self._cache[key]

    def get(self, signal_name: str, args: list[str]) -> np.ndarray:
        """Dispatch to unary or pairwise based on arg count."""
        if len(args) == 1:
            return self.get_unary(signal_name, args[0])
        if len(args) == 2:
            return self.get_pairwise(signal_name, args[0], args[1])
        raise ValueError(f"Signal '{signal_name}' with {len(args)} args not supported")


def _compute_unary(signal_name: str, track: AgentTrack) -> np.ndarray:
    """Compute a named unary signal."""
    if signal_name == "speed":
        return compute_speed(track)
    if signal_name == "accel":
        return compute_accel(track)
    if signal_name == "heading":
        return compute_heading(track)
    if signal_name == "yaw_rate":
        return compute_yaw_rate(track)
    raise ValueError(f"Unknown unary signal: '{signal_name}'")


def _compute_pairwise(signal_name: str, a: AgentTrack, b: AgentTrack) -> np.ndarray:
    """Compute a named pairwise signal."""
    if signal_name == "distance":
        return compute_distance(a, b)
    if signal_name == "closing_speed":
        return compute_closing_speed(a, b)
    if signal_name == "ttc":
        return compute_ttc(a, b)
    raise ValueError(f"Unknown pairwise signal: '{signal_name}'")


def _dt_array(timestamps: list[datetime]) -> np.ndarray:
    """Compute dt between consecutive timestamps. Shape: (T-1,)."""
    ts = np.array([t.timestamp() for t in timestamps])
    return np.diff(ts)
