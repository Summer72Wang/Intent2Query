"""RefAV-style program-synthesis baseline: the atomic-function API over our scenes.

Mirrors RefProg (Davidson, Ramanan, Peri, CVPR 2026): an LLM writes a Python program over an API of atomic
functions whose listing (signatures + docstrings) is the prompt; a *scenario* maps each track to the timestamps at
which it satisfies a condition; composition is pointwise set algebra (scenario_and / scenario_or / scenario_not,
reverse_relationship); there is no temporal operator and no score. As in RefProg, the prompt asks for code even when
the API is not expressive enough, and programs run without verification (here in a restricted namespace with a
timeout). The atomic functions use the same signals, thresholds (registry defaults) and map zones as Intent2Query,
and the same data fixes (heading convention, duplicate tracks), so both methods share one vocabulary. A scene is
retrieved iff the program's output scenario is non-empty.
"""
from __future__ import annotations

import math
import signal
import sys

import numpy as np

DT = 0.1


# ----------------------------------------------------------------------------------------------------------------
# per-scene context: 10 Hz grid over the scene, per-track signals, lazily computed pair signals
# ----------------------------------------------------------------------------------------------------------------
class SceneCtx:
    def __init__(self, scene, zones):
        from shapely import contains_xy
        self.scene = scene
        t0 = scene.t_start
        self.g = np.arange(0.0, (scene.t_end - t0).total_seconds() + 1e-9, DT)
        self.tracks = list(scene.tracks)
        n, m = len(self.tracks), len(self.g)
        self.valid = np.zeros((n, m), bool)
        self.x = np.full((n, m), np.nan); self.y = np.full((n, m), np.nan)
        self.speed = np.full((n, m), np.nan); self.accel = np.full((n, m), np.nan)
        self.yaw = np.full((n, m), np.nan); self.head = np.full((n, m), np.nan)
        self.cls = []
        self.zone = {z: np.zeros((n, m), bool) for z in ("xwalk", "sidewalk", "pedwait", "stopbar")}
        for i, t in enumerate(self.tracks):
            st = np.array([(x - t0).total_seconds() for x in t.timestamps])
            v = (self.g >= st[0] - 1e-9) & (self.g <= st[-1] + 1e-9)
            self.valid[i] = v
            gg = self.g[v]
            self.x[i, v] = np.interp(gg, st, t.x); self.y[i, v] = np.interp(gg, st, t.y)
            if t.speed is not None:
                self.speed[i, v] = np.interp(gg, st, t.speed)
            if t.accel is not None:
                self.accel[i, v] = np.interp(gg, st, t.accel)
            if t.heading_deg is not None:
                h = np.degrees(np.interp(gg, st, np.unwrap(np.radians(t.heading_deg))))
                self.head[i, v] = h % 360.0
                yr = -np.gradient(h, DT) if len(h) > 1 else np.zeros_like(h)   # left (counter-clockwise) positive
                self.yaw[i, v] = yr
            c = "PEDESTRIAN" if t.sub_class == "pedestrian" else \
                "CYCLIST" if (t.agent_class == "cyclist" or t.sub_class == "bicycle") else \
                "VEHICLE" if t.agent_class == "vehicle" else "OTHER"
            self.cls.append(c)
            if zones and t.utm_x is not None:
                ux, uy = np.interp(gg, st, t.utm_x), np.interp(gg, st, t.utm_y)
                for zd in zones:
                    zt = zd["zone_type"]
                    if zt in self.zone:
                        self.zone[zt][i, v] |= contains_xy(zd["polygon"], ux, uy)
        self._pair = {}

    def pair(self, i, j):
        """distance, closing speed (+ = approaching), ttc, both-valid mask on the grid."""
        k = (i, j) if i < j else (j, i)
        if k not in self._pair:
            both = self.valid[i] & self.valid[j]
            d = np.hypot(self.x[i] - self.x[j], self.y[i] - self.y[j])
            cs = np.full_like(d, np.nan)
            idx = np.where(both)[0]
            if idx.size > 1:
                cs[idx] = -np.gradient(d[idx], DT)
            with np.errstate(divide="ignore", invalid="ignore"):
                ttc = np.where(cs > 0.1, d / cs, np.inf)
            self._pair[k] = (d, cs, ttc, both)
        return self._pair[k]


CTX: SceneCtx = None  # bound per scene by the runner
OUTPUT = {}


def _sc(mask_by_track):
    return {i: m for i, m in mask_by_track.items() if m.any()}


# ----------------------------------------------------------------------------------------------------------------
# API (the listing below is what the LLM sees)
# ----------------------------------------------------------------------------------------------------------------
def get_objects_of_category(category: str) -> dict:
    """Returns a scenario with every object of the given category at every timestamp it is observed.
    Args: category: one of "VEHICLE", "PEDESTRIAN", "CYCLIST", "ANY".
    Example: peds = get_objects_of_category("PEDESTRIAN")"""
    return _sc({i: CTX.valid[i].copy() for i, c in enumerate(CTX.cls) if category == "ANY" or c == category})


def stationary(track_candidates: dict) -> dict:
    """Timestamps at which the object's speed is at most 0.5 m/s.
    Example: stopped_cars = stationary(get_objects_of_category("VEHICLE"))"""
    return _sc({i: m & (CTX.speed[i] <= 0.5) for i, m in track_candidates.items()})


def has_velocity(track_candidates: dict, min_velocity: float = 0.5, max_velocity: float = math.inf) -> dict:
    """Timestamps at which the object's speed (m/s) is in (min_velocity, max_velocity]. Moving: min_velocity=0.5.
    Example: fast_cars = has_velocity(vehicles, min_velocity=10)"""
    return _sc({i: m & (CTX.speed[i] > min_velocity) & (CTX.speed[i] <= max_velocity) for i, m in track_candidates.items()})


def accelerating(track_candidates: dict, min_accel: float = 1.0, max_accel: float = math.inf) -> dict:
    """Timestamps at which longitudinal acceleration (m/s^2) is in [min_accel, max_accel]. Braking: use a negative
    range, e.g. accelerating(cars, min_accel=-math.inf, max_accel=-1.0); hard braking: max_accel=-2.5.
    Example: braking = accelerating(vehicles, min_accel=-math.inf, max_accel=-1.0)"""
    return _sc({i: m & (CTX.accel[i] >= min_accel) & (CTX.accel[i] <= max_accel) for i, m in track_candidates.items()})


TURNING = "refav"          # "refav": RefAV's turning(); "pointwise": |yaw rate| >= 25 deg/s at a timestamp
TURN_ANGLE_THRESH = 45.0   # degrees, RefAV atomic_functions.turning()
ANG_VEL_THRESH = 5.0       # deg/s, RefAV atomic_functions.turning() (runs at either end of the track)


def _turn_masks(i):
    """RefAV's turning(): split the yaw-rate series (central difference, no smoothing, left positive, as RefAV's
    get_nth_yaw_deriv) into runs of constant sign and integrate each run over time. A run whose heading change exceeds
    45 degrees is a turn (left if positive). A run touching the first or last sample also counts if the rate at that end
    and the run's mean rate exceed 5 deg/s and the change exceeds 15 degrees. Returns (left, right) masks."""
    n = CTX.valid.shape[1]
    left, right = np.zeros(n, bool), np.zeros(n, bool)
    idx = np.where(CTX.valid[i] & np.isfinite(CTX.yaw[i]))[0]
    if idx.size < 2:
        return left, right
    y = CTX.yaw[i, idx]
    sg = np.sign(y)
    a, L = 0, len(y)
    while a < L:
        b = a
        while b + 1 < L and sg[b + 1] == sg[a]:
            b += 1
        seg = y[a:b + 1]
        change, mean = float(seg.sum() * DT), float(seg.mean())
        ends = ([seg[0]] if a == 0 else []) + ([seg[-1]] if b == L - 1 else [])

        def edge(s):
            return any(s * e > ANG_VEL_THRESH for e in ends) and s * mean > ANG_VEL_THRESH and \
                s * change > TURN_ANGLE_THRESH / 3
        if change > TURN_ANGLE_THRESH or edge(1.0):
            left[idx[a:b + 1]] = True
        elif change < -TURN_ANGLE_THRESH or edge(-1.0):
            right[idx[a:b + 1]] = True
        a = b + 1
    return left, right


def turning(track_candidates: dict, direction: str = None) -> dict:
    """Timestamps at which the object is turning: a run of yaw rate in one direction whose heading change exceeds
    45 degrees, to the left ("left"), to the right ("right"), or either (None).
    Example: left_turners = turning(vehicles, "left")"""
    if TURNING == "pointwise":
        def ok(i):
            y = CTX.yaw[i]
            return (y >= 25) if direction == "left" else (y <= -25) if direction == "right" else (np.abs(y) >= 25)
        return _sc({i: m & ok(i) for i, m in track_candidates.items()})
    out = {}
    for i, m in track_candidates.items():
        lm, rm = _turn_masks(i)
        out[i] = m & (lm if direction == "left" else rm if direction == "right" else (lm | rm))
    return _sc(out)


def at_pedestrian_crossing(track_candidates: dict) -> dict:
    """Timestamps at which the object is inside a crosswalk."""
    return _sc({i: m & CTX.zone["xwalk"][i] for i, m in track_candidates.items()})


def on_sidewalk(track_candidates: dict) -> dict:
    """Timestamps at which the object is on a sidewalk."""
    return _sc({i: m & CTX.zone["sidewalk"][i] for i, m in track_candidates.items()})


def in_pedestrian_waiting_area(track_candidates: dict) -> dict:
    """Timestamps at which the object is in a pedestrian waiting area."""
    return _sc({i: m & CTX.zone["pedwait"][i] for i, m in track_candidates.items()})


def at_stop_bar(track_candidates: dict) -> dict:
    """Timestamps at which the object is on a stop bar."""
    return _sc({i: m & CTX.zone["stopbar"][i] for i, m in track_candidates.items()})


def _relational(track_candidates, related_candidates, test):
    out = {}
    for i, m in track_candidates.items():
        acc = np.zeros_like(m)
        for j, mj in related_candidates.items():
            if j == i:
                continue
            d, cs, ttc, both = CTX.pair(i, j)
            acc |= m & mj & both & test(i, j, d, cs, ttc)
        out[i] = acc
    return _sc(out)


def near_objects(track_candidates: dict, related_candidates: dict, distance_thresh: float = 5.0) -> dict:
    """Timestamps at which the object is within distance_thresh meters of at least one related object.
    Example: peds_near_cars = near_objects(peds, vehicles, distance_thresh=3)"""
    return _relational(track_candidates, related_candidates, lambda i, j, d, cs, ttc: d <= distance_thresh)


def heading_toward(track_candidates: dict, related_candidates: dict, min_closing_speed: float = 1.0) -> dict:
    """Timestamps at which the object and a related object approach each other at >= min_closing_speed m/s."""
    return _relational(track_candidates, related_candidates, lambda i, j, d, cs, ttc: cs >= min_closing_speed)


def has_low_time_to_collision(track_candidates: dict, related_candidates: dict, max_ttc: float = 1.5,
                              max_distance: float = 3.0) -> dict:
    """Timestamps of a near miss / conflict: within max_distance meters of a related object while closing with
    time-to-collision <= max_ttc seconds."""
    return _relational(track_candidates, related_candidates, lambda i, j, d, cs, ttc: (d <= max_distance) & (ttc <= max_ttc))


def has_objects_in_relative_direction(track_candidates: dict, related_candidates: dict, direction: str,
                                      within_distance: float = 25.0) -> dict:
    """Timestamps at which a related object is in the given direction ("forward", "backward", "left", "right")
    of the object, within within_distance meters."""
    def test(i, j, d, cs, ttc):
        h = np.radians(CTX.head[i])
        fx, fy = np.sin(h), np.cos(h)
        rx, ry = CTX.x[j] - CTX.x[i], CTX.y[j] - CTX.y[i]
        lon, lat = rx * fx + ry * fy, -rx * fy + ry * fx
        sel = {"forward": lon > 0, "backward": lon < 0, "left": lat > 0, "right": lat < 0}[direction]
        return sel & (d <= within_distance)
    return _relational(track_candidates, related_candidates, test)


def following(track_candidates: dict, related_candidates: dict) -> dict:
    """Timestamps at which the object follows a related object: the related object is ahead within 25 m and both
    head in about the same direction (within 45 degrees)."""
    def test(i, j, d, cs, ttc):
        h = np.radians(CTX.head[i])
        lon = (CTX.x[j] - CTX.x[i]) * np.sin(h) + (CTX.y[j] - CTX.y[i]) * np.cos(h)
        dh = np.abs((CTX.head[i] - CTX.head[j] + 180) % 360 - 180)
        return (lon > 0) & (d <= 25) & (dh <= 45)
    return _relational(track_candidates, related_candidates, test)


def scenario_and(scenario_dicts: list) -> dict:
    """Objects and timestamps present in all of the given scenarios."""
    if not scenario_dicts:
        return {}
    keys = set(scenario_dicts[0])
    for s in scenario_dicts[1:]:
        keys &= set(s)
    out = {}
    for k in keys:
        m = scenario_dicts[0][k].copy()
        for s in scenario_dicts[1:]:
            m &= s[k]
        out[k] = m
    return _sc(out)


def scenario_or(scenario_dicts: list) -> dict:
    """Objects and timestamps present in any of the given scenarios."""
    out = {}
    for s in scenario_dicts:
        for k, m in s.items():
            out[k] = out.get(k, np.zeros_like(m)) | m
    return _sc(out)


def scenario_not(scenario: dict, track_candidates: dict) -> dict:
    """Objects of track_candidates at the timestamps where they are NOT in scenario.
    Example: peds_not_in_crosswalk = scenario_not(at_pedestrian_crossing(peds), peds)"""
    return _sc({i: m & ~scenario.get(i, np.zeros_like(m)) for i, m in track_candidates.items()})


def reverse_relationship(func):
    """Wraps a relational function so that it returns the related objects instead of the referred ones.
    Example: cars_near_peds_from_the_peds_side = reverse_relationship(near_objects)(peds, vehicles)"""
    def wrapped(track_candidates, related_candidates, *a, **k):
        return func(related_candidates, track_candidates, *a, **k)
    return wrapped


def output_scenario(scenario: dict) -> None:
    """Outputs the final scenario. Every program must end with output_scenario(scenario)."""
    OUTPUT["scenario"] = scenario


API = [get_objects_of_category, stationary, has_velocity, accelerating, turning, at_pedestrian_crossing, on_sidewalk,
       in_pedestrian_waiting_area, at_stop_bar, near_objects, heading_toward, has_low_time_to_collision,
       has_objects_in_relative_direction, following, scenario_and, scenario_or, scenario_not, reverse_relationship,
       output_scenario]
