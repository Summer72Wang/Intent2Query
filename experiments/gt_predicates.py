"""Composable ground-truth predicate library for benchmark query evaluation.

Provides reusable atomic predicates at the track and scene level,
plus boolean and temporal combinators, enabling declarative ground-truth
specifications that scale to 300+ queries.

All predicates operate on raw track signals (speed, accel, heading,
positions, UTM coordinates) and zone polygons — NOT the DSL executor.
This ensures ground truth is independent of the system under evaluation.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any, Callable, Optional

import numpy as np

from intent2query.world.schemas import AgentTrack, Scene

# ---------------------------------------------------------------------------
# Constants (thresholds for signal checks)
# ---------------------------------------------------------------------------

SPEED_STOP = 0.5        # m/s
SPEED_MOVING = 1.0      # m/s
ACCEL_HARD_BRAKE = -2.5  # m/s^2
ACCEL_DECEL = -1.0       # m/s^2
ACCEL_ACCEL = 2.0        # m/s^2
TURN_DEG = 25.0          # degrees net heading change
NEAR_DIST = 5.0          # meters
TTC_THRESH = 1.5         # seconds
CONFLICT_DIST = 3.0      # meters
COLLISION_DIST = 1.0     # meters
STOP_DURATION = 2.0      # seconds

# Type aliases
AgentFilter = Callable[[AgentTrack], bool]
ScenePred = Callable[["Scene", dict[int, list]], bool]
ZoneData = dict[int, list]

# ---------------------------------------------------------------------------
# Agent type filters
# ---------------------------------------------------------------------------

def is_vehicle(t: AgentTrack) -> bool:
    return t.agent_class == "vehicle" or t.sub_class in ("car", "heavy", "bus", "trailer")

def is_pedestrian(t: AgentTrack) -> bool:
    return t.sub_class == "pedestrian"

def is_cyclist(t: AgentTrack) -> bool:
    return t.agent_class == "cyclist" or t.sub_class == "bicycle"

def is_any(t: AgentTrack) -> bool:
    return True

def agents_of(scene: Scene, af: AgentFilter) -> list[AgentTrack]:
    return [t for t in scene.tracks if af(t)]

# ---------------------------------------------------------------------------
# Track-level unary predicates
# ---------------------------------------------------------------------------

def track_has_hard_brake(t: AgentTrack) -> bool:
    return t.accel is not None and float(np.min(t.accel)) <= ACCEL_HARD_BRAKE

def track_has_decel(t: AgentTrack) -> bool:
    return t.accel is not None and float(np.min(t.accel)) <= ACCEL_DECEL

def track_has_accel(t: AgentTrack) -> bool:
    return t.accel is not None and float(np.max(t.accel)) >= ACCEL_ACCEL

def track_is_moving(t: AgentTrack) -> bool:
    return t.speed is not None and float(np.max(t.speed)) >= SPEED_MOVING

def track_is_stopped(t: AgentTrack) -> bool:
    return t.speed is not None and float(np.min(t.speed)) <= SPEED_STOP

def track_has_turn_left(t: AgentTrack) -> bool:
    if t.heading_deg is None or len(t.heading_deg) < 2:
        return False
    unwrapped = np.unwrap(np.radians(t.heading_deg))
    delta_deg = np.degrees(unwrapped[-1] - unwrapped[0])
    return delta_deg <= -TURN_DEG

def track_has_turn_right(t: AgentTrack) -> bool:
    if t.heading_deg is None or len(t.heading_deg) < 2:
        return False
    unwrapped = np.unwrap(np.radians(t.heading_deg))
    delta_deg = np.degrees(unwrapped[-1] - unwrapped[0])
    return delta_deg >= TURN_DEG

def track_has_speed_above(t: AgentTrack, threshold: float) -> bool:
    return t.speed is not None and float(np.max(t.speed)) > threshold

def track_has_speed_below(t: AgentTrack, threshold: float) -> bool:
    return t.speed is not None and float(np.min(t.speed)) < threshold

def track_has_long_stop(t: AgentTrack, min_duration: float = STOP_DURATION) -> bool:
    if t.speed is None or len(t.speed) < 4:
        return False
    stop_mask = t.speed <= SPEED_STOP
    ts = np.array([(tt - t.timestamps[0]).total_seconds() for tt in t.timestamps])
    in_stop = False
    start = 0.0
    for i in range(len(stop_mask)):
        if stop_mask[i]:
            if not in_stop:
                start = ts[i]
                in_stop = True
            if ts[i] - start >= min_duration:
                return True
        else:
            in_stop = False
    return False

# ---------------------------------------------------------------------------
# Track-level temporal sequence predicates
# ---------------------------------------------------------------------------

def track_moving_then_stop(t: AgentTrack) -> bool:
    if t.speed is None or len(t.speed) < 4:
        return False
    moving_idxs = np.where(t.speed >= SPEED_MOVING)[0]
    stop_idxs = np.where(t.speed <= SPEED_STOP)[0]
    if len(moving_idxs) == 0 or len(stop_idxs) == 0:
        return False
    return int(stop_idxs[-1]) > int(moving_idxs[0])

def track_decel_then_stop(t: AgentTrack) -> bool:
    if t.accel is None or t.speed is None or len(t.speed) < 4:
        return False
    decel_idxs = np.where(t.accel <= ACCEL_DECEL)[0]
    stop_idxs = np.where(t.speed <= SPEED_STOP)[0]
    if len(decel_idxs) == 0 or len(stop_idxs) == 0:
        return False
    return int(stop_idxs[-1]) > int(decel_idxs[0])

def track_turn_left_then_stop(t: AgentTrack) -> bool:
    if t.heading_deg is None or t.speed is None or len(t.speed) < 4:
        return False
    unwrapped = np.unwrap(np.radians(t.heading_deg))
    cumulative = np.degrees(unwrapped - unwrapped[0])
    turn_idxs = np.where(cumulative <= -TURN_DEG)[0]
    stop_idxs = np.where(t.speed <= SPEED_STOP)[0]
    if len(turn_idxs) == 0 or len(stop_idxs) == 0:
        return False
    return int(stop_idxs[-1]) > int(turn_idxs[0])

def track_turn_right_then_stop(t: AgentTrack) -> bool:
    if t.heading_deg is None or t.speed is None or len(t.speed) < 4:
        return False
    unwrapped = np.unwrap(np.radians(t.heading_deg))
    cumulative = np.degrees(unwrapped - unwrapped[0])
    turn_idxs = np.where(cumulative >= TURN_DEG)[0]
    stop_idxs = np.where(t.speed <= SPEED_STOP)[0]
    if len(turn_idxs) == 0 or len(stop_idxs) == 0:
        return False
    return int(stop_idxs[-1]) > int(turn_idxs[0])

def track_moving_then_hard_brake(t: AgentTrack) -> bool:
    if t.speed is None or t.accel is None or len(t.speed) < 4:
        return False
    moving_idxs = np.where(t.speed >= SPEED_MOVING)[0]
    brake_idxs = np.where(t.accel <= ACCEL_HARD_BRAKE)[0]
    if len(moving_idxs) == 0 or len(brake_idxs) == 0:
        return False
    return int(brake_idxs[-1]) > int(moving_idxs[0])

def track_stop_then_move(t: AgentTrack) -> bool:
    if t.speed is None or len(t.speed) < 4:
        return False
    stop_idxs = np.where(t.speed <= SPEED_STOP)[0]
    moving_idxs = np.where(t.speed >= SPEED_MOVING)[0]
    if len(stop_idxs) == 0 or len(moving_idxs) == 0:
        return False
    return int(moving_idxs[-1]) > int(stop_idxs[0])

def track_accel_then_decel(t: AgentTrack) -> bool:
    if t.accel is None or len(t.accel) < 4:
        return False
    accel_idxs = np.where(t.accel >= ACCEL_ACCEL)[0]
    decel_idxs = np.where(t.accel <= ACCEL_DECEL)[0]
    if len(accel_idxs) == 0 or len(decel_idxs) == 0:
        return False
    return int(decel_idxs[-1]) > int(accel_idxs[0])

def track_u_turn(t: AgentTrack) -> bool:
    if t.heading_deg is None or len(t.heading_deg) < 4:
        return False
    unwrapped = np.unwrap(np.radians(t.heading_deg))
    delta = abs(np.degrees(unwrapped[-1] - unwrapped[0]))
    return delta >= 150.0

# ---------------------------------------------------------------------------
# Pairwise alignment
# ---------------------------------------------------------------------------

def align_pair(a: AgentTrack, b: AgentTrack) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Align two tracks to overlapping timestamps at 10 Hz.

    Returns (ax, ay, bx, by, t_seconds) or None if no overlap.
    """
    a_start, a_end = a.timestamps[0], a.timestamps[-1]
    b_start, b_end = b.timestamps[0], b.timestamps[-1]
    t0 = max(a_start, b_start)
    t1 = min(a_end, b_end)
    if t0 >= t1:
        return None
    duration = (t1 - t0).total_seconds()
    if duration < 0.1:
        return None
    n = max(2, int(round(duration * 10)) + 1)
    target_ts = np.linspace(0, duration, n)
    a_ts = np.array([(t - t0).total_seconds() for t in a.timestamps])
    b_ts = np.array([(t - t0).total_seconds() for t in b.timestamps])
    ax = np.interp(target_ts, a_ts, a.x)
    ay = np.interp(target_ts, a_ts, a.y)
    bx = np.interp(target_ts, b_ts, b.x)
    by = np.interp(target_ts, b_ts, b.y)
    return ax, ay, bx, by, target_ts

# ---------------------------------------------------------------------------
# Pairwise track predicates
# ---------------------------------------------------------------------------

def pair_near(a: AgentTrack, b: AgentTrack, thresh: float = NEAR_DIST) -> bool:
    aligned = align_pair(a, b)
    if aligned is None:
        return False
    ax, ay, bx, by, _ = aligned
    dist = np.sqrt((ax - bx)**2 + (ay - by)**2)
    return bool(np.any(dist <= thresh))

def pair_approaching(a: AgentTrack, b: AgentTrack, thresh_mps: float = 1.0) -> bool:
    aligned = align_pair(a, b)
    if aligned is None:
        return False
    ax, ay, bx, by, ts = aligned
    dist = np.sqrt((ax - bx)**2 + (ay - by)**2)
    if len(dist) < 2:
        return False
    dt = np.diff(ts)
    closing = -np.diff(dist) / np.maximum(dt, 1e-9)
    return bool(np.any(closing >= thresh_mps))

def pair_conflict_proximity(a: AgentTrack, b: AgentTrack,
                            d_thresh: float = CONFLICT_DIST,
                            ttc_thresh: float = TTC_THRESH) -> bool:
    aligned = align_pair(a, b)
    if aligned is None:
        return False
    ax, ay, bx, by, ts = aligned
    dist = np.sqrt((ax - bx)**2 + (ay - by)**2)
    if len(dist) < 2:
        return False
    dt = np.diff(ts)
    closing = -np.diff(dist) / np.maximum(dt, 1e-9)
    for i in range(len(closing)):
        if closing[i] > 0 and dist[i] <= d_thresh:
            ttc = dist[i] / closing[i]
            if ttc <= ttc_thresh:
                return True
    return False

def pair_near_miss(a: AgentTrack, b: AgentTrack) -> bool:
    return pair_conflict_proximity(a, b, d_thresh=CONFLICT_DIST, ttc_thresh=TTC_THRESH)

def pair_no_collision(a: AgentTrack, b: AgentTrack, min_dist: float = COLLISION_DIST) -> bool:
    aligned = align_pair(a, b)
    if aligned is None:
        return True
    ax, ay, bx, by, _ = aligned
    dist = np.sqrt((ax - bx)**2 + (ay - by)**2)
    return bool(np.all(dist > min_dist))

def pair_behind(a: AgentTrack, b: AgentTrack, min_frac: float = 0.5) -> bool:
    """Is b behind a (in a's rear half-plane) for >= min_frac of overlap?"""
    aligned = align_pair(a, b)
    if aligned is None:
        return False
    ax, ay, bx, by, _ = aligned
    epoch = max(a.timestamps[0], b.timestamps[0])
    end = min(a.timestamps[-1], b.timestamps[-1])
    a_rel = np.array([(t - epoch).total_seconds() for t in a.timestamps])
    if a.heading_deg is None:
        return False
    heading_rad = np.interp(
        np.linspace(0, (end - epoch).total_seconds(), len(ax)),
        a_rel, np.unwrap(np.radians(a.heading_deg)))
    fx = np.sin(heading_rad)
    fy = np.cos(heading_rad)
    dx = bx - ax
    dy = by - ay
    fwd_proj = dx * fx + dy * fy
    return float(np.mean(fwd_proj < 0)) >= min_frac

def pair_ahead_of(a: AgentTrack, b: AgentTrack, min_frac: float = 0.5) -> bool:
    """Is a ahead of b, i.e. b in a's rear half-plane?"""
    return pair_behind(a, b, min_frac)

def pair_left_of(a: AgentTrack, b: AgentTrack, min_frac: float = 0.5) -> bool:
    """Is a to the left of b?"""
    aligned = align_pair(a, b)
    if aligned is None:
        return False
    ax, ay, bx, by, _ = aligned
    epoch = max(a.timestamps[0], b.timestamps[0])
    end = min(a.timestamps[-1], b.timestamps[-1])
    b_rel = np.array([(t - epoch).total_seconds() for t in b.timestamps])
    if b.heading_deg is None:
        return False
    heading_rad = np.interp(
        np.linspace(0, (end - epoch).total_seconds(), len(ax)),
        b_rel, np.unwrap(np.radians(b.heading_deg)))
    fx = np.sin(heading_rad)
    fy = np.cos(heading_rad)
    dx = ax - bx
    dy = ay - by
    left_proj = dx * (-fy) + dy * fx
    return float(np.mean(left_proj > 0)) >= min_frac

def pair_right_of(a: AgentTrack, b: AgentTrack, min_frac: float = 0.5) -> bool:
    return pair_left_of(b, a, min_frac)

def pair_follow(a: AgentTrack, b: AgentTrack, max_dist: float = 25.0, min_frac: float = 0.5) -> bool:
    """Is a following b (behind + same direction + within max_dist)?"""
    if not pair_behind(b, a, min_frac=0.3):
        return False
    aligned = align_pair(a, b)
    if aligned is None:
        return False
    ax, ay, bx, by, _ = aligned
    dist = np.sqrt((ax - bx)**2 + (ay - by)**2)
    close_frac = float(np.mean(dist <= max_dist))
    return close_frac >= min_frac

# ---------------------------------------------------------------------------
# Map zone helpers
# ---------------------------------------------------------------------------

def _get_zone_polygons(scene: Scene, zone_type: str, zones: ZoneData) -> list:
    if scene.intersection_id is None:
        return []
    return [z["polygon"] for z in zones.get(scene.intersection_id, []) if z["zone_type"] == zone_type]

def track_in_zone(t: AgentTrack, polys: list) -> np.ndarray:
    """Boolean mask: is agent centroid inside any polygon at each timestep."""
    from shapely.geometry import Point
    if not polys or t.utm_x is None or t.utm_y is None:
        return np.zeros(t.num_samples, dtype=bool)
    result = np.zeros(t.num_samples, dtype=bool)
    for i in range(t.num_samples):
        pt = Point(t.utm_x[i], t.utm_y[i])
        for p in polys:
            if p.contains(pt):
                result[i] = True
                break
    return result

def track_in_crosswalk(t: AgentTrack, scene: Scene, zones: ZoneData) -> np.ndarray:
    return track_in_zone(t, _get_zone_polygons(scene, "xwalk", zones))

def track_in_pedwait(t: AgentTrack, scene: Scene, zones: ZoneData) -> np.ndarray:
    return track_in_zone(t, _get_zone_polygons(scene, "pedwait", zones))

def track_in_sidewalk(t: AgentTrack, scene: Scene, zones: ZoneData) -> np.ndarray:
    return track_in_zone(t, _get_zone_polygons(scene, "sidewalk", zones))

def track_on_stopbar(t: AgentTrack, scene: Scene, zones: ZoneData) -> np.ndarray:
    return track_in_zone(t, _get_zone_polygons(scene, "stopbar", zones))

# ---------------------------------------------------------------------------
# Scene-level unary predicates
# ---------------------------------------------------------------------------

def any_agent(scene: Scene, af: AgentFilter, track_pred: Callable[[AgentTrack], bool]) -> bool:
    """True if any agent matching af satisfies track_pred."""
    return any(track_pred(t) for t in agents_of(scene, af))

def has_hard_brake(scene: Scene, af: AgentFilter = is_vehicle) -> bool:
    return any_agent(scene, af, track_has_hard_brake)

def has_decel(scene: Scene, af: AgentFilter = is_vehicle) -> bool:
    return any_agent(scene, af, track_has_decel)

def has_accel(scene: Scene, af: AgentFilter = is_vehicle) -> bool:
    return any_agent(scene, af, track_has_accel)

def has_turn_left(scene: Scene, af: AgentFilter = is_vehicle) -> bool:
    return any_agent(scene, af, track_has_turn_left)

def has_turn_right(scene: Scene, af: AgentFilter = is_vehicle) -> bool:
    return any_agent(scene, af, track_has_turn_right)

def has_moving(scene: Scene, af: AgentFilter = is_vehicle) -> bool:
    return any_agent(scene, af, track_is_moving)

def has_stopped(scene: Scene, af: AgentFilter = is_vehicle) -> bool:
    return any_agent(scene, af, track_is_stopped)

def has_long_stop(scene: Scene, af: AgentFilter = is_vehicle, min_dur: float = STOP_DURATION) -> bool:
    return any(track_has_long_stop(t, min_dur) for t in agents_of(scene, af))

def has_speed_above(scene: Scene, af: AgentFilter, threshold: float) -> bool:
    return any(track_has_speed_above(t, threshold) for t in agents_of(scene, af))

def has_speed_below(scene: Scene, af: AgentFilter, threshold: float) -> bool:
    return any(track_has_speed_below(t, threshold) for t in agents_of(scene, af))

def has_u_turn(scene: Scene, af: AgentFilter = is_vehicle) -> bool:
    return any_agent(scene, af, track_u_turn)

# Scene-level temporal unary
def has_moving_then_stop(scene: Scene, af: AgentFilter = is_vehicle) -> bool:
    return any_agent(scene, af, track_moving_then_stop)

def has_decel_then_stop(scene: Scene, af: AgentFilter = is_vehicle) -> bool:
    return any_agent(scene, af, track_decel_then_stop)

def has_turn_left_then_stop(scene: Scene, af: AgentFilter = is_vehicle) -> bool:
    return any_agent(scene, af, track_turn_left_then_stop)

def has_turn_right_then_stop(scene: Scene, af: AgentFilter = is_vehicle) -> bool:
    return any_agent(scene, af, track_turn_right_then_stop)

def has_moving_then_hard_brake(scene: Scene, af: AgentFilter = is_vehicle) -> bool:
    return any_agent(scene, af, track_moving_then_hard_brake)

def has_stop_then_move(scene: Scene, af: AgentFilter = is_vehicle) -> bool:
    return any_agent(scene, af, track_stop_then_move)

def has_accel_then_decel(scene: Scene, af: AgentFilter = is_vehicle) -> bool:
    return any_agent(scene, af, track_accel_then_decel)

# ---------------------------------------------------------------------------
# Scene-level pairwise predicates
# ---------------------------------------------------------------------------

def any_pair(scene: Scene, af1: AgentFilter, af2: AgentFilter,
             pair_pred: Callable[[AgentTrack, AgentTrack], bool],
             same_class: bool = False) -> bool:
    """True if any (agent1, agent2) pair satisfies pair_pred.

    If af1 == af2 and same_class is True, uses combinations to avoid
    double-counting. Otherwise tries all (a, b) for a in af1, b in af2.
    """
    agents1 = agents_of(scene, af1)
    agents2 = agents_of(scene, af2)
    if same_class:
        for a, b in combinations(agents1, 2):
            if pair_pred(a, b) or pair_pred(b, a):
                return True
    else:
        for a in agents1:
            for b in agents2:
                if a is not b and pair_pred(a, b):
                    return True
    return False

def any_near(scene: Scene, af1: AgentFilter, af2: AgentFilter,
             thresh: float = NEAR_DIST, same_class: bool = False) -> bool:
    return any_pair(scene, af1, af2, lambda a, b: pair_near(a, b, thresh), same_class)

def any_approaching(scene: Scene, af1: AgentFilter, af2: AgentFilter,
                    same_class: bool = False) -> bool:
    return any_pair(scene, af1, af2, pair_approaching, same_class)

def any_conflict(scene: Scene, af1: AgentFilter, af2: AgentFilter,
                 same_class: bool = False) -> bool:
    return any_pair(scene, af1, af2, pair_conflict_proximity, same_class)

def any_near_miss(scene: Scene, af1: AgentFilter, af2: AgentFilter,
                  same_class: bool = False) -> bool:
    return any_pair(scene, af1, af2, pair_near_miss, same_class)

def any_behind(scene: Scene, af1: AgentFilter, af2: AgentFilter,
               same_class: bool = False) -> bool:
    """Is an af1 agent behind an af2 agent?"""
    return any_pair(scene, af1, af2, lambda a, b: pair_behind(b, a), same_class)

def any_left_of(scene: Scene, af1: AgentFilter, af2: AgentFilter) -> bool:
    return any_pair(scene, af1, af2, pair_left_of)

def any_right_of(scene: Scene, af1: AgentFilter, af2: AgentFilter) -> bool:
    return any_pair(scene, af1, af2, pair_right_of)

def any_follow(scene: Scene, af1: AgentFilter, af2: AgentFilter,
               same_class: bool = False) -> bool:
    return any_pair(scene, af1, af2, pair_follow, same_class)

# ---------------------------------------------------------------------------
# Scene-level map predicates
# ---------------------------------------------------------------------------

def any_in_crosswalk(scene: Scene, af: AgentFilter, zones: ZoneData) -> bool:
    return any(np.any(track_in_crosswalk(t, scene, zones)) for t in agents_of(scene, af))

def any_in_pedwait(scene: Scene, af: AgentFilter, zones: ZoneData) -> bool:
    return any(np.any(track_in_pedwait(t, scene, zones)) for t in agents_of(scene, af))

def any_in_sidewalk(scene: Scene, af: AgentFilter, zones: ZoneData) -> bool:
    return any(np.any(track_in_sidewalk(t, scene, zones)) for t in agents_of(scene, af))

def any_on_stopbar(scene: Scene, af: AgentFilter, zones: ZoneData) -> bool:
    return any(np.any(track_on_stopbar(t, scene, zones)) for t in agents_of(scene, af))

def any_stopped_on_stopbar(scene: Scene, af: AgentFilter, zones: ZoneData) -> bool:
    for t in agents_of(scene, af):
        sb = track_on_stopbar(t, scene, zones)
        if t.speed is None:
            continue
        if np.any(sb & (t.speed <= SPEED_STOP)):
            return True
    return False

def any_zone_transition(scene: Scene, af: AgentFilter, zones: ZoneData,
                        from_zone: str, to_zone: str) -> bool:
    """Agent is in from_zone at some time, then in to_zone at a later time."""
    zone_fn = {"xwalk": "xwalk", "crosswalk": "xwalk", "pedwait": "pedwait",
               "sidewalk": "sidewalk", "stopbar": "stopbar"}
    from_type = zone_fn.get(from_zone, from_zone)
    to_type = zone_fn.get(to_zone, to_zone)
    for t in agents_of(scene, af):
        from_mask = track_in_zone(t, _get_zone_polygons(scene, from_type, zones))
        to_mask = track_in_zone(t, _get_zone_polygons(scene, to_type, zones))
        from_idxs = np.where(from_mask)[0]
        to_idxs = np.where(to_mask)[0]
        if len(from_idxs) > 0 and len(to_idxs) > 0 and int(to_idxs[-1]) > int(from_idxs[0]):
            return True
    return False

def any_stopbar_before_brake(scene: Scene, af: AgentFilter, zones: ZoneData) -> bool:
    for t in agents_of(scene, af):
        sb = track_on_stopbar(t, scene, zones)
        if t.accel is None:
            continue
        brake_mask = t.accel <= ACCEL_HARD_BRAKE
        sb_idxs = np.where(sb)[0]
        brake_idxs = np.where(brake_mask)[0]
        if len(sb_idxs) > 0 and len(brake_idxs) > 0 and int(brake_idxs[-1]) > int(sb_idxs[0]):
            return True
    return False

def any_not_in_crosswalk(scene: Scene, af: AgentFilter, zones: ZoneData) -> bool:
    """Agent is NOT in crosswalk at some point while moving (jaywalking check)."""
    for t in agents_of(scene, af):
        xw = track_in_crosswalk(t, scene, zones)
        if t.speed is not None and np.any(~xw & (t.speed >= SPEED_MOVING)):
            return True
    return False

# ---------------------------------------------------------------------------
# Compound scene predicates (combining unary + pairwise + map)
# ---------------------------------------------------------------------------

def vehicle_hard_brake_near_ped(scene: Scene, zones: ZoneData) -> bool:
    for v in agents_of(scene, is_vehicle):
        if not track_has_hard_brake(v):
            continue
        for p in agents_of(scene, is_pedestrian):
            if pair_near(v, p):
                return True
    return False

def vehicle_yields_to_ped(scene: Scene, zones: ZoneData) -> bool:
    for v in agents_of(scene, is_vehicle):
        if not (track_has_hard_brake(v) or track_decel_then_stop(v)):
            continue
        for p in agents_of(scene, is_pedestrian):
            if pair_near(v, p):
                xw = track_in_crosswalk(p, scene, zones)
                if np.any(xw):
                    return True
    return False

def ped_crosses_while_vehicle_stops_stopbar(scene: Scene, zones: ZoneData) -> bool:
    for p in agents_of(scene, is_pedestrian):
        xw = track_in_crosswalk(p, scene, zones)
        if not np.any(xw):
            continue
        for v in agents_of(scene, is_vehicle):
            sb = track_on_stopbar(v, scene, zones)
            if v.speed is None:
                continue
            if np.any(sb & (v.speed <= SPEED_STOP)):
                return True
    return False

def ped_vehicle_interact_crosswalk_no_collision(scene: Scene, zones: ZoneData) -> bool:
    for p in agents_of(scene, is_pedestrian):
        xw = track_in_crosswalk(p, scene, zones)
        if not np.any(xw):
            continue
        for v in agents_of(scene, is_vehicle):
            if pair_near(p, v) and pair_no_collision(p, v):
                return True
    return False

def vehicle_approaches_ped_before_stop(scene: Scene, zones: ZoneData) -> bool:
    for v in agents_of(scene, is_vehicle):
        if not track_is_stopped(v):
            continue
        for p in agents_of(scene, is_pedestrian):
            if pair_approaching(v, p):
                return True
    return False

# ---------------------------------------------------------------------------
# Boolean and temporal combinators
# ---------------------------------------------------------------------------

def and_preds(scene: Scene, zones: ZoneData, *preds: Callable) -> bool:
    return all(p(scene, zones) for p in preds)

def or_preds(scene: Scene, zones: ZoneData, *preds: Callable) -> bool:
    return any(p(scene, zones) for p in preds)

def not_pred(scene: Scene, zones: ZoneData, pred: Callable) -> bool:
    return not pred(scene, zones)
