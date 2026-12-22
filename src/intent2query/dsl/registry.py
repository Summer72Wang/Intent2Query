"""DSL registry: single source of truth for signals, predicates, and macros.

Used by: parser prompts, validation, executor dispatch, documentation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional


# ---------------------------------------------------------------------------
# Parameter specification
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class ParamSpec:
    """Declares one tunable parameter for a predicate or macro."""

    name: str
    py_type: type = float
    default: Any = None
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    description: str = ""


# ---------------------------------------------------------------------------
# Signal specification
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class SignalSpec:
    """Metadata for a continuous signal in the signal algebra S."""

    name: str
    arity: int  # 1 = unary (single agent), 2 = pairwise
    unit: str = ""
    description: str = ""
    derived: bool = False  # True if numerically derived (e.g., accel, yaw_rate)


SIGNALS: dict[str, SignalSpec] = {
    # --- Unary signals ---
    "speed": SignalSpec("speed", 1, "m/s", "Scalar speed |v|"),
    "accel": SignalSpec("accel", 1, "m/s^2", "Longitudinal acceleration d|v|/dt", derived=True),
    "heading": SignalSpec("heading", 1, "deg", "Heading clockwise from north"),
    "yaw_rate": SignalSpec("yaw_rate", 1, "deg/s", "Heading rate of change", derived=True),
    # --- Pairwise signals ---
    "distance": SignalSpec("distance", 2, "m", "Centroid-to-centroid distance"),
    "closing_speed": SignalSpec("closing_speed", 2, "m/s",
                                "Rate of distance decrease (positive = approaching)"),
    "ttc": SignalSpec("ttc", 2, "s",
                      "Time-to-collision: distance / closing_speed; +inf when not approaching"),
}


def get_signal(name: str) -> Optional[SignalSpec]:
    return SIGNALS.get(name)


def list_signals() -> list[str]:
    return sorted(SIGNALS)


# ---------------------------------------------------------------------------
# Relational predicate specification (R)
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class RelationalSpec:
    """Metadata for a geometric relational predicate."""

    name: str
    arity: int
    params: list[ParamSpec] = field(default_factory=list)
    description: str = ""
    approximate: bool = False  # True if semantics are approximate (no lane data)


RELATIONAL_PREDICATES: dict[str, RelationalSpec] = {
    "near": RelationalSpec(
        "near", 2,
        [ParamSpec("threshold_m", float, 5.0, 0.1, 200.0, "Distance threshold (m)")],
        "distance(x,y,t) <= threshold_m",
    ),
    "approaching": RelationalSpec(
        "approaching", 2,
        [ParamSpec("threshold_mps", float, 1.0, 0.0, 50.0, "Closing speed threshold (m/s)")],
        "closing_speed(x,y,t) >= threshold_mps",
    ),
    "conflict_proximity": RelationalSpec(
        "conflict_proximity", 2,
        [
            ParamSpec("distance_m", float, 3.0, 0.1, 50.0, "Distance threshold (m)"),
            ParamSpec("ttc_s", float, 1.5, 0.1, 30.0, "TTC threshold (s)"),
        ],
        "distance <= d AND ttc <= tau (same timestep)",
    ),
    "ahead_of": RelationalSpec(
        "ahead_of", 2,
        [ParamSpec("min_fraction", float, 0.6, 0.0, 1.0, "Fraction of overlap")],
        "B in A's forward half-plane for >= min_fraction of overlap",
        approximate=True,
    ),
    "behind": RelationalSpec(
        "behind", 2,
        [ParamSpec("min_fraction", float, 0.6, 0.0, 1.0, "Fraction of overlap")],
        "B in A's rear half-plane for >= min_fraction of overlap",
        approximate=True,
    ),
    "follow": RelationalSpec(
        "follow", 2,
        [
            ParamSpec("max_distance_m", float, 25.0, 1.0, 200.0, "Max following distance"),
            ParamSpec("heading_tol_deg", float, 45.0, 1.0, 180.0, "Heading tolerance"),
            ParamSpec("speed_rel_tol", float, 0.8, 0.0, 2.0, "Relative speed tolerance"),
            ParamSpec("min_fraction", float, 0.4, 0.0, 1.0, "Min fraction of overlap"),
        ],
        "A behind B, similar heading/speed, within distance threshold",
        approximate=True,
    ),
}


def get_relational(name: str) -> Optional[RelationalSpec]:
    return RELATIONAL_PREDICATES.get(name)


def list_relational() -> list[str]:
    return sorted(RELATIONAL_PREDICATES)


# ---------------------------------------------------------------------------
# Map-aware predicate specification (M)
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class MapSpec:
    """Metadata for a map-aware predicate grounded on zone polygons."""

    name: str
    arity: int  # always 1 (agent only; zone is implicit)
    zone_type: Optional[str] = None  # required zone type, e.g. "xwalk"
    params: list[ParamSpec] = field(default_factory=list)
    description: str = ""
    requires_map: bool = True


MAP_PREDICATES: dict[str, MapSpec] = {
    "in_crosswalk": MapSpec("in_crosswalk", 1, "xwalk", description="Agent centroid inside crosswalk polygon"),
    "in_sidewalk": MapSpec("in_sidewalk", 1, "sidewalk", description="Agent centroid inside sidewalk polygon"),
    "in_pedwait": MapSpec("in_pedwait", 1, "pedwait", description="Agent centroid inside pedestrian waiting zone"),
    "on_stopbar": MapSpec("on_stopbar", 1, "stopbar", description="Agent centroid inside stop bar polygon"),
    "inside": MapSpec(
        "inside", 1, None,
        [ParamSpec("zone_type", str, None, description="Zone type to check against")],
        "Agent centroid inside specified zone polygon",
    ),
}


def get_map_predicate(name: str) -> Optional[MapSpec]:
    return MAP_PREDICATES.get(name)


def list_map_predicates() -> list[str]:
    return sorted(MAP_PREDICATES)


# ---------------------------------------------------------------------------
# Event macro specification (E)
# ---------------------------------------------------------------------------

MacroKind = Literal["unary", "pairwise", "map_aware"]


@dataclass(slots=True)
class MacroSpec:
    """Metadata for a named event macro."""

    name: str
    arity: int
    macro_kind: MacroKind
    params: list[ParamSpec] = field(default_factory=list)
    agent_types: Optional[list[Optional[str]]] = None  # per-arg type constraints
    requires_map: bool = False
    description: str = ""
    expansion_doc: str = ""  # human-readable expansion formula


EVENT_MACROS: dict[str, MacroSpec] = {
    # --- Unary motion macros ---
    "moving": MacroSpec(
        "moving", 1, "unary",
        [ParamSpec("speed_thresh", float, 0.5, 0.0, 50.0, "Speed threshold (m/s)")],
        description="Agent is in motion",
        expansion_doc="speed(x) > speed_thresh",
    ),
    "stop": MacroSpec(
        "stop", 1, "unary",
        [ParamSpec("speed_thresh", float, 0.5, 0.0, 10.0, "Speed threshold (m/s)")],
        description="Agent is stationary",
        expansion_doc="speed(x) <= speed_thresh",
    ),
    "decelerating": MacroSpec(
        "decelerating", 1, "unary",
        [ParamSpec("accel_thresh", float, -1.0, -20.0, 0.0, "Accel threshold (m/s^2)")],
        description="Agent is decelerating",
        expansion_doc="accel(x) < accel_thresh",
    ),
    "hard_brake": MacroSpec(
        "hard_brake", 1, "unary",
        [ParamSpec("accel_thresh", float, -2.5, -20.0, 0.0, "Hard brake threshold (m/s^2)")],
        description="Agent brakes hard",
        expansion_doc="accel(x) <= accel_thresh",
    ),
    "accelerating": MacroSpec(
        "accelerating", 1, "unary",
        [ParamSpec("accel_thresh", float, 1.0, 0.0, 20.0, "Accel threshold (m/s^2)")],
        description="Agent accelerates",
        expansion_doc="accel(x) >= accel_thresh",
    ),
    "turn_left": MacroSpec(
        "turn_left", 1, "unary",
        [ParamSpec("yaw_thresh", float, 25.0, 1.0, 180.0, "Yaw rate threshold (deg/s)")],
        description="Agent turns left (positive yaw rate)",
        expansion_doc="Eventually[0,T](yaw_rate(x) >= yaw_thresh)",
    ),
    "turn_right": MacroSpec(
        "turn_right", 1, "unary",
        [ParamSpec("yaw_thresh", float, -25.0, -180.0, -1.0, "Yaw rate threshold (deg/s)")],
        description="Agent turns right (negative yaw rate)",
        expansion_doc="Eventually[0,T](yaw_rate(x) <= yaw_thresh)",
    ),
    # --- Pairwise macros ---
    "near_miss": MacroSpec(
        "near_miss", 2, "pairwise",
        [
            ParamSpec("distance_m", float, 3.0, 0.1, 50.0, "Distance threshold (m)"),
            ParamSpec("ttc_s", float, 1.5, 0.1, 30.0, "TTC threshold (s)"),
        ],
        description="Two agents have a near-miss conflict",
        expansion_doc="Eventually[0,T](distance(x,y) <= d AND ttc(x,y) <= tau)",
    ),
    "follow_geom": MacroSpec(
        "follow_geom", 2, "pairwise",
        [
            ParamSpec("max_distance_m", float, 25.0, 1.0, 200.0, "Max following distance (m)"),
            ParamSpec("closing_thresh", float, 0.5, 0.0, 10.0, "Min closing speed (m/s)"),
        ],
        description="Agent A geometrically follows agent B",
        expansion_doc="Always[0,T](distance(x,y) <= d AND approaching(x,y))",
    ),
    # --- Map-aware / social macros ---
    "cross_from_sidewalk": MacroSpec(
        "cross_from_sidewalk", 1, "map_aware",
        agent_types=["Pedestrian"],
        requires_map=True,
        description="Pedestrian crosses from sidewalk into crosswalk",
        expansion_doc="in_sidewalk(p) Until[0,T] in_crosswalk(p)",
    ),
    "enter_crosswalk": MacroSpec(
        "enter_crosswalk", 1, "map_aware",
        requires_map=True,
        description="Agent transitions from outside to inside crosswalk",
        expansion_doc="Not(in_crosswalk(x)) Until[0,T] in_crosswalk(x)",
    ),
    "exit_crosswalk": MacroSpec(
        "exit_crosswalk", 1, "map_aware",
        requires_map=True,
        description="Agent transitions from inside to outside crosswalk",
        expansion_doc="in_crosswalk(x) Until[0,T] Not(in_crosswalk(x))",
    ),
    "approach_stopbar": MacroSpec(
        "approach_stopbar", 1, "map_aware",
        agent_types=["Vehicle"],
        requires_map=True,
        description="Vehicle approaches the stop bar",
        expansion_doc="Eventually[0,T](near_stopbar(v) AND moving(v))",
    ),
    "leave_pedwait": MacroSpec(
        "leave_pedwait", 1, "map_aware",
        agent_types=["Pedestrian"],
        requires_map=True,
        description="Pedestrian leaves the waiting zone",
        expansion_doc="in_pedwait(p) Until[0,T] Not(in_pedwait(p))",
    ),
    "stop_at_stopbar": MacroSpec(
        "stop_at_stopbar", 1, "map_aware",
        agent_types=["Vehicle"],
        requires_map=True,
        description="Vehicle stops at the stop bar",
        expansion_doc="Eventually[0,T](on_stopbar(v) AND stop(v))",
    ),
    "yield_to": MacroSpec(
        "yield_to", 2, "map_aware",
        agent_types=["Vehicle", "Pedestrian"],
        requires_map=True,
        description="Vehicle yields to pedestrian at intersection",
        expansion_doc=(
            "Eventually[0,T](approach_stopbar(v) "
            "AND (in_pedwait(p) Until[0,T] in_crosswalk(p)) "
            "AND Eventually[0,T](hard_brake(v)) "
            "AND Always[0,T](NOT collision(v,p)))"
        ),
    ),
}


def get_macro(name: str) -> Optional[MacroSpec]:
    return EVENT_MACROS.get(name)


def list_macros() -> list[str]:
    return sorted(EVENT_MACROS)


# ---------------------------------------------------------------------------
# Unified lookup (for validation / prompt generation)
# ---------------------------------------------------------------------------

def lookup_any(name: str) -> Optional[object]:
    """Look up a name in signals, relational predicates, map predicates, or macros."""
    return (
        SIGNALS.get(name)
        or RELATIONAL_PREDICATES.get(name)
        or MAP_PREDICATES.get(name)
        or EVENT_MACROS.get(name)
    )
