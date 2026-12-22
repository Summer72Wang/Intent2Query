"""NL2LTL-Rule baseline: untyped natural-language-to-LTL translation with Boolean evaluation.

A rule-based translator maps an intent to an LTL formula over scene-level atomic propositions (the
first matching rule among regular expressions); each proposition is evaluated with fixed thresholds
over all agents, without consistent variable binding across propositions. F and G are evaluated on
scene-level truth, and U is approximated by conjunction. A scene is retrieved if the formula holds.
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np

from intent2query.world.schemas import AgentTrack, Scene


SPEED_STOP = 0.5


SPEED_MOVING = 1.0


ACCEL_HARD_BRAKE = -2.5


ACCEL_DECEL = -1.0


ACCEL_ACCEL = 2.0


TURN_DEG = 25.0


NEAR_DIST = 5.0


AP_EVALUATORS: dict[str, Any] = {}


def _any_track(scene, pred):
    return any(pred(t) for t in scene.tracks)


def _eval_moving(scene, args):
    return _any_track(scene, lambda t: t.speed is not None and float(np.max(t.speed)) >= SPEED_MOVING)


def _eval_stopped(scene, args):
    return _any_track(scene, lambda t: t.speed is not None and float(np.min(t.speed)) <= SPEED_STOP)


def _eval_hard_brake(scene, args):
    return _any_track(scene, lambda t: t.accel is not None and float(np.min(t.accel)) <= ACCEL_HARD_BRAKE)


def _eval_decel(scene, args):
    return _any_track(scene, lambda t: t.accel is not None and float(np.min(t.accel)) <= ACCEL_DECEL)


def _eval_accel(scene, args):
    return _any_track(scene, lambda t: t.accel is not None and float(np.max(t.accel)) >= ACCEL_ACCEL)


def _eval_turn_left(scene, args):
    for t in scene.tracks:
        if t.heading_deg is None or len(t.heading_deg) < 2:
            continue
        unwrapped = np.unwrap(np.radians(t.heading_deg))
        if np.degrees(unwrapped[-1] - unwrapped[0]) <= -TURN_DEG:
            return True
    return False


def _eval_turn_right(scene, args):
    for t in scene.tracks:
        if t.heading_deg is None or len(t.heading_deg) < 2:
            continue
        unwrapped = np.unwrap(np.radians(t.heading_deg))
        if np.degrees(unwrapped[-1] - unwrapped[0]) >= TURN_DEG:
            return True
    return False


def _eval_near(scene, args):
    from itertools import combinations
    for a, b in combinations(scene.tracks, 2):
        if _tracks_near(a, b, NEAR_DIST):
            return True
    return False


def _eval_approaching(scene, args):
    from itertools import combinations
    for a, b in combinations(scene.tracks, 2):
        if _tracks_approaching(a, b):
            return True
    return False


def _eval_in_crosswalk(scene, args):
    return False


def _eval_in_sidewalk(scene, args):
    return False


def _eval_vehicle(scene, args):
    return any(t.agent_class == "vehicle" or t.sub_class in ("car", "heavy", "bus") for t in scene.tracks)


def _eval_pedestrian(scene, args):
    return any(t.sub_class == "pedestrian" for t in scene.tracks)


def _eval_cyclist(scene, args):
    return any(t.agent_class == "cyclist" or t.sub_class == "bicycle" for t in scene.tracks)


def _tracks_near(a: AgentTrack, b: AgentTrack, thresh: float = NEAR_DIST) -> bool:
    a_start, a_end = a.timestamps[0], a.timestamps[-1]
    b_start, b_end = b.timestamps[0], b.timestamps[-1]
    t0 = max(a_start, b_start)
    t1 = min(a_end, b_end)
    if t0 >= t1:
        return False
    dur = (t1 - t0).total_seconds()
    if dur < 0.1:
        return False
    n = max(2, int(round(dur * 10)) + 1)
    target = np.linspace(0, dur, n)
    a_ts = np.array([(t - t0).total_seconds() for t in a.timestamps])
    b_ts = np.array([(t - t0).total_seconds() for t in b.timestamps])
    ax = np.interp(target, a_ts, a.x)
    ay = np.interp(target, a_ts, a.y)
    bx = np.interp(target, b_ts, b.x)
    by = np.interp(target, b_ts, b.y)
    dist = np.sqrt((ax - bx)**2 + (ay - by)**2)
    return bool(np.any(dist <= thresh))


def _tracks_approaching(a: AgentTrack, b: AgentTrack) -> bool:
    a_start, a_end = a.timestamps[0], a.timestamps[-1]
    b_start, b_end = b.timestamps[0], b.timestamps[-1]
    t0 = max(a_start, b_start)
    t1 = min(a_end, b_end)
    if t0 >= t1:
        return False
    dur = (t1 - t0).total_seconds()
    if dur < 0.1:
        return False
    n = max(2, int(round(dur * 10)) + 1)
    target = np.linspace(0, dur, n)
    a_ts = np.array([(t - t0).total_seconds() for t in a.timestamps])
    b_ts = np.array([(t - t0).total_seconds() for t in b.timestamps])
    ax = np.interp(target, a_ts, a.x)
    ay = np.interp(target, a_ts, a.y)
    bx = np.interp(target, b_ts, b.x)
    by = np.interp(target, b_ts, b.y)
    dist = np.sqrt((ax - bx)**2 + (ay - by)**2)
    if len(dist) < 2:
        return False
    dt = np.diff(target)
    closing = -np.diff(dist) / np.maximum(dt, 1e-9)
    return bool(np.any(closing >= 1.0))


AP_EVALUATORS = {
    "moving": _eval_moving,
    "stopped": _eval_stopped,
    "hard_brake": _eval_hard_brake,
    "decel": _eval_decel,
    "accel": _eval_accel,
    "turn_left": _eval_turn_left,
    "turn_right": _eval_turn_right,
    "near": _eval_near,
    "approaching": _eval_approaching,
    "in_crosswalk": _eval_in_crosswalk,
    "in_sidewalk": _eval_in_sidewalk,
    "vehicle": _eval_vehicle,
    "pedestrian": _eval_pedestrian,
    "cyclist": _eval_cyclist,
}


def parse_ltl_formula(formula_str: str) -> dict:
    """Parse an LTL formula string into a simple AST."""
    formula_str = formula_str.strip()
    if not formula_str:
        return {"type": "true"}
    return _parse_ltl(formula_str, 0)[0]


def _parse_ltl(s: str, pos: int) -> tuple[dict, int]:
    s = s.strip()
    if pos >= len(s):
        return {"type": "true"}, pos

    # Skip whitespace
    while pos < len(s) and s[pos] == " ":
        pos += 1

    if pos >= len(s):
        return {"type": "true"}, pos

    # Parenthesized
    if s[pos] == "(":
        inner, pos = _parse_ltl(s, pos + 1)
        while pos < len(s) and s[pos] == " ":
            pos += 1
        if pos < len(s) and s[pos] == ")":
            pos += 1
        return _check_binary(s, pos, inner)

    # Negation
    if s[pos] == "!":
        child, pos = _parse_ltl(s, pos + 1)
        return _check_binary(s, pos, {"type": "not", "child": child})

    # Eventually
    if s[pos] == "F":
        child, pos = _parse_ltl(s, pos + 1)
        return _check_binary(s, pos, {"type": "eventually", "child": child})

    # Always
    if s[pos] == "G":
        child, pos = _parse_ltl(s, pos + 1)
        return _check_binary(s, pos, {"type": "always", "child": child})

    # Atomic proposition
    match = re.match(r"(\w+)\s*\(([^)]*)\)", s[pos:])
    if match:
        name = match.group(1).lower()
        args = [a.strip() for a in match.group(2).split(",") if a.strip()]
        pos += match.end()
        node = {"type": "ap", "name": name, "args": args}
        return _check_binary(s, pos, node)

    # Bare identifier
    match = re.match(r"(\w+)", s[pos:])
    if match:
        name = match.group(1).lower()
        pos += match.end()
        if name in ("true",):
            return _check_binary(s, pos, {"type": "true"})
        if name in ("false",):
            return _check_binary(s, pos, {"type": "false"})
        node = {"type": "ap", "name": name, "args": []}
        return _check_binary(s, pos, node)

    return {"type": "true"}, len(s)


def _check_binary(s: str, pos: int, left: dict) -> tuple[dict, int]:
    while pos < len(s) and s[pos] == " ":
        pos += 1
    if pos >= len(s):
        return left, pos

    if s[pos] == "&":
        right, pos = _parse_ltl(s, pos + 1)
        return {"type": "and", "left": left, "right": right}, pos

    if s[pos] == "|":
        right, pos = _parse_ltl(s, pos + 1)
        return {"type": "or", "left": left, "right": right}, pos

    if s[pos] == "U":
        right, pos = _parse_ltl(s, pos + 1)
        return {"type": "until", "left": left, "right": right}, pos

    return left, pos


def eval_ltl(ast: dict, scene: Scene) -> bool:
    """Evaluate an LTL AST against a scene (boolean, no quantitative)."""
    t = ast.get("type", "true")

    if t == "true":
        return True
    if t == "false":
        return False

    if t == "ap":
        name = ast.get("name", "")
        args = ast.get("args", [])
        evaluator = AP_EVALUATORS.get(name)
        if evaluator is None:
            return True  # unknown AP defaults to True (permissive)
        return evaluator(scene, args)

    if t == "not":
        return not eval_ltl(ast["child"], scene)

    if t == "and":
        return eval_ltl(ast["left"], scene) and eval_ltl(ast["right"], scene)

    if t == "or":
        return eval_ltl(ast["left"], scene) or eval_ltl(ast["right"], scene)

    # For "eventually" and "always", without a proper time-step model
    # we approximate: eventually = exists at some point = eval child once
    # always = holds throughout = eval child once
    if t in ("eventually", "always"):
        return eval_ltl(ast["child"], scene)

    if t == "until":
        return eval_ltl(ast["left"], scene) and eval_ltl(ast["right"], scene)

    return True


RULE_TEMPLATES: list[tuple[str, str]] = [
    (r"vehicle.*brakes?\s*hard", "F(vehicle(x) & hard_brake(x))"),
    (r"vehicle.*decelerat", "F(vehicle(x) & decel(x))"),
    (r"vehicle.*accelerat", "F(vehicle(x) & accel(x))"),
    (r"vehicle.*turns?\s*left", "F(vehicle(x) & turn_left(x))"),
    (r"vehicle.*turns?\s*right", "F(vehicle(x) & turn_right(x))"),
    (r"vehicle.*stop", "F(vehicle(x) & stopped(x))"),
    (r"vehicle.*mov", "F(vehicle(x) & moving(x))"),
    (r"pedestrian.*stop", "F(pedestrian(x) & stopped(x))"),
    (r"pedestrian.*mov|pedestrian.*walk", "F(pedestrian(x) & moving(x))"),
    (r"pedestrian.*cross", "F(pedestrian(x) & in_crosswalk(x))"),
    (r"cyclist.*brak", "F(cyclist(x) & hard_brake(x))"),
    (r"cyclist.*stop", "F(cyclist(x) & stopped(x))"),
    (r"cyclist.*mov", "F(cyclist(x) & moving(x))"),
    (r"near\s*miss|collision|conflict|low\s*ttc", "F(near(x,y) & approaching(x,y))"),
    (r"vehicle.*near.*pedestrian|pedestrian.*near.*vehicle", "F(vehicle(x) & pedestrian(y) & near(x,y))"),
    (r"vehicle.*near.*cyclist|cyclist.*near.*vehicle", "F(vehicle(x) & cyclist(y) & near(x,y))"),
    (r"vehicle.*approach.*pedestrian", "F(vehicle(x) & pedestrian(y) & approaching(x,y))"),
    (r"vehicle.*approach.*cyclist", "F(vehicle(x) & cyclist(y) & approaching(x,y))"),
    (r"two\s*vehicles?\s*near", "F(vehicle(x) & vehicle(y) & near(x,y))"),
    (r"crosswalk", "F(in_crosswalk(x))"),
    (r"sidewalk", "F(in_sidewalk(x))"),
    (r"yield|stop.*for.*pedestrian", "F(vehicle(x) & decel(x) & pedestrian(y) & near(x,y))"),
]


def rule_based_nl_to_ltl(nl: str) -> str:
    nl_lower = nl.lower()
    for pattern, ltl in RULE_TEMPLATES:
        if re.search(pattern, nl_lower):
            return ltl
    return "F(moving(x))"
