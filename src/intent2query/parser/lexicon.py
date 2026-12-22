"""Lexicon for the controlled NL -> DSL pipeline.

Hand-curated synonym tables and regex templates for deterministic parsing.
Covers all 300 benchmark queries.
"""

from __future__ import annotations

import re

# ----- Agent class words ---------------------------------------------------

CLASS_WORDS: dict[str, str] = {
    # vehicle family
    "vehicle": "vehicle",
    "vehicles": "vehicle",
    "car": "vehicle",
    "cars": "vehicle",
    "sedan": "vehicle",
    "suv": "vehicle",
    "van": "vehicle",
    "truck": "vehicle",
    "trucks": "vehicle",
    "bus": "vehicle",
    # pedestrians
    "pedestrian": "pedestrian",
    "pedestrians": "pedestrian",
    "person": "pedestrian",
    "people": "pedestrian",
    "walker": "pedestrian",
    # cyclists
    "cyclist": "cyclist",
    "cyclists": "cyclist",
    "bicycle": "cyclist",
    "bike": "cyclist",
    "biker": "cyclist",
    # generic (approximate: defaults to vehicle for binding resolution)
    "agent": "vehicle",
    "agents": "vehicle",
}

CLASS_PREFIX = {
    "vehicle": "V",
    "pedestrian": "P",
    "cyclist": "C",
}

# ----- Predicate templates -------------------------------------------------
#
# Each row is (compiled_regex, predicate_name, arity).
# arity=1 -> unary, applied to the clause subject.
# arity=2 -> pairwise, args = (clause subject, "other" mention).
#
# ALL templates are tried per clause (every match adds an atom).
# More specific patterns are listed before their generic counterparts
# for clarity; ordering does not affect which patterns match.

PRED_TEMPLATES: list[tuple[re.Pattern[str], str, int]] = [
    # ===== UNARY MOTION (specific -> general) =====

    # U-turn / sharp turn / swerve / direction change
    (re.compile(r"\bu[\s-]?turn\b"), "u_turn", 1),
    (re.compile(r"\bsharp\s+turn\b|\bchanges?\s+direction\b|\bswerves?\b"), "u_turn", 1),

    # Emergency / abrupt / rapid braking (before generic brake patterns)
    (re.compile(r"\bemergency\s+stop\b|\babrupt(ly)?\s+(stop|halt|brak)"), "brake_hard", 1),
    (re.compile(r"\brapidly\s+decelerat"), "brake_hard", 1),

    # Standard hard brake
    (re.compile(r"\b(brak(e|es|ed|ing)|break(s|ing)?)\s+hard(ly)?\b|\bhard[\s-]brak(e|es|ed|ing)\b|\bslams?\s+(on\s+)?the\s+brakes?\b"), "brake_hard", 1),

    # Speed above (exceeds / faster than / fast / runs)
    (re.compile(r"\bexceeds?\s+\d+|\bfaster\s+than\s+\d+|\bmoving\s+fast\b|\bfast\s+above\s+\d+"), "speed_above", 1),
    (re.compile(r"\bwalks?\s+fast\b"), "speed_above", 1),
    (re.compile(r"\bruns?\b|\brunning\b"), "speed_above", 1),

    # Speed below (creeps / walking pace / slowly)
    (re.compile(r"\bcreeps?\b|\bwalking\s+pace\b|\bslowly\b"), "speed_below", 1),

    # Stop (stationary / stands still / stands / waits)
    # Negative lookahead: exclude "stop bar/line" (zone name), "stops walking/moving" (transition)
    # Negative lookbehind: exclude "without stopping/stopped", "emergency/abrupt stop" (already brake_hard)
    (re.compile(r"(?<!\bwithout\s)\b(is\s+|was\s+)?stopp(ed|ing|s)?\b(?!\s+(walk|mov|rid))|(?<!\bwithout\s)(?<!emergency\s)(?<!abrupt\s)(?<!abruptly\s)\bstops?\b(?!\s*(bar|line|walk|mov|rid))|\bcomes?\s+to\s+a\s+stop\b|\bhalt(s|ed|ing)?\b|\bstationary\b|\bstands?\s+still\b|\bstands?\b"), "stop", 1),
    (re.compile(r"\bwaits?\b(?!\s*(zone|area))|\bwaiting\b(?!\s*(zone|area))"), "stop", 1),

    # Moving (expanded: moves, walks, walking, riding, passes, resumes, begins)
    (re.compile(r"\bbegins?\s+to\s+(walk|move)\b|\bresumes?\b|\bstarts?\s+(moving|walking|riding|to\s+move)\b"), "moving", 1),
    (re.compile(r"\b(is\s+|was\s+)?moving\b|\bdrives?\b|\bdriving\b|\bin\s+motion\b|\btravel(s|ing|ed)?\b|\bmoves?\b|\bwalks?\b|\bwalking\b|\briding\b|\bpasses?\b|\bproceeds?\b|\btransitions?\b"), "moving", 1),

    # Decelerating (expanded: standalone slows, brakes without "hard")
    (re.compile(r"\bdecelerat(e|es|ed|ing)\b|\bslows?\s+(down|for)\b|\bslows\b"), "decelerating", 1),
    (re.compile(r"\bbrakes?\b|\bbraking\b"), "decelerating", 1),

    # Accelerating
    (re.compile(r"\baccelerat(e|es|ed|ing)\b|\bspeeds?\s+up\b"), "accelerate", 1),

    # Turn left / right
    (re.compile(r"\bturn(s|ed|ing)?\s+left\b|\bmakes?\s+a\s+left\s+turn\b"), "turn_left", 1),
    (re.compile(r"\bturn(s|ed|ing)?\s+right\b|\bmakes?\s+a\s+right\s+turn\b"), "turn_right", 1),

    # ===== SAFETY / PAIRWISE (specific -> general) =====

    # Near miss / close encounter / narrowly avoid
    (re.compile(r"\bnear[\s-]?miss(es)?\b|\bnearly\s+(hits?|collid(es?|ed)?)\b|\balmost\s+(hits?|collid(es?|ed)?)\b"), "near_miss", 2),
    (re.compile(r"\bclose\s+encounter\b"), "near_miss", 2),
    (re.compile(r"\bnarrowly\s+avoid\b"), "near_miss", 2),

    # Conflict / TTC / collision (expanded: low TTC, collision course)
    (re.compile(r"\blow[\s-]?(time[\s-]?to[\s-]?collision|ttc)\b"), "conflict_proximity", 2),
    (re.compile(r"\bcollision\s+course\b"), "conflict_proximity", 2),
    (re.compile(r"\bcollision[\s-]?risk\b|\bdangerously\s+close\b|\bconflict\b"), "conflict_proximity", 2),

    # Yield
    (re.compile(r"\byields?\s+to\b|\bgives?\s+way\b"), "yield_to", 2),

    # ===== MAP-AWARE =====

    # Zone transitions (specific patterns before generic zone predicates)
    (re.compile(r"\bcross(es|ed|ing)?\s+from\s+(the\s+)?sidewalk\b"), "cross_from_sidewalk", 1),
    (re.compile(r"\b(cross(es|ed|ing)?|transitions?)\s+from\s+(the\s+)?(waiting\s+(zone|area)|pedwait)\s+to\s+(the\s+)?sidewalk\b"), "leave_pedwait", 1),
    (re.compile(r"\b(cross(es|ed|ing)?|transitions?)\s+from\s+(the\s+)?crosswalk\s+to\s+(the\s+)?(waiting\s+(zone|area)|pedwait)\b"), "exit_crosswalk", 1),
    (re.compile(r"\b(exits?|leaves?)\s+(the\s+)?crosswalk\b"), "exit_crosswalk", 1),
    (re.compile(r"\b(exits?|leaves?)\s+(the\s+)?(waiting\s+(zone|area)|pedwait)\b"), "leave_pedwait", 1),
    (re.compile(r"\b(exits?|leaves?)\s+(the\s+)?sidewalk\b"), "leave_sidewalk", 1),
    (re.compile(r"\benters?\s+(the\s+)?sidewalk\b"), "enter_sidewalk", 1),

    # Zone membership
    (re.compile(r"\benters?\s+(the\s+)?crosswalk\b|\bin(side)?\s+(the\s+)?crosswalk\b"), "in_crosswalk", 1),
    (re.compile(r"\b(through|across)\s+(the\s+)?crosswalk\b"), "in_crosswalk", 1),
    (re.compile(r"\b(in|at|inside)\s+(the\s+)?(pedestrian\s+)?waiting\s+(zone|area)\b"), "in_pedwait", 1),
    (re.compile(r"\b(on|along|in)\s+(the\s+)?sidewalk\b"), "in_sidewalk", 1),

    # Stop bar
    (re.compile(r"\bstops?\s+at\s+(the\s+)?stop\s*bar\b"), "stop_at_stopbar", 1),
    (re.compile(r"\bapproach(es|ed|ing)?\s+(the\s+)?stop\s*bar\b"), "approach_stopbar", 1),
    (re.compile(r"\bpass(es|ed|ing)?\s+(the\s+)?stop\s*bar\b"), "on_stopbar", 1),
    (re.compile(r"\b(at|on|over|through|reaches?)\s+(the\s+)?stop\s*bar\b"), "on_stopbar", 1),

    # Generic "crosses" -> in_crosswalk (pedestrian crossing context)
    (re.compile(r"\bcrosses?\b|\bcrossing\b"), "in_crosswalk", 1),

    # ===== GEOMETRIC PAIRWISE =====

    # Within X meters / comes within (before generic near)
    (re.compile(r"\bwithin\s+\d+\.?\d*\s*m(et(er|re)s?)?\b|\bcomes?\s+within\s+\d+"), "near", 2),

    # Close proximity / encroaches / adjacent (before generic near)
    (re.compile(r"\bclose\s+proximity\b|\bin\s+close\s+proximity\b"), "near", 2),
    (re.compile(r"\bencroach(es|ing)?\s+(on|upon)\b"), "near", 2),
    (re.compile(r"\badjacent\s+to\b"), "near", 2),

    # Approaching / toward
    (re.compile(r"\bapproach(es|ed|ing)?\b|\btoward\b"), "approaching", 2),

    # Near / close to / nearby / in proximity
    (re.compile(r"\b(close\s+to|near\s+to|near\s+a|near\b|nearby|in\s+proximity\s+(to|of))\b"), "near", 2),
    (re.compile(r"\bclose\b"), "near", 2),

    # Follow / tailgate
    (re.compile(r"\bfollow(s|ing|ed)?\b|\btailgat(e|es|ed|ing)\b"), "follow", 2),

    # Spatial relations
    (re.compile(r"\bahead\s+of\b|\bin\s+front\s+of\b"), "ahead_of", 2),
    (re.compile(r"\bbehind\b"), "behind", 2),
    (re.compile(r"\b(to\s+the\s+)?right\s+of\b|\bon\s+the\s+right\b"), "right_of", 2),
    (re.compile(r"\bbeside\b|\b(to\s+the\s+)?left\s+of\b|\bon\s+the\s+left\b"), "left_of", 2),

    # ===== INTERACTION (catch-all) =====
    (re.compile(r"\binteract(s|ed|ing|ion)?\b"), "near", 2),
    (re.compile(r"\bwithout\s+collision\b|\bno\s+collision\b"), "no_collision", 1),
]

# ----- Clause splitters ----------------------------------------------------

CLAUSE_SPLITTERS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bbefore\b"), "before"),
    (re.compile(r"\bthen\b"), "before"),
    (re.compile(r"\b,?\s*and\s+then\b"), "before"),
    (re.compile(r"\bafter\b"), "after"),
    (re.compile(r"\bas\b"), "and"),
    (re.compile(r"\bwhile\b"), "and"),
    (re.compile(r"\band\b"), "and"),
]
