"""Lexicon for the controlled NL -> DSL pipeline.

Hand-curated synonym tables and regex templates for deterministic parsing.
Covers all 30 benchmark queries.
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
}

CLASS_PREFIX = {
    "vehicle": "V",
    "pedestrian": "P",
    "cyclist": "C",
}

# ----- Predicate templates -------------------------------------------------
#
# Each row is (compiled_regex, predicate_name, arity).
# arity=1 → unary, applied to the clause subject.
# arity=2 → pairwise, args = (clause subject, "other" mention).
#
# ORDER MATTERS: more specific patterns must come before general ones
# (e.g., "near miss" before "near", "close to" before general "close").

PRED_TEMPLATES: list[tuple[re.Pattern[str], str, int]] = [
    # ----- unary motion -----
    (re.compile(r"\b(is\s+|was\s+)?stopp(ed|ing|s)?\b|\bstops?\b|\bcomes?\s+to\s+a\s+stop\b|\bhalt(s|ed|ing)?\b"), "stop", 1),
    (re.compile(r"\b(is\s+|was\s+)?moving\b|\bdrives?\b|\bdriving\b|\bin\s+motion\b|\btravel(s|ing|ed)?\b"), "moving", 1),
    (re.compile(r"\b(brak(e|es|ed|ing)|break(s|ing)?)\s+hard(ly)?\b|\bhard[\s-]brak(e|es|ed|ing)\b|\bslams?\s+(on\s+)?the\s+brakes?\b"), "brake_hard", 1),
    (re.compile(r"\bdecelerat(e|es|ed|ing)\b|\bslows?\s+(down|for)\b"), "decelerating", 1),
    (re.compile(r"\baccelerat(e|es|ed|ing)\b|\bspeeds?\s+up\b"), "accelerate", 1),
    (re.compile(r"\bturn(s|ed|ing)?\s+left\b|\bmakes?\s+a\s+left\s+turn\b"), "turn_left", 1),
    (re.compile(r"\bturn(s|ed|ing)?\s+right\b|\bmakes?\s+a\s+right\s+turn\b"), "turn_right", 1),

    # ----- safety / pairwise (specific first) -----
    (re.compile(r"\bnear[\s-]?miss(es)?\b|\bnearly\s+(hits?|collid(es?|ed)?)\b|\balmost\s+(hits?|collid(es?|ed)?)\b"), "near_miss", 2),
    (re.compile(r"\bcollision[\s-]?risk\b|\bdangerously\s+close\b|\blow[\s-]?ttc\s+conflict\b|\bttc\s+conflict\b|\bconflict\b"), "conflict_proximity", 2),
    (re.compile(r"\byields?\s+to\b|\bgives?\s+way\b"), "yield_to", 2),

    # ----- map-aware unary -----
    (re.compile(r"\bcross(es|ed|ing)?\s+from\s+(the\s+)?sidewalk\b"), "cross_from_sidewalk", 1),
    (re.compile(r"\bleaves?\s+(the\s+)?(waiting\s+zone|pedwait)\b"), "leave_pedwait", 1),
    (re.compile(r"\benters?\s+(the\s+)?crosswalk\b|\bin(side)?\s+(the\s+)?crosswalk\b"), "in_crosswalk", 1),
    (re.compile(r"\bstops?\s+at\s+(the\s+)?stop\s*bar\b"), "stop_at_stopbar", 1),
    (re.compile(r"\b(at|on|reaches?)\s+(the\s+)?stop\s*bar\b"), "on_stopbar", 1),

    # ----- geometric pairwise -----
    (re.compile(r"\bapproach(es|ed|ing)?\b"), "approaching", 2),
    (re.compile(r"\b(close\s+to|near\s+to|near\s+a|near\b|nearby|in\s+proximity\s+(to|of)|close\s+to)\b"), "near", 2),
    (re.compile(r"\bfollow(s|ing|ed)?\b|\btailgat(e|es|ed|ing)\b"), "follow", 2),
    (re.compile(r"\bahead\s+of\b|\bin\s+front\s+of\b"), "ahead_of", 2),
    (re.compile(r"\bbehind\b"), "behind", 2),
    (re.compile(r"\bbeside\b|\b(to\s+the\s+)?left\s+of\b|\bon\s+the\s+left\b"), "left_of", 2),

    # ----- interaction (catch-all) -----
    (re.compile(r"\binteract(s|ed|ing|ion)?\b"), "near", 2),
    (re.compile(r"\bwithout\s+collision\b|\bno\s+collision\b"), "no_collision", 1),  # modifier, not a standalone predicate
]

# ----- Clause splitters ----------------------------------------------------

CLAUSE_SPLITTERS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bbefore\b"), "before"),
    (re.compile(r"\bthen\b"), "before"),
    (re.compile(r"\b,?\s*and\s+then\b"), "before"),
    (re.compile(r"\bas\b"), "and"),
    (re.compile(r"\bwhile\b"), "and"),
    (re.compile(r"\band\b"), "and"),
]
