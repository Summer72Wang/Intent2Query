"""Intent2Query predicate library (Phase 2).

Predicates take ``AgentTrack`` (or pairs) plus parameters and return a
``PredicateResult``. They have no dependency on map data and no knowledge
of the future AST/IR layer.
"""

from intent2query.predicates.result import PredicateResult
from intent2query.predicates.unary import (
    accelerate,
    brake_hard,
    moving,
    stop,
    turn_left,
    turn_right,
)
from intent2query.predicates.pairwise import ahead_of, behind, distance_lt, follow
from intent2query.predicates.safety import min_ttc, near_miss

__all__ = [
    "PredicateResult",
    "stop",
    "moving",
    "brake_hard",
    "accelerate",
    "turn_left",
    "turn_right",
    "distance_lt",
    "ahead_of",
    "behind",
    "follow",
    "min_ttc",
    "near_miss",
]
