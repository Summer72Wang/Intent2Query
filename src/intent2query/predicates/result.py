"""Structured result type returned by every Intent2Query predicate.

Predicates are deliberately kept independent of the future AST/IR layer:
they take ``AgentTrack`` (or pairs of them) plus parameters and return a
``PredicateResult``. The IR executor will wrap, combine, and quantify these
results — but it consumes them, it does not define them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass(slots=True)
class PredicateResult:
    """Outcome of evaluating a predicate over a track / track pair / window.

    Attributes
    ----------
    holds:
        Boolean truth value of the predicate.
    score:
        Optional continuous score in roughly ``[0, 1]`` (or domain units).
        Predicates that have no meaningful score leave this ``None``.
    evidence:
        Free-form dict of the key numeric / temporal values the predicate
        relied on. Always include enough to reproduce the verdict.
    warnings:
        Heuristic / data-quality caveats. Empty if the predicate's inputs
        were sufficient and unambiguous.
    """

    holds: bool
    score: Optional[float] = None
    evidence: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:  # convenience
        return self.holds
