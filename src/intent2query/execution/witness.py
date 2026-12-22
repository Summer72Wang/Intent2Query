"""Witness and execution result data structures."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional


def _safe_score(v: float) -> float:
    """Clamp non-finite floats to 0 for JSON serialization."""
    return round(v, 6) if math.isfinite(v) else 0.0


@dataclass(slots=True)
class Witness:
    """A satisfying assignment of a query over a scene.

    Contains the agent binding, the best time index, the robustness score,
    and per-subformula evidence collected during evaluation.
    """

    binding: dict[str, str]  # variable name -> agent_id
    time_index: int  # maximizing start time index
    timestamp: Optional[datetime] = None  # absolute time at time_index
    score: float = 0.0  # robustness at best time
    evidence: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_serializable(self) -> dict[str, Any]:
        return {
            "binding": self.binding,
            "time_index": self.time_index,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "score": _safe_score(self.score),
            "evidence": self.evidence,
            "warnings": self.warnings,
        }


@dataclass(slots=True)
class ExecutionResult:
    """Outcome of executing a query against one scene."""

    matched: bool
    scene_id: str
    score: float = 0.0  # max robustness over all bindings and times
    witness: Optional[Witness] = None  # best witness if matched
    witnesses: list[Witness] = field(default_factory=list)  # all witnesses (find_all)
    failed_formulas: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_serializable(self) -> dict[str, Any]:
        return {
            "matched": self.matched,
            "scene_id": self.scene_id,
            "score": _safe_score(self.score),
            "witness": self.witness.to_serializable() if self.witness else None,
            "warnings": self.warnings,
        }
