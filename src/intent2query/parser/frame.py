"""Intermediate query frame produced by the extractor and consumed by the compiler."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class Mention:
    name: str               # auto-assigned, e.g. "V1", "P1"
    agent_class: str        # canonical: vehicle | pedestrian | cyclist
    char_start: int         # start char offset in the original (lowercased) text
    char_end: int


@dataclass(slots=True)
class FrameAtom:
    predicate: str
    args: list[str]         # mention names, in call order
    interval_id: str        # opaque clause-interval id, e.g. "I0"


@dataclass(slots=True)
class TemporalLink:
    kind: str               # "before"
    a_interval: str
    b_interval: str


@dataclass(slots=True)
class QueryFrame:
    text: str
    mentions: list[Mention] = field(default_factory=list)
    atoms: list[FrameAtom] = field(default_factory=list)
    temporal_links: list[TemporalLink] = field(default_factory=list)
    interval_ids: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
