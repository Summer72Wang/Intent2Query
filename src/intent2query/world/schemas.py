"""Canonical world-model schemas: ``AgentTrack`` and ``Scene``.

These dataclasses are the *only* representation downstream layers
(predicates, IR executor, NL parser, OS2 export) consume. Loaders translate
into them; nothing translates out of anything else into them.

Design rules
------------
- No coupling to OpenSCENARIO or any DSL.
- No database dependency.
- Both local XY and UTM coordinates are preserved when available.
- Optional fields stay optional; missing kinematics are derived where
  possible by helpers in :mod:`intent2query.world.kinematics`.
- Map semantics are *not* required for Phase 1 but the schema leaves a hook
  (``map_ref``) for later phases.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Optional

import numpy as np

AgentClass = Literal["vehicle", "pedestrian", "cyclist", "unknown"]


@dataclass(slots=True)
class AgentTrack:
    """A single tracked object resampled to a uniform schema.

    All array fields share the same length ``T`` and are aligned by index to
    ``timestamps``. Arrays are stored as ``float64`` numpy arrays for
    downstream numeric work.
    """

    agent_id: str
    scene_id: Optional[str]
    intersection_id: Optional[int]
    agent_class: AgentClass
    sub_class: str
    timestamps: list[datetime]
    # Local sensor frame (meters)
    x: np.ndarray
    y: np.ndarray
    # UTM frame (meters), optional
    utm_x: Optional[np.ndarray] = None
    utm_y: Optional[np.ndarray] = None
    # Velocity components in local frame (m/s), optional
    vx: Optional[np.ndarray] = None
    vy: Optional[np.ndarray] = None
    # Heading in degrees clockwise from north, optional
    heading_deg: Optional[np.ndarray] = None
    # Object dimensions (meters), optional
    length: Optional[float] = None
    width: Optional[float] = None
    height: Optional[float] = None
    # Derived signals (filled by builder); kept None if not yet computed.
    speed: Optional[np.ndarray] = None
    accel: Optional[np.ndarray] = None  # signed longitudinal proxy

    @property
    def num_samples(self) -> int:
        return len(self.timestamps)

    @property
    def duration_s(self) -> float:
        if self.num_samples < 2:
            return 0.0
        return (self.timestamps[-1] - self.timestamps[0]).total_seconds()

    def time_slice(self, t_start: datetime, t_end: datetime) -> "AgentTrack":
        """Return a copy of this track restricted to ``[t_start, t_end]``."""
        idx = [
            i for i, t in enumerate(self.timestamps) if t_start <= t <= t_end
        ]
        if not idx:
            return AgentTrack(
                agent_id=self.agent_id,
                scene_id=self.scene_id,
                intersection_id=self.intersection_id,
                agent_class=self.agent_class,
                sub_class=self.sub_class,
                timestamps=[],
                x=np.array([], dtype=np.float64),
                y=np.array([], dtype=np.float64),
                length=self.length,
                width=self.width,
                height=self.height,
            )
        sel = np.asarray(idx, dtype=np.int64)

        def take(arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
            return None if arr is None else arr[sel]

        return AgentTrack(
            agent_id=self.agent_id,
            scene_id=self.scene_id,
            intersection_id=self.intersection_id,
            agent_class=self.agent_class,
            sub_class=self.sub_class,
            timestamps=[self.timestamps[i] for i in idx],
            x=self.x[sel],
            y=self.y[sel],
            utm_x=take(self.utm_x),
            utm_y=take(self.utm_y),
            vx=take(self.vx),
            vy=take(self.vy),
            heading_deg=take(self.heading_deg),
            length=self.length,
            width=self.width,
            height=self.height,
            speed=take(self.speed),
            accel=take(self.accel),
        )


@dataclass(slots=True)
class Scene:
    """A coherent multi-agent episode.

    A ``Scene`` is the unit of retrieval. Times are absolute ``datetime``
    objects; the executor converts to relative seconds when needed.
    """

    scene_id: str
    intersection_id: Optional[int]
    t_start: datetime
    t_end: datetime
    tracks: list[AgentTrack] = field(default_factory=list)
    # Hook for future map semantics. Kept opaque in Phase 1.
    map_ref: Optional[str] = None
    # Free-form provenance for debugging / eval.
    source: Optional[str] = None

    @property
    def duration_s(self) -> float:
        return (self.t_end - self.t_start).total_seconds()

    @property
    def num_agents(self) -> int:
        return len(self.tracks)

    def class_histogram(self) -> dict[str, int]:
        hist: dict[str, int] = {}
        for tr in self.tracks:
            hist[tr.agent_class] = hist.get(tr.agent_class, 0) + 1
        return hist
