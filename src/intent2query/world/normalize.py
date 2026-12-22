"""Class normalization and Raw → AgentTrack conversion."""

from __future__ import annotations

from typing import Optional

import numpy as np

from intent2query.data.loaders import RawTrajectoryRecord
from intent2query.world.kinematics import derive_speed, derive_signed_accel, derive_heading_from_xy
from intent2query.world.schemas import AgentClass, AgentTrack

_VEHICLE_LIGHT = {"car", "sedan", "suv", "van"}
_VEHICLE_HEAVY = {"truck", "bus", "lorry", "semi"}
_CYCLIST = {"bicycle", "cyclist", "bike"}


def normalize_class(classification: str, sub: str) -> tuple[AgentClass, str]:
    """Map raw labels into the canonical (agent_class, sub_class) vocabulary."""
    c = (classification or "").strip().upper()
    s = (sub or "").strip().lower()

    if c == "VEHICLE":
        if s in _VEHICLE_HEAVY:
            return "vehicle", "heavy"
        if s in _VEHICLE_LIGHT or s == "":
            return "vehicle", "car"
        if s in _CYCLIST:
            return "cyclist", s
        return "vehicle", s or "car"
    if c == "PEDESTRIAN":
        return "pedestrian", s or "pedestrian"
    if s in _CYCLIST or c in {"BICYCLE", "CYCLIST"}:
        return "cyclist", s or "cyclist"
    # Check sub_class for pedestrian indicators regardless of classification
    if s in {"pedestrian", "person", "walker"}:
        return "pedestrian", "pedestrian"
    return "unknown", s or "unknown"


def _arr(values: Optional[list[float]]) -> Optional[np.ndarray]:
    if values is None:
        return None
    return np.asarray(values, dtype=np.float64)


def record_to_track(rec: RawTrajectoryRecord, scene_id: Optional[str] = None) -> AgentTrack:
    """Convert one raw trajectory record into a normalized ``AgentTrack``.

    Missing kinematic fields are derived from positions where possible.
    """
    agent_class, sub = normalize_class(rec.classification, rec.sub_classification)

    x = np.asarray(rec.obj_x, dtype=np.float64)
    y = np.asarray(rec.obj_y, dtype=np.float64)
    vx = _arr(rec.vel_x)
    vy = _arr(rec.vel_y)
    heading = _arr(rec.heading)

    # Derive what we can from positions if missing.
    if heading is None and rec.num_samples >= 2:
        heading = derive_heading_from_xy(x, y)

    speed = derive_speed(x, y, rec.ts, vx=vx, vy=vy)
    accel = derive_signed_accel(speed, rec.ts)

    return AgentTrack(
        agent_id=str(rec.object_id),
        scene_id=scene_id,
        intersection_id=rec.intersection_id,
        agent_class=agent_class,
        sub_class=sub,
        timestamps=list(rec.ts),
        x=x,
        y=y,
        utm_x=_arr(rec.utm_x),
        utm_y=_arr(rec.utm_y),
        vx=vx,
        vy=vy,
        heading_deg=heading,
        length=rec.obj_length,
        width=rec.obj_width,
        height=rec.obj_height,
        speed=speed,
        accel=accel,
    )
