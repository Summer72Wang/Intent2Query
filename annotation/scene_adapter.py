"""Scene cache adapter: converts Scene objects to web-safe JSON.

Handles numpy array serialization, datetime conversion, and
optional derived signal computation for the annotation viewer.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from intent2query.world.schemas import AgentTrack, Scene


def scene_to_json(scene: Scene) -> dict[str, Any]:
    """Convert a Scene object to a JSON-serializable dict."""
    return {
        "scene_id": scene.scene_id,
        "intersection_id": scene.intersection_id,
        "t_start": scene.t_start.isoformat(),
        "t_end": scene.t_end.isoformat(),
        "duration_s": round(scene.duration_s, 3),
        "num_agents": scene.num_agents,
        "map_ref": scene.map_ref,
        "tracks": [_track_to_json(t) for t in scene.tracks],
    }


def scene_summary(scene: Scene) -> dict[str, Any]:
    """Lightweight scene summary (no track arrays)."""
    class_counts: dict[str, int] = {}
    for t in scene.tracks:
        class_counts[t.agent_class] = class_counts.get(t.agent_class, 0) + 1
    return {
        "scene_id": scene.scene_id,
        "intersection_id": scene.intersection_id,
        "duration_s": round(scene.duration_s, 3),
        "num_agents": scene.num_agents,
        "class_counts": class_counts,
    }


def _track_to_json(track: AgentTrack) -> dict[str, Any]:
    """Convert an AgentTrack to a JSON-serializable dict."""
    d: dict[str, Any] = {
        "agent_id": track.agent_id,
        "agent_class": track.agent_class,
        "sub_class": track.sub_class,
        "num_samples": track.num_samples,
        "duration_s": round(track.duration_s, 3),
        "timestamps": [t.isoformat() for t in track.timestamps],
        "x": _arr(track.x),
        "y": _arr(track.y),
    }
    if track.utm_x is not None:
        d["utm_x"] = _arr(track.utm_x)
    if track.utm_y is not None:
        d["utm_y"] = _arr(track.utm_y)
    if track.speed is not None:
        d["speed_max"] = round(float(np.max(track.speed)), 3)
        d["speed_mean"] = round(float(np.mean(track.speed)), 3)
    if track.accel is not None:
        d["accel_min"] = round(float(np.min(track.accel)), 3)
        d["accel_max"] = round(float(np.max(track.accel)), 3)
    if track.length is not None:
        d["length"] = track.length
    if track.width is not None:
        d["width"] = track.width
    return d


def _arr(a: np.ndarray) -> list[float]:
    """Convert numpy array to list of rounded floats."""
    return [round(float(v), 4) for v in a]
