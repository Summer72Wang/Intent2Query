"""Compact scene caption of the Embedding Retrieval baseline (all-MiniLM-L6-v2).

Kept as in the baseline's original implementation: at most 12 agents and 8 pairs, and turns named by
the sign of the stored heading change. prep.py builds it from the stored tracks (before the heading
convention and duplicate removal of intent2query.data.corpus) and adds the zone section itself.
"""
from __future__ import annotations

import math
from itertools import combinations
from typing import Any

import numpy as np

try:
    from shapely.geometry import Point, Polygon
    from shapely.prepared import prep
    _HAS_SHAPELY = True
except ImportError:
    _HAS_SHAPELY = False

from intent2query.world.schemas import AgentTrack, Scene


def _check_zone_occupancy(
    track: AgentTrack,
    zone_list: list[dict[str, Any]],
) -> list[str]:
    """Return natural-language descriptions of zone occupancy events."""
    if not zone_list or not _HAS_SHAPELY:
        return []

    descriptions: list[str] = []
    n = track.num_samples

    for zone_info in zone_list:
        zone_type = zone_info["zone_type"]
        poly = zone_info["polygon"]
        prepped = prep(poly)

        inside = np.zeros(n, dtype=bool)
        coords = track.utm_x if track.utm_x is not None else track.x
        coord_y = track.utm_y if track.utm_y is not None else track.y

        for i in range(n):
            inside[i] = prepped.contains(Point(float(coords[i]), float(coord_y[i])))

        if not np.any(inside):
            continue

        # Find entry time (first True after a False, or index 0 if starts inside)
        transitions = np.diff(inside.astype(int))
        entries = np.where(transitions == 1)[0]  # index of last False before entry
        exits = np.where(transitions == -1)[0]

        cls = _classify_agent(track)
        if len(entries) > 0:
            entry_idx = entries[0] + 1
            t_entry = entry_idx * 0.1  # approximate at 10Hz
            descriptions.append(
                f"{cls} #{track.agent_id} enters {zone_type} at t={t_entry:.1f}s"
            )
        elif inside[0]:
            descriptions.append(
                f"{cls} #{track.agent_id} starts inside {zone_type}"
            )

        if len(exits) > 0:
            exit_idx = exits[-1] + 1
            t_exit = exit_idx * 0.1
            descriptions.append(
                f"{cls} #{track.agent_id} exits {zone_type} at t={t_exit:.1f}s"
            )

    return descriptions


def _classify_agent(track: AgentTrack) -> str:
    """Return human-readable agent type string."""
    if track.sub_class == "pedestrian":
        return "Pedestrian"
    if track.agent_class == "cyclist" or track.sub_class == "bicycle":
        return "Cyclist"
    return "Vehicle"


def caption_scene(
    scene: Scene,
    zones: dict[int, list[dict[str, Any]]] | None = None,
    max_agents: int = 12,
    max_pairs: int = 8,
) -> str:
    """Generate a detailed natural-language caption for a scene.

    The caption is designed to be semantically rich so that a sentence
    embedding can capture relevant motion patterns.
    """
    lines: list[str] = []

    # ---- Agent type counts ----
    type_counts: dict[str, int] = {}
    for t in scene.tracks:
        cls = _classify_agent(t).lower()
        type_counts[cls] = type_counts.get(cls, 0) + 1
    count_parts = [f"{cnt} {typ}{'s' if cnt > 1 else ''}" for typ, cnt in sorted(type_counts.items())]
    lines.append(
        f"Scene with {', '.join(count_parts)}, "
        f"duration {scene.duration_s:.1f} seconds."
    )

    # ---- Per-agent descriptions ----
    for t in scene.tracks[:max_agents]:
        cls = _classify_agent(t)
        parts: list[str] = [f"{cls} {t.agent_id}"]

        # Speed range
        if t.speed is not None and len(t.speed) > 0:
            s_min, s_max = float(t.speed.min()), float(t.speed.max())
            parts.append(f"speed {s_min:.1f}-{s_max:.1f} m/s")

            # Detect stopped
            if s_min < 0.5:
                parts.append("stops or nearly stops")

            # Speed change description
            if len(t.speed) >= 2:
                s_start = float(t.speed[0])
                s_end = float(t.speed[-1])
                speed_change = s_end - s_start
                if abs(speed_change) > 2.0:
                    if speed_change > 0:
                        parts.append(f"accelerates from {s_start:.1f} to {s_end:.1f} m/s")
                    else:
                        parts.append(f"decelerates from {s_start:.1f} to {s_end:.1f} m/s")

        # Acceleration extremes
        if t.accel is not None and len(t.accel) > 0:
            a_min = float(t.accel.min())
            a_max = float(t.accel.max())
            parts.append(f"accel range [{a_min:.1f}, {a_max:.1f}] m/s²")
            if a_min < -2.5:
                parts.append("hard braking detected")
            if a_max > 2.5:
                parts.append("strong acceleration detected")

        # Heading change
        if t.heading_deg is not None and len(t.heading_deg) >= 2:
            unwrapped = np.unwrap(np.radians(t.heading_deg))
            total_delta = np.degrees(unwrapped[-1] - unwrapped[0])
            if abs(total_delta) > 15:
                direction = "left" if total_delta > 0 else "right"
                parts.append(f"turns {direction} ~{abs(total_delta):.0f}°")
            elif abs(total_delta) < 5:
                parts.append("travels straight")

        # Temporal speed events (deceleration/acceleration episodes)
        if t.speed is not None and len(t.speed) >= 10:
            _add_temporal_speed_events(t, parts)

        lines.append(". ".join(parts) + ".")

    # ---- Pairwise descriptions ----
    pair_count = 0
    for i in range(len(scene.tracks)):
        if pair_count >= max_pairs:
            break
        for j in range(i + 1, len(scene.tracks)):
            if pair_count >= max_pairs:
                break
            a, b = scene.tracks[i], scene.tracks[j]
            n = min(a.num_samples, b.num_samples)
            if n < 2:
                continue

            dx = a.x[:n] - b.x[:n]
            dy = a.y[:n] - b.y[:n]
            dists = np.sqrt(dx ** 2 + dy ** 2)
            d_min = float(dists.min())
            d_max = float(dists.max())
            d_mean = float(dists.mean())

            cls_a = _classify_agent(a)
            cls_b = _classify_agent(b)

            pair_parts: list[str] = [
                f"{cls_a} {a.agent_id} and {cls_b} {b.agent_id}"
            ]

            # Distance range
            pair_parts.append(f"distance range {d_min:.1f}-{d_max:.1f} m")

            # Approach/diverge pattern
            dd = np.diff(dists)
            if len(dd) > 0:
                closing_phase = float(np.sum(dd < 0)) / len(dd)
                if closing_phase > 0.7:
                    pair_parts.append("approaching throughout")
                elif closing_phase < 0.3:
                    pair_parts.append("diverging throughout")
                elif d_min < d_max * 0.5:
                    # Find approximate closest-approach time
                    t_closest = np.argmin(dists)
                    t_frac = t_closest / max(n - 1, 1)
                    pair_parts.append(f"closest approach at ~{t_frac * 100:.0f}% through scene")

            # Close encounter
            if d_min < 3.0:
                pair_parts.append("very close encounter")
            elif d_min < 5.0:
                pair_parts.append("close encounter")

            # Closing speed
            if len(dd) > 0:
                max_closing_speed = float(-np.min(dd)) * 10  # approx m/s at 10Hz
                if max_closing_speed > 5.0:
                    pair_parts.append(f"max closing speed ~{max_closing_speed:.1f} m/s")

            lines.append(". ".join(pair_parts) + ".")
            pair_count += 1

    # ---- Zone occupancy ----
    if zones and scene.intersection_id is not None:
        zone_list = zones.get(scene.intersection_id, [])
        if zone_list:
            for t in scene.tracks[:max_agents]:
                zone_descs = _check_zone_occupancy(t, zone_list)
                lines.extend(zone_descs)

    return "\n".join(lines)


def _add_temporal_speed_events(track: AgentTrack, parts: list[str]) -> None:
    """Detect and describe significant speed change episodes."""
    speed = track.speed
    n = len(speed)
    # Use a simple sliding window to find decel/accel episodes
    window = max(n // 5, 5)  # ~20% of track length or 5 samples

    for start in range(0, n - window, window):
        end = min(start + window, n - 1)
        s_start = float(speed[start])
        s_end = float(speed[end])
        delta = s_end - s_start

        # Convert sample indices to approximate seconds (assume 10Hz)
        t_start_s = start * 0.1
        t_end_s = end * 0.1

        if delta < -3.0:
            parts.append(
                f"decelerates from {s_start:.1f} to {s_end:.1f} m/s "
                f"between t={t_start_s:.1f}s and t={t_end_s:.1f}s"
            )
        elif delta > 3.0:
            parts.append(
                f"accelerates from {s_start:.1f} to {s_end:.1f} m/s "
                f"between t={t_start_s:.1f}s and t={t_end_s:.1f}s"
            )
