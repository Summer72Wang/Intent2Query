"""Scene segmentation: ``gap_aware`` (default) and ``fixed_window`` fallback.

Both modes consume a list of ``RawTrajectoryRecord`` objects, normalize them
into ``AgentTrack`` instances, and emit ``Scene`` episodes. Map semantics are
not required; an optional ROI predicate hook is reserved for later phases.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Callable, Iterable, Literal, Optional

from intent2query.data.loaders import RawTrajectoryRecord
from intent2query.world.normalize import record_to_track
from intent2query.world.schemas import AgentTrack, Scene

Segmentation = Literal["gap_aware", "fixed_window"]
RoiPredicate = Callable[[AgentTrack], "list[bool]"]


def _all_tracks(records: Iterable[RawTrajectoryRecord]) -> list[AgentTrack]:
    return [record_to_track(r) for r in records if r.num_samples > 0]


def _global_span(tracks: list[AgentTrack]) -> tuple[datetime, datetime]:
    starts = [t.timestamps[0] for t in tracks if t.timestamps]
    ends = [t.timestamps[-1] for t in tracks if t.timestamps]
    return min(starts), max(ends)


def _slice_tracks(tracks: list[AgentTrack], t0: datetime, t1: datetime) -> list[AgentTrack]:
    out: list[AgentTrack] = []
    for tr in tracks:
        sub = tr.time_slice(t0, t1)
        if sub.num_samples > 0:
            out.append(sub)
    return out


def _make_scene(
    idx: int,
    tracks: list[AgentTrack],
    t0: datetime,
    t1: datetime,
    intersection_id: Optional[int],
    source: Optional[str],
) -> Scene:
    scene_id = f"scene_{idx:05d}"
    sliced = _slice_tracks(tracks, t0, t1)
    for tr in sliced:
        tr.scene_id = scene_id
    return Scene(
        scene_id=scene_id,
        intersection_id=intersection_id,
        t_start=t0,
        t_end=t1,
        tracks=sliced,
        source=source,
    )


def _gap_aware_segments(
    tracks: list[AgentTrack],
    inactivity_gap: float,
    min_dur: float,
    max_dur: float,
    context_pad: float,
) -> list[tuple[datetime, datetime]]:
    """Build (t0, t1) segments from the union of all sample timestamps.

    A new segment starts when the gap between consecutive sample timestamps
    (anywhere across all tracks) exceeds ``inactivity_gap``. Segments longer
    than ``max_dur`` are split; segments shorter than ``min_dur`` are dropped.
    """
    all_ts: list[datetime] = []
    for tr in tracks:
        all_ts.extend(tr.timestamps)
    if not all_ts:
        return []
    all_ts.sort()

    gap = timedelta(seconds=inactivity_gap)
    pad = timedelta(seconds=context_pad)
    max_d = timedelta(seconds=max_dur)
    min_d = timedelta(seconds=min_dur)

    raw_segments: list[tuple[datetime, datetime]] = []
    seg_start = all_ts[0]
    prev = all_ts[0]
    for t in all_ts[1:]:
        if t - prev > gap:
            raw_segments.append((seg_start, prev))
            seg_start = t
        prev = t
    raw_segments.append((seg_start, prev))

    out: list[tuple[datetime, datetime]] = []
    for s, e in raw_segments:
        s_pad = s - pad
        e_pad = e + pad
        # Split if too long.
        cur = s_pad
        while e_pad - cur > max_d:
            out.append((cur, cur + max_d))
            cur = cur + max_d
        if e_pad - cur >= min_d:
            out.append((cur, e_pad))
    return out


def _fixed_window_segments(
    tracks: list[AgentTrack], window_s: float, stride_s: float
) -> list[tuple[datetime, datetime]]:
    if not tracks:
        return []
    t_start, t_end = _global_span(tracks)
    win = timedelta(seconds=window_s)
    stride = timedelta(seconds=stride_s)
    out: list[tuple[datetime, datetime]] = []
    cur = t_start
    while cur < t_end:
        out.append((cur, cur + win))
        cur = cur + stride
    return out


def build_scenes(
    records: list[RawTrajectoryRecord],
    *,
    segmentation: Segmentation = "gap_aware",
    inactivity_gap_s: float = 2.0,
    min_scene_duration_s: float = 6.0,
    max_scene_duration_s: float = 20.0,
    context_padding_s: float = 2.0,
    window_s: float = 12.0,
    stride_s: float = 6.0,
    min_dynamic_agents: int = 2,
    source: Optional[str] = None,
) -> list[Scene]:
    """Convert raw records into a list of ``Scene`` episodes."""
    tracks = _all_tracks(records)
    if not tracks:
        return []

    intersection_id = next(
        (t.intersection_id for t in tracks if t.intersection_id is not None), None
    )

    if segmentation == "gap_aware":
        segments = _gap_aware_segments(
            tracks,
            inactivity_gap=inactivity_gap_s,
            min_dur=min_scene_duration_s,
            max_dur=max_scene_duration_s,
            context_pad=context_padding_s,
        )
    elif segmentation == "fixed_window":
        segments = _fixed_window_segments(tracks, window_s=window_s, stride_s=stride_s)
    else:
        raise ValueError(f"unknown segmentation mode: {segmentation!r}")

    scenes: list[Scene] = []
    for i, (t0, t1) in enumerate(segments):
        scene = _make_scene(i, tracks, t0, t1, intersection_id, source)
        if scene.num_agents < min_dynamic_agents:
            continue
        scenes.append(scene)
    return scenes
