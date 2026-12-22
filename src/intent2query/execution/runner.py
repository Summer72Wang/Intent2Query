"""Query execution runner: evaluates DSL queries over scene collections.

Replaces the old interval-enumeration executor with STL robustness
evaluation over the shared time grid.

Algorithm:
  1. For each scene, enumerate valid agent bindings (respecting types + constraints)
  2. For each binding, resample tracks to a shared time grid
  3. Compute robustness trace rho(phi, t) for all t
  4. Scene score = max over bindings, max over t
  5. Match if score > 0
  6. Return best witness with evidence
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta
from itertools import permutations
from typing import Any, Literal, Optional

import numpy as np

MAX_BINDINGS = 2000
SCENE_TIMEOUT_S = 5.0

from intent2query.dsl.ast import Binding, Constraint, Query
from intent2query.execution.map_predicates import ZoneData
from intent2query.execution.robustness import EvalContext, compute_robustness
from intent2query.execution.witness import ExecutionResult, Witness
from intent2query.world.schemas import AgentTrack, Scene

Mode = Literal["find_first", "find_all"]

# Default resampling rate for shared time grid
DEFAULT_SAMPLE_HZ: float = 10.0


def execute_query(
    query: Query,
    scene: Scene,
    *,
    mode: Mode = "find_first",
    zones: Optional[ZoneData] = None,
    sample_hz: float = DEFAULT_SAMPLE_HZ,
) -> ExecutionResult:
    """Execute a DSL query against a single scene.

    Args:
        query: The DSL Query AST.
        scene: Scene with agent tracks.
        mode: "find_first" returns on first match; "find_all" collects all.
        zones: Optional zone polygon data for map predicates.
        sample_hz: Resampling rate for the shared time grid.

    Returns:
        ExecutionResult with match status, score, and witness(es).
    """
    best_score = -np.inf
    best_witness: Optional[Witness] = None
    all_witnesses: list[Witness] = []
    all_warnings: list[str] = []

    # Compute scene duration for horizon
    duration_s = scene.duration_s
    dt = 1.0 / sample_hz

    scene_deadline = time.monotonic() + SCENE_TIMEOUT_S

    for agent_binding in _iter_agent_bindings(query.bindings, query.constraints, scene):
        if time.monotonic() > scene_deadline:
            all_warnings.append(f"Scene {scene.scene_id}: binding timeout ({SCENE_TIMEOUT_S}s)")
            break
        # Resample all bound tracks to shared time grid
        resampled = _resample_tracks(agent_binding, scene, sample_hz)
        if resampled is None:
            continue

        # Build evaluation context
        ctx = EvalContext(
            binding=resampled,
            dt=dt,
            zones=zones,
            horizon=duration_s,
        )

        # Compute robustness trace
        rho = compute_robustness(query.body, ctx)

        # Find best time index
        t_best = int(np.argmax(rho))
        score = float(rho[t_best])

        if score > best_score:
            best_score = score
            # Build agent_id mapping
            binding_ids = {var: track.agent_id for var, track in agent_binding.items()}
            # Resolve timestamp
            ts = resampled[next(iter(resampled))].timestamps[t_best]
            best_witness = Witness(
                binding=binding_ids,
                time_index=t_best,
                timestamp=ts,
                score=score,
                evidence=ctx.evidence,
                warnings=ctx.warnings,
            )

        all_warnings.extend(ctx.warnings)

        if score > 0:
            binding_ids = {var: track.agent_id for var, track in agent_binding.items()}
            ts = resampled[next(iter(resampled))].timestamps[t_best]
            w = Witness(
                binding=binding_ids,
                time_index=t_best,
                timestamp=ts,
                score=score,
                evidence=ctx.evidence,
                warnings=ctx.warnings,
            )
            if mode == "find_first":
                return ExecutionResult(
                    matched=True,
                    scene_id=scene.scene_id,
                    score=score,
                    witness=w,
                    witnesses=[w],
                    warnings=all_warnings,
                )
            all_witnesses.append(w)

    matched = best_score > 0
    return ExecutionResult(
        matched=matched,
        scene_id=scene.scene_id,
        score=float(best_score) if np.isfinite(best_score) else 0.0,
        witness=best_witness if matched else None,
        witnesses=all_witnesses if mode == "find_all" else ([best_witness] if matched and best_witness else []),
        warnings=all_warnings,
    )


def execute_query_batch(
    query: Query,
    scenes: list[Scene],
    *,
    mode: Mode = "find_first",
    zones_by_intersection: Optional[dict[int, ZoneData]] = None,
    sample_hz: float = DEFAULT_SAMPLE_HZ,
) -> list[ExecutionResult]:
    """Execute a query against a batch of scenes."""
    results = []
    for scene in scenes:
        # Look up zones for this scene's intersection
        scene_zones = None
        if zones_by_intersection and scene.intersection_id is not None:
            scene_zones = zones_by_intersection.get(scene.intersection_id)
        result = execute_query(
            query, scene, mode=mode, zones=scene_zones, sample_hz=sample_hz
        )
        results.append(result)
    return results


# ---------------------------------------------------------------------------
# Agent binding enumeration
# ---------------------------------------------------------------------------

_AGENT_TYPE_MAP: dict[str, str] = {
    "Vehicle": "vehicle",
    "Pedestrian": "pedestrian",
    "Cyclist": "cyclist",
}


def _iter_agent_bindings(
    bindings: list[Binding],
    constraints: list[Constraint],
    scene: Scene,
) -> list[dict[str, AgentTrack]]:
    """Enumerate valid agent bindings respecting type constraints and distinctness."""
    k = len(bindings)
    if k == 0:
        return [{}]
    if k > len(scene.tracks):
        return []

    # Filter tracks by type for each binding
    candidates_per_slot: list[list[AgentTrack]] = []
    for b in bindings:
        required_class = _AGENT_TYPE_MAP.get(b.agent_type)
        slot_candidates = [
            t for t in scene.tracks
            if required_class is None or t.agent_class == required_class
        ]
        candidates_per_slot.append(slot_candidates)

    # Generate assignments via recursive backtracking with distinctness
    distinct_pairs: set[frozenset[str]] = set()
    for c in constraints:
        if c.kind == "distinct":
            distinct_pairs.add(frozenset({c.left, c.right}))
    # Default: all bindings are distinct (different agents)
    for i, b1 in enumerate(bindings):
        for b2 in bindings[i + 1:]:
            distinct_pairs.add(frozenset({b1.name, b2.name}))

    results: list[dict[str, AgentTrack]] = []
    _backtrack(bindings, candidates_per_slot, distinct_pairs, 0, {}, results)
    return results


def _backtrack(
    bindings: list[Binding],
    candidates: list[list[AgentTrack]],
    distinct_pairs: set[frozenset[str]],
    idx: int,
    current: dict[str, AgentTrack],
    results: list[dict[str, AgentTrack]],
) -> None:
    if len(results) >= MAX_BINDINGS:
        return
    if idx == len(bindings):
        results.append(dict(current))
        return
    b = bindings[idx]
    for track in candidates[idx]:
        if len(results) >= MAX_BINDINGS:
            return
        # Check distinctness
        ok = True
        for var, bound_track in current.items():
            if frozenset({b.name, var}) in distinct_pairs:
                if bound_track.agent_id == track.agent_id:
                    ok = False
                    break
        if ok:
            current[b.name] = track
            _backtrack(bindings, candidates, distinct_pairs, idx + 1, current, results)
            del current[b.name]


# ---------------------------------------------------------------------------
# Track resampling to shared time grid
# ---------------------------------------------------------------------------

def _resample_tracks(
    binding: dict[str, AgentTrack],
    scene: Scene,
    sample_hz: float,
) -> Optional[dict[str, AgentTrack]]:
    """Resample all bound tracks to a shared regular time grid.

    The grid spans the bound agents' common observation window [latest start, earliest end], so a
    binding is evaluated only while all of its agents are observed (interpolation never holds an
    agent's first or last state outside its track). Returns None if the agents are never observed
    at the same time.
    """
    if not binding:
        return {}
    t0 = max(t.timestamps[0] for t in binding.values())
    t1 = min(t.timestamps[-1] for t in binding.values())
    duration_s = (t1 - t0).total_seconds()
    if duration_s <= 0:
        return None
    n_samples = max(2, int(round(duration_s * sample_hz)) + 1)
    dt = duration_s / max(n_samples - 1, 1)

    # Build target timestamps
    target_ts = [t0 + timedelta(seconds=i * dt) for i in range(n_samples)]
    target_seconds = np.array([i * dt for i in range(n_samples)])

    result: dict[str, AgentTrack] = {}
    for var, track in binding.items():
        resampled = _resample_one(track, target_ts, target_seconds, t0)
        if resampled is None:
            return None
        result[var] = resampled

    return result


def _resample_one(
    track: AgentTrack,
    target_ts: list[datetime],
    target_seconds: np.ndarray,
    epoch: datetime,
) -> Optional[AgentTrack]:
    """Resample a single track onto the target time grid via linear interpolation."""
    if track.num_samples < 2:
        return None

    # Source time in seconds since epoch
    src_t = np.array([(t - epoch).total_seconds() for t in track.timestamps])

    # Interpolate required fields
    x = np.interp(target_seconds, src_t, track.x)
    y = np.interp(target_seconds, src_t, track.y)

    # Optional fields
    vx = _interp_opt(target_seconds, src_t, track.vx)
    vy = _interp_opt(target_seconds, src_t, track.vy)
    utm_x = _interp_opt(target_seconds, src_t, track.utm_x)
    utm_y = _interp_opt(target_seconds, src_t, track.utm_y)
    heading_deg = _interp_heading(target_seconds, src_t, track.heading_deg)

    # Compute derived signals
    speed = None
    if vx is not None and vy is not None:
        speed = np.sqrt(vx ** 2 + vy ** 2)
    elif track.speed is not None:
        speed = _interp_opt(target_seconds, src_t, track.speed)

    accel = None
    if vx is None and track.accel is not None:
        # Direct interpolation for datasets without vx/vy (e.g. NGSIM)
        accel = _interp_opt(target_seconds, src_t, track.accel)
    elif speed is not None and len(target_seconds) > 1:
        dt_arr = np.diff(target_seconds)
        dv = np.diff(speed)
        a = dv / np.maximum(dt_arr, 1e-9)
        accel = np.concatenate([[a[0]], a])

    return AgentTrack(
        agent_id=track.agent_id,
        scene_id=track.scene_id,
        intersection_id=track.intersection_id,
        agent_class=track.agent_class,
        sub_class=track.sub_class,
        timestamps=target_ts,
        x=x,
        y=y,
        utm_x=utm_x,
        utm_y=utm_y,
        vx=vx,
        vy=vy,
        heading_deg=heading_deg,
        length=track.length,
        width=track.width,
        height=track.height,
        speed=speed,
        accel=accel,
    )


def _interp_opt(
    target: np.ndarray, src_t: np.ndarray, src_v: Optional[np.ndarray]
) -> Optional[np.ndarray]:
    if src_v is None:
        return None
    return np.interp(target, src_t, src_v)


def _interp_heading(
    target: np.ndarray, src_t: np.ndarray, heading: Optional[np.ndarray]
) -> Optional[np.ndarray]:
    """Interpolate heading with unwrap to handle 0/360 boundary."""
    if heading is None:
        return None
    unwrapped = np.unwrap(np.radians(heading))
    interp = np.interp(target, src_t, unwrapped)
    return np.degrees(interp) % 360.0
