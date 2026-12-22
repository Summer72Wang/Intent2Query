"""Tests for the STL robustness evaluator and query runner."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from intent2query.dsl import (
    Always,
    And,
    Binding,
    Constraint,
    EventAtom,
    Eventually,
    Not,
    NumericAtom,
    Or,
    Query,
    Until,
)
from intent2query.execution.robustness import EvalContext, compute_robustness
from intent2query.execution.runner import execute_query, execute_query_batch
from intent2query.execution.signals import compute_speed, compute_accel, compute_distance
from intent2query.execution.witness import ExecutionResult
from intent2query.world.schemas import AgentTrack, Scene

_UTC = timezone.utc
T0 = datetime(2024, 1, 1, tzinfo=_UTC)


def _track(
    agent_id: str,
    xs: list[float],
    ys: list[float],
    *,
    dt: float = 0.1,
    t0: datetime = T0,
    vx: list[float] | None = None,
    vy: list[float] | None = None,
    agent_class: str = "vehicle",
) -> AgentTrack:
    """Create a test track with uniform time spacing."""
    n = len(xs)
    timestamps = [t0 + timedelta(seconds=i * dt) for i in range(n)]
    x_arr = np.array(xs, dtype=float)
    y_arr = np.array(ys, dtype=float)
    vx_arr = np.array(vx, dtype=float) if vx else None
    vy_arr = np.array(vy, dtype=float) if vy else None

    # Compute derived signals
    speed = None
    if vx_arr is not None and vy_arr is not None:
        speed = np.sqrt(vx_arr**2 + vy_arr**2)
    accel = None
    if speed is not None and n > 1:
        dv = np.diff(speed)
        a = dv / dt
        accel = np.concatenate([[a[0]], a])

    return AgentTrack(
        agent_id=agent_id,
        scene_id="test",
        intersection_id=None,
        agent_class=agent_class,
        sub_class=agent_class,
        timestamps=timestamps,
        x=x_arr,
        y=y_arr,
        vx=vx_arr,
        vy=vy_arr,
        speed=speed,
        accel=accel,
    )


def _scene(tracks: list[AgentTrack], scene_id: str = "s") -> Scene:
    ts = [t for tr in tracks for t in tr.timestamps]
    return Scene(
        scene_id=scene_id,
        intersection_id=None,
        t_start=min(ts),
        t_end=max(ts),
        tracks=tracks,
    )


# ---------------------------------------------------------------------------
# Signal computation tests
# ---------------------------------------------------------------------------

class TestSignals:
    def test_speed(self):
        track = _track("a", [0, 1, 2], [0, 0, 0], vx=[10.0, 10.0, 10.0], vy=[0, 0, 0])
        speed = compute_speed(track)
        np.testing.assert_allclose(speed, [10.0, 10.0, 10.0])

    def test_accel(self):
        track = _track("a", [0, 1, 3], [0, 0, 0], vx=[0, 10, 20], vy=[0, 0, 0])
        accel = compute_accel(track)
        # speed: 0, 10, 20 -> accel: 100, 100 (dt=0.1)
        assert accel[1] > 0

    def test_distance(self):
        a = _track("a", [0, 0], [0, 0])
        b = _track("b", [3, 4], [4, 3])
        dist = compute_distance(a, b)
        np.testing.assert_allclose(dist, [5.0, 5.0])


# ---------------------------------------------------------------------------
# Robustness evaluator tests
# ---------------------------------------------------------------------------

class TestRobustness:
    def _ctx(self, binding: dict[str, AgentTrack], dt: float = 0.1):
        return EvalContext(binding=binding, dt=dt)

    def test_numeric_atom_positive(self):
        """speed > 0.5 should be positive when speed is high."""
        track = _track("a", list(range(10)), [0]*10, vx=[5.0]*10, vy=[0]*10)
        ctx = self._ctx({"v": track})
        formula = NumericAtom(signal="speed", args=["v"], op=">", value=0.5)
        rho = compute_robustness(formula, ctx)
        assert np.all(rho > 0)

    def test_numeric_atom_negative(self):
        """speed > 10 should be negative when speed is low."""
        track = _track("a", list(range(10)), [0]*10, vx=[1.0]*10, vy=[0]*10)
        ctx = self._ctx({"v": track})
        formula = NumericAtom(signal="speed", args=["v"], op=">", value=10.0)
        rho = compute_robustness(formula, ctx)
        assert np.all(rho < 0)

    def test_not_negates(self):
        track = _track("a", list(range(10)), [0]*10, vx=[5.0]*10, vy=[0]*10)
        ctx = self._ctx({"v": track})
        formula = Not(child=NumericAtom(signal="speed", args=["v"], op=">", value=0.5))
        rho = compute_robustness(formula, ctx)
        assert np.all(rho < 0)

    def test_and_min(self):
        track = _track("a", list(range(10)), [0]*10, vx=[5.0]*10, vy=[0]*10)
        ctx = self._ctx({"v": track})
        f1 = NumericAtom(signal="speed", args=["v"], op=">", value=0.5)
        f2 = NumericAtom(signal="speed", args=["v"], op=">", value=3.0)
        formula = And(items=[f1, f2])
        rho = compute_robustness(formula, ctx)
        # Should be min(5-0.5, 5-3) = 2.0
        np.testing.assert_allclose(rho, 2.0)

    def test_or_max(self):
        track = _track("a", list(range(10)), [0]*10, vx=[5.0]*10, vy=[0]*10)
        ctx = self._ctx({"v": track})
        f1 = NumericAtom(signal="speed", args=["v"], op=">", value=0.5)
        f2 = NumericAtom(signal="speed", args=["v"], op=">", value=100.0)
        formula = Or(items=[f1, f2])
        rho = compute_robustness(formula, ctx)
        # Should be max(4.5, -95) = 4.5
        np.testing.assert_allclose(rho, 4.5)

    def test_eventually_finds_peak(self):
        # Speed: [0, 0, 0, 10, 0, 0, 0, 0, 0, 0]
        track = _track("a", list(range(10)), [0]*10,
                        vx=[0, 0, 0, 10, 0, 0, 0, 0, 0, 0], vy=[0]*10)
        ctx = self._ctx({"v": track})
        formula = Eventually(
            interval=[0.0, 0.9],  # 9 samples at dt=0.1
            child=NumericAtom(signal="speed", args=["v"], op=">", value=5.0),
        )
        rho = compute_robustness(formula, ctx)
        # At t=0, eventually finds speed=10 at t=3 -> rho=10-5=5
        assert rho[0] > 0

    def test_always_enforces_all(self):
        # All high speed
        track = _track("a", list(range(10)), [0]*10, vx=[5.0]*10, vy=[0]*10)
        ctx = self._ctx({"v": track})
        formula = Always(
            interval=[0.0, 0.5],
            child=NumericAtom(signal="speed", args=["v"], op=">", value=0.5),
        )
        rho = compute_robustness(formula, ctx)
        assert np.all(rho[:5] > 0)  # First few indices should be positive

    def test_event_atom_expansion(self):
        """EventAtom should expand and evaluate correctly."""
        track = _track("a", list(range(10)), [0]*10, vx=[5.0]*10, vy=[0]*10)
        ctx = self._ctx({"v": track})
        formula = EventAtom(name="moving", args=["v"])
        rho = compute_robustness(formula, ctx)
        # moving expands to speed > 0.5, speed=5 -> rho = 4.5
        np.testing.assert_allclose(rho, 4.5)


# ---------------------------------------------------------------------------
# Runner tests
# ---------------------------------------------------------------------------

class TestRunner:
    def _moving_scene(self):
        t = _track("agent1", list(range(30)), [0]*30,
                    vx=[5.0]*30, vy=[0]*30, agent_class="vehicle")
        return _scene([t])

    def _stationary_scene(self):
        t = _track("agent2", [0]*30, [0]*30,
                    vx=[0.0]*30, vy=[0]*30, agent_class="vehicle")
        return _scene([t], scene_id="s2")

    def test_moving_query_matches(self):
        q = Query(
            bindings=[Binding("v", "Vehicle")],
            body=EventAtom(name="moving", args=["v"]),
        )
        result = execute_query(q, self._moving_scene())
        assert result.matched
        assert result.score > 0
        assert result.witness is not None
        assert result.witness.binding["v"] == "agent1"

    def test_moving_query_no_match_on_stationary(self):
        q = Query(
            bindings=[Binding("v", "Vehicle")],
            body=EventAtom(name="moving", args=["v"]),
        )
        result = execute_query(q, self._stationary_scene())
        assert not result.matched

    def test_class_filter(self):
        """Pedestrian binding should not match vehicle track."""
        q = Query(
            bindings=[Binding("p", "Pedestrian")],
            body=EventAtom(name="moving", args=["p"]),
        )
        result = execute_query(q, self._moving_scene())
        assert not result.matched

    def test_pairwise_query(self):
        a = _track("a", [0]*20, [0]*20, vx=[0]*20, vy=[0]*20, agent_class="vehicle")
        b = _track("b", [2]*20, [0]*20, vx=[0]*20, vy=[0]*20, agent_class="pedestrian")
        scene = _scene([a, b])
        q = Query(
            bindings=[Binding("v", "Vehicle"), Binding("p", "Pedestrian")],
            constraints=[Constraint("distinct", "v", "p")],
            body=NumericAtom(signal="distance", args=["v", "p"], op="<=", value=5.0),
        )
        result = execute_query(q, scene)
        assert result.matched

    def test_batch_execution(self):
        q = Query(
            bindings=[Binding("v", "Vehicle")],
            body=EventAtom(name="moving", args=["v"]),
        )
        results = execute_query_batch(q, [self._moving_scene(), self._stationary_scene()])
        assert len(results) == 2
        assert results[0].matched
        assert not results[1].matched

    def test_temporal_until(self):
        """moving Until stop: speed goes from high to zero."""
        # First 15 samples: moving. Last 15: stopped.
        vx = [5.0]*15 + [0.0]*15
        track = _track("a", list(range(30)), [0]*30, vx=vx, vy=[0]*30)
        scene = _scene([track])
        q = Query(
            bindings=[Binding("v", "Vehicle")],
            body=Until(
                interval=[0.0, 3.0],
                left=EventAtom(name="moving", args=["v"]),
                right=EventAtom(name="stop", args=["v"]),
            ),
        )
        result = execute_query(q, scene)
        assert result.matched
        assert result.score > 0

    def test_not_query(self):
        """NOT moving should match stationary scene."""
        q = Query(
            bindings=[Binding("v", "Vehicle")],
            body=Not(child=EventAtom(name="moving", args=["v"])),
        )
        result = execute_query(q, self._stationary_scene())
        assert result.matched

    def test_find_all_mode(self):
        a = _track("a", list(range(30)), [0]*30, vx=[5.0]*30, vy=[0]*30, agent_class="vehicle")
        b = _track("b", list(range(30)), [1]*30, vx=[5.0]*30, vy=[0]*30, agent_class="vehicle")
        scene = _scene([a, b])
        q = Query(
            bindings=[Binding("v", "Vehicle")],
            body=EventAtom(name="moving", args=["v"]),
        )
        result = execute_query(q, scene, mode="find_all")
        assert result.matched
        # Should find witnesses for both agents
        assert len(result.witnesses) >= 2
