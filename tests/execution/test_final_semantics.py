"""Semantics the evaluation relies on: heading convention, yaw-rate sign, ahead/behind reading, Until,
observed-window evaluation, untyped variables and duplicate-track removal."""
from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "predicates"))
from conftest import T0, make_track  # noqa: E402

from intent2query.data.corpus import drop_duplicate_tracks, to_schema_heading  # noqa: E402
from intent2query.dsl import from_dict, validate_query  # noqa: E402
from intent2query.execution import runner as R  # noqa: E402
from intent2query.execution.relations import evaluate_relational  # noqa: E402
from intent2query.execution.robustness import _until  # noqa: E402
from intent2query.execution.signals import compute_yaw_rate  # noqa: E402
from intent2query.world.schemas import Scene  # noqa: E402


def test_yaw_rate_positive_for_left_turns():
    xs = list(np.linspace(0.0, 5.0, 20))
    left = make_track("left", xs, xs, heading_deg=list(np.linspace(90.0, 0.0, 20)))    # east -> north
    right = make_track("right", xs, xs, heading_deg=list(np.linspace(0.0, 90.0, 20)))  # north -> east
    assert np.mean(compute_yaw_rate(left)) > 0
    assert np.mean(compute_yaw_rate(right)) < 0


def test_ahead_of_and_behind_read_naturally():
    # both drive north (heading 0 deg, clockwise from north); A is 10 m further north than B
    a = make_track("A", [0.0] * 30, list(np.linspace(10, 13, 30)), heading_deg=[0.0] * 30)
    b = make_track("B", [0.0] * 30, list(np.linspace(0, 3, 30)), heading_deg=[0.0] * 30)
    holds = lambda pred, x, y: bool(evaluate_relational(pred, [x, y], {})[0].all())  # noqa: E731
    assert holds("ahead_of", a, b) and not holds("ahead_of", b, a)
    assert holds("behind", b, a) and not holds("behind", a, b)


def test_until_requires_left_operand_before_right():
    ctx = SimpleNamespace(time_offset=lambda s: max(0, int(round(s / 0.1))))
    left, right = -np.ones(20), -np.ones(20)
    right[10] = 1.0
    assert _until(left, right, [0.0, 1.9], ctx).max() < 0       # right holds, left never: false
    left[5:10] = 1.0
    assert _until(left, right, [0.0, 1.9], ctx).max() > 0       # left on [5, 10), right at 10: true
    left2 = -np.ones(20)
    left2[10] = 1.0
    assert _until(left2, right, [0.0, 1.9], ctx).max() < 0      # both only at 10: no left sample before right


def test_binding_evaluated_on_common_observation_window():
    a = make_track("A", [0.0] * 30, [0.0] * 30)                                   # 0.0 - 2.9 s
    b = make_track("B", [5.0] * 30, [0.0] * 30)
    b.timestamps = [t + timedelta(seconds=1.0) for t in b.timestamps]           # 1.0 - 3.9 s
    scene = Scene(scene_id="s", intersection_id=1, t_start=T0, t_end=T0 + timedelta(seconds=3.9), tracks=[a, b])
    rs = R._resample_tracks({"x": a, "y": b}, scene, 10.0)
    ts = rs["x"].timestamps
    assert ts[0] == T0 + timedelta(seconds=1.0) and abs((ts[-1] - T0).total_seconds() - 2.9) < 1e-9
    c = make_track("C", [0.0] * 5, [0.0] * 5)
    c.timestamps = [t + timedelta(seconds=10.0) for t in c.timestamps]          # never overlaps A
    assert R._resample_tracks({"x": a, "y": c}, scene, 10.0) is None


def test_untyped_variable_binds_any_agent():
    q = from_dict({"bindings": [{"name": "x", "type": "Any"}],
                   "body": {"kind": "EventAtom", "name": "moving", "args": ["x"]}})
    assert validate_query(q).ok
    car = make_track("car", [0.0, 1.0, 2.0], [0.0] * 3)
    ped = make_track("ped", [0.0, 0.1, 0.2], [5.0] * 3, agent_class="pedestrian")
    scene = Scene(scene_id="s", intersection_id=1, t_start=T0, t_end=T0 + timedelta(seconds=0.2), tracks=[car, ped])
    assert {b["x"].agent_id for b in R._iter_agent_bindings(q.bindings, q.constraints, scene)} == {"car", "ped"}


def test_heading_convention_and_duplicate_removal():
    t = make_track("1", list(np.arange(30.0)), [0.0] * 30, heading_deg=[0.0, 90.0, 180.0] * 10)  # ccw from +x
    dup = make_track("1", list(np.arange(20.0) + 0.2), [0.0] * 20, heading_deg=[0.0] * 20)  # same id, shorter, 0.2 m away
    scene = Scene(scene_id="s", intersection_id=1, t_start=T0, t_end=T0 + timedelta(seconds=2.9), tracks=[t, dup])
    assert to_schema_heading([scene], "laddms") == 2
    assert np.allclose(t.heading_deg[:3], [90.0, 0.0, 270.0])                          # east, north, west
    assert to_schema_heading([scene], "ngsim") == 0                                    # other corpora: unchanged
    assert drop_duplicate_tracks([scene]) == 1 and scene.tracks == [t]
