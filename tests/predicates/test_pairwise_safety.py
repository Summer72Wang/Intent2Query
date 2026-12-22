import numpy as np

from intent2query.predicates import ahead_of, behind, distance_lt, follow, min_ttc, near_miss
from tests.predicates.conftest import make_track


def _eastbound(agent_id: str, x0: float, speed: float = 10.0, n: int = 31, dt: float = 0.1):
    xs = [x0 + i * speed * dt for i in range(n)]
    ys = [0.0] * n
    return make_track(agent_id, xs, ys, dt=dt, heading_deg=[90.0] * n)


def test_distance_lt_true_for_close_pair():
    a = _eastbound("a", 0.0)
    b = _eastbound("b", 3.0)
    assert distance_lt(a, b, threshold_m=5.0).holds


def test_distance_lt_false_for_far_pair():
    a = _eastbound("a", 0.0)
    b = _eastbound("b", 100.0)
    assert not distance_lt(a, b, threshold_m=5.0).holds


def test_ahead_of_and_behind_are_complementary():
    a = _eastbound("a", 0.0)
    b = _eastbound("b", 20.0)
    assert ahead_of(a, b).holds
    assert behind(b, a).holds
    assert not ahead_of(b, a).holds


def test_follow_detects_following_pair():
    leader = _eastbound("leader", 15.0, speed=10.0)
    follower = _eastbound("follower", 0.0, speed=10.0)
    r = follow(follower, leader)
    assert r.holds
    assert r.evidence["fraction_following"] >= 0.6


def test_follow_rejects_opposite_directions():
    a = _eastbound("a", 0.0)
    # westbound
    xs = [50.0 - i * 1.0 for i in range(31)]
    b = make_track("b", xs, [0.0] * 31, heading_deg=[270.0] * 31)
    assert not follow(a, b).holds


def test_min_ttc_for_head_on_collision_course():
    a = _eastbound("a", 0.0, speed=5.0)
    # b moving west toward a, starting at x=20
    xs = [20.0 - i * 5.0 * 0.1 for i in range(31)]
    b = make_track("b", xs, [0.0] * 31, heading_deg=[270.0] * 31)
    r = min_ttc(a, b)
    assert r.holds
    assert r.evidence["min_ttc_s"] < 3.0


def test_min_ttc_diverging_pair_returns_false():
    a = _eastbound("a", 0.0, speed=5.0)
    # b moving east faster, ahead → diverging
    b = _eastbound("b", 30.0, speed=10.0)
    r = min_ttc(a, b)
    assert not r.holds
    assert r.evidence["approaching_samples"] == 0


def test_near_miss_triggers_for_collision_course():
    a = _eastbound("a", 0.0, speed=5.0)
    xs = [10.0 - i * 5.0 * 0.1 for i in range(31)]
    b = make_track("b", xs, [0.0] * 31, heading_deg=[270.0] * 31)
    r = near_miss(a, b)
    assert r.holds
    assert "trigger_t_s" in r.evidence


def test_near_miss_false_for_far_pair():
    a = _eastbound("a", 0.0)
    b = _eastbound("b", 200.0)
    assert not near_miss(a, b).holds


def test_pairwise_handles_no_overlap():
    import datetime as dt

    a = _eastbound("a", 0.0)
    b = _eastbound("b", 0.0)
    # shift b by 1 hour so windows don't overlap
    b.timestamps = [t + dt.timedelta(hours=1) for t in b.timestamps]
    r = distance_lt(a, b)
    assert not r.holds
    assert r.warnings


def test_uneven_grids_align_via_interpolation():
    # a sampled at 10 Hz, b at 5 Hz, both eastbound, b 4 m ahead
    a = _eastbound("a", 0.0, speed=10.0, n=21, dt=0.1)
    b = _eastbound("b", 4.0, speed=10.0, n=11, dt=0.2)
    r = distance_lt(a, b, threshold_m=5.0)
    assert r.holds
    assert abs(r.evidence["min_distance_m"] - 4.0) < 0.5
