from intent2query.predicates import (
    accelerate,
    brake_hard,
    moving,
    stop,
    turn_left,
    turn_right,
)


def test_stop_holds_for_stationary(stationary_track):
    r = stop(stationary_track)
    assert r.holds
    assert r.evidence["fraction_below"] == 1.0


def test_stop_false_for_cruising(cruising_track):
    assert not stop(cruising_track).holds


def test_moving_holds_for_cruising(cruising_track):
    r = moving(cruising_track)
    assert r.holds
    assert r.evidence["max_speed"] >= 9.0


def test_moving_false_for_stationary(stationary_track):
    assert not moving(stationary_track).holds


def test_brake_hard_detects_deceleration(braking_track):
    r = brake_hard(braking_track)
    assert r.holds
    assert r.evidence["min_accel"] <= -2.5


def test_brake_hard_false_for_cruising(cruising_track):
    assert not brake_hard(cruising_track).holds


def test_accelerate_false_for_braking(braking_track):
    assert not accelerate(braking_track).holds


def test_turn_left_detects_left(left_turn_track):
    r = turn_left(left_turn_track)
    assert r.holds
    assert r.evidence["net_heading_delta_deg"] < -25.0


def test_turn_left_false_for_right(right_turn_track):
    assert not turn_left(right_turn_track).holds


def test_turn_right_detects_right(right_turn_track):
    r = turn_right(right_turn_track)
    assert r.holds
    assert r.evidence["net_heading_delta_deg"] > 25.0
