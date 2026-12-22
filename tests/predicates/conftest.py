"""Synthetic ``AgentTrack`` factories for predicate tests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np
import pytest

from intent2query.world.kinematics import derive_signed_accel, derive_speed
from intent2query.world.schemas import AgentTrack

T0 = datetime(2026, 4, 8, 12, 0, 0, tzinfo=timezone.utc)


def make_track(
    agent_id: str,
    xs: list[float],
    ys: list[float],
    *,
    dt: float = 0.1,
    heading_deg: Optional[list[float]] = None,
    agent_class: str = "vehicle",
) -> AgentTrack:
    n = len(xs)
    ts = [T0 + timedelta(seconds=i * dt) for i in range(n)]
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    speed = derive_speed(x, y, ts)
    accel = derive_signed_accel(speed, ts)
    h = np.asarray(heading_deg, dtype=np.float64) if heading_deg is not None else None
    return AgentTrack(
        agent_id=agent_id,
        scene_id="scene_test",
        intersection_id=1,
        agent_class=agent_class,  # type: ignore[arg-type]
        sub_class="car",
        timestamps=ts,
        x=x,
        y=y,
        heading_deg=h,
        speed=speed,
        accel=accel,
    )


@pytest.fixture
def stationary_track() -> AgentTrack:
    return make_track("stop", [10.0] * 30, [0.0] * 30)


@pytest.fixture
def cruising_track() -> AgentTrack:
    # 10 m/s east for 3 s
    xs = [i * 1.0 for i in range(31)]
    ys = [0.0] * 31
    return make_track("cruise", xs, ys, heading_deg=[90.0] * 31)


@pytest.fixture
def braking_track() -> AgentTrack:
    # decelerate from ~10 m/s to ~0 m/s over 1 s
    dt = 0.1
    v0, v1 = 10.0, 0.0
    n = 11
    speeds = np.linspace(v0, v1, n)
    xs = np.concatenate([[0.0], np.cumsum(speeds[:-1] * dt)])
    ys = np.zeros(n)
    return make_track("brake", xs.tolist(), ys.tolist(), dt=dt, heading_deg=[90.0] * n)


@pytest.fixture
def left_turn_track() -> AgentTrack:
    # heading sweeps from 90° (east) to 0° (north): a left turn (CCW), Δ = -90°
    headings = list(np.linspace(90.0, 0.0, 20))
    # positions can be anything sensible
    xs = list(np.linspace(0.0, 5.0, 20))
    ys = list(np.linspace(0.0, 5.0, 20))
    return make_track("left", xs, ys, heading_deg=headings)


@pytest.fixture
def right_turn_track() -> AgentTrack:
    headings = list(np.linspace(0.0, 90.0, 20))  # +90° → right
    xs = list(np.linspace(0.0, 5.0, 20))
    ys = list(np.linspace(0.0, -5.0, 20))
    return make_track("right", xs, ys, heading_deg=headings)
