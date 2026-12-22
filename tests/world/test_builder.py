from pathlib import Path

from intent2query.data.loaders import load_lidar_json
from intent2query.world.builder import build_scenes

FIXTURE = Path(__file__).parent.parent / "fixtures" / "synthetic_lidar.json"


def test_gap_aware_splits_on_inactivity() -> None:
    recs = load_lidar_json(FIXTURE)
    # Two activity bursts in fixture, separated by ~13s of silence.
    scenes = build_scenes(
        recs,
        segmentation="gap_aware",
        inactivity_gap_s=2.0,
        min_scene_duration_s=4.0,
        max_scene_duration_s=20.0,
        context_padding_s=1.0,
        min_dynamic_agents=2,
    )
    assert len(scenes) == 2
    for s in scenes:
        assert s.num_agents >= 2
        assert s.duration_s >= 4.0


def test_fixed_window_fallback() -> None:
    recs = load_lidar_json(FIXTURE)
    scenes = build_scenes(
        recs,
        segmentation="fixed_window",
        window_s=12.0,
        stride_s=6.0,
        min_dynamic_agents=1,
    )
    assert len(scenes) >= 1
    assert all(s.duration_s > 0 for s in scenes)


def test_min_dynamic_agents_filter() -> None:
    recs = load_lidar_json(FIXTURE)
    scenes = build_scenes(
        recs,
        segmentation="gap_aware",
        min_dynamic_agents=99,
    )
    assert scenes == []


def test_scene_tracks_are_time_sliced() -> None:
    recs = load_lidar_json(FIXTURE)
    scenes = build_scenes(recs, segmentation="gap_aware", min_dynamic_agents=2)
    for s in scenes:
        for tr in s.tracks:
            assert tr.timestamps[0] >= s.t_start
            assert tr.timestamps[-1] <= s.t_end
            assert tr.scene_id == s.scene_id
