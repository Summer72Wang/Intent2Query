"""Tests for the annotation system: DB, scene adapter, export."""

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from annotation.db import AnnotationDB, Annotation
from annotation.scene_adapter import scene_to_json, scene_summary
from annotation.export import export_labels_jsonl, export_gold_sets
from intent2query.world.schemas import AgentTrack, Scene


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def db(tmp_path):
    """Create a temporary annotation DB."""
    return AnnotationDB(tmp_path / "test.db")


@pytest.fixture
def sample_scene():
    """Create a sample Scene for testing."""
    T0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
    tracks = [
        AgentTrack(
            agent_id="1", scene_id="s1", intersection_id=5,
            agent_class="vehicle", sub_class="car",
            timestamps=[T0], x=np.array([0.0]), y=np.array([0.0]),
            speed=np.array([5.0]),
        ),
    ]
    return Scene(
        scene_id="s1", intersection_id=5,
        t_start=T0, t_end=T0, tracks=tracks,
    )


# ---------------------------------------------------------------------------
# DB tests
# ---------------------------------------------------------------------------

class TestAnnotationDB:
    def test_save_and_get(self, db):
        ann = Annotation(scene_id="s1", query_id="q1", relevance_label="exact", confidence=4)
        saved = db.save(ann)
        assert saved.annotation_id
        assert saved.updated_at

        loaded = db.get("s1", "q1")
        assert loaded is not None
        assert loaded.relevance_label == "exact"
        assert loaded.confidence == 4

    def test_upsert(self, db):
        db.save(Annotation(scene_id="s1", query_id="q1", relevance_label="unsure"))
        db.save(Annotation(scene_id="s1", query_id="q1", relevance_label="exact"))
        loaded = db.get("s1", "q1")
        assert loaded.relevance_label == "exact"

    def test_list_for_query(self, db):
        db.save(Annotation(scene_id="s1", query_id="q1", relevance_label="exact"))
        db.save(Annotation(scene_id="s2", query_id="q1", relevance_label="negative"))
        db.save(Annotation(scene_id="s3", query_id="q2", relevance_label="exact"))

        q1_anns = db.list_for_query("q1")
        assert len(q1_anns) == 2

    def test_list_for_scene(self, db):
        db.save(Annotation(scene_id="s1", query_id="q1", relevance_label="exact"))
        db.save(Annotation(scene_id="s1", query_id="q2", relevance_label="negative"))

        s1_anns = db.list_for_scene("s1")
        assert len(s1_anns) == 2

    def test_delete(self, db):
        db.save(Annotation(scene_id="s1", query_id="q1", relevance_label="exact"))
        assert db.delete("s1", "q1")
        assert db.get("s1", "q1") is None

    def test_progress(self, db):
        db.save(Annotation(scene_id="s1", query_id="q1", relevance_label="exact"))
        db.save(Annotation(scene_id="s2", query_id="q1", relevance_label="negative"))
        p = db.progress()
        assert p["total_annotations"] == 2
        assert p["by_label"]["exact"] == 1
        assert p["by_query"]["q1"] == 2

    def test_labeled_scene_ids(self, db):
        db.save(Annotation(scene_id="s1", query_id="q1", relevance_label="exact"))
        db.save(Annotation(scene_id="s3", query_id="q1", relevance_label="negative"))
        labeled = db.labeled_scene_ids("q1")
        assert labeled == {"s1", "s3"}

    def test_bound_agents_json(self, db):
        ann = Annotation(
            scene_id="s1", query_id="q1",
            bound_agents={"V1": "42", "P1": "99"},
        )
        db.save(ann)
        loaded = db.get("s1", "q1")
        assert loaded.bound_agents == {"V1": "42", "P1": "99"}

    def test_witness_times(self, db):
        ann = Annotation(
            scene_id="s1", query_id="q1",
            witness_time_start=1.5, witness_time_end=3.2,
        )
        db.save(ann)
        loaded = db.get("s1", "q1")
        assert loaded.witness_time_start == 1.5
        assert loaded.witness_time_end == 3.2

    def test_quick_tags(self, db):
        ann = Annotation(
            scene_id="s1", query_id="q1",
            quick_tags=["hard_brake", "near_miss"],
        )
        db.save(ann)
        loaded = db.get("s1", "q1")
        assert loaded.quick_tags == ["hard_brake", "near_miss"]

    def test_evidence_markers(self, db):
        markers = [
            {"time": 2.5, "frame": 25, "label": "ped enters crosswalk"},
            {"time": 4.1, "frame": 41, "label": "vehicle brakes"},
        ]
        ann = Annotation(
            scene_id="s1", query_id="q1",
            evidence_markers=markers,
        )
        db.save(ann)
        loaded = db.get("s1", "q1")
        assert len(loaded.evidence_markers) == 2
        assert loaded.evidence_markers[0]["label"] == "ped enters crosswalk"

    def test_quick_tags_upsert(self, db):
        """Quick tags should persist across upserts."""
        db.save(Annotation(scene_id="s1", query_id="q1", quick_tags=["stop"]))
        db.save(Annotation(scene_id="s1", query_id="q1", quick_tags=["stop", "hard_brake"]))
        loaded = db.get("s1", "q1")
        assert loaded.quick_tags == ["stop", "hard_brake"]

    def test_schema_migration(self, tmp_path):
        """DB with old schema should get new columns via migration."""
        db = AnnotationDB(tmp_path / "migrate_test.db")
        # Save with new fields
        ann = Annotation(
            scene_id="s1", query_id="q1",
            quick_tags=["tag1"], evidence_markers=[{"t": 1}],
        )
        db.save(ann)
        loaded = db.get("s1", "q1")
        assert loaded.quick_tags == ["tag1"]
        assert loaded.evidence_markers == [{"t": 1}]


# ---------------------------------------------------------------------------
# Scene adapter tests
# ---------------------------------------------------------------------------

class TestSceneAdapter:
    def test_scene_to_json(self, sample_scene):
        d = scene_to_json(sample_scene)
        assert d["scene_id"] == "s1"
        assert d["intersection_id"] == 5
        assert isinstance(d["t_start"], str)  # ISO string
        assert len(d["tracks"]) == 1
        assert d["tracks"][0]["agent_id"] == "1"
        assert isinstance(d["tracks"][0]["x"], list)  # numpy -> list

    def test_scene_summary(self, sample_scene):
        s = scene_summary(sample_scene)
        assert s["scene_id"] == "s1"
        assert s["num_agents"] == 1
        assert s["class_counts"]["vehicle"] == 1
        assert "tracks" not in s  # summary has no track arrays


# ---------------------------------------------------------------------------
# Export tests
# ---------------------------------------------------------------------------

class TestExport:
    def test_export_labels_jsonl(self, db, tmp_path):
        db.save(Annotation(scene_id="s1", query_id="q1", relevance_label="exact", confidence=5))
        db.save(Annotation(scene_id="s2", query_id="q1", relevance_label="negative"))
        annotations = db.list_all()

        path = tmp_path / "labels.jsonl"
        export_labels_jsonl(annotations, path)

        lines = path.read_text().strip().split("\n")
        assert len(lines) == 2
        record = json.loads(lines[0])
        assert "query_id" in record
        assert "relevance_label" in record

    def test_export_gold_sets(self, db, tmp_path):
        db.save(Annotation(scene_id="s1", query_id="q1", relevance_label="exact"))
        db.save(Annotation(scene_id="s2", query_id="q1", relevance_label="exact"))
        db.save(Annotation(scene_id="s3", query_id="q1", relevance_label="negative"))
        db.save(Annotation(scene_id="s4", query_id="q2", relevance_label="partial"))
        annotations = db.list_all()

        path = tmp_path / "gold.json"
        export_gold_sets(annotations, path)

        data = json.loads(path.read_text())
        assert len(data) == 2  # two queries
        q1 = next(d for d in data if d["query_id"] == "q1")
        assert len(q1["positive_scene_ids"]) == 2
        assert len(q1["negative_scene_ids"]) == 1


# ---------------------------------------------------------------------------
# Merge to benchmark tests
# ---------------------------------------------------------------------------

class TestMergeToBenchmark:
    def test_merge_from_db(self, db, tmp_path):
        """Annotations should merge into benchmark positive_scene_ids."""
        from annotation.merge_to_benchmark import merge_from_db

        # Create annotations
        db.save(Annotation(scene_id="s1", query_id="q1", relevance_label="exact"))
        db.save(Annotation(scene_id="s2", query_id="q1", relevance_label="exact"))
        db.save(Annotation(scene_id="s3", query_id="q1", relevance_label="negative"))

        # Create a minimal benchmark
        benchmark = [
            {"query_id": "q1", "nl_query": "test", "gold_dsl": None,
             "query_category": "test", "difficulty": "easy",
             "positive_scene_ids": [], "requires_map": False,
             "requires_pairwise": False, "requires_temporal": False,
             "requires_macro": True, "notes": ""},
        ]
        bench_path = tmp_path / "bench.json"
        bench_path.write_text(json.dumps(benchmark))
        out_path = tmp_path / "bench_labeled.json"

        merge_from_db(str(db._path), str(bench_path), str(out_path))

        result = json.loads(out_path.read_text())
        assert result[0]["positive_scene_ids"] == ["s1", "s2"]
        assert result[0]["hard_negative_scene_ids"] == ["s3"]

    def test_merge_includes_partial_when_flagged(self, db, tmp_path):
        from annotation.merge_to_benchmark import merge_from_db

        db.save(Annotation(scene_id="s1", query_id="q1", relevance_label="exact"))
        db.save(Annotation(scene_id="s2", query_id="q1", relevance_label="partial"))

        benchmark = [{"query_id": "q1", "nl_query": "t", "positive_scene_ids": []}]
        bench_path = tmp_path / "bench.json"
        bench_path.write_text(json.dumps(benchmark))
        out_path = tmp_path / "out.json"

        # Without flag: only exact
        merge_from_db(str(db._path), str(bench_path), str(out_path), include_partial_as_positive=False)
        result = json.loads(out_path.read_text())
        assert result[0]["positive_scene_ids"] == ["s1"]

        # With flag: exact + partial
        merge_from_db(str(db._path), str(bench_path), str(out_path), include_partial_as_positive=True)
        result = json.loads(out_path.read_text())
        assert sorted(result[0]["positive_scene_ids"]) == ["s1", "s2"]
