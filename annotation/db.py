"""Annotation database: SQLite storage for scene-query labels.

Stores annotations separately from the scene cache. Supports
multiple annotators, revision history via updated_at, quick tags,
evidence markers, and incremental saves.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Optional


@dataclass
class Annotation:
    """One (scene_id, query_id) annotation record."""

    annotation_id: str = ""
    scene_id: str = ""
    query_id: str = ""
    annotator_id: str = "default"
    relevance_label: str = "unsure"  # exact, partial, negative, unsure
    confidence: int = 3  # 1-5
    bound_agents: dict[str, str] = field(default_factory=dict)
    witness_time_start: Optional[float] = None
    witness_time_end: Optional[float] = None
    notes: str = ""
    quick_tags: list[str] = field(default_factory=list)
    evidence_markers: list[dict[str, Any]] = field(default_factory=list)
    source_split: str = ""  # train, dev, test
    review_status: str = "draft"  # draft, reviewed, finalized
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


RELEVANCE_LABELS = ("exact", "partial", "negative", "unsure")
REVIEW_STATUSES = ("draft", "reviewed", "finalized")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS annotations (
    annotation_id TEXT PRIMARY KEY,
    scene_id TEXT NOT NULL,
    query_id TEXT NOT NULL,
    annotator_id TEXT NOT NULL DEFAULT 'default',
    relevance_label TEXT NOT NULL DEFAULT 'unsure',
    confidence INTEGER NOT NULL DEFAULT 3,
    bound_agents TEXT NOT NULL DEFAULT '{}',
    witness_time_start REAL,
    witness_time_end REAL,
    notes TEXT NOT NULL DEFAULT '',
    quick_tags TEXT NOT NULL DEFAULT '[]',
    evidence_markers TEXT NOT NULL DEFAULT '[]',
    source_split TEXT NOT NULL DEFAULT '',
    review_status TEXT NOT NULL DEFAULT 'draft',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(scene_id, query_id, annotator_id)
);

CREATE INDEX IF NOT EXISTS idx_scene ON annotations(scene_id);
CREATE INDEX IF NOT EXISTS idx_query ON annotations(query_id);
CREATE INDEX IF NOT EXISTS idx_annotator ON annotations(annotator_id);
CREATE INDEX IF NOT EXISTS idx_label ON annotations(relevance_label);
"""

_MIGRATION = """
-- Add columns if they don't exist (safe for existing DBs)
ALTER TABLE annotations ADD COLUMN quick_tags TEXT NOT NULL DEFAULT '[]';
ALTER TABLE annotations ADD COLUMN evidence_markers TEXT NOT NULL DEFAULT '[]';
"""


class AnnotationDB:
    """SQLite-backed annotation store."""

    def __init__(self, db_path: str | Path = "annotations/labels.db") -> None:
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        """Add new columns to existing DBs without breaking them."""
        existing = {
            row[1] for row in
            self._conn.execute("PRAGMA table_info(annotations)").fetchall()
        }
        if "quick_tags" not in existing:
            try:
                self._conn.execute(
                    "ALTER TABLE annotations ADD COLUMN quick_tags TEXT NOT NULL DEFAULT '[]'"
                )
            except sqlite3.OperationalError:
                pass
        if "evidence_markers" not in existing:
            try:
                self._conn.execute(
                    "ALTER TABLE annotations ADD COLUMN evidence_markers TEXT NOT NULL DEFAULT '[]'"
                )
            except sqlite3.OperationalError:
                pass
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def save(self, ann: Annotation) -> Annotation:
        """Insert or update an annotation."""
        now = datetime.now(timezone.utc).isoformat()
        if not ann.annotation_id:
            ann.annotation_id = str(uuid.uuid4())[:8]
        if not ann.created_at:
            ann.created_at = now
        ann.updated_at = now

        self._conn.execute(
            """INSERT INTO annotations
               (annotation_id, scene_id, query_id, annotator_id,
                relevance_label, confidence, bound_agents,
                witness_time_start, witness_time_end, notes,
                quick_tags, evidence_markers,
                source_split, review_status, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(scene_id, query_id, annotator_id) DO UPDATE SET
                 relevance_label=excluded.relevance_label,
                 confidence=excluded.confidence,
                 bound_agents=excluded.bound_agents,
                 witness_time_start=excluded.witness_time_start,
                 witness_time_end=excluded.witness_time_end,
                 notes=excluded.notes,
                 quick_tags=excluded.quick_tags,
                 evidence_markers=excluded.evidence_markers,
                 review_status=excluded.review_status,
                 updated_at=excluded.updated_at
            """,
            (ann.annotation_id, ann.scene_id, ann.query_id, ann.annotator_id,
             ann.relevance_label, ann.confidence,
             json.dumps(ann.bound_agents),
             ann.witness_time_start, ann.witness_time_end, ann.notes,
             json.dumps(ann.quick_tags), json.dumps(ann.evidence_markers),
             ann.source_split, ann.review_status, ann.created_at, ann.updated_at),
        )
        self._conn.commit()
        return ann

    def get(self, scene_id: str, query_id: str, annotator_id: str = "default") -> Optional[Annotation]:
        row = self._conn.execute(
            "SELECT * FROM annotations WHERE scene_id=? AND query_id=? AND annotator_id=?",
            (scene_id, query_id, annotator_id),
        ).fetchone()
        return self._row_to_annotation(row) if row else None

    def list_for_query(self, query_id: str) -> list[Annotation]:
        rows = self._conn.execute(
            "SELECT * FROM annotations WHERE query_id=? ORDER BY scene_id", (query_id,),
        ).fetchall()
        return [self._row_to_annotation(r) for r in rows]

    def list_for_scene(self, scene_id: str) -> list[Annotation]:
        rows = self._conn.execute(
            "SELECT * FROM annotations WHERE scene_id=? ORDER BY query_id", (scene_id,),
        ).fetchall()
        return [self._row_to_annotation(r) for r in rows]

    def list_all(self) -> list[Annotation]:
        rows = self._conn.execute(
            "SELECT * FROM annotations ORDER BY updated_at DESC"
        ).fetchall()
        return [self._row_to_annotation(r) for r in rows]

    def progress(self) -> dict[str, Any]:
        total = self._conn.execute("SELECT COUNT(*) FROM annotations").fetchone()[0]
        by_label: dict[str, int] = {}
        for row in self._conn.execute(
            "SELECT relevance_label, COUNT(*) FROM annotations GROUP BY relevance_label"
        ).fetchall():
            by_label[row[0]] = row[1]
        by_query: dict[str, int] = {}
        for row in self._conn.execute(
            "SELECT query_id, COUNT(*) FROM annotations GROUP BY query_id"
        ).fetchall():
            by_query[row[0]] = row[1]
        return {"total_annotations": total, "by_label": by_label, "by_query": by_query}

    def labeled_scene_ids(self, query_id: str) -> set[str]:
        rows = self._conn.execute(
            "SELECT scene_id FROM annotations WHERE query_id=?", (query_id,),
        ).fetchall()
        return {r[0] for r in rows}

    def delete(self, scene_id: str, query_id: str, annotator_id: str = "default") -> bool:
        cur = self._conn.execute(
            "DELETE FROM annotations WHERE scene_id=? AND query_id=? AND annotator_id=?",
            (scene_id, query_id, annotator_id),
        )
        self._conn.commit()
        return cur.rowcount > 0

    @staticmethod
    def _row_to_annotation(row: sqlite3.Row) -> Annotation:
        # Handle both old rows (without new columns) and new rows
        keys = row.keys()
        return Annotation(
            annotation_id=row["annotation_id"],
            scene_id=row["scene_id"],
            query_id=row["query_id"],
            annotator_id=row["annotator_id"],
            relevance_label=row["relevance_label"],
            confidence=row["confidence"],
            bound_agents=json.loads(row["bound_agents"]),
            witness_time_start=row["witness_time_start"],
            witness_time_end=row["witness_time_end"],
            notes=row["notes"],
            quick_tags=json.loads(row["quick_tags"]) if "quick_tags" in keys else [],
            evidence_markers=json.loads(row["evidence_markers"]) if "evidence_markers" in keys else [],
            source_split=row["source_split"],
            review_status=row["review_status"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
