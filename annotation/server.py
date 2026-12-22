"""Intent2Query Annotation Server.

Web-based scene annotation tool for building gold-standard
evaluation benchmarks. Provides APIs for scene browsing,
query-aware annotation, and progress tracking.

Usage:
    cd annotation
    PYTHONPATH=../src python server.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from fastapi import FastAPI, HTTPException, Query as QueryParam
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from intent2query.data.corpus import load_corpus
from intent2query.world.schemas import Scene

from annotation.db import AnnotationDB, Annotation
from annotation.scene_adapter import scene_to_json, scene_summary
from annotation.export import export_all

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

import os  # noqa: E402

DATA_DIR = Path(os.environ.get("I2Q_DATA_DIR", Path(__file__).parent.parent / "data"))
ZONES_PATH = DATA_DIR / "location_zones.pkl"
BENCHMARK_PATH = Path(__file__).parent.parent / "benchmark" / "laddms.json"
DB_PATH = Path(__file__).parent / "data" / "labels.db"

print("Loading scenes...")
t0 = time.time()
SCENES: list[Scene] = load_corpus(DATA_DIR, "laddms")[0]
SCENE_MAP: dict[str, Scene] = {s.scene_id: s for s in SCENES}
print(f"  Loaded {len(SCENES)} scenes in {time.time()-t0:.1f}s")

# Load zones
ZONES: dict[int, list[dict[str, Any]]] = {}
if ZONES_PATH.exists():
    import pickle
    with open(ZONES_PATH, "rb") as f:
        raw_zones = pickle.load(f)
    for k, v in raw_zones.items():
        iid = v["install_id"]
        if iid not in ZONES:
            ZONES[iid] = []
        coords = list(v["geom"].exterior.coords)
        ZONES[iid].append({
            "id": k, "zone_type": v["zone_type"],
            "coords": [[round(c[0], 2), round(c[1], 2)] for c in coords],
        })
    print(f"  Loaded zones for {len(ZONES)} intersections")

# Load benchmark queries
QUERIES: list[dict[str, Any]] = []
if BENCHMARK_PATH.exists():
    QUERIES = json.loads(BENCHMARK_PATH.read_text())
    print(f"  Loaded {len(QUERIES)} benchmark queries")

# Init DB
db = AnnotationDB(DB_PATH)
print(f"  Annotation DB: {DB_PATH}")

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(title="Intent2Query Annotation Tool")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

# Serve static files
STATIC_DIR = Path(__file__).parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# Request/Response models
# ---------------------------------------------------------------------------

class AnnotationRequest(BaseModel):
    scene_id: str
    query_id: str
    annotator_id: str = "default"
    relevance_label: str = "unsure"
    confidence: int = 3
    bound_agents: dict[str, str] = {}
    witness_time_start: Optional[float] = None
    witness_time_end: Optional[float] = None
    notes: str = ""
    quick_tags: list[str] = []
    evidence_markers: list[dict] = []
    review_status: str = "draft"


# ---------------------------------------------------------------------------
# Scene endpoints
# ---------------------------------------------------------------------------

@app.get("/api/scenes")
def list_scenes(
    offset: int = 0,
    limit: int = 50,
    intersection_id: Optional[int] = None,
    min_agents: int = 0,
    max_agents: int = 100,
    query_id: Optional[str] = None,
    unlabeled_only: bool = False,
    search: Optional[str] = None,
):
    """List scenes with filtering and pagination."""
    result = list(SCENES)

    if intersection_id is not None:
        result = [s for s in result if s.intersection_id == intersection_id]
    if min_agents > 0:
        result = [s for s in result if s.num_agents >= min_agents]
    if max_agents < 100:
        result = [s for s in result if s.num_agents <= max_agents]
    if search:
        result = [s for s in result if search.lower() in s.scene_id.lower()]

    # Filter by labeling status
    if unlabeled_only and query_id:
        labeled = db.labeled_scene_ids(query_id)
        result = [s for s in result if s.scene_id not in labeled]

    total = len(result)
    page = result[offset:offset + limit]

    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "scenes": [scene_summary(s) for s in page],
    }


@app.get("/api/scenes/{scene_id}")
def get_scene(scene_id: str):
    """Get full scene data with track arrays for visualization."""
    scene = SCENE_MAP.get(scene_id)
    if not scene:
        raise HTTPException(404, f"Scene {scene_id} not found")
    data = scene_to_json(scene)
    # Add zones if available
    if scene.intersection_id is not None:
        data["zones"] = ZONES.get(scene.intersection_id, [])
    # Add existing annotations
    data["annotations"] = [a.to_dict() for a in db.list_for_scene(scene_id)]
    return data


# ---------------------------------------------------------------------------
# Query endpoints
# ---------------------------------------------------------------------------

@app.get("/api/queries")
def list_queries():
    """List benchmark queries."""
    return {"queries": QUERIES}


@app.get("/api/queries/{query_id}/candidates")
def get_query_candidates(
    query_id: str,
    limit: int = 50,
    offset: int = 0,
    unlabeled_only: bool = False,
):
    """Get candidate scenes for a query (all scenes, sorted by scene_id)."""
    labeled = db.labeled_scene_ids(query_id)
    candidates = []
    for s in SCENES:
        is_labeled = s.scene_id in labeled
        if unlabeled_only and is_labeled:
            continue
        candidates.append({
            **scene_summary(s),
            "is_labeled": is_labeled,
        })

    total = len(candidates)
    page = candidates[offset:offset + limit]
    return {"total": total, "offset": offset, "candidates": page}


# ---------------------------------------------------------------------------
# Annotation endpoints
# ---------------------------------------------------------------------------

@app.post("/api/annotations")
def save_annotation(req: AnnotationRequest):
    """Save or update an annotation."""
    ann = Annotation(
        scene_id=req.scene_id,
        query_id=req.query_id,
        annotator_id=req.annotator_id,
        relevance_label=req.relevance_label,
        confidence=req.confidence,
        bound_agents=req.bound_agents,
        witness_time_start=req.witness_time_start,
        witness_time_end=req.witness_time_end,
        notes=req.notes,
        quick_tags=req.quick_tags,
        evidence_markers=req.evidence_markers,
        review_status=req.review_status,
    )
    saved = db.save(ann)
    return {"status": "saved", "annotation": saved.to_dict()}


@app.get("/api/annotations")
def get_annotation(
    scene_id: str,
    query_id: str,
    annotator_id: str = "default",
):
    """Get an existing annotation."""
    ann = db.get(scene_id, query_id, annotator_id)
    if ann:
        return {"annotation": ann.to_dict()}
    return {"annotation": None}


@app.get("/api/annotations/query/{query_id}")
def list_query_annotations(query_id: str):
    """List all annotations for a query."""
    anns = db.list_for_query(query_id)
    return {"annotations": [a.to_dict() for a in anns]}


@app.delete("/api/annotations")
def delete_annotation(
    scene_id: str,
    query_id: str,
    annotator_id: str = "default",
):
    deleted = db.delete(scene_id, query_id, annotator_id)
    return {"deleted": deleted}


# ---------------------------------------------------------------------------
# Progress and export
# ---------------------------------------------------------------------------

@app.get("/api/progress")
def get_progress():
    """Get annotation progress summary."""
    progress = db.progress()
    progress["total_scenes"] = len(SCENES)
    progress["total_queries"] = len(QUERIES)
    return progress


@app.post("/api/export")
def run_export():
    """Export annotations to evaluation-ready files."""
    export_dir = Path(__file__).parent / "data" / "exports"
    export_all(db, export_dir)
    return {"status": "exported", "path": str(export_dir)}


# ---------------------------------------------------------------------------
# Frontend
# ---------------------------------------------------------------------------

@app.get("/")
def serve_frontend():
    """Serve the annotation frontend."""
    html_path = STATIC_DIR / "index.html"
    if html_path.exists():
        return FileResponse(html_path)
    return HTMLResponse("<h1>Annotation Tool</h1><p>Static files not found. Run from annotation/ directory.</p>")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
