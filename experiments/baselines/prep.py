"""Precompute the baselines' scene representations for all corpora.

Per corpus, <work>/<corpus>.pkl holds the scene ids, the 26 scene features, the 12 STL signals, the
compact caption (cap1, Embedding Retrieval) and the full caption (cap2, every other text baseline),
and the intents with their labels. The compact caption is built from the stored tracks, as in the
original Embedding Retrieval baseline; every other representation is built after the heading
convention and duplicate removal of intent2query.data.corpus. <work>/folds.json is a copy of
benchmark/folds.json.

    python experiments/baselines/prep.py --data-dir data --work work
"""
from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import numpy as np

import common as C


def caption_v1_with_zones(scene, zones_v1: dict) -> str:
    """Compact caption (compact_caption.caption_scene) with an equivalent, vectorized zone section, so the
    940 LADDMS captions build in seconds."""
    import shapely
    from compact_caption import caption_scene, _classify_agent
    base = caption_scene(scene, zones=None)
    zl = zones_v1.get(scene.intersection_id, []) if zones_v1 else []
    if not zl:
        return base
    extra = []
    for t in scene.tracks[:12]:
        xs = np.asarray(t.utm_x if t.utm_x is not None else t.x, float)
        ys = np.asarray(t.utm_y if t.utm_y is not None else t.y, float)
        for ztype, poly in zl:
            inside = shapely.contains_xy(poly, xs, ys)
            if not inside.any():
                continue
            tr = np.diff(inside.astype(int))
            entries = np.where(tr == 1)[0]
            exits = np.where(tr == -1)[0]
            cls = _classify_agent(t)
            if len(entries) > 0:
                extra.append(f"{cls} #{t.agent_id} enters {ztype} at t={(entries[0] + 1) * 0.1:.1f}s")
            elif inside[0]:
                extra.append(f"{cls} #{t.agent_id} starts inside {ztype}")
            if len(exits) > 0:
                extra.append(f"{cls} #{t.agent_id} exits {ztype} at t={(exits[-1] + 1) * 0.1:.1f}s")
    return base + ("\n" + "\n".join(extra) if extra else "")


def load_zones_v1(path: Path) -> dict:
    from shapely.geometry import Polygon
    with open(path, "rb") as f:
        raw = pickle.load(f)
    z: dict = {}
    for v in raw.values():
        z.setdefault(v["install_id"], []).append((v["zone_type"], Polygon(v["geom"].exterior.coords)))
    return z


def main():
    import shutil
    from intent2query.data.corpus import drop_duplicate_tracks, load_raw_scenes, to_schema_heading
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--corpora", default=",".join(C.CORPORA),
                    help="comma-separated subset of laddms,ngsim,interaction (default: all three)")
    a = ap.parse_args()
    corpora = [c.strip() for c in a.corpora.split(",") if c.strip()]
    assert set(corpora) <= set(C.CORPORA), corpora
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    for corpus in corpora:
        t0 = time.time()
        scenes, bench = load_raw_scenes(a.data_dir, corpus), C.load_bench(corpus)
        zpath = Path(a.data_dir) / "location_zones.pkl"
        z1 = load_zones_v1(zpath) if corpus == "laddms" else {}
        cap1 = [caption_v1_with_zones(s, z1) for s in scenes]
        print(f"{corpus}: heading convention on {to_schema_heading(scenes, corpus)} tracks, "
              f"{drop_duplicate_tracks(scenes)} duplicate tracks dropped", flush=True)
        zones = C.load_zones(zpath) if corpus == "laddms" else {}
        infos = C.precompute_corpus(scenes, zones)
        feats = np.stack([C.scene_features(si) for si in infos])
        stl = [C.stl_signals(si) for si in infos]
        cap2 = [C.caption_v2(si) for si in infos]
        sids = [s.scene_id for s in scenes]
        intents = [dict(qid=b["query_id"], nl=b["nl_query"], diff=b["difficulty"],
                        cat=b.get("query_category", ""), pos=sorted(b.get("positive_scene_ids", [])))
                   for b in bench]
        with open(work / f"{corpus}.pkl", "wb") as f:
            pickle.dump(dict(sids=sids, feats=feats, stl=stl, cap1=cap1, cap2=cap2, intents=intents,
                             n_pairs=[len(si.pairs) for si in infos]), f)
        print(f"{corpus}: {len(scenes)} scenes, {len(intents)} intents, "
              f"{time.time() - t0:.0f}s", flush=True)
    shutil.copy(C.PKG / "benchmark" / "folds.json", work / "folds.json")


if __name__ == "__main__":
    main()
