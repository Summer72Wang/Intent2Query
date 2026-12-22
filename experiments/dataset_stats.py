"""Corpus statistics of Table 1 (needs the scene caches).

    python experiments/dataset_stats.py --data-dir data

Agent tracks: track instances over all scenes; trajectory-hours: the sum of the track durations. Both are reported
for the tracks as stored and after the co-located duplicate tracks are removed (the corpus every method is evaluated
on); the two differ only on LADDMS. Intents and difficulty counts come from benchmark/.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG / "src"))

from intent2query.data.corpus import CORPORA, drop_duplicate_tracks, load_raw_scenes  # noqa: E402


def stats(scenes):
    tracks = [t for s in scenes for t in s.tracks]
    return dict(scenes=len(scenes), tracks=len(tracks),
                trajectory_hours=sum(t.duration_s for t in tracks) / 3600.0,
                classes=dict(Counter(t.agent_class for t in tracks)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    a = ap.parse_args()
    out = {}
    for c in CORPORA:
        scenes = load_raw_scenes(a.data_dir, c)
        stored = stats(scenes)
        drop_duplicate_tracks(scenes)
        bench = json.load(open(PKG / "benchmark" / f"{c}.json"))
        out[c] = dict(stored=stored, evaluated=stats(scenes), intents=len(bench),
                      difficulty=dict(Counter(b["difficulty"] for b in bench)))
        e = out[c]["evaluated"]
        print(f"{c:12s} scenes {stored['scenes']:4d} | tracks {stored['tracks']:6,d} stored, {e['tracks']:6,d} evaluated | "
              f"trajectory-hours {stored['trajectory_hours']:.1f} stored, {e['trajectory_hours']:.1f} evaluated | "
              f"classes {e['classes']} | intents {len(bench)} {out[c]['difficulty']}")
    json.dump(out, open(PKG / "results" / "dataset_stats.json", "w"), indent=1)


if __name__ == "__main__":
    main()
