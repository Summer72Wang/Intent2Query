"""Build the reference relevance labels (positive_scene_ids) of the benchmark.

Each intent has a rule-based filter in gt_specs.py (built from gt_predicates.py) that reads the raw
track signals and zone polygons directly, not the DSL executor, so retrieval evaluation does not
test the executor against itself. Scenes are loaded with the same conventions as everywhere else
(intent2query.data.corpus: one heading convention, co-located duplicate tracks removed).

    python experiments/labels_build.py --data-dir data --corpus laddms --check
        recompute the labels and compare them with benchmark/laddms.json
    python experiments/labels_build.py --data-dir data --corpus laddms --out labels/
        write labels/laddms.json (the benchmark file with recomputed positive_scene_ids)
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

G: dict = {}


def _label(qid: str):
    from gt_specs import GT_SPECS
    filt = GT_SPECS[qid]["filter"]
    pos = []
    for s in G["scenes"]:
        try:
            if filt(s, G["zones"]):
                pos.append(s.scene_id)
        except Exception:  # a filter that cannot evaluate a scene does not match it
            pass
    return qid, pos


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--corpus", required=True, choices=["laddms", "ngsim", "interaction"])
    ap.add_argument("--out", help="directory for the relabeled benchmark file")
    ap.add_argument("--check", action="store_true", help="compare with benchmark/<corpus>.json")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    from intent2query.data.corpus import load_corpus
    bench = json.load(open(PKG / "benchmark" / f"{a.corpus}.json"))
    scenes, zones = load_corpus(a.data_dir, a.corpus, verbose=True)
    G.update(scenes=scenes, zones=zones)
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers) as pool:
        new = dict(pool.map(_label, [b["query_id"] for b in bench]))
    print(f"labeled {len(bench)} intents in {(time.time() - t0) / 60:.1f} min", flush=True)
    if a.check:
        diff = {b["query_id"]: (len(b["positive_scene_ids"]), len(new[b["query_id"]])) for b in bench
                if set(b["positive_scene_ids"]) != set(new[b["query_id"]])}
        print(f"{len(bench) - len(diff)} of {len(bench)} intents match benchmark/{a.corpus}.json"
              + ("" if not diff else f"; differing (shipped, recomputed): {diff}"))
    if a.out:
        rows = [dict(b, positive_scene_ids=new[b["query_id"]]) for b in bench]
        Path(a.out).mkdir(parents=True, exist_ok=True)
        json.dump(rows, open(Path(a.out) / f"{a.corpus}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
