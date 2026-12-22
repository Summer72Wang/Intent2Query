"""Build the scene caches of the three corpora from the raw trajectory data (see the README for the data sources).

    # LADDMS (LiDAR trajectory JSON files): gap-aware segmentation, scenes with >= 2 moving agents
    python experiments/build_scenes.py --corpus laddms --raw data/raw_json/*.json --out data/scenes_cache.pkl

    # NGSIM (trajectory CSV) and INTERACTION (a recording directory): 12 s windows, 6 s stride
    python experiments/build_scenes.py --corpus ngsim --raw data/external/ngsim --out data/cross_dataset_benchmarks/ngsim_scenes.pkl
    python experiments/build_scenes.py --corpus interaction --raw data/external/interaction \
        --out data/cross_dataset_benchmarks/interaction_scenes.pkl

The caches store the tracks as read from the data; intent2query.data.corpus applies the heading convention and
removes co-located duplicate tracks when a corpus is loaded. results/scene_ids.json lists the scene ids of the
evaluated corpora (LADDMS 940, NGSIM 174, INTERACTION 51).
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG / "src"))

from intent2query.world.builder import build_scenes  # noqa: E402
from intent2query.world.cache import save_scenes_pickle  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, choices=["laddms", "ngsim", "interaction"])
    ap.add_argument("--raw", required=True, nargs="+", help="LADDMS: JSON file(s); NGSIM/INTERACTION: data directory")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.corpus == "laddms":
        from intent2query.data.loaders import load_lidar_json
        records = [r for path in a.raw for r in load_lidar_json(path)]
        scenes = build_scenes(records, segmentation="gap_aware", min_dynamic_agents=2)
        save_scenes_pickle(scenes, a.out)
    else:
        if a.corpus == "ngsim":
            from intent2query.data.adapters.ngsim import load_ngsim_dataset as load
        else:
            from intent2query.data.adapters.interaction import load_interaction_dataset as load
        records = load(a.raw[0])
        scenes = build_scenes(records, segmentation="fixed_window", window_s=12.0, stride_s=6.0,
                              min_dynamic_agents=2, source=a.corpus)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "wb") as f:
            pickle.dump(scenes, f)
    print(f"{a.corpus}: {len(records)} trajectory records -> {len(scenes)} scenes -> {a.out}")


if __name__ == "__main__":
    main()
