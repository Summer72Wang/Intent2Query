"""Collect an i2q_run.py output directory (<run>/<corpus>/<query_id>.npz) into one file per corpus.

    python experiments/pack_results.py runs/rule results/intent2query/rule

writes results/intent2query/rule/<corpus>.npz with
  query_ids  (n_intents,)            in benchmark order
  scene_ids  (n_scenes,)
  score      (n_intents, n_scenes)   robustness (> 0: retrieved; -inf: no valid binding or no program)
  secs       (n_intents, n_scenes)   wall-clock seconds per scene
  btimeout   (n_intents, n_scenes)   the 5 s per-scene binding budget was reached
  parse_ok   (n_intents,)            the front end produced a valid program
  dsl        (n_intents,)            the executed program (JSON)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parent.parent


def pack(run_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for cdir in sorted(p for p in run_dir.iterdir() if p.is_dir()):
        corpus = cdir.name
        bench = json.load(open(PKG / "benchmark" / f"{corpus}.json"))
        qids = [b["query_id"] for b in bench]
        missing = [q for q in qids if not (cdir / f"{q}.npz").exists()]
        if missing:
            print(f"{run_dir.name}/{corpus}: {len(missing)} intents missing, skipped")
            continue
        sids = json.load(open(cdir / "_scene_ids.json"))
        Z = [np.load(cdir / f"{q}.npz") for q in qids]
        np.savez_compressed(out_dir / f"{corpus}.npz", query_ids=np.array(qids), scene_ids=np.array(sids),
                            score=np.stack([z["score"] for z in Z]), secs=np.stack([z["secs"] for z in Z]),
                            btimeout=np.stack([z["btimeout"] for z in Z]),
                            parse_ok=np.array([bool(z["parse_ok"]) for z in Z]),
                            dsl=np.array([str(z["dsl"]) for z in Z]))
        print(f"{run_dir.name}/{corpus}: {len(qids)} intents x {len(sids)} scenes")


def load(path: str | Path) -> dict:
    """Read a packed file: {query_id: {'score', 'secs', 'btimeout', 'parse_ok', 'dsl'}} plus 'scene_ids'."""
    z = np.load(path)
    out = {q: dict(score=z["score"][i], secs=z["secs"][i], btimeout=z["btimeout"][i],
                   parse_ok=bool(z["parse_ok"][i]), dsl=str(z["dsl"][i])) for i, q in enumerate(z["query_ids"])}
    out["scene_ids"] = [str(s) for s in z["scene_ids"]]
    return out


if __name__ == "__main__":
    pack(Path(sys.argv[1]), Path(sys.argv[2]))
