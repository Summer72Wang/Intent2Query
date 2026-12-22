"""RefAV-style baseline: per-intent rows from the executions.

Each intent's final program is the initial one unless it raised, in which case it is the repaired one; scenes on which
the final program still raises retrieve nothing.

    python experiments/baselines/refav_score.py --refav results/baselines/refav --out results/baselines/rows
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refav", required=True, help="directory with exec_{initial,repair}_<corpus>.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for corpus in C.CORPORA:
        ini = json.load(open(Path(a.refav) / f"exec_initial_{corpus}.json"))
        rep = json.load(open(Path(a.refav) / f"exec_repair_{corpus}.json"))
        rows = []
        for b in C.load_bench(corpus):
            q = b["query_id"]
            e = rep.get(q, ini[q]) if ini[q]["exception"] else ini[q]
            pos = set(b["positive_scene_ids"])
            p, r, f = C.prf(set(e["retrieved"]), pos)
            rows.append(dict(qid=q, diff=b["difficulty"], runnable=True, repaired=bool(ini[q]["exception"]) and q in rep,
                             raises=bool(e["exception"]), p=p, r=r, f1=f, n_pos=len(pos), retrieved=e["retrieved"]))
        C.save_json(dict(method="refav", corpus=corpus, rows=rows), Path(a.out) / f"refav__{corpus}.json")
        print(f"refav {corpus:12s} {len(rows)} intents, F1 {sum(r['f1'] for r in rows) / len(rows):.3f}, "
              f"final program raises on {sum(r['raises'] for r in rows)}", flush=True)


if __name__ == "__main__":
    main()
