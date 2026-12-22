"""Run the NL2LTL-Rule baseline on every intent and scene of a corpus.

    python experiments/baselines/run_nl2ltl.py --data-dir data --out results/baselines/rows

Output: <out>/nl2ltl__<corpus>.json, per intent the LTL formula, the retrieved scene ids and P, R, F1.
It returns an unranked set; make_tables.py scores its ranking as the expected value when the
retrieved scenes come first in random order.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import common as C
import nl2ltl as N


def run(corpus: str, data_dir: str):
    scenes, bench, _ = C.load_corpus(corpus, data_dir)
    rows = []
    for b in bench:
        pos = set(b["positive_scene_ids"]) & {s.scene_id for s in scenes}
        ltl = N.rule_based_nl_to_ltl(b["nl_query"])
        formula = N.parse_ltl_formula(ltl)
        matched = []
        for s in scenes:
            try:
                if N.eval_ltl(formula, s):
                    matched.append(s.scene_id)
            except Exception:  # a proposition that cannot be evaluated on a scene does not hold
                pass
        p, r, f = C.prf(set(matched), pos)
        rows.append(dict(qid=b["query_id"], diff=b["difficulty"], runnable=True, ltl=ltl, p=p, r=r, f1=f,
                         n_pos=len(pos), retrieved=matched))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpora", nargs="*", default=list(C.CORPORA))
    a = ap.parse_args()
    for corpus in a.corpora:
        rows = run(corpus, a.data_dir)
        C.save_json(dict(method="nl2ltl", corpus=corpus, rows=rows), Path(a.out) / f"nl2ltl__{corpus}.json")
        f1 = sum(r["f1"] for r in rows) / len(rows)
        print(f"nl2ltl {corpus:12s} {len(rows)} intents, F1 {f1:.3f}", flush=True)


if __name__ == "__main__":
    main()
