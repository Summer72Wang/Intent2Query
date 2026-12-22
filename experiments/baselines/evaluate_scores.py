"""Per-intent metrics of the score-based baselines from their (intent x scene) score matrices.

Needs only the benchmark labels, the scene ids and the score matrices, so the shipped matrices
(results/baselines/scores) can be re-evaluated without the trajectory data or a GPU.

  embedders and rerankers   <scores>/<model>__<corpus>.npy; retrieve the scenes whose score is at least
                            a cutoff chosen on the other intent fold (highest mean F1 over 50 percentiles)
  LLM judges                <scores>/judge_<tag>__<corpus>.npz; retrieve the scenes with p_yes > 0.5,
                            rank by p_yes; LADDMS: the 100-intent subset for the Qwen judges and the 30
                            expert-written intents Q01-Q30 for Claude Opus 5.5 (other intents are not runnable)
  fine-tuned bge-large      <scores>/ft_bge_large/<run>__<corpus>.npy; in-domain: the model trained on the
                            other fold, cutoff chosen on its training intents; transfer: trained on all
                            LADDMS intents, LADDMS cutoff, applied to NGSIM and INTERACTION

    python experiments/baselines/evaluate_scores.py --scores results/baselines/scores --out results/baselines/rows

Output: <out>/<method>__<corpus>.json, per intent P, R, F1, nDCG@10, P@5, P@10, R@10.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import common as C
import evalkit as E
from run_classic import rank_at

BI_ENCODERS = ("minilm_v1cap", "minilm", "bge_large", "e5_large", "bge_m3", "qwen3_emb")
CROSS_ENCODERS = ("ms_marco", "bge_reranker")
JUDGES = ("qwen7b", "qwen14b", "opus55_expert30")   # opus55_expert30: Claude Opus 5.5 on Q01-Q30 (run_judge_api.py)


def load_intents(corpus: str, scene_ids: list) -> dict:
    """The fields of a prep.py work file that evaluation needs: scene ids and intents with labels."""
    idx = {s: i for i, s in enumerate(scene_ids)}
    intents = []
    for b in C.load_bench(corpus):
        m = np.zeros(len(scene_ids), bool)
        m[[idx[s] for s in b["positive_scene_ids"] if s in idx]] = True
        intents.append(dict(qid=b["query_id"], nl=b["nl_query"], diff=b["difficulty"],
                            cat=b.get("query_category", ""), posmask=m))
    return dict(sids=scene_ids, intents=intents)


def with_rank10(rows, score_of):
    for r in rows:
        s = score_of(r["qid"]) if r["runnable"] else None
        r["p10"], r["r10"] = rank_at(*s) if s is not None else (0.0, 0.0)
    return rows


def save(out, method, corpus, rows, **extra):
    C.save_json(dict(method=method, corpus=corpus, rows=rows, **extra), out / f"{method}__{corpus}.json")
    s = E.summarize(rows)
    print(f"{method:22s} {corpus:12s} runnable {s['runnable']:3d}/{s['N']:3d}  P={s['p']:.3f} R={s['r']:.3f} "
          f"F1={s['f1']:.3f} nDCG@10={s['ndcg10'] or 0:.3f}", flush=True)


def eval_matrix(d, S, folds):
    tr = {it["qid"]: [E.trial(S[i].astype(float), it["posmask"])] for i, it in enumerate(d["intents"])
          if np.isfinite(S[i]).all()}
    rows, thrs = E.evaluate(d["intents"], tr, folds, "score")
    pos = {it["qid"]: i for i, it in enumerate(d["intents"])}
    return with_rank10(rows, lambda q: (S[pos[q]].astype(float), d["intents"][pos[q]]["posmask"])), thrs


def eval_judge(d, PY, folds):
    tr = {it["qid"]: [E.trial(PY[i].astype(float), it["posmask"], pred=PY[i] > 0.5)]
          for i, it in enumerate(d["intents"]) if np.isfinite(PY[i]).all()}
    rows, _ = E.evaluate(d["intents"], tr, folds, "set")
    pos = {it["qid"]: i for i, it in enumerate(d["intents"])}
    return with_rank10(rows, lambda q: (PY[pos[q]].astype(float), d["intents"][pos[q]]["posmask"]))


def eval_finetuned(D, ft, folds, out):
    def items(S, d, idx):
        return [(S[i], d["intents"][i]["posmask"]) for i in idx]

    def rows_for(d, S_by_fold, thr_by_fold):
        rows = []
        for i, it in enumerate(d["intents"]):
            k = folds[it["qid"]]
            S = S_by_fold[k] if isinstance(S_by_fold, dict) else S_by_fold
            thr = thr_by_fold[k] if isinstance(thr_by_fold, dict) else thr_by_fold
            p, r, f, _ = C.f1_at(S[i], it["posmask"], thr)
            nd, p5 = C.ranking_metrics(S[i], it["posmask"])
            p10, r10 = rank_at(S[i].astype(float), it["posmask"])
            rows.append(dict(qid=it["qid"], diff=it["diff"], cat=it.get("cat", ""), fold=k, runnable=True,
                             p=p, r=r, f1=f, ndcg10=nd, p5=p5, p10=p10, r10=r10))
        return rows

    have = lambda n: (ft / f"{n}.npy").exists()
    lad = D["laddms"]
    if have("lad_f0__laddms") and have("lad_f1__laddms"):
        S = {k: np.load(ft / f"lad_f{k}__laddms.npy") for k in (0, 1)}
        thr = {k: C.choose_threshold(items(S[k], lad, [i for i, it in enumerate(lad["intents"])
                                                         if folds[it["qid"]] != k])) for k in (0, 1)}
        save(out, "ft_bge_large", "laddms", rows_for(lad, S, thr))
    if have("lad_all__laddms"):
        S = np.load(ft / "lad_all__laddms.npy")
        thr = C.choose_threshold(items(S, lad, range(len(lad["intents"]))))
        for c in ("ngsim", "interaction"):
            save(out, "ft_bge_large_transfer", c, rows_for(D[c], np.load(ft / f"lad_all__{c}.npy"), thr))
    for c in ("ngsim", "interaction"):
        if have(f"{c}_f0__{c}") and have(f"{c}_f1__{c}"):
            d = D[c]
            S = {k: np.load(ft / f"{c}_f{k}__{c}.npy") for k in (0, 1)}
            thr = {k: C.choose_threshold(items(S[k], d, [i for i, it in enumerate(d["intents"])
                                                         if folds[it["qid"]] != k])) for k in (0, 1)}
            save(out, "ft_bge_large", c, rows_for(d, S, thr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True, help="directory with the score matrices")
    ap.add_argument("--scene-ids", default=str(C.PKG / "results" / "scene_ids.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sc, out = Path(a.scores), Path(a.out)
    sids = json.load(open(a.scene_ids))
    folds = C.folds()
    D = {c: load_intents(c, sids[c]) for c in C.CORPORA}
    for c, d in D.items():
        for name in BI_ENCODERS + CROSS_ENCODERS:
            p = sc / f"{name}__{c}.npy"
            if p.exists():
                rows, thrs = eval_matrix(d, np.load(p), folds)
                save(out, name, c, rows, thresholds=thrs)
        for tag in JUDGES:
            p = sc / f"judge_{tag}__{c}.npz"
            if p.exists():
                save(out, f"judge_{tag}", c, eval_judge(d, np.load(p)["p_yes"], folds))
    eval_finetuned(D, sc / "ft_bge_large", folds, out)


if __name__ == "__main__":
    main()
