"""Evaluation of per-intent trials: cutoffs from the other intent fold, set and score modes, summaries."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

import common as C


def load_work(work: str, corpus: str) -> dict:
    with open(Path(work) / f"{corpus}.pkl", "rb") as f:
        d = pickle.load(f)
    idx = {s: i for i, s in enumerate(d["sids"])}
    for it in d["intents"]:
        m = np.zeros(len(d["sids"]), bool)
        m[[idx[s] for s in it["pos"] if s in idx]] = True
        it["posmask"] = m
    return d


def trial(scores, posmask, cand=None, pred=None) -> dict:
    """scores: float array over scenes (NaN = not a candidate) or None;
    cand: bool candidates (default: all, or finite scores); pred: bool predicted set (set methods)."""
    n = len(posmask)
    if cand is None:
        cand = np.ones(n, bool) if scores is None else ~np.isnan(scores)
    if scores is not None:
        scores = np.where(cand, scores, np.nan)
    return dict(scores=scores, posmask=posmask, cand=cand, pred=pred)


def _set_prf(t):
    c, y, pr = t["cand"], t["posmask"], t["pred"]
    tp = int((pr & y & c).sum())
    nret = int((pr & c).sum())
    npos = int((y & c).sum())
    p = tp / nret if nret else 0.0
    r = tp / npos if npos else 0.0
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f


def evaluate(intents: list, trials: dict, folds: dict, mode: str, thr_override=None):
    """trials: qid -> list of trial dicts (one per draw); missing/empty = not runnable.
    mode 'score': cutoff chosen on the other fold (or thr_override); mode 'set': use t['pred'].
    Returns (rows, thresholds)."""
    thrs = {}
    if mode == "score" and thr_override is None:
        for k in (0, 1):
            items = [(t["scores"], t["posmask"] & t["cand"]) for q, ts in trials.items()
                     if ts and folds[q] != k for t in ts]
            thrs[k] = C.choose_threshold(items)
    rows = []
    for it in intents:
        q = it["qid"]
        ts = trials.get(q) or []
        row = dict(qid=q, diff=it["diff"], cat=it.get("cat", ""), fold=folds.get(q), runnable=bool(ts))
        if not ts:
            row.update(p=0.0, r=0.0, f1=0.0, ndcg10=0.0, p5=0.0)
            rows.append(row)
            continue
        acc = []
        for t in ts:
            if mode == "score":
                thr = thr_override if thr_override is not None else thrs[folds[q]]
                p, r, f, _ = C.f1_at(t["scores"], t["posmask"] & t["cand"], thr)
            else:
                p, r, f = _set_prf(t)
            if t["scores"] is not None:
                nd, p5 = C.ranking_metrics(t["scores"], t["posmask"])
            else:
                nd, p5 = np.nan, np.nan
            acc.append((p, r, f, nd, p5))
        a = np.array(acc, float)
        row.update(p=a[:, 0].mean(), r=a[:, 1].mean(), f1=a[:, 2].mean(),
                   ndcg10=float(np.nanmean(a[:, 3])) if not np.all(np.isnan(a[:, 3])) else None,
                   p5=float(np.nanmean(a[:, 4])) if not np.all(np.isnan(a[:, 4])) else None)
        rows.append(row)
    return rows, thrs


def summarize(rows: list, ids=None) -> dict:
    rs = [r for r in rows if ids is None or r["qid"] in ids]
    out = dict(N=len(rs), runnable=sum(r["runnable"] for r in rs))
    for k in ("p", "r", "f1", "ndcg10", "p5"):
        v = [r[k] for r in rs if r.get(k) is not None]
        out[k] = float(np.mean(v)) if v else None
    for d in ("easy", "medium", "hard"):
        v = [r["f1"] for r in rs if r["diff"] == d]
        out[f"f1_{d}"] = float(np.mean(v)) if v else None
    return out
