"""Few-Shot (k = 1, 3, 10) and query by example (QBE-DT, QBE-SVM, QBE-STL; k = 10), in-domain.

Few-Shot ranks scenes by cosine similarity of their 26 z-scored features to the mean of k relevant
example scenes, and retrieves the scenes above a cutoff chosen on the other intent fold. QBE trains
a classifier on 10 relevant and 10 non-relevant scenes (decision tree, depth 5; RBF SVM, C = 1; or
the best STL template of Table 15) and retrieves the scenes it classifies as relevant. Each intent
uses exactly the stated number of examples: Few-Shot needs k + 1 relevant scenes, QBE 11 relevant
and 10 non-relevant ones; an intent without them cannot be run and counts as 0. Examples are drawn
five times (seeds 42-46), excluded from scoring, and the results are averaged over the draws.

    python experiments/baselines/run_classic.py --work work --out results/baselines

Output: <out>/<method>__<corpus>.json, per intent P, R, F1, nDCG@10, P@5, P@10, R@10.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import common as C
import evalkit as E

DRAWS = 5
K_QBE = 10
FEWSHOT_K = (1, 3, 10)
QBE = ("qbe_dt", "qbe_svm", "qbe_stl")


def zscore(X):
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-9] = 1.0
    return (X - mu) / sd


def cosine(Z, c):
    n = np.linalg.norm(Z, axis=1) * max(np.linalg.norm(c), 1e-9)
    return (Z @ c) / np.maximum(n, 1e-9)


def fewshot_trials(d, k):
    Z = zscore(d["feats"])
    out = {}
    for it in d["intents"]:
        P = sorted(np.where(it["posmask"])[0].tolist())
        if len(P) < k + 1:
            continue
        ts = []
        for dr in range(DRAWS):
            ex = random.Random(42 + dr).sample(P, k)
            cand = np.ones(len(Z), bool)
            cand[ex] = False
            ts.append(E.trial(cosine(Z, Z[ex].mean(0)), it["posmask"], cand))
        out[it["qid"]] = ts
    return out


def _fit_predict(method, Xtr, ytr, Xte, seed):
    if len(set(ytr)) < 2:  # only positives available: everything is predicted positive
        return np.ones(len(Xte), bool), np.ones(len(Xte))
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xte)
    if method == "qbe_dt":
        clf = DecisionTreeClassifier(max_depth=5, random_state=seed).fit(A, ytr)
        return clf.predict(B) == 1, clf.predict_proba(B)[:, list(clf.classes_).index(1)]
    clf = SVC(kernel="rbf", gamma="scale", C=1.0).fit(A, ytr)
    return clf.predict(B) == 1, clf.decision_function(B)


def _stl_fit_predict(sig_tr, ytr, sig_te):
    from stl_templates import _mine_best_template
    pos = [s for s, y in zip(sig_tr, ytr) if y == 1]
    neg = [s for s, y in zip(sig_tr, ytr) if y == 0]
    if not neg:
        return np.ones(len(sig_te), bool), np.ones(len(sig_te))
    _, _, key, direction, theta, _ = _mine_best_template(pos, neg)
    v = np.array([s[key] for s in sig_te], float)
    if direction == "lt":
        return v < theta, theta - v
    return v > theta, v - theta


def qbe_trials(d, method, K=K_QBE):
    Z, S = zscore(d["feats"]), d["stl"]
    out = {}
    for it in d["intents"]:
        P = sorted(np.where(it["posmask"])[0].tolist())
        N = sorted(np.where(~it["posmask"])[0].tolist())
        if len(P) < K + 1 or len(N) < K:
            continue
        ts = []
        for dr in range(DRAWS):
            rng = random.Random(42 + dr)
            pos, neg = rng.sample(P, K), rng.sample(N, K)
            ytr, tr_idx = [1] * K + [0] * K, pos + neg
            cand = np.ones(len(Z), bool)
            cand[tr_idx] = False
            if method == "qbe_stl":
                pred, score = _stl_fit_predict([S[i] for i in tr_idx], ytr, S)
            else:
                pred, score = _fit_predict(method, Z[tr_idx], ytr, Z, 42 + dr)
            ts.append(E.trial(np.asarray(score, float), it["posmask"], cand, np.asarray(pred, bool)))
        out[it["qid"]] = ts
    return out


def rank_at(scores, posmask, k=10):
    """P@k, R@k (NaN scores excluded; stable sort)."""
    ok = ~np.isnan(scores)
    s, y = scores[ok], posmask[ok]
    if s.size == 0 or y.sum() == 0:
        return 0.0, 0.0
    order = np.argsort(-s, kind="stable")
    yk = y[order][:k]
    return (float(yk.mean()) if s.size >= k else float(y[order].mean())), float(yk.sum() / y.sum())


def add_rank10(rows, trials):
    for r in rows:
        ts = trials.get(r["qid"]) or []
        v = np.array([rank_at(t["scores"], t["posmask"]) for t in ts]).mean(0) if ts else (0.0, 0.0)
        r["p10"], r["r10"] = float(v[0]), float(v[1])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    folds = json.load(open(Path(a.work) / "folds.json"))
    out = Path(a.out)
    for corpus in C.CORPORA:
        d = E.load_work(a.work, corpus)
        runs = ([(f"fewshot_k{k}", fewshot_trials(d, k), "score") for k in FEWSHOT_K]
                + [(m, qbe_trials(d, m), "set") for m in QBE])
        for name, tr, mode in runs:
            rows, thrs = E.evaluate(d["intents"], tr, folds, mode)
            C.save_json(dict(method=name, corpus=corpus, thresholds=thrs, rows=add_rank10(rows, tr)),
                        out / f"{name}__{corpus}.json")
            s = E.summarize(rows)
            print(f"{name:12s} {corpus:12s} runnable {s['runnable']:3d}/{s['N']:3d}  P={s['p']:.3f} "
                  f"R={s['r']:.3f} F1={s['f1']:.3f} nDCG@10={s['ndcg10']:.3f}", flush=True)


if __name__ == "__main__":
    main()
