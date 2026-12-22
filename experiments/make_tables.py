"""Rebuild the paper's result tables from benchmark/ and results/ (no trajectory data or GPU needed).

    python experiments/make_tables.py            # writes results/tables.md and results/tables.json

Conventions (as in the paper):
  * Per-intent precision, recall and F1, averaged over intents. Intent2Query retrieves the scenes with robustness > 0.
  * Ranking: scenes sorted by score (stable; Intent2Query: robustness, scenes without a valid binding last), binary
    relevance; P@k, R@k, nDCG@k with the ideal DCG over min(k, #relevant). NL2LTL-Rule and RefAV return unranked sets:
    their values are the exact expectation when the retrieved scenes come first in random order.
  * F1 subscripts/superscripts: 95% percentile bootstrap over intents (10,000 resamples, seed 42), as offsets from the
    mean. Differences: paired bootstrap over intents (same settings).
  * A method whose scores cover only part of a corpus (in the shipped results: LLM-as-Judge and bge-reranker-v2-m3
    on LADDMS, run on the 100-intent subset of benchmark/subset_100.json) is reported over the intents it covers,
    marked with a dagger, and is not a candidate for "best baseline". Coverage is read from the results, so a judge
    run on all LADDMS intents (run_judge.py without --intents subset) is reported over all of them.
  * The frontier LLM judge (Claude Opus 5.5, experiments/baselines/run_judge_api.py) was run on the 30 expert-written
    LADDMS intents Q01-Q30 only. It appears in Tables 3 and 5 marked with a double dagger, is never a candidate for
    "best baseline" (it is not in Tables 4, 10, 11), and is compared with Intent2Query on the same 30 intents in the
    table "Frontier LLM judge" (paired bootstrap, ties in its stated-confidence ranking broken at random, API cost and
    runtime from its run record).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG / "experiments" / "baselines"))
sys.path.insert(0, str(PKG / "experiments" / "parsing"))
sys.path.insert(0, str(PKG / "experiments"))

import common as C  # noqa: E402
from pack_results import load as load_packed  # noqa: E402

RES = PKG / "results"
CORP = ("laddms", "ngsim", "interaction")
NAME = {"laddms": "LADDMS", "ngsim": "NGSIM", "interaction": "INTERACTION"}
DIFFS = ("easy", "medium", "hard")
BENCH = {c: C.load_bench(c) for c in CORP}
IDS = {c: [b["query_id"] for b in BENCH[c]] for c in CORP}
DIFF = {c: {b["query_id"]: b["difficulty"] for b in BENCH[c]} for c in CORP}
POS = {c: {b["query_id"]: set(b["positive_scene_ids"]) for b in BENCH[c]} for c in CORP}
OUT: list[str] = []
DATA: dict = {}

METHODS = [("Few-Shot (k=1)", "fewshot_k1"), ("Few-Shot (k=3)", "fewshot_k3"), ("Few-Shot (k=10)", "fewshot_k10"), None,
           ("LLM-as-Judge (7B)", "judge_qwen7b"), ("LLM-as-Judge (14B)", "judge_qwen14b"), None,
           ("Embedding Retrieval", "minilm_v1cap"), ("Embed + Rerank", "ms_marco"), None,
           ("QBE-DT (k=10)", "qbe_dt"), ("QBE-SVM (k=10)", "qbe_svm"), ("QBE-STL (k=10)", "qbe_stl"), None,
           ("NL2LTL-Rule", "nl2ltl"), ("RefAV", "refav"), None, ("Intent2Query", "i2q")]
BASELINES = [s for s in METHODS if s and s[1] != "i2q"]
# Claude Opus 5.5 as LLM-as-Judge on Q01-Q30 (LADDMS only); shown after the Qwen judges in Tables 3 and 5
FRONTIER = ("LLM-as-Judge (Opus 5.5)", "judge_opus55_expert30")
FRONTIER_QIDS = [f"Q{i:02d}" for i in range(1, 31)]


# ---------------------------------------------------------------- helpers
def boot(x):
    """Mean and 95% percentile-bootstrap offsets (lo - mean, hi - mean)."""
    x = np.asarray(x, float)
    m = x[np.random.default_rng(42).integers(0, len(x), size=(10000, len(x)))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(x.mean()), float(lo - x.mean()), float(hi - x.mean())


def f3(v):
    return "–" if v is None else f"{v:.3f}"


def sgn(v):
    return f"{v:+.3f}"


def ci(mu, lo, hi):
    return f"{mu:.3f} [{lo:+.3f}, {hi:+.3f}]"


def rank_at(scores, posmask, k=10):
    """P@k, R@k, nDCG@k (stable sort, binary relevance)."""
    y = np.asarray(posmask, bool)
    if y.sum() == 0:
        return 0.0, 0.0, 0.0
    order = np.argsort(-scores, kind="stable")
    yk = y[order][:k]
    dcg = float((yk / np.log2(np.arange(2, len(yk) + 2))).sum())
    idcg = float((1.0 / np.log2(np.arange(2, min(k, int(y.sum())) + 2))).sum())
    p = float(yk.mean()) if len(scores) >= k else float(y[order].mean())
    return p, float(yk.sum() / y.sum()), dcg / idcg


def set_rank10(m, tp, npos, n, k=10):
    """Expected P@k, R@k, nDCG@k of an unranked set of m scenes (tp relevant) placed first in random order."""
    if npos == 0:
        return 0.0, 0.0, 0.0
    rel = np.array([tp / m if i < m else (npos - tp) / max(n - m, 1) for i in range(k)])
    idcg = float((1.0 / np.log2(np.arange(2, min(k, npos) + 2))).sum())
    return float(rel.mean()), float(rel.sum() / npos), float((rel / np.log2(np.arange(2, k + 2))).sum() / idcg)


def table(header, rows, title, notes=()):
    OUT.append(f"\n## {title}\n")
    OUT.append("| " + " | ".join(header) + " |")
    OUT.append("|" + "|".join("---" for _ in header) + "|")
    for r in rows:
        OUT.append("| " + " | ".join(r) + " |" if r else "| " + " | ".join("" for _ in header) + " |")
    for n in notes:
        OUT.append(f"\n{n}")


# ---------------------------------------------------------------- per-intent results
def i2q_results(config, corpus):
    z = load_packed(RES / "intent2query" / config / f"{corpus}.npz")
    sids = z["scene_ids"]
    out = {}
    for q in IDS[corpus]:
        sc = z[q]["score"].astype(float)
        posmask = np.array([s in POS[corpus][q] for s in sids])
        p, r, f = C.prf({s for s, v in zip(sids, sc) if v > 0}, POS[corpus][q])
        rk = np.where(np.isfinite(sc), sc, -1e9)
        out[q] = dict(p=p, r=r, f1=f, rank10=rank_at(rk, posmask), score=rk, posmask=posmask,
                      secs=float(np.nansum(z[q]["secs"])), dsl=z[q]["dsl"])
    return out


def baseline_rows(method, corpus):
    path = RES / "baselines" / "rows" / f"{method}__{corpus}.json"
    rows = {r["qid"]: r for r in json.load(open(path))["rows"]}
    n = len(json.load(open(RES / "scene_ids.json"))[corpus])
    out = {}
    for q in IDS[corpus]:
        r = rows[q]
        if not r["runnable"] and (method.startswith("judge") or method == "bge_reranker"):
            continue                                  # scored on part of the corpus: reported over what it covers
        if "retrieved" in r:                          # set-returning methods
            ret = set(r["retrieved"])
            rk = set_rank10(len(ret), len(ret & POS[corpus][q]), len(POS[corpus][q]), n)
        else:
            rk = (r.get("p10", 0.0), r.get("r10", 0.0), r.get("ndcg10") or 0.0)
        out[q] = dict(p=r["p"], r=r["r"], f1=r["f1"], rank10=rk)
    return out


I2Q = {c: i2q_results("rule", c) for c in CORP}
GOLD = i2q_results("gold", "laddms")
PRF = {(m, c): (I2Q[c] if m == "i2q" else baseline_rows(m, c)) for _, m in filter(None, METHODS) for c in CORP}
HAS_FRONTIER = (RES / "baselines" / "rows" / f"{FRONTIER[1]}__laddms.json").exists()
if HAS_FRONTIER:
    PRF[(FRONTIER[1], "laddms")] = baseline_rows(FRONTIER[1], "laddms")


def laddms_methods():
    """METHODS with the frontier judge after the Qwen judges (Tables 3 and 5)."""
    out = []
    for spec in METHODS:
        out.append(spec)
        if HAS_FRONTIER and spec and spec[1] == "judge_qwen14b":
            out.append(FRONTIER)
    return out


def frontier_note():
    if not HAS_FRONTIER:
        return ""
    cnt = Counter(DIFF["laddms"][q] for q in PRF[(FRONTIER[1], "laddms")])
    return (f"‡ {FRONTIER[0]}: Claude Opus 5.5, LADDMS values over the {sum(cnt.values())} expert-written intents "
            f"Q01–Q30 only (easy {cnt['easy']}, medium {cnt['medium']}, hard {cnt['hard']}); see the table "
            f"\"Frontier LLM judge\".")


def agg(d, corpus, dn=None, key=None):
    qs = [q for q in IDS[corpus] if q in d and (dn is None or DIFF[corpus][q] == dn)]
    if key:
        return np.array([d[q][key] for q in qs]), qs
    return np.array([[d[q]["p"], d[q]["r"], d[q]["f1"]] for q in qs]), qs


def partial(m, c):
    """True if method m has results for only part of corpus c's intents."""
    d = PRF.get((m, c))
    return d is not None and len(d) < len(IDS[c])


def mark(m, c):
    if m == FRONTIER[1]:
        return "‡"
    return "†" if partial(m, c) else ""


def partial_note(c="laddms"):
    """Footnote for the methods that cover part of a corpus (empty if none)."""
    ms = [(name, m) for name, m in BASELINES if partial(m, c)]
    if not ms:
        return ""
    n = len(PRF[(ms[0][1], c)])
    cnt = Counter(DIFF[c][q] for q in PRF[(ms[0][1], c)])
    return (f"† {', '.join(name for name, _ in ms)}: {NAME[c]} values over the {n} intents they were run on "
            f"(easy {cnt['easy']}, medium {cnt['medium']}, hard {cnt['hard']}).")


# ---------------------------------------------------------------- Table 2: parsing
def table2():
    from parse_metrics import program_metrics
    gold = {b["query_id"]: b["gold_dsl"] for b in BENCH["laddms"]}
    rows_spec = [("Rule", "—", "rule_early"), None, ("LLM", "0.5b", "qwen2.5_0.5b"), ("+GCD", "0.5b", "qwen2.5_0.5b_gcd"), None,
                 ("LLM", "1.5b", "qwen2.5_1.5b"), ("+GCD", "1.5b", "qwen2.5_1.5b_gcd"), None,
                 ("LLM (30 examples)", "7b", "qwen2.5_7b_fewshot30"), ("+GCD", "7b", "qwen2.5_7b_gcd")]
    keys = ("dsl_valid", "executable", "pred_arg_f1", "frame_accuracy")
    n = Counter(DIFF["laddms"].values())
    rows, data = [], {}
    for spec in rows_spec:
        if spec is None:
            rows.append(None)
            continue
        parser, model, f = spec
        P = json.load(open(RES / "parsing" / f"{f}.json"))
        cells = [parser, model]
        for dn in DIFFS:
            qs = [q for q in IDS["laddms"] if DIFF["laddms"][q] == dn]
            M = [program_metrics(P[q]["query"], gold[q]) for q in qs]
            v = [float(np.mean([float(m[k]) for m in M])) for k in keys]
            lat = float(np.mean([P[q]["latency_ms"] or 0 for q in qs]))
            cells += [f"{x:.2f}" for x in v] + [f"{lat:.0f}"]
            data[f"{f}|{dn}"] = v + [lat]
        rows.append(cells)
    DATA["table2"] = data
    hdr = ["Parser", "Model"] + [f"{h} ({dn[:1].upper()})" for dn in DIFFS for h in ("DSLV", "Exec", "PAF1", "FrAc", "Lat. ms")]
    table(hdr, rows, f"Table 2. Parsing on all 300 LADDMS intents (easy {n['easy']} / medium {n['medium']} / hard {n['hard']})",
          ["DSLV/Exec: valid program; PAF1: predicate-argument F1 against the gold program; FrAc: frame accuracy. "
           "Metrics are recomputed from the stored programs against benchmark/laddms.json. Rule: the rule parser with its "
           "earlier lexicon (experiments/parsing/rule_early). LLM (30 examples): Qwen2.5-7B with the 30 hand-written "
           "intents as worked examples (leave-one-out on those 30).",
           "Lat. ms: mean latency recorded in these runs (machine-dependent); the paper's latency and overhead columns "
           "come from a separate timing run on the 30 hand-written intents and are not regenerated here."])


# ---------------------------------------------------------------- Tables 3, 4, 10, 11
def table3():
    rows = []
    for spec in laddms_methods() + [("  w/ oracle DSL", "gold")]:
        if spec is None:
            rows.append(None)
            continue
        name, m = spec
        d = GOLD if m == "gold" else PRF[(m, "laddms")]
        cells = [name + mark(m, "laddms")]
        for dn in DIFFS:
            a, _ = agg(d, "laddms", dn)
            cells += [f3(x) for x in a.mean(0)]
        a, qs = agg(d, "laddms")
        cells += [f3(a[:, 0].mean()), f3(a[:, 1].mean()), ci(*boot(a[:, 2]))]
        rows.append(cells)
        DATA.setdefault("table3", {})[m] = cells[1:]
    n = Counter(DIFF["laddms"].values())
    hdr = ["Method"] + [f"{x} ({dn})" for dn in DIFFS for x in ("P", "R", "F1")] + ["P (all)", "R (all)", "F1 (all) [95% CI]"]
    # pooled medium + hard
    mh = [q for q in IDS["laddms"] if DIFF["laddms"][q] != "easy"]
    pooled = {m: float(np.mean([PRF[(m, "laddms")][q]["f1"] for q in mh if q in PRF[(m, "laddms")]]))
              for _, m in filter(None, METHODS)}
    best_b = max((v, m) for m, v in pooled.items() if m != "i2q")
    DATA["medium_hard_pooled_f1"] = pooled
    table(hdr, rows, f"Table 3. LADDMS retrieval by difficulty (easy {n['easy']}, medium {n['medium']}, hard {n['hard']})",
          [x for x in [partial_note("laddms"), frontier_note()] if x] + [
           f"Medium and hard intents pooled ({len(mh)}): Intent2Query F1 {pooled['i2q']:.3f}; best baseline "
           f"{best_b[1]} {best_b[0]:.3f}."])


def table4():
    rows = []
    for spec in METHODS:
        if spec is None:
            rows.append(None)
            continue
        name, m = spec
        cells = [name + ("†" if any(partial(m, c) for c in CORP) else "")]
        for c in CORP:
            a, _ = agg(PRF[(m, c)], c)
            cells += [f3(a[:, 0].mean()), f3(a[:, 1].mean()), ci(*boot(a[:, 2]))]
        rows.append(cells)
        DATA.setdefault("table4", {})[m] = cells[1:]
    hdr = ["Method"] + [f"{x} ({NAME[c]})" for c in CORP for x in ("P", "R", "F1 [95% CI]")]
    table(hdr, rows, "Table 4. Retrieval on LADDMS (300 intents), NGSIM (86) and INTERACTION (200)",
          [x for x in [partial_note(c) for c in CORP] if x]
          + ["INTERACTION intents without a relevant scene count as F1 = 0."])


def table10():
    rows = []
    for c in CORP:
        nd = Counter(DIFF[c][q] for q in IDS[c])
        rows.append([f"**{NAME[c]}** (easy {nd['easy']}, medium {nd['medium']}, hard {nd['hard']})"] + [""] * 12)
        vals = {}
        for name, m in BASELINES + [("Intent2Query", "i2q")]:
            v = []
            for dn in DIFFS + (None,):
                v += list(agg(PRF[(m, c)], c, dn)[0].mean(0))
            vals[m] = v
        # best baseline per column; methods run on part of the dataset (†) are not candidates
        elig = [m for _, m in BASELINES if not partial(m, c)]
        best = [max(vals[m][j] for m in elig) for j in range(12)]
        for name, m in BASELINES + [("Intent2Query", "i2q")]:
            rows.append([name + mark(m, c)] + [(f"_{f3(x)}_" if m in elig and abs(x - best[j]) < 1e-12 else f3(x))
                                               for j, x in enumerate(vals[m])])
        DATA.setdefault("table10", {})[c] = vals
    hdr = ["Method"] + [f"{x} ({dn})" for dn in DIFFS + ("all",) for x in ("P", "R", "F1")]
    table(hdr, rows, "Table 10. Retrieval by difficulty on all three datasets",
          ["_Italic_: best baseline in the column among the baselines that run on all intents of the dataset."]
          + [x for x in [partial_note(c) for c in CORP] if x])


def table11():
    rows, data = [], []
    for c in CORP:
        for dn in DIFFS:
            qs = [q for q in IDS[c] if DIFF[c][q] == dn]
            cand = [(name, m) for name, m in BASELINES if not partial(m, c)]
            fm = {m: float(np.mean([PRF[(m, c)][q]["f1"] for q in qs])) for _, m in cand}
            bname, bm = max(cand, key=lambda s: fm[s[1]])
            i2 = [I2Q[c][q]["f1"] for q in qs]
            d, lo, hi = C.paired_bootstrap(i2, [PRF[(bm, c)][q]["f1"] for q in qs])
            rows.append([NAME[c], dn, str(len(qs)), f3(float(np.mean(i2))), f"{bname} ({f3(fm[bm])})", sgn(d),
                         f"[{sgn(lo)}, {sgn(hi)}]"])
            data.append(dict(corpus=c, diff=dn, n=len(qs), i2q=float(np.mean(i2)), best=bname, best_f1=fm[bm],
                             d=d, lo=lo, hi=hi))
    # methods run on part of a dataset: compared with Intent2Query on the intents they cover
    sub_lines = []
    for c in CORP:
        for name, m in BASELINES:
            if not partial(m, c):
                continue
            for dn in DIFFS:
                qs = [q for q in IDS[c] if DIFF[c][q] == dn and q in PRF[(m, c)]]
                d, lo, hi = C.paired_bootstrap([I2Q[c][q]["f1"] for q in qs], [PRF[(m, c)][q]["f1"] for q in qs])
                jf = float(np.mean([PRF[(m, c)][q]["f1"] for q in qs]))
                iq = float(np.mean([I2Q[c][q]["f1"] for q in qs]))
                sub_lines.append(f"{name}, {NAME[c]} {dn} ({len(qs)} intents it was run on): {jf:.3f}, Intent2Query "
                                 f"{iq:.3f}, ΔF1 {sgn(d)} [{sgn(lo)}, {sgn(hi)}]")
                data.append(dict(corpus=f"{c}_subset", diff=dn, n=len(qs), i2q=iq, best=name, best_f1=jf, d=d, lo=lo,
                                 hi=hi))
    DATA["table11"] = data
    table(["Dataset", "Difficulty", "N", "Intent2Query F1", "Best baseline", "ΔF1", "95% CI"], rows,
          "Table 11. Intent2Query against the best baseline in each cell",
          ["Best baseline: highest F1 in the cell among the baselines run on all intents of the dataset (Table 10). "
           "ΔF1 = Intent2Query − baseline, paired bootstrap over the intents of the cell."]
          + (["Baselines run on part of a dataset, compared on the intents they cover:\n\n"
              + "\n".join(f"- {s}" for s in sub_lines)] if sub_lines else []))


# ---------------------------------------------------------------- Tables 5, 6
def table5():
    rows = []
    for spec in laddms_methods():
        if spec is None:
            rows.append(None)
            continue
        name, m = spec
        d = PRF[(m, "laddms")]
        cells = [name + mark(m, "laddms")]
        for j in range(3):
            for dn in DIFFS + (None,):
                x = np.array([d[q]["rank10"][j] for q in IDS["laddms"] if q in d and (dn is None or DIFF["laddms"][q] == dn)])
                cells.append(ci(*boot(x)) if (j == 2 and dn is None) else f3(float(x.mean())))
        rows.append(cells)
        DATA.setdefault("table5", {})[m] = cells[1:]
    hdr = ["Method"] + [f"{h} ({dn})" for h in ("P@10", "R@10", "nDCG@10") for dn in ("easy", "med", "hard", "all")]
    table(hdr, rows, "Table 5. Ranking quality on LADDMS",
          ["NL2LTL-Rule and RefAV return unranked sets: expected values with the retrieved scenes first in random order."]
          + [x for x in [partial_note("laddms"), frontier_note()] if x])


def table6():
    N = len(I2Q["laddms"][IDS["laddms"][0]]["score"])
    rows = []
    groups = {dn: [q for q in IDS["laddms"] if DIFF["laddms"][q] == dn] for dn in DIFFS}
    groups["all"] = IDS["laddms"]
    for k in (10, 20, 50, 100, None):
        cells = [f"@{k}" if k else "Full output"]
        for j in range(3):
            for g, qs in groups.items():
                v = []
                for q in qs:
                    r = I2Q["laddms"][q]
                    if k:
                        v.append(rank_at(r["score"], r["posmask"], k)[j])
                    else:
                        v.append((r["p"], r["r"], rank_at(r["score"], r["posmask"], N)[2])[j])
                cells.append(f3(float(np.mean(v))))
        rows.append(cells)
    DATA["table6"] = rows
    hdr = ["Depth"] + [f"{h} ({g})" for h in ("P", "R", "nDCG") for g in ("easy", "med", "hard", "all")]
    table(hdr, rows, "Table 6. Intent2Query ranking at depth on LADDMS",
          ["Full output: P and R of the retrieved set; nDCG over the ranking of all scenes."])


# ---------------------------------------------------------------- Table 9: benchmark composition
def table9():
    cats = [("unary_motion", "Unary motion"), ("pairwise", "Pairwise geometry"), ("safety", "Safety oriented"),
            ("temporal", "Temporal composition"), ("map_aware", "Map-aware zones"), ("interaction", "Interaction macros")]
    rows = []
    for key, label in cats + [(None, "Total")]:
        cells = [label]
        for c in CORP:
            cnt = Counter(DIFF[c][b["query_id"]] for b in BENCH[c] if key is None or b["query_category"] == key)
            tot = sum(cnt.values())
            cells += [str(cnt[dn]) for dn in DIFFS] + [str(tot)] if tot else ["—"] * 4
        rows.append(cells)
    DATA["table9"] = rows
    table(["Category"] + [f"{x} ({NAME[c]})" for c in CORP for x in ("Easy", "Med", "Hard", "All")], rows,
          "Table 9. Intents by category and difficulty")


# ---------------------------------------------------------------- Table 12: ablations
def boolean_ranking():
    """nDCG@10 when the matched scenes are ranked first in random order (30 draws), against robustness ranking."""
    disc = 1.0 / np.log2(np.arange(2, 12))

    def ndcg10(order, rel):
        r = rel[order[:10]]
        ideal = disc[:min(10, int(rel.sum()))].sum()
        return float((r * disc[:len(r)]).sum() / ideal) if ideal > 0 else np.nan
    rng = np.random.default_rng(42)
    rob, boo = [], []
    for q in IDS["laddms"]:
        r = I2Q["laddms"][q]
        rel = r["posmask"].astype(float)
        if rel.sum() == 0:
            continue
        sc = r["score"]
        rob.append(ndcg10(np.argsort(-sc, kind="stable"), rel))
        m, u = np.where(sc > 0)[0], np.where(sc <= 0)[0]
        boo.append(float(np.mean([ndcg10(np.concatenate([rng.permutation(m), rng.permutation(u)]), rel)
                                  for _ in range(30)])))
    rob, boo = np.array(rob), np.array(boo)
    d = boo - rob
    mm = (rob - boo)[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return float(boo.mean()), (float(d.mean()), -float(np.percentile(mm, 97.5)), -float(np.percentile(mm, 2.5)))


def table12():
    full = I2Q["laddms"]
    fF1 = np.array([full[q]["f1"] for q in IDS["laddms"]])
    fND = np.array([full[q]["rank10"][2] for q in IDS["laddms"]])
    rows, data = [], {}
    conf = [("Full (Intent2Query)", "rule"), None, ("No types", "no_types"), ("No map", "no_map"),
            ("No pairwise", "no_pairwise"), ("No temporal", "no_temporal"), ("No macros", "no_macros"), None,
            ("Boolean-only", "BOOL"), ("No ranking", "BOOL")]
    bnd, bd = boolean_ranking()
    for spec in conf:
        if spec is None:
            rows.append(None)
            continue
        name, cfg = spec
        r = full if cfg in ("rule", "BOOL") else i2q_results(cfg, "laddms")
        F1 = np.array([r[q]["f1"] for q in IDS["laddms"]])
        ND = np.array([r[q]["rank10"][2] for q in IDS["laddms"]])
        P, R = np.mean([r[q]["p"] for q in IDS["laddms"]]), np.mean([r[q]["r"] for q in IDS["laddms"]])
        mu, lo, hi = boot(F1)
        if cfg == "rule":
            dF1, dND, nd = "—", "—", f3(ND.mean())
        elif cfg == "BOOL":
            dF1, nd = "0.000", f3(bnd)
            dND = f"{sgn(bd[0])} [{sgn(bd[1])}, {sgn(bd[2])}]"
        else:
            a = C.paired_bootstrap(F1, fF1)
            b = C.paired_bootstrap(ND, fND)
            dF1, dND, nd = f"{sgn(a[0])} [{sgn(a[1])}, {sgn(a[2])}]", f"{sgn(b[0])} [{sgn(b[1])}, {sgn(b[2])}]", f3(ND.mean())
        rows.append([name, f3(P), f3(R), f3(F1.mean()), dF1, f"[{mu + lo:.3f}, {mu + hi:.3f}]", nd, dND])
        data[name] = rows[-1][1:]
    DATA["table12"] = data
    table(["Configuration", "P", "R", "F1", "ΔF1 [95% CI]", "95% CI (F1)", "nDCG@10", "ΔnDCG [95% CI]"], rows,
          "Table 12. Component ablations on LADDMS (rule front end)",
          ["Δ = configuration − Full, paired bootstrap over intents. Boolean-only and No ranking retrieve the same scenes "
           "as Full; their nDCG@10 ranks the retrieved scenes first in random order (30 draws per intent)."])


# ---------------------------------------------------------------- Table 13: runtime of the shipped run
def table13():
    secs = np.array([I2Q["laddms"][q]["secs"] for q in IDS["laddms"]])
    nb = np.array([len(json.loads(I2Q["laddms"][q]["dsl"])["bindings"]) if I2Q["laddms"][q]["dsl"] else 0
                   for q in IDS["laddms"]])
    rows = [["STL evaluation, median", f"{np.median(secs):.1f} s"], ["STL evaluation, mean", f"{secs.mean():.1f} s"],
            ["STL evaluation, 95th percentile", f"{np.percentile(secs, 95):.1f} s"]]
    for k, label in ((1, "single-agent"), (2, "two-agent"), (3, "three-agent")):
        if (nb == k).any():
            rows.append([f"{label.capitalize()} programs, mean (n={int((nb == k).sum())})", f"{secs[nb == k].mean():.1f} s"])
    rows.append(["300 intents x 940 scenes, total (one process)", f"{secs.sum() / 60:.0f} min"])
    DATA["table13_shipped_run"] = rows
    table(["Stage", "Time"], rows, "Table 13 (shipped run). Execution time per intent on LADDMS",
          ["Wall-clock seconds recorded in results/intent2query/rule (per scene, summed per intent), measured on a laptop "
           "with three runs in parallel. The paper's Table 13 was measured separately on a workstation (one thread); "
           "timings depend on the machine and are not expected to match."])


# ---------------------------------------------------------------- Table 17: text models
def table17():
    models = [("_Zero-shot bi-encoders_", None), ("all-MiniLM-L6-v2, compact caption (Embedding Retrieval)", "minilm_v1cap"),
              ("all-MiniLM-L6-v2, full caption", "minilm"), ("bge-large-en-v1.5", "bge_large"), ("e5-large-v2", "e5_large"),
              ("bge-m3", "bge_m3"), ("Qwen3-Embedding-0.6B", "qwen3_emb"), ("_Zero-shot cross-encoders_", None),
              ("ms-marco-MiniLM-L-6-v2 (Embed + Rerank)", "ms_marco"), ("bge-reranker-v2-m3", "bge_reranker"),
              ("_Fine-tuned on labels_", None), ("bge-large-en-v1.5, fine-tuned on each set", "ft_bge_large"),
              ("  transfer: fine-tuned on LADDMS", "ft_bge_large_transfer")]
    rows, data, parts = [], {}, []
    for name, m in models:
        if m is None:
            rows.append([name] + [""] * 6)
            continue
        cells = [name]
        for c in CORP:
            path = RES / "baselines" / "rows" / f"{m}__{c}.json"
            if not path.exists():
                cells += ["–", "–"]
                continue
            d = baseline_rows(m, c)
            qs = [q for q in IDS[c] if q in d]
            f = [d[q]["f1"] for q in qs]
            dd, lo, hi = C.paired_bootstrap([I2Q[c][q]["f1"] for q in qs], f)
            mark_ = "†" if len(qs) < len(IDS[c]) else ""
            if mark_:
                parts.append(f"{name.strip()} on {NAME[c]}: the {len(qs)} intents it was run on, where Intent2Query "
                             f"scores {np.mean([I2Q[c][q]['f1'] for q in qs]):.3f}; ΔF1 is computed there.")
            cells += [f"{np.mean(f):.3f}{mark_}", f"{sgn(dd)} [{lo:.3f}, {hi:.3f}]"]
            data[f"{m}|{c}"] = (float(np.mean(f)), dd, lo, hi, len(qs))
        rows.append(cells)
    rows.append(["Intent2Query"] + sum(([f3(float(np.mean([I2Q[c][q]["f1"] for q in IDS[c]]))), "–"] for c in CORP), []))
    DATA["table17"] = data
    table(["Model"] + [f"{h} ({NAME[c]})" for c in CORP for h in ("F1", "ΔF1 [95% CI]")], rows,
          "Table 17. Text models: F1 and Intent2Query − model", [f"† {x}" for x in parts])


# ---------------------------------------------------------------- frontier LLM judge on Q01-Q30
def table_frontier():
    """Claude Opus 5.5 as LLM-as-Judge against Intent2Query on the 30 expert-written intents it was run on."""
    if not HAS_FRONTIER:
        return
    c, fm = "laddms", FRONTIER[1]
    op, iq = PRF[(fm, c)], I2Q[c]
    qs = [q for q in IDS[c] if q in op]
    assert qs == FRONTIER_QIDS, qs
    n = Counter(DIFF[c][q] for q in qs)
    rows, data = [], {}
    for name, d in ((FRONTIER[0], op), ("Intent2Query", iq)):
        cells = [name]
        for dn in DIFFS:
            cells.append(f3(float(np.mean([d[q]["f1"] for q in qs if DIFF[c][q] == dn]))))
        a = np.array([[d[q]["p"], d[q]["r"], d[q]["f1"]] for q in qs])
        rk = np.array([d[q]["rank10"] for q in qs], float)
        cells += [f3(a[:, 0].mean()), f3(a[:, 1].mean()), ci(*boot(a[:, 2])),
                  f3(rk[:, 0].mean()), f3(rk[:, 1].mean()), ci(*boot(rk[:, 2]))]
        rows.append(cells)
        data[name] = cells[1:]
    notes = []
    diffs = []
    for lab, j in (("F1", None), ("P@10", 0), ("nDCG@10", 2)):
        val = (lambda d, q: d[q]["f1"]) if j is None else (lambda d, q, j=j: d[q]["rank10"][j])
        dd, lo, hi = C.paired_bootstrap([val(iq, q) for q in qs], [val(op, q) for q in qs])
        diffs.append(f"{lab} {sgn(dd)} [{sgn(lo)}, {sgn(hi)}]")
        data[f"intent2query_minus_judge_{lab}"] = (dd, lo, hi)
    wins = sum(iq[q]["f1"] > op[q]["f1"] for q in qs)
    notes.append(f"Intent2Query − judge, paired bootstrap over the {len(qs)} intents: " + "; ".join(diffs)
                 + f". Intent2Query has the higher F1 on {wins} of {len(qs)} intents.")
    # the judge ranks by its stated confidence, so many scenes tie: expected values over random tie orders
    z = np.load(RES / "baselines" / "scores" / f"{fm}__{c}.npz")
    PY, pos = z["p_yes"], {q: i for i, q in enumerate(IDS[c])}
    rng = np.random.default_rng(0)

    def exp_rank(score, posmask, reps=300):
        acc = np.zeros(3)
        for _ in range(reps):
            perm = rng.permutation(len(score))
            acc += rank_at(score[perm], posmask[perm])
        return acc / reps
    er = {"judge": {}, "i2q": {}}
    for q in qs:
        er["judge"][q] = exp_rank(PY[pos[q]].astype(float), iq[q]["posmask"])
        er["i2q"][q] = exp_rank(iq[q]["score"], iq[q]["posmask"])
    m = {k: np.mean([er[k][q] for q in qs], axis=0) for k in er}
    dd, lo, hi = C.paired_bootstrap([er["i2q"][q][2] for q in qs], [er["judge"][q][2] for q in qs])
    notes.append(f"Ties broken at random (mean of 300 random orders per intent, seed 0): P@10 {m['judge'][0]:.3f} "
                 f"(judge) vs {m['i2q'][0]:.3f}; nDCG@10 {m['judge'][2]:.3f} vs {m['i2q'][2]:.3f}; "
                 f"ΔnDCG@10 {sgn(dd)} [{sgn(lo)}, {sgn(hi)}].")
    data["random_ties"] = dict(judge=list(m["judge"]), i2q=list(m["i2q"]), d_ndcg10=(dd, lo, hi))
    rec_path = RES / "baselines" / "api_judge" / "opus55_expert30" / "run_record.json"
    if rec_path.exists():
        from datetime import datetime
        rec = json.load(open(rec_path))
        secs = sum((datetime.fromisoformat(r["finished"]) - datetime.fromisoformat(r["started"])).total_seconds()
                   for r in rec["sync_runs"])
        usd = rec["cost_usd_all_calls"]
        notes.append(f"API cost and runtime (run record; cost at list prices from the token usage the API reports): "
                     f"${usd:.2f} for {rec['answered']:,} judgments, ${usd / len(qs):.2f} per intent; "
                     f"{secs / 60:.0f} min of wall-clock time with four concurrent requests, about "
                     f"{secs / len(qs):.0f} s per intent over {len(json.load(open(RES / 'scene_ids.json'))[c]):,} scenes.")
        data["cost_usd"], data["wall_clock_s"] = usd, secs
    DATA["frontier_q01_q30"] = data
    hdr = (["Method"] + [f"F1 ({dn} {n[dn]})" for dn in DIFFS]
           + ["P (all)", "R (all)", "F1 (all) [95% CI]", "P@10", "R@10", "nDCG@10 [95% CI]"])
    table(hdr, rows, f"Frontier LLM judge: Claude Opus 5.5 against Intent2Query on the {len(qs)} expert-written "
          "LADDMS intents Q01–Q30", notes)


def main():
    OUT.append("# Intent2Query: result tables rebuilt from results/\n")
    OUT.append("Generated by experiments/make_tables.py. Table numbers follow the paper.")
    for fn in (table2, table3, table4, table5, table6, table9, table10, table11, table12, table13, table17, table_frontier):
        fn()
    (RES / "tables.md").write_text("\n".join(OUT) + "\n")
    json.dump(DATA, open(RES / "tables.json", "w"), indent=1, default=float)
    print("\n".join(OUT))


if __name__ == "__main__":
    main()
