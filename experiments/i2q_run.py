"""Run Intent2Query over a corpus and store every scene's robustness score.

For each intent the front end compiles the text into a DSL program, and the executor evaluates it on
every scene. A scene's score is the robustness of its first binding with positive robustness (the
retrieved set is every scene with score > 0), or the best robustness over all bindings when none
is positive (used for ranking); -inf when the scene has no valid binding or the program failed.
Bindings get a 5 s budget per scene (runner.SCENE_TIMEOUT_S).

Front ends:
  rule            the rule-based front end (the configuration of every main-text result)
  rule_extended   the extended rule front end (App. K)
  gold            the benchmark's gold programs ("w/ oracle DSL")
  programs        programs read from a JSON file {query_id: {"query": <DSL dict> | null, ...}}
                  (LLM front ends; see parse_llm.py)

Output: <out>/<corpus>/<query_id>.npz with score, secs (wall-clock per scene), btimeout (binding
budget hit), parse_ok and dsl; <out>/<corpus>/_scene_ids.json. Intents already present are skipped,
so an interrupted run resumes. pack_results.py collects the directory into one file.

    python experiments/i2q_run.py --data-dir data --corpus laddms --front-end rule --out runs/rule
    python experiments/i2q_run.py --data-dir data --corpus laddms --front-end rule --ablation no_map --out runs/no_map
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG / "src"))

G: dict = {}


def load_benchmark(corpus: str, bench_dir: Path | None = None) -> list:
    return json.load(open(Path(bench_dir or PKG / "benchmark") / f"{corpus}.json"))


def make_parser(front_end: str, bench: list, programs: str | None = None):
    """Return parse(intent) -> Query | None for a front end."""
    from intent2query.dsl import from_dict, validate_query
    if front_end == "rule":
        from intent2query.parser.pipeline import nl_to_ir

        def parse(b):
            c = nl_to_ir(b["nl_query"])
            return c.query if c.ok else None
    elif front_end == "rule_extended":
        from intent2query.parser.rule_extended import nl_to_ir_extended

        def parse(b):
            c = nl_to_ir_extended(b["nl_query"])
            return c.query if c.ok else None
    elif front_end == "gold":
        def parse(b):
            q = from_dict(b["gold_dsl"])
            return q if validate_query(q).ok else None
    elif front_end == "programs":
        progs = json.load(open(programs))

        def parse(b):
            rec = progs.get(b["query_id"])
            if not rec or not rec.get("query"):
                return None
            try:
                q = from_dict(rec["query"])
            except Exception:
                return None
            return q if validate_query(q).ok else None
    else:
        raise ValueError(front_end)
    return parse


def scene_score(query, scene, zones):
    """runner.execute_query(mode='find_first') without the result object: (score, binding budget hit)."""
    from intent2query.execution import runner as R
    from intent2query.execution.robustness import EvalContext, compute_robustness
    best = -np.inf
    timed_out = False
    deadline = time.monotonic() + R.SCENE_TIMEOUT_S
    dt = 1.0 / R.DEFAULT_SAMPLE_HZ
    for b in R._iter_agent_bindings(query.bindings, query.constraints, scene):
        if time.monotonic() > deadline:
            timed_out = True
            break
        rs = R._resample_tracks(b, scene, R.DEFAULT_SAMPLE_HZ)
        if rs is None:
            continue
        ctx = EvalContext(binding=rs, dt=dt, zones=zones, horizon=scene.duration_s)
        rho = compute_robustness(query.body, ctx)
        s = float(rho[int(np.argmax(rho))])
        if s > best:
            best = s
        if s > 0:
            return s, timed_out
    return best, timed_out


def _work(qi: int):
    b = G["bench"][qi]
    qid = b["query_id"]
    path = G["out"] / f"{qid}.npz"
    if path.exists():
        return qid, "cached"
    t_all = time.time()
    try:
        query = G["parse"](b)
        if query is not None and G["ablation"]:
            from i2q_ablations import ablate
            query = ablate(query, G["ablation"])
    except Exception:
        query = None
    n = len(G["scenes"])
    score, secs, bto = np.full(n, -np.inf), np.zeros(n), np.zeros(n, bool)
    if query is not None:
        for si, sc in enumerate(G["scenes"]):
            z = G["zones"].get(sc.intersection_id) if (G["zones"] and sc.intersection_id is not None) else None
            t0 = time.monotonic()
            try:
                score[si], bto[si] = scene_score(query, sc, z)
            except Exception:
                score[si] = -np.inf
            secs[si] = time.monotonic() - t0
    dsl = ""
    if query is not None:
        from intent2query.dsl import to_dict
        try:
            dsl = json.dumps(to_dict(query), default=str)
        except Exception:
            dsl = str(query)
    np.savez(path, score=score, secs=secs, btimeout=bto, parse_ok=query is not None, dsl=dsl)
    return qid, (f"parse={'ok' if query is not None else 'FAIL'} matched={int((score > 0).sum())} "
                 f"t={time.time() - t_all:.0f}s")


def main():
    from i2q_ablations import ABLATIONS
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", required=True, help="directory with the scene caches (see README)")
    ap.add_argument("--corpus", required=True, choices=["laddms", "ngsim", "interaction"])
    ap.add_argument("--front-end", default="rule", choices=["rule", "rule_extended", "gold", "programs"])
    ap.add_argument("--programs", help="program file for --front-end programs")
    ap.add_argument("--ablation", choices=ABLATIONS, help="remove one DSL layer (Table 12)")
    ap.add_argument("--intents", nargs="*", help="only these query ids (default: all)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.front_end == "programs" and not a.programs:
        ap.error("--front-end programs needs --programs")
    from intent2query.data.corpus import load_corpus
    out = Path(a.out) / a.corpus
    out.mkdir(parents=True, exist_ok=True)
    scenes, zones = load_corpus(a.data_dir, a.corpus, verbose=True)
    bench = load_benchmark(a.corpus)
    if a.intents:
        bench = [b for b in bench if b["query_id"] in set(a.intents)]
    G.update(out=out, scenes=scenes, zones=zones, bench=bench, ablation=a.ablation,
             parse=make_parser(a.front_end, bench, a.programs))
    json.dump([s.scene_id for s in scenes], open(out / "_scene_ids.json", "w"))
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers) as pool:
        for k, (qid, msg) in enumerate(pool.imap_unordered(_work, range(len(bench))), 1):
            print(f"[{a.corpus} {k}/{len(bench)} {(time.time() - t0) / 60:.1f} min] {qid} {msg}", flush=True)


if __name__ == "__main__":
    main()
