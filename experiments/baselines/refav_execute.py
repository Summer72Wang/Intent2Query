"""RefAV-style baseline, execution of the generated programs over a corpus.

The environment is close to RefAV's eval.py, which exec()s the program with the atomic functions, numpy and Path in
scope and full builtins:
- builtins: Python's, minus file/process access and dynamic code (open, exec, eval, compile, input, ...);
- imports: math, numpy, typing, collections, itertools, functools, copy, pathlib, re and operator work; importing
  RefAV's own modules (refAV.atomic_functions, ...) yields our API; any other import raises ImportError (RefAV
  reports "invalid imports" as failures);
- variables description, log_dir and output_dir are defined, and output_scenario accepts RefAV's extra arguments;
- a per-scene time limit (--scene-timeout; RefAV has none; no program reached it in our runs).
A scene is retrieved iff the output scenario contains at least one object at one timestamp. A program "raises" if it
has no code block, does not compile, or raises (or times out) on at least one scene; as in RefAV, such programs get
one repair (refav_generate.py --mode repair). Calling no output_scenario is not an exception in RefAV (no prediction).
Scenes are loaded with intent2query.data.corpus, like Intent2Query.

    python experiments/baselines/refav_execute.py --data-dir data --corpus laddms --programs P_laddms.json \
        --field code --out E_initial_laddms.json
    python experiments/baselines/refav_execute.py ... --field repair_code --out E_repair_laddms.json
"""
import argparse
import builtins
import json
import math
import multiprocessing as mp
import os
import signal
import sys
import time
import traceback
import types
from copy import deepcopy
from pathlib import Path

import numpy as np

import common as C  # noqa: E402  (adds the package source to sys.path)
import refav_api as RS  # noqa: E402
import refav_prompt as V  # noqa: E402

BLOCKED = {"open", "exec", "eval", "compile", "input", "breakpoint", "exit", "quit", "help", "globals", "locals",
           "vars", "memoryview", "__import__"}
ALLOWED_IMPORTS = {"math", "numpy", "typing", "collections", "itertools", "functools", "copy", "pathlib", "re",
                   "operator"}
G = {}
SCENE_TIMEOUT = 60.0


class Timeout(Exception):
    pass


def _alarm(*_):
    raise Timeout(f"execution exceeded {SCENE_TIMEOUT:g} s on a scene")


def output_scenario(scenario, *args, **kwargs):
    """Accepts RefAV's call output_scenario(scenario, description, log_dir, output_dir, ...)."""
    if not isinstance(scenario, dict):
        raise TypeError(f"output_scenario expects a scenario dictionary, got {type(scenario).__name__}")
    RS.OUTPUT["scenario"] = scenario


API = {f.__name__: f for f in RS.API}
API["output_scenario"] = output_scenario
API_MOD = types.ModuleType("refAV.atomic_functions")
for _n, _f in API.items():
    setattr(API_MOD, _n, _f)
API_MOD.__all__ = list(API)
API_MOD.atomic_functions = API_MOD
API_MOD.utils = API_MOD


def _import(name, globals=None, locals=None, fromlist=(), level=0):
    if "refav" in name.lower() or "atomic_functions" in name:
        return API_MOD
    if name.split(".")[0] in ALLOWED_IMPORTS:
        return builtins.__import__(name, globals, locals, fromlist, level)
    raise ImportError(f"No module named '{name}'")


BUILTINS = {k: getattr(builtins, k) for k in dir(builtins) if k not in BLOCKED}
BUILTINS["__import__"] = _import


def _nonempty(v):
    if isinstance(v, dict):
        return any(_nonempty(x) for x in v.values())
    if isinstance(v, np.ndarray):
        return bool(v.size) and bool(np.any(v))
    if isinstance(v, (list, tuple, set)):
        return any(_nonempty(x) if isinstance(x, (dict, np.ndarray, list, tuple, set)) else True for x in v)
    return bool(v)


def _scene_job(si):
    s = G["scenes"][si]
    z = G["zones"].get(s.intersection_id) if s.intersection_id is not None else None
    RS.CTX = RS.SceneCtx(s, z)
    hits, errs, tbs, noout, secs = [], {}, {}, [], {}
    for qid, (code, text) in G["compiled"].items():
        RS.OUTPUT.clear()
        ns = dict(API)
        ns.update(math=math, np=np, numpy=np, inf=math.inf, Path=Path, deepcopy=deepcopy, description=text,
                  log_dir=Path("log_dir"), output_dir=Path("output_dir"), __builtins__=BUILTINS, __name__="__main__")
        signal.setitimer(signal.ITIMER_REAL, SCENE_TIMEOUT)
        t1 = time.perf_counter()
        try:
            exec(code, ns)
            out = RS.OUTPUT.get("scenario", None)
            if out is None:
                noout.append(qid)
            elif _nonempty(out):
                hits.append(qid)
        except BaseException as e:  # noqa: BLE001  (SystemExit, Timeout, any runtime error)
            signal.setitimer(signal.ITIMER_REAL, 0)
            errs[qid] = "timeout" if isinstance(e, Timeout) else type(e).__name__
            tbs[qid] = traceback.format_exc(limit=4)[-3000:]
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            secs[qid] = time.perf_counter() - t1
    return s.scene_id, hits, errs, tbs, noout, secs


def main():
    global SCENE_TIMEOUT
    from intent2query.data.corpus import load_corpus
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--corpus", required=True, choices=C.CORPORA)
    ap.add_argument("--programs", required=True)
    ap.add_argument("--field", default="code", choices=["code", "repair_code"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--scene-timeout", type=float, default=SCENE_TIMEOUT)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    field, SCENE_TIMEOUT = a.field, a.scene_timeout
    signal.signal(signal.SIGALRM, _alarm)
    progs = json.load(open(a.programs))
    if field == "repair_code":
        progs = {q: r for q, r in progs.items() if "repair_raw" in r}
    res, compiled = {}, {}
    for q, r in progs.items():
        code = r.get(field)
        base = dict(retrieved=[], errors={}, exception=False, traceback=None, no_output_scenes=0)
        if not code:
            res[q] = dict(base, exception=True, errors={"no code block": 1}, traceback=V.NO_CODE_TRACEBACK)
            continue
        try:
            compiled[q] = (compile(code, "<scenario>", "exec"), r["text"])
            res[q] = base
        except SyntaxError:
            res[q] = dict(base, exception=True, errors={"SyntaxError": 1}, traceback=traceback.format_exc(limit=2))
    scenes, zones = load_corpus(a.data_dir, a.corpus)
    G.update(scenes=scenes, zones=zones, compiled=compiled)
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers) as pool:
        for k, (sid, hits, errs, tbs, noout, secs) in enumerate(
                pool.imap_unordered(_scene_job, range(len(scenes)), chunksize=4), 1):
            for q in hits:
                res[q]["retrieved"].append(sid)
            for q, e in errs.items():
                res[q]["errors"][e] = res[q]["errors"].get(e, 0) + 1
                res[q]["exception"] = True
                if res[q]["traceback"] is None:
                    res[q]["traceback"] = tbs[q]
            for q in noout:
                res[q]["no_output_scenes"] += 1
            for q, sec in secs.items():
                res[q]["max_scene_s"] = max(res[q].get("max_scene_s", 0.0), sec)
            if k % 200 == 0:
                print(f"{field}: {k}/{len(scenes)} scenes {(time.time() - t0) / 60:.1f} min", flush=True)
    for v in res.values():
        v["retrieved"].sort()
    json.dump(res, open(a.out, "w"), indent=1)
    n = len(res)
    print(f"{field}: {n} programs; raising (no code, syntax, runtime or timeout on >= 1 scene): "
          f"{sum(v['exception'] for v in res.values())}; no output_scenario on every scene: "
          f"{sum(v['no_output_scenes'] == len(scenes) for v in res.values())}")


if __name__ == "__main__":
    main()
