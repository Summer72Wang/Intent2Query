"""RefAV-style baseline, program generation with a local LLM (Ollama, qwen2.5:7b, temperature 0, up to 2,048
new tokens) from RefAV's prompt template (refav_prompt.py).

    # LADDMS: one program per intent, then one repair for every program that raised during execution
    python experiments/baselines/refav_generate.py --corpus laddms --mode initial --programs P_laddms.json
    python experiments/baselines/refav_generate.py --corpus laddms --mode repair --programs P_laddms.json \
        --exec-initial E_initial_laddms.json

    # NGSIM / INTERACTION: every intent text is also a LADDMS intent text and the prompt depends only on the
    # text, so the initial program is the LADDMS program for the same text; repairs use that corpus's errors.
    python experiments/baselines/refav_generate.py --corpus ngsim --mode initial --programs P_ngsim.json \
        --laddms-programs P_laddms.json

The program file maps query id -> {text, raw, code, ...; repair_raw, repair_code, ...}; it is resumable.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import common as C
import refav_prompt as V

MODEL = "qwen2.5:7b"
OLLAMA = "http://localhost:11434/api/chat"


def chat(prompt):
    import requests
    r = requests.post(OLLAMA, timeout=1800, json=dict(
        model=MODEL, stream=False, messages=[{"role": "user", "content": prompt}],
        options=dict(temperature=0.0, num_predict=2048, num_ctx=8192)))
    r.raise_for_status()
    j = r.json()
    return j["message"]["content"], j.get("done_reason"), j.get("eval_count")


def copy_from_laddms(bench, laddms_programs):
    """Initial programs of another corpus: the LADDMS program generated for the same intent text."""
    by_text = {r["text"]: q for q, r in laddms_programs.items()}
    out = {}
    for b in bench:
        lq = by_text[b["nl_query"]]
        r = laddms_programs[lq]
        out[b["query_id"]] = dict(text=b["nl_query"], from_laddms=lq,
                                  **{k: r[k] for k in ("raw", "code", "done_reason", "tokens", "secs") if k in r})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="laddms", choices=C.CORPORA)
    ap.add_argument("--mode", required=True, choices=["initial", "repair"])
    ap.add_argument("--programs", required=True, help="program file (read and updated)")
    ap.add_argument("--exec-initial", help="execution of the initial programs (repair mode)")
    ap.add_argument("--laddms-programs", help="LADDMS program file (initial mode on NGSIM / INTERACTION)")
    a = ap.parse_args()
    out = Path(a.programs)
    bench = C.load_bench(a.corpus)
    done = json.load(open(out)) if out.exists() else {}
    if a.mode == "initial" and a.corpus != "laddms":
        done = copy_from_laddms(bench, json.load(open(a.laddms_programs)))
        C.save_json(done, out)
        print(f"{a.corpus}: {len(done)} initial programs copied from LADDMS", flush=True)
        return
    if a.mode == "repair":
        ex = json.load(open(a.exec_initial))
        todo = [b for b in bench if ex[b["query_id"]]["exception"]]
    else:
        todo = bench
    t0 = time.time()
    for k, b in enumerate(todo, 1):
        q = b["query_id"]
        rec = done.setdefault(q, dict(text=b["nl_query"]))
        key = "raw" if a.mode == "initial" else "repair_raw"
        if key in rec:
            continue
        if a.mode == "initial":
            p = V.prompt(b["nl_query"])
        else:
            p = V.repair_prompt(b["nl_query"], rec.get("code") or "", ex[q]["traceback"])
        t1 = time.time()
        raw, reason, n = chat(p)
        code = V.extract_code(raw)
        if a.mode == "initial":
            rec.update(raw=raw, code=code, done_reason=reason, tokens=n, secs=time.time() - t1)
        else:
            rec.update(repair_raw=raw, repair_code=code, repair_done_reason=reason, repair_tokens=n,
                       repair_secs=time.time() - t1)
        if k % 10 == 0 or k == len(todo):
            C.save_json(done, out)
            print(f"{a.mode} {k}/{len(todo)} {(time.time() - t0) / 60:.1f} min", flush=True)
    C.save_json(done, out)


if __name__ == "__main__":
    main()
