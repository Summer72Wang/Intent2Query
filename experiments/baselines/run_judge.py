"""LLM-as-Judge with local MLX models (Apple silicon).

For every (intent, scene) pair the model reads the instruction, the scene caption and the
intent, and we read the next-token distribution at the start of the answer:
p_yes = P(yes|Yes) / P(yes|Yes|no|No). The decision is p_yes > 0.5 (the same answer greedy
decoding gives when the model answers yes or no); p_yes is also the ranking score.

The scene part of the prompt is shared by all intents, so its KV cache is computed once per
scene and reused for a batch of intents. Intents are batched in order of token length (less
padding), and the output layer is applied only at the answer position; --legacy restores the
original order and the output layer at every position. Both give the same p_yes up to
floating-point rounding (check with --verify).

    python experiments/baselines/run_judge.py --work work --model mlx-community/Qwen2.5-7B-Instruct-4bit \
        --tag qwen7b --corpus laddms --intents subset
    (the 14B judge: --model mlx-community/Qwen2.5-14B-Instruct-4bit --tag qwen14b --batch 16)

LADDMS is judged on the 100-intent subset (benchmark/subset_100.json), NGSIM and INTERACTION on all
intents. Writes <work>/scores/judge_<tag>__<corpus>.npz (p_yes and the probability mass of the four
answer tokens); evaluate_scores.py computes the metrics. Needs Apple silicon (MLX).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import KVCache, make_prompt_cache

import common as C
import evalkit as E

INSTRUCTION = ("You are a traffic scene analyst. Given a scene description and a query, "
               "determine if the scene matches the query. Answer ONLY 'yes' or 'no'.")


def build(tokenizer, caption: str, intent: str):
    content = f"{INSTRUCTION}\n\nScene:\n{caption}\n\nQuery:\n\"{intent}\""
    return tokenizer.apply_chat_template([{"role": "user", "content": content}],
                                         add_generation_prompt=True, tokenize=False)


def split_prompt(tokenizer, caption: str, intents: list):
    """Return prefix token ids (shared) and per-intent suffix ids; verifies the split."""
    full0 = build(tokenizer, caption, intents[0])
    marker = "\n\nQuery:\n"
    cut = full0.index(marker) + len(marker)
    prefix_str = full0[:cut]
    pre = tokenizer.encode(prefix_str, add_special_tokens=False)
    sufs = []
    for k, q in enumerate(intents):
        full = build(tokenizer, caption, q)
        assert full.startswith(prefix_str)
        s = tokenizer.encode(full[cut:], add_special_tokens=False)
        if k == 0:
            assert tokenizer.encode(full, add_special_tokens=False) == pre + s, "token boundary"
        sufs.append(s)
    return pre, sufs


def tile(cache1, B):
    out = []
    for c in cache1:
        k = c.keys[..., :c.offset, :]
        v = c.values[..., :c.offset, :]
        nc = KVCache()
        nc.state = (mx.repeat(k, B, axis=0), mx.repeat(v, B, axis=0), c.offset)
        out.append(nc)
    return out


def prefill(model, pre):
    cache = make_prompt_cache(model)
    for i in range(0, len(pre), 512):
        model(mx.array(pre[i:i + 512])[None], cache=cache)
        mx.eval([c.keys for c in cache])
    return cache


def batch_size(a_batch, budget_gb, kv_tok, n_pre):
    return int(max(1, min(a_batch, budget_gb * 1e9 // (kv_tok * (n_pre + 64)))))


def score(model, cache, sufs, B, yes_ids, no_ids, pad, legacy=False):
    """P(yes)+P(Yes) and P(no)+P(No) at the answer position of every suffix, in the order of sufs."""
    n = len(sufs)
    order = list(range(n)) if legacy else sorted(range(n), key=lambda i: len(sufs[i]))
    PYs, PNs = np.empty(n), np.empty(n)
    for b0 in range(0, n, B):
        idx = order[b0:b0 + B]
        chunk = [sufs[i] for i in idx]
        L = max(len(x) for x in chunk)
        arr = np.full((len(chunk), L), pad, np.int32)
        for j, x in enumerate(chunk):
            arr[j, :len(x)] = x
        rows, last = mx.arange(len(chunk)), mx.array([len(x) - 1 for x in chunk])
        if legacy:
            lg = model(mx.array(arr), cache=tile(cache, len(chunk)))[rows, last]
        else:
            h = model.model(mx.array(arr), tile(cache, len(chunk)))[rows, last]
            lg = model.model.embed_tokens.as_linear(h) if model.args.tie_word_embeddings else model.lm_head(h)
        pr = mx.softmax(lg.astype(mx.float32), axis=-1)
        py, pn = pr[:, yes_ids].sum(-1), pr[:, no_ids].sum(-1)
        mx.eval(py, pn)
        PYs[idx], PNs[idx] = np.array(py), np.array(pn)
    return PYs, PNs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--intents", default="all", choices=["all", "subset"])
    ap.add_argument("--qids", default="",
                    help="explicit intents instead of --intents: 'expert30' (the hand-written Q01-Q30), a "
                         "comma-separated list, or a range such as Q01-Q30")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--kv-budget-gb", type=float, default=4.0)
    ap.add_argument("--max-scenes", type=int, default=0, help="debug: stop after n scenes")
    ap.add_argument("--legacy", action="store_true", help="original intent order, output layer at every position")
    ap.add_argument("--verify", type=int, default=0,
                    help="recompute the first n finished scenes (legacy and default path), compare with the saved "
                         "p_yes, and exit without saving")
    ap.add_argument("--verify-kv-budget-gb", type=float, default=4.0, help="budget of the run that saved them")
    a = ap.parse_args()
    d = E.load_work(a.work, a.corpus)
    n_q, n_s = len(d["intents"]), len(d["sids"])
    sel = list(range(n_q))
    if a.qids:
        keep = set(C.parse_qids(a.qids))
        sel = [i for i, it in enumerate(d["intents"]) if it["qid"] in keep]
        assert len(sel) == len(keep), f"unknown query ids: {sorted(keep - {d['intents'][i]['qid'] for i in sel})}"
    elif a.intents == "subset":
        keep = set(C.subset_ids())
        sel = [i for i, it in enumerate(d["intents"]) if it["qid"] in keep]
    out = Path(a.work) / "scores" / f"judge_{a.tag}__{a.corpus}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        z = np.load(out)
        PY, MASS = z["p_yes"], z["mass"]
    else:
        PY, MASS = np.full((n_q, n_s), np.nan), np.full((n_q, n_s), np.nan)

    mx.set_cache_limit(1 << 30)  # keep MLX's buffer cache small
    model, tok = load(a.model)
    ids = {w: tok.encode(w, add_special_tokens=False) for w in ("yes", "Yes", "no", "No")}
    assert all(len(v) == 1 for v in ids.values()), ids
    yes_ids = [ids["yes"][0], ids["Yes"][0]]
    no_ids = [ids["no"][0], ids["No"][0]]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    intents = [d["intents"][i]["nl"] for i in sel]
    # bytes of KV per token (both K and V), from the model config
    args = model.args
    kv_heads = getattr(args, "num_key_value_heads", None) or args.num_attention_heads
    head_dim = getattr(args, "head_dim", None) or args.hidden_size // args.num_attention_heads
    kv_tok = 2 * args.num_hidden_layers * kv_heads * head_dim * 2
    if a.verify:
        fin = [s for s in range(n_s) if not np.isnan(PY[sel, s]).any()][:a.verify]
        for s in fin:
            pre, sufs = split_prompt(tok, d["cap2"][s], intents)
            cache = prefill(model, pre)
            b_old, b_new = (batch_size(a.batch, g, kv_tok, len(pre)) for g in (a.verify_kv_budget_gb, a.kv_budget_gb))
            res = {}
            for name, B, leg in (("legacy", b_old, True), ("default", b_new, False)):
                py, pn = score(model, cache, sufs, B, yes_ids, no_ids, pad, legacy=leg)
                res[name] = (py / np.maximum(py + pn, 1e-12), py + pn)
            saved = PY[sel, s]
            for name, (p, m) in res.items():
                print(f"[verify] scene {s} prefix={len(pre)} {name:7s} B={b_old if name == 'legacy' else b_new:2d}: "
                      f"max|p_yes - saved| {np.abs(p - saved).max():.2e}, mean {np.abs(p - saved).mean():.2e}, "
                      f"decisions differing {int(((p > 0.5) != (saved > 0.5)).sum())} of {len(p)}, "
                      f"max|mass - saved| {np.abs(m - MASS[sel, s]).max():.2e}", flush=True)
            del cache
            mx.clear_cache()
        return
    t0 = time.time()
    done = 0
    for s in range(n_s):
        if not np.isnan(PY[sel, s]).any():
            continue
        pre, sufs = split_prompt(tok, d["cap2"][s], intents)
        cache = prefill(model, pre)
        B = batch_size(a.batch, a.kv_budget_gb, kv_tok, len(pre))
        py, pn = score(model, cache, sufs, B, yes_ids, no_ids, pad, legacy=a.legacy)
        PY[sel, s] = py / np.maximum(py + pn, 1e-12)
        MASS[sel, s] = py + pn
        del cache
        mx.clear_cache()
        done += 1
        np.savez(out, p_yes=PY, mass=MASS)
        if done % 5 == 0 or s == n_s - 1:
            el = time.time() - t0
            print(f"[{a.tag} {a.corpus}] scene {s + 1}/{n_s} prefix={len(pre)} B={B} "
                  f"{el / done:.1f}s/scene elapsed={el / 60:.1f}min", flush=True)
        if a.max_scenes and done >= a.max_scenes:
            break
    np.savez(out, p_yes=PY, mass=MASS)
    print("done", out, flush=True)


if __name__ == "__main__":
    main()
