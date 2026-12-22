"""Zero-shot bi-encoders and cross-encoders over scene captions: score every (intent, scene) pair.

Bi-encoders embed the intent and the scene caption (split at line boundaries into passages that fit
the model's window, each repeating the header line; a scene's score is its best passage) and score
by cosine similarity. Cross-encoders score (intent, passage) pairs directly. Model names, captions
and input templates are in BI / CE below (Table 16). Runs on Apple-silicon GPUs (device "mps");
change DEVICE for CUDA.

    python experiments/baselines/run_embed.py --work work --models minilm_v1cap minilm bge_large e5_large bge_m3 qwen3_emb
    python experiments/baselines/run_embed.py --work work --rerank ms_marco
    python experiments/baselines/run_embed.py --work work --rerank bge_reranker --rerank-subset

Writes <work>/scores/<model>__<corpus>.npy (intents x scenes; NaN where not scored). The cutoffs and
metrics are computed by evaluate_scores.py.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import common as C
import evalkit as E

DEVICE = "mps"

QWEN_INSTR = ("Instruct: Given a description of a traffic scenario, retrieve descriptions of "
              "traffic scenes that contain it\nQuery:")
BI = {
    # name: (hf id, caption version, query prompt, passage prompt, max_seq_length)
    "minilm_v1cap": ("sentence-transformers/all-MiniLM-L6-v2", "cap1", "", "", None),
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", "cap2", "", "", None),
    "bge_large": ("BAAI/bge-large-en-v1.5", "cap2",
                  "Represent this sentence for searching relevant passages: ", "", None),
    "e5_large": ("intfloat/e5-large-v2", "cap2", "query: ", "passage: ", None),
    "bge_m3": ("BAAI/bge-m3", "cap2", "", "", 1024),
    "qwen3_emb": ("Qwen/Qwen3-Embedding-0.6B", "cap2", QWEN_INSTR, "", 1024),
}
CE = {
    "ms_marco": ("cross-encoder/ms-marco-MiniLM-L-6-v2", 512),
    "bge_reranker": ("BAAI/bge-reranker-v2-m3", 1024),
}


def chunk_caption(cap: str, tok, budget: int) -> list:
    """Split a caption at line boundaries into passages of at most `budget` tokens;
    every passage repeats the header line (agent counts, duration)."""
    lines = cap.split("\n")
    head, body = lines[0], lines[1:]
    lens = [len(x) for x in tok(lines, add_special_tokens=False)["input_ids"]]
    hn, bl = lens[0], lens[1:]
    chunks, cur, n = [], [head], hn
    for ln, k in zip(body, bl):
        if n + k + 1 > budget and len(cur) > 1:
            chunks.append("\n".join(cur))
            cur, n = [head], hn
        cur.append(ln)
        n += k + 1
    chunks.append("\n".join(cur))
    return chunks


def maxp(S_chunks: np.ndarray, owner: np.ndarray, n_scenes: int) -> np.ndarray:
    S = np.full((S_chunks.shape[0], n_scenes), -np.inf)
    for c in range(S_chunks.shape[1]):
        o = owner[c]
        S[:, o] = np.maximum(S[:, o], S_chunks[:, c])
    return S


def encode_bi(name, W, emb_dir):
    from sentence_transformers import SentenceTransformer
    hf, cap, qp, pp, msl = BI[name]
    if name == "qwen3_emb":  # fp16 is ~1.5x faster on MPS; embeddings checked finite
        import torch
        m = SentenceTransformer(hf, device=DEVICE, model_kwargs={"torch_dtype": torch.float16})
    else:
        m = SentenceTransformer(hf, device=DEVICE)
    if msl:
        m.max_seq_length = msl
    window = int(m.max_seq_length)
    budget = window - 4 - len(m.tokenizer(pp, add_special_tokens=False)["input_ids"])
    stats = {}
    for corpus, d in W.items():
        if (emb_dir / f"{name}__{corpus}.npy").exists():  # reuse (captions unchanged)
            print(f"  {name} {corpus}: cached", flush=True)
            continue
        t0 = time.time()
        chunks, owner = [], []
        for si, c in enumerate(d[cap]):
            for ch in chunk_caption(c, m.tokenizer, budget):
                chunks.append(pp + ch)
                owner.append(si)
        owner = np.array(owner)
        P = m.encode(chunks, batch_size=8 if window <= 512 else 2, normalize_embeddings=True,
                     convert_to_numpy=True, show_progress_bar=False)
        import torch
        torch.mps.empty_cache()
        Q = m.encode([qp + it["nl"] for it in d["intents"]], batch_size=32,
                     normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        S = maxp(Q @ P.T, owner, len(d["sids"]))
        np.save(emb_dir / f"{name}__{corpus}.npy", S)
        per = np.bincount(owner, minlength=len(d["sids"]))
        ntok = [len(x) for x in m.tokenizer(d[cap], add_special_tokens=True)["input_ids"]]
        stats[corpus] = dict(window=window, frac_split=float(np.mean(per > 1)),
                             passages_mean=float(per.mean()), passages_max=int(per.max()),
                             tok_median=float(np.median(ntok)), tok_p95=float(np.percentile(ntok, 95)),
                             secs=time.time() - t0)
        print(f"  {name} {corpus}: {S.shape} {stats[corpus]}", flush=True)
    return stats


def encode_ce(name, W, emb_dir, corpora, subset=None):
    from sentence_transformers import CrossEncoder
    hf, maxlen = CE[name]
    m = CrossEncoder(hf, max_length=maxlen, device=DEVICE)
    stats = {}
    for corpus in corpora:
        d = W[corpus]
        todo = set(range(len(d["intents"])))
        if subset is not None and corpus == "laddms":
            todo = {i for i, it in enumerate(d["intents"]) if it["qid"] in subset}
        path = emb_dir / f"{name}__{corpus}.npy"
        S = np.load(path) if path.exists() else np.full((len(d["intents"]), len(d["sids"])), np.nan)
        t0 = time.time()
        qlen = max(len(m.tokenizer(it["nl"])["input_ids"]) for it in d["intents"])
        chunks, owner = [], []
        for si, c in enumerate(d["cap2"]):
            for ch in chunk_caption(c, m.tokenizer, maxlen - qlen - 4):
                chunks.append(ch)
                owner.append(si)
        owner = np.array(owner)
        for qi, it in enumerate(d["intents"]):
            if qi not in todo or not np.isnan(S[qi]).any():
                continue
            sc = m.predict([(it["nl"], c) for c in chunks], batch_size=32, show_progress_bar=False)
            S[qi] = maxp(np.asarray(sc, float)[None], owner, len(d["sids"]))[0]
            if qi % 10 == 9:
                np.save(path, S)
                print(f"  {name} {corpus}: {qi + 1}/{len(d['intents'])} intents, "
                      f"{time.time() - t0:.0f}s", flush=True)
        np.save(path, S)
        per = np.bincount(owner, minlength=len(d["sids"]))
        stats[corpus] = dict(window=maxlen, frac_split=float(np.mean(per > 1)),
                             passages_mean=float(per.mean()), secs=time.time() - t0)
        print(f"  {name} {corpus}: done {stats[corpus]}", flush=True)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--models", nargs="*", default=[], choices=list(BI))
    ap.add_argument("--rerank", nargs="*", default=[], choices=list(CE))
    ap.add_argument("--rerank-corpora", nargs="*", default=list(C.CORPORA))
    ap.add_argument("--rerank-subset", action="store_true", help="LADDMS: only the 100-intent subset")
    a = ap.parse_args()
    W = {c: E.load_work(a.work, c) for c in C.CORPORA}
    emb_dir = Path(a.work) / "scores"
    emb_dir.mkdir(parents=True, exist_ok=True)
    statp = emb_dir / "encoder_stats.json"
    stats = json.load(open(statp)) if statp.exists() else {}
    for name in a.models:
        stats[name] = {**stats.get(name, {}), **encode_bi(name, W, emb_dir)}
        C.save_json(stats, statp)
    for name in a.rerank:
        sub = set(C.subset_ids()) if a.rerank_subset else None
        stats[name] = encode_ce(name, W, emb_dir, a.rerank_corpora, sub)
        C.save_json(stats, statp)


if __name__ == "__main__":
    main()
