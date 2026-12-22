"""Fine-tuned bi-encoder (bge-large-en-v1.5, CoSENT loss, one epoch) on the intents of one fold.

Runs (each: train once, score, discard the model):
  lad_f0, lad_f1 : trained on the LADDMS intents outside fold 0 / fold 1, scored on all corpora
  lad_all        : trained on all LADDMS intents, scored on NGSIM and INTERACTION (transfer row)
  ngsim_f0/f1, interaction_f0/f1 : trained on one fold of the target corpus (in-domain)
Per training intent: up to 32 relevant scenes and as many non-relevant ones, half of them the
non-relevant scenes the base model scores highest. Runs on Apple-silicon GPUs (device "mps").

    python experiments/baselines/run_finetune.py --work work [--runs ...]

Writes <work>/scores/ft_bge_large/<run>__<corpus>.npy; evaluate_scores.py chooses the cutoffs (on the
training intents) and computes the metrics.
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import tempfile
import time
from pathlib import Path

import numpy as np

import common as C
import evalkit as E
from run_embed import chunk_caption, maxp

BASE = "BAAI/bge-large-en-v1.5"
QP = "Represent this sentence for searching relevant passages: "
MAXLEN = 512
NPOS = 32  # positives per training intent (negatives: same number, half hard)
DEVICE = "mps"


def chunks_for(W, tok):
    out = {}
    budget = MAXLEN - 4
    for c, d in W.items():
        ch, ow = [], []
        for si, cap in enumerate(d["cap2"]):
            for x in chunk_caption(cap, tok, budget):
                ch.append(x)
                ow.append(si)
        out[c] = (ch, np.array(ow))
    return out


def score_corpus(model, d, chunks, owner):
    import torch
    P = model.encode(chunks, batch_size=8, normalize_embeddings=True, convert_to_numpy=True,
                     show_progress_bar=False)
    torch.mps.empty_cache()
    Q = model.encode([QP + it["nl"] for it in d["intents"]], batch_size=32, normalize_embeddings=True,
                     convert_to_numpy=True, show_progress_bar=False)
    Sc = Q @ P.T
    return maxp(Sc, owner, len(d["sids"])), Sc


def best_chunk(Sc, owner, n_scenes):
    """For each (intent, scene), index of the chunk with the highest base-model score."""
    best = np.zeros((Sc.shape[0], n_scenes), int)
    bestv = np.full((Sc.shape[0], n_scenes), -np.inf)
    for c in range(Sc.shape[1]):
        o = owner[c]
        upd = Sc[:, c] > bestv[:, o]
        best[upd, o] = c
        bestv[upd, o] = Sc[upd, c]
    return best


def make_pairs(d, qidx, S_base, Sc_base, chunks, owner, seed=42):
    rng = random.Random(seed)
    bc = best_chunk(Sc_base, owner, len(d["sids"]))
    s1, s2, y = [], [], []
    for qi in qidx:
        it = d["intents"][qi]
        P = np.where(it["posmask"])[0].tolist()
        N = np.where(~it["posmask"])[0].tolist()
        if not P or not N:
            continue
        pos = rng.sample(P, min(NPOS, len(P)))
        n_hard = min(len(pos) // 2 + len(pos) % 2, len(N))
        hard = sorted(N, key=lambda s: -S_base[qi, s])[:n_hard]
        rest = [s for s in N if s not in set(hard)]
        neg = hard + rng.sample(rest, min(len(pos) - n_hard, len(rest)))
        for s, lab in [(s, 1.0) for s in pos] + [(s, 0.0) for s in neg]:
            s1.append(QP + it["nl"])
            s2.append(chunks[bc[qi, s]])
            y.append(lab)
    return s1, s2, y


def train(s1, s2, y, seed=42):
    from datasets import Dataset
    from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                       SentenceTransformerTrainingArguments, losses)
    model = SentenceTransformer(BASE, device=DEVICE)
    model.max_seq_length = MAXLEN
    model[0].auto_model.gradient_checkpointing_enable()  # bounded memory on a 32 GB laptop
    ds = Dataset.from_dict({"sentence1": s1, "sentence2": s2, "score": y}).shuffle(seed=seed)
    with tempfile.TemporaryDirectory() as tmp:
        args = SentenceTransformerTrainingArguments(
            output_dir=tmp, num_train_epochs=1, per_device_train_batch_size=8,
            learning_rate=2e-5, warmup_steps=0.1, seed=seed, save_strategy="no",
            logging_steps=100, report_to="none")
        SentenceTransformerTrainer(model=model, args=args, train_dataset=ds,
                                   loss=losses.CoSENTLoss(model)).train()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--runs", nargs="*",
                    default=["lad_f0", "lad_f1", "lad_all", "ngsim_f0", "ngsim_f1",
                             "interaction_f0", "interaction_f1"])
    a = ap.parse_args()
    from sentence_transformers import SentenceTransformer
    folds = json.load(open(Path(a.work) / "folds.json"))
    W = {c: E.load_work(a.work, c) for c in C.CORPORA}
    ft_dir = Path(a.work) / "scores" / "ft_bge_large"
    ft_dir.mkdir(parents=True, exist_ok=True)
    base = SentenceTransformer(BASE, device=DEVICE)
    base.max_seq_length = MAXLEN
    CH = chunks_for(W, base.tokenizer)
    BASE_S = {c: score_corpus(base, W[c], *CH[c]) for c in W}
    del base
    gc.collect()
    log = {}
    for run in a.runs:
        src, part = run.rsplit("_", 1)
        src = {"lad": "laddms"}.get(src, src)
        d = W[src]
        qidx = [i for i, it in enumerate(d["intents"])
                if part == "all" or folds[it["qid"]] != int(part[1])]
        s1, s2, y = make_pairs(d, qidx, BASE_S[src][0], BASE_S[src][1], *CH[src])
        t0 = time.time()
        model = train(s1, s2, y)
        targets = list(W) if src == "laddms" else [src]
        for c in targets:
            S, _ = score_corpus(model, W[c], *CH[c])
            np.save(ft_dir / f"{run}__{c}.npy", S)
        log[run] = dict(train_intents=len(qidx), pairs=len(y), positives=int(sum(y)),
                        minutes=(time.time() - t0) / 60)
        print(run, log[run], flush=True)
        del model
        gc.collect()
        C.save_json(log, ft_dir / "finetune_log.json")


if __name__ == "__main__":
    main()
