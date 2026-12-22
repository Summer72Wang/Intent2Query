"""LLM-as-Judge through the OpenAI and Anthropic APIs (the frontier-model comparison).

The task is the same as in run_judge.py. For every (intent, scene) pair, the model reads an instruction, the scene
caption (cap2 from prep.py) and the intent, and judges whether the scene matches.

One change is needed because Claude's API returns no token probabilities. The model answers with the JSON
{"answer": "yes"|"no", "confidence": 50-100}, and p_yes is its stated probability of "yes":
- confidence/100 for "yes";
- 1 - confidence/100 for "no";
- always kept strictly off 0.5.
So the retrieval decision p_yes > 0.5 is exactly the model's answer, and scenes are ranked by its confidence.
evaluate_scores.eval_judge reads the result the same way as the local judges' results.

Only the caption text and the intent are sent. Requests are named <qid>__<scene index>, never by scene id.
API keys are read from an env file of KEY=VALUE lines (default ~/.config/i2q-frontier/env) and never printed.
Commands that send data need --data-approved, which records that the data owner allowed sending LADDMS captions
to the provider.

    # 1. No network: pairs, token and cost estimate
    python experiments/baselines/run_judge_api.py dry-run --work work --provider anthropic --model claude-opus-5-5
    # 2. A few synchronous calls at the standard price: accepted parameters, output size, reasoning tokens
    python experiments/baselines/run_judge_api.py smoke --work work --provider openai --model gpt-6.1-sol \\
        --params '{"reasoning_effort": "none"}' --data-approved
    # 3. Batch submission. It refuses if the estimate exceeds --max-usd, and a rerun sends only pairs that are
    #    neither answered nor in flight.
    python experiments/baselines/run_judge_api.py submit ... --max-usd 40 --data-approved
    # 4. Poll; then download and parse, and write <work>/scores/judge_<tag>__laddms.npz and a run record
    python experiments/baselines/run_judge_api.py status ...
    python experiments/baselines/run_judge_api.py collect ...
    # The reported Claude Opus 5.5 run (Q01-Q30): synchronous calls, each scene's caption cached across its intents,
    # a hard --max-usd, resumable (a rerun sends only unanswered pairs)
    python experiments/baselines/run_judge_api.py run --work work --provider anthropic --model claude-opus-5-5 \\
        --tag opus55_expert30 --qids expert30 --structured --max-tokens 256 \\
        --params '{"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}}' \\
        --max-usd 60 --workers 4 --data-approved

Intents default to the 30 hand-written ones (Q01-Q30). State, request files, raw batch outputs and parsed
results live in <work>/api_judge/<tag>/.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import ssl
import stat
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import common as C
import evalkit as E

PROMPT_VERSION = "judge-api/1"
INSTRUCTION = ("You are a traffic scene analyst. Given a scene description and a query, "
               "determine if the scene matches the query. Reply with a JSON object only: "
               '{"answer": "yes" or "no", "confidence": an integer from 50 to 100 giving how sure you are}.')
SCHEMA = {"type": "object",
          "properties": {"answer": {"type": "string", "enum": ["yes", "no"]}, "confidence": {"type": "integer"}},
          "required": ["answer", "confidence"], "additionalProperties": False}
# Batch prices in USD per 1M tokens (input, output), read on 2026-12-21 from the official pages
# (developers.openai.com/api/docs/pricing, platform.claude.com/docs/en/about-claude/pricing).
BATCH_PRICES = {"gpt-6.1-sol": (1.00, 5.00), "claude-opus-5-5": (2.00, 10.00)}
STANDARD_PRICES = {"gpt-6.1-sol": (2.00, 10.00), "claude-opus-5-5": (4.00, 20.00)}
# Standard (non-batch) prices with prompt caching, USD per 1M tokens: uncached input, output, 5-minute cache write,
# cache read (same pages, same date).
CACHED_PRICES = {"claude-opus-5-5": dict(input=4.00, output=20.00, cache_write=5.00, cached=0.20)}
KEY_NAME = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
CHUNK = 10_000  # requests per batch (below both providers' per-batch limits)


# ----------------------------------------------------------------------------------------------------------------
# prompts, pairs, answers
# ----------------------------------------------------------------------------------------------------------------
def prompt(caption: str, intent: str) -> str:
    """Same layout as run_judge.build: instruction, scene caption, quoted intent, as one user message."""
    return f"{INSTRUCTION}\n\nScene:\n{caption}\n\nQuery:\n\"{intent}\""


def cid(qid: str, s: int) -> str:
    return f"{qid}__{s:04d}"


def pairs(d: dict, qids: list) -> list:
    """[(custom_id, intent row, scene index, prompt)] in intent order, then scene order."""
    pos = {it["qid"]: i for i, it in enumerate(d["intents"])}
    missing = [q for q in qids if q not in pos]
    assert not missing, f"unknown query ids: {missing}"
    return [(cid(q, s), pos[q], s, prompt(d["cap2"][s], d["intents"][pos[q]]["nl"]))
            for q in qids for s in range(len(d["sids"]))]


def parse_judgement(text: str):
    """Model text -> (answer, confidence or None), or None when no yes/no answer can be read."""
    if not text:
        return None
    t = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
    j = None
    for cand in (t, (re.search(r"\{.*\}", t, re.S) or [None])[0]):
        if cand:
            try:
                j = json.loads(cand)
                break
            except (json.JSONDecodeError, TypeError):
                pass
    if not isinstance(j, dict):
        return None
    ans = str(j.get("answer", "")).strip().lower()
    if ans not in ("yes", "no"):
        return None
    try:
        conf = float(j.get("confidence"))
        conf = conf if math.isfinite(conf) else None
    except (TypeError, ValueError):
        conf = None
    return ans, conf


def p_yes_of(ans: str, conf) -> float:
    """The stated probability of "yes"; strictly above 0.5 for "yes" and strictly below for "no"."""
    c = 0.5 if conf is None else min(max(conf, 50.0), 100.0) / 100.0
    eps = 1e-6
    return max(c, 0.5 + eps) if ans == "yes" else min(1.0 - c, 0.5 - eps)


# ----------------------------------------------------------------------------------------------------------------
# keys and HTTP (stdlib only)
# ----------------------------------------------------------------------------------------------------------------
def load_key(provider: str, env_file: str) -> str:
    name = KEY_NAME[provider]
    if os.environ.get(name):
        return os.environ[name]
    p = Path(env_file).expanduser()
    if not p.exists():
        raise SystemExit(f"{name} is not set and {p} does not exist")
    if p.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        print(f"warning: {p} is readable by other users; run: chmod 600 {p}")
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        if k.startswith("export "):
            k = k[len("export "):].strip()
        if k == name and v.strip().strip("\"'"):
            return v.strip().strip("\"'")
    raise SystemExit(f"{name} was not found in {p}")


def ssl_context():
    """Certificate-verifying context. A python.org Python without its 'Install Certificates' step has no CA
    bundle of its own; use macOS's system bundle then (verification stays on)."""
    paths = ssl.get_default_verify_paths()
    if os.environ.get("SSL_CERT_FILE") or (paths.cafile and Path(paths.cafile).exists()):
        return ssl.create_default_context()
    if Path("/etc/ssl/cert.pem").exists():
        return ssl.create_default_context(cafile="/etc/ssl/cert.pem")
    return ssl.create_default_context()


def http(method: str, url: str, headers: dict, body=None, raw: bool = False, timeout: int = 600):
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ssl_context()) as r:
            b = r.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{method} {url} -> HTTP {e.code}: {e.read().decode(errors='replace')[:2000]}") from None
    return b if raw else json.loads(b)


def multipart(fields: dict, file_field: str, filename: str, content: bytes):
    boundary = uuid.uuid4().hex
    out = [f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
           for k, v in fields.items()]
    out.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
               f'Content-Type: application/jsonl\r\n\r\n'.encode() + content + b"\r\n")
    out.append(f"--{boundary}--\r\n".encode())
    return b"".join(out), f"multipart/form-data; boundary={boundary}"


# ----------------------------------------------------------------------------------------------------------------
# providers
# ----------------------------------------------------------------------------------------------------------------
class OpenAIJudge:
    base = "https://api.openai.com/v1"

    def __init__(self, key, model, params, max_tokens):
        self.h = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        self.model, self.params, self.max_tokens = model, params, max_tokens

    def body(self, p):
        return {"model": self.model, "messages": [{"role": "user", "content": p}],
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": "judgement", "strict": True, "schema": SCHEMA}},
                "max_completion_tokens": self.max_tokens, **self.params}

    @staticmethod
    def read(j):
        """Chat-completion JSON -> (text, usage, model, finish, note)."""
        ch = j["choices"][0]
        u = j.get("usage") or {}
        usage = dict(input=u.get("prompt_tokens", 0), output=u.get("completion_tokens", 0),
                     reasoning=(u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
                     cached=(u.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        msg = ch.get("message") or {}
        return msg.get("content") or "", usage, j.get("model", ""), ch.get("finish_reason", ""), msg.get("refusal")

    def sync(self, p):
        return self.read(http("POST", f"{self.base}/chat/completions", self.h, self.body(p)))

    def submit(self, reqs, tag):
        lines = [json.dumps({"custom_id": c, "method": "POST", "url": "/v1/chat/completions", "body": self.body(p)})
                 for c, p in reqs]
        content = ("\n".join(lines) + "\n").encode()
        body, ctype = multipart({"purpose": "batch"}, "file", f"{tag}.jsonl", content)
        f = http("POST", f"{self.base}/files", {**self.h, "Content-Type": ctype}, body)
        b = http("POST", f"{self.base}/batches", self.h,
                 {"input_file_id": f["id"], "endpoint": "/v1/chat/completions", "completion_window": "24h",
                  "metadata": {"tag": tag}})
        return b["id"], content

    def status(self, bid):
        b = http("GET", f"{self.base}/batches/{bid}", self.h)
        s = b.get("status", "")
        return dict(state=s, done=s in ("completed", "failed", "expired", "cancelled"),
                    counts=b.get("request_counts") or {}, files=[b.get("output_file_id"), b.get("error_file_id")],
                    errors=b.get("errors"))

    def results(self, st):
        for fid in [f for f in st["files"] if f]:
            raw = http("GET", f"{self.base}/files/{fid}/content", self.h, raw=True)
            for line in raw.decode().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                resp = r.get("response") or {}
                if resp.get("status_code") == 200 and resp.get("body"):
                    text, usage, model, finish, note = self.read(resp["body"])
                    yield dict(custom_id=r["custom_id"], ok=True, text=text, usage=usage, model=model,
                               finish=finish, note=note)
                else:
                    yield dict(custom_id=r["custom_id"], ok=False,
                               error=r.get("error") or (resp.get("body") or {}).get("error") or resp)


class AnthropicJudge:
    base = "https://api.anthropic.com/v1"

    def __init__(self, key, model, params, max_tokens):
        self.h = {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        self.model, self.params, self.max_tokens = model, params, max_tokens

    def body(self, p, cache=False):
        """cache=True sends the same text as two blocks, instruction + scene (marked for prompt caching) and the
        query, so the calls for one scene's intents read the caption from the cache. The model sees the same text."""
        content = p
        if cache:
            cut = p.rindex("\n\nQuery:\n") + 2
            content = [{"type": "text", "text": p[:cut], "cache_control": {"type": "ephemeral"}},
                       {"type": "text", "text": p[cut:]}]
            assert content[0]["text"] + content[1]["text"] == p
        return {"model": self.model, "max_tokens": self.max_tokens,
                "messages": [{"role": "user", "content": content}], **self.params}

    @staticmethod
    def read(j):
        blocks = j.get("content") or []
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        thinking = sum(1 for b in blocks if b.get("type") in ("thinking", "redacted_thinking"))
        u = j.get("usage") or {}
        usage = dict(input=u.get("input_tokens", 0), output=u.get("output_tokens", 0),
                     cached=u.get("cache_read_input_tokens", 0) or 0,
                     cache_write=u.get("cache_creation_input_tokens", 0) or 0, reasoning=None)
        return text, usage, j.get("model", ""), j.get("stop_reason", ""), (f"{thinking} thinking blocks"
                                                                             if thinking else None)

    def sync(self, p, cache=False):
        return self.read(http("POST", f"{self.base}/messages", self.h, self.body(p, cache)))

    def count_tokens(self, p):
        return http("POST", f"{self.base}/messages/count_tokens", self.h,
                    {"model": self.model, "messages": [{"role": "user", "content": p}]})["input_tokens"]

    def submit(self, reqs, tag):
        payload = {"requests": [{"custom_id": c, "params": self.body(p)} for c, p in reqs]}
        b = http("POST", f"{self.base}/messages/batches", self.h, payload)
        return b["id"], ("\n".join(json.dumps(r) for r in payload["requests"]) + "\n").encode()

    def status(self, bid):
        b = http("GET", f"{self.base}/messages/batches/{bid}", self.h)
        s = b.get("processing_status", "")
        return dict(state=s, done=s == "ended", counts=b.get("request_counts") or {},
                    files=[b.get("results_url")], errors=None)

    def results(self, st):
        url = st["files"][0]
        raw = http("GET", url, self.h, raw=True)
        for line in raw.decode().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            res = r.get("result") or {}
            if res.get("type") == "succeeded":
                text, usage, model, finish, note = self.read(res["message"])
                yield dict(custom_id=r["custom_id"], ok=True, text=text, usage=usage, model=model,
                           finish=finish, note=note)
            else:
                yield dict(custom_id=r["custom_id"], ok=False, error=res)


PROVIDERS = {"openai": OpenAIJudge, "anthropic": AnthropicJudge}


# ----------------------------------------------------------------------------------------------------------------
# run state
# ----------------------------------------------------------------------------------------------------------------
class Run:
    def __init__(self, a):
        self.a = a
        self.dir = Path(a.work) / "api_judge" / a.tag
        self.state_path = self.dir / "state.json"
        self.results_path = self.dir / "results.jsonl"

    def state(self):
        if self.state_path.exists():
            st = json.loads(self.state_path.read_text())
            for k in ("provider", "model", "prompt_version"):
                want = PROMPT_VERSION if k == "prompt_version" else getattr(self.a, k)
                assert st[k] == want, f"{self.dir} belongs to a run with {k}={st[k]!r}, not {want!r}; use another --tag"
            # a run may grow (a pilot on a few intents, then the rest): answers are kept per (intent, scene)
            st["qids"] = list(dict.fromkeys(st["qids"] + self.a.qid_list))
            return st
        return dict(tag=self.a.tag, provider=self.a.provider, model=self.a.model, qids=self.a.qid_list,
                    prompt_version=PROMPT_VERSION, params=self.a.params, max_tokens=self.a.max_tokens,
                    created=now(), batches=[])

    def save(self, st):
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, indent=1))
        tmp.replace(self.state_path)

    def answered(self):
        """custom_id -> latest parsed record for every pair with a readable answer."""
        out = {}
        if self.results_path.exists():
            for line in self.results_path.read_text().splitlines():
                r = json.loads(line)
                if r.get("answer") in ("yes", "no"):
                    out[r["custom_id"]] = r
        return out

    def in_flight(self, st):
        ids = set()
        for b in st["batches"]:
            if not b.get("collected"):
                ids.update(json.loads((self.dir / b["ids_file"]).read_text()))
        return ids


def all_records(run):
    if run.results_path.exists():
        for line in run.results_path.read_text().splitlines():
            yield json.loads(line)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def estimate(prs, model, tokens_per_char, out_tokens, prices=None):
    chars = sum(len(p) for _, _, _, p in prs)
    t_in = chars * tokens_per_char + 8 * len(prs)  # + message framing
    t_out = out_tokens * len(prs)
    pi, po = (prices or BATCH_PRICES).get(model, (float("nan"), float("nan")))
    return t_in, t_out, (t_in * pi + t_out * po) / 1e6


# ----------------------------------------------------------------------------------------------------------------
# commands
# ----------------------------------------------------------------------------------------------------------------
def cmd_dry_run(a, d, prs):
    t_in, t_out, usd = estimate(prs, a.model, a.tokens_per_char, a.est_output)
    print(f"{a.provider} {a.model}: {len(a.qid_list)} intents x {len(d['sids'])} scenes = {len(prs):,} requests")
    print(f"  input ≈ {t_in / 1e6:.1f}M tokens ({a.tokens_per_char:.3f} tokens/char), output ≈ {t_out / 1e6:.2f}M "
          f"({a.est_output}/request)")
    print(f"  batch cost ≈ ${usd:,.2f}" + ("" if a.model in BATCH_PRICES else " (no price on file for this model)"))
    if a.count_tokens:
        if a.provider != "anthropic":
            print("  --count-tokens: only the Anthropic API has a token-counting endpoint; use smoke for OpenAI")
            return
        if not a.data_approved:
            raise SystemExit("--count-tokens sends captions to the provider; add --data-approved")
        j = AnthropicJudge(load_key(a.provider, a.env), a.model, {}, 1)
        idx = np.linspace(0, len(prs) - 1, a.count_tokens).astype(int)
        n_tok = sum(j.count_tokens(prs[i][3]) for i in idx)
        n_chr = sum(len(prs[i][3]) for i in idx)
        tpc = n_tok / n_chr
        t_in2, _, usd2 = estimate(prs, a.model, tpc, a.est_output)
        print(f"  counted {a.count_tokens} prompts: {tpc:.3f} tokens/char -> input ≈ {t_in2 / 1e6:.1f}M, "
              f"batch cost ≈ ${usd2:,.2f}")


def cmd_smoke(a, d, prs):
    if not a.data_approved:
        raise SystemExit("smoke sends captions to the provider; add --data-approved")
    j = PROVIDERS[a.provider](load_key(a.provider, a.env), a.model, a.params, a.max_tokens)
    idx = np.linspace(0, len(prs) - 1, a.n).astype(int)
    out = Path(a.work) / "api_judge" / a.tag / "smoke.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    tin = tout = tchar = 0
    with open(out, "a") as f:
        for i in idx:
            c, _, _, p = prs[i]
            t0 = time.time()
            text, usage, model, finish, note = j.sync(p)
            dt = time.time() - t0
            pj = parse_judgement(text)
            print(f"{c}: {pj} | in {usage['input']} out {usage['output']} reasoning {usage['reasoning']} "
                  f"cached {usage['cached']} | {finish} | {model} | {dt:.1f}s" + (f" | {note}" if note else ""))
            f.write(json.dumps(dict(custom_id=c, text=text, usage=usage, model=model, finish=finish, note=note,
                                    params=a.params, at=now())) + "\n")
            tin, tout, tchar = tin + usage["input"], tout + usage["output"], tchar + len(p)
    tpc, opr = tin / tchar, tout / len(idx)
    _, _, usd = estimate(prs, a.model, tpc, opr)
    print(f"measured {tpc:.3f} tokens/char and {opr:.1f} output tokens/request -> full batch run ≈ ${usd:,.2f}")


def cmd_submit(a, d, prs):
    if not a.data_approved:
        raise SystemExit("submit sends captions to the provider; add --data-approved")
    run = Run(a)
    st = run.state()
    done, flying = set(run.answered()), run.in_flight(st)
    todo = [(c, p) for c, _, _, p in prs if c not in done and c not in flying]
    print(f"{len(prs):,} pairs: {len(done):,} answered, {len(flying):,} in flight, {len(todo):,} to submit")
    if not todo:
        return
    todo_prs = [x for x in prs if x[0] in {c for c, _ in todo}]
    _, _, usd = estimate(todo_prs, a.model, a.tokens_per_char, a.est_output)
    print(f"estimated batch cost of this submission ≈ ${usd:,.2f} (cap ${a.max_usd:,.2f})")
    if not (usd <= a.max_usd):
        raise SystemExit("estimate exceeds --max-usd; nothing submitted")
    j = PROVIDERS[a.provider](load_key(a.provider, a.env), a.model, a.params, a.max_tokens)
    for k in range(0, len(todo), CHUNK):
        chunk = todo[k:k + CHUNK]
        bid, content = j.submit(chunk, f"{a.tag}-{len(st['batches'])}")
        ids_file = f"requests/{bid}.ids.json"
        (run.dir / "requests").mkdir(parents=True, exist_ok=True)
        (run.dir / ids_file).write_text(json.dumps([c for c, _ in chunk]))
        (run.dir / "requests" / f"{bid}.jsonl").write_bytes(content)
        st["batches"].append(dict(id=bid, n=len(chunk), submitted=now(), ids_file=ids_file, params=a.params,
                                  max_tokens=a.max_tokens, collected=False))
        run.save(st)
        print(f"submitted {bid}: {len(chunk):,} requests")


def call_cost(model, usage):
    pr = CACHED_PRICES.get(model)
    if not pr:
        pi, po = STANDARD_PRICES.get(model, (float("nan"), float("nan")))
        pr = dict(input=pi, output=po, cache_write=pi, cached=pi)
    return sum((usage.get(k) or 0) * pr[k] for k in pr) / 1e6


def cmd_run(a, d, prs):
    """Synchronous calls with prompt caching (Anthropic). Scenes run in parallel. Within a scene, the intents
    run one after another, so every call after the first reads the caption from the cache. Cost is summed from
    each response's usage, and the run stops at --max-usd. Rerunning sends only unanswered pairs."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    if not a.data_approved:
        raise SystemExit("run sends captions to the provider; add --data-approved")
    if a.provider != "anthropic":
        raise SystemExit("run (synchronous, cached) is implemented for Anthropic; use submit for OpenAI")
    run = Run(a)
    st = run.state()
    done = set(run.answered())
    by_scene = {}
    for c, qi, s, p in prs:
        if c not in done:
            by_scene.setdefault(s, []).append((c, p))
    n_todo = sum(len(v) for v in by_scene.values())
    print(f"{len(prs):,} pairs: {len(done):,} answered, {n_todo:,} to run over {len(by_scene)} scenes; "
          f"cap ${a.max_usd:.2f}, {a.workers} workers")
    if not n_todo:
        return write_scores(a, d, prs, run, st)
    j = AnthropicJudge(load_key(a.provider, a.env), a.model, a.params, a.max_tokens)
    lock, stop = threading.Lock(), threading.Event()
    tally = dict(spent=0.0, calls=0, answered=0, unreadable=0, errors=0, t0=time.time())
    st.setdefault("sync_runs", []).append(dict(started=now(), params=a.params, max_tokens=a.max_tokens,
                                               cap_usd=a.max_usd, mode="sync-cached"))
    run.save(st)

    def call(c, p):
        for attempt in range(6):
            try:
                return j.sync(p, cache=True), None
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                code = int(m.group(1)) if (m := re.search(r"HTTP (\d+)", msg)) else None
                if code in (400, 401, 403) and re.search(r"credit|billing|balance|permission|auth", msg, re.I):
                    stop.set()
                    return None, msg
                if code in (429, 500, 502, 503, 504, 529) or code is None:
                    time.sleep(min(60, 2 ** attempt * 2))
                    continue
                return None, msg
        return None, "gave up after retries"

    def scene(items):
        for c, p in items:
            if stop.is_set():
                return
            res, err = call(c, p)
            with lock:
                tally["calls"] += 1
                if res is None:
                    tally["errors"] += 1
                    rec = dict(custom_id=c, mode="sync-cached", ok=False, error=err[:500], at=now())
                    if tally["errors"] > 25:
                        stop.set()
                else:
                    text, usage, model, finish, note = res
                    pj = parse_judgement(text)
                    cost = call_cost(a.model, usage)
                    tally["spent"] += cost
                    tally["answered" if pj else "unreadable"] += 1
                    rec = dict(custom_id=c, mode="sync-cached", ok=True, answer=pj[0] if pj else None,
                               confidence=pj[1] if pj else None, text=text, usage=usage, model=model,
                               finish=finish, note=note, cost=cost, at=now())
                    if tally["spent"] >= a.max_usd:
                        stop.set()
                with open(run.results_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                if tally["calls"] % 200 == 0:
                    el = time.time() - tally["t0"]
                    print(f"  {tally['calls']:,}/{n_todo:,} calls, ${tally['spent']:.2f}, {el / 60:.1f} min, "
                          f"{tally['errors']} errors", flush=True)

    run.dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(scene, [by_scene[s] for s in sorted(by_scene)]))
    st["sync_runs"][-1].update(finished=now(), **{k: v for k, v in tally.items() if k != "t0"})
    run.save(st)
    print(f"done: {tally['calls']:,} calls, {tally['answered']:,} answered, {tally['unreadable']} unreadable, "
          f"{tally['errors']} errors, ${tally['spent']:.2f}" + (" (stopped early)" if stop.is_set() else ""))
    write_scores(a, d, prs, run, st)


def cmd_status(a, d, prs):
    run = Run(a)
    st = run.state()
    j = PROVIDERS[a.provider](load_key(a.provider, a.env), a.model, a.params, a.max_tokens)
    for b in st["batches"]:
        if b.get("collected"):
            print(f"{b['id']}: collected")
            continue
        s = j.status(b["id"])
        b["state"] = s["state"]
        print(f"{b['id']}: {s['state']} {s['counts']}" + (f" errors={s['errors']}" if s.get("errors") else ""))
    run.save(st)


def cmd_collect(a, d, prs):
    run = Run(a)
    st = run.state()
    j = PROVIDERS[a.provider](load_key(a.provider, a.env), a.model, a.params, a.max_tokens)
    (run.dir / "raw").mkdir(parents=True, exist_ok=True)
    for b in st["batches"]:
        if b.get("collected"):
            continue
        s = j.status(b["id"])
        if not s["done"]:
            print(f"{b['id']}: {s['state']} {s['counts']}, not finished")
            continue
        n_ok = n_bad = 0
        with open(run.results_path, "a") as f, open(run.dir / "raw" / f"{b['id']}.jsonl", "w") as rawf:
            for r in j.results(s):
                rawf.write(json.dumps(r) + "\n")
                pj = parse_judgement(r.get("text", "")) if r["ok"] else None
                rec = dict(custom_id=r["custom_id"], batch=b["id"], ok=r["ok"], answer=pj[0] if pj else None,
                           confidence=pj[1] if pj else None, text=r.get("text"), usage=r.get("usage"),
                           model=r.get("model"), finish=r.get("finish"), note=r.get("note"), error=r.get("error"))
                f.write(json.dumps(rec) + "\n")
                n_ok, n_bad = n_ok + bool(pj), n_bad + (not pj)
        b.update(collected=True, state=s["state"], collected_at=now(), n_answered=n_ok, n_unreadable=n_bad)
        run.save(st)
        print(f"{b['id']}: {n_ok:,} answered, {n_bad:,} errored or unreadable")
    write_scores(a, d, prs, run, st)


def write_scores(a, d, prs, run, st):
    ans = run.answered()
    n_q, n_s = len(d["intents"]), len(d["sids"])
    PY, ANS, CONF = (np.full((n_q, n_s), np.nan) for _ in range(3))
    usage = dict(input=0, output=0, reasoning=0, cached=0, cache_write=0)
    models, missing_conf, spent = {}, 0, 0.0
    for c, qi, s, _ in prs:
        r = ans.get(c)
        if r is None:
            continue
        PY[qi, s] = p_yes_of(r["answer"], r["confidence"])
        ANS[qi, s] = 1.0 if r["answer"] == "yes" else 0.0
        CONF[qi, s] = np.nan if r["confidence"] is None else r["confidence"]
        missing_conf += r["confidence"] is None
        for k in usage:
            usage[k] += (r.get("usage") or {}).get(k) or 0
        models[r.get("model", "")] = models.get(r.get("model", ""), 0) + 1
    pi, po = BATCH_PRICES.get(a.model, (float("nan"), float("nan")))
    for r in all_records(run):  # every billed call, answered or not
        u = r.get("usage") or {}
        spent += r["cost"] if "cost" in r else ((u.get("input") or 0) * pi + (u.get("output") or 0) * po) / 1e6
    n_done = int(np.isfinite(PY).sum())
    record = dict(tag=a.tag, provider=a.provider, model=a.model, models_reported=models, qids=a.qid_list,
                  prompt_version=PROMPT_VERSION, instruction=INSTRUCTION, params=st.get("params"),
                  max_tokens=st.get("max_tokens"), pairs=len(prs), answered=n_done, missing_confidence=missing_conf,
                  usage_of_answered_pairs=usage, cost_usd_all_calls=spent, batches=st["batches"],
                  sync_runs=st.get("sync_runs", []), written=now())
    (run.dir / "run_record.json").write_text(json.dumps(record, indent=1))
    print(f"{n_done:,}/{len(prs):,} pairs answered; usage {usage}; cost of all calls so far ≈ ${spent:,.2f}")
    if n_done < len(prs) and not a.partial:
        print("not all pairs answered: run submit again for the rest (or collect --partial to write what exists)")
        return
    out = Path(a.work) / "scores" / f"judge_{a.tag}__{a.corpus}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, p_yes=PY, answer=ANS, confidence=CONF)
    print("wrote", out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["dry-run", "smoke", "submit", "status", "collect", "run"])
    ap.add_argument("--work", required=True)
    ap.add_argument("--corpus", default="laddms")
    ap.add_argument("--provider", required=True, choices=sorted(PROVIDERS))
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", default="", help="default: <model>_<qids>, e.g. claude-opus-5-5_expert30")
    ap.add_argument("--qids", default="expert30", help="'expert30' (Q01-Q30), a list, or a range; see common.parse_qids")
    ap.add_argument("--params", default="{}", help="extra request fields as JSON, e.g. '{\"temperature\": 0}'")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--env", default="~/.config/i2q-frontier/env")
    ap.add_argument("--data-approved", action="store_true",
                    help="the data owner approved sending LADDMS captions to this provider")
    ap.add_argument("--max-usd", type=float, default=0.0, help="submit refuses if the estimate is above this")
    ap.add_argument("--tokens-per-char", type=float, default=0.25, help="for estimates; smoke measures it")
    ap.add_argument("--est-output", type=float, default=20, help="output tokens per request, for estimates")
    ap.add_argument("--count-tokens", type=int, default=0, help="dry-run: count N sampled prompts (Anthropic)")
    ap.add_argument("--n", type=int, default=5, help="smoke: number of calls")
    ap.add_argument("--partial", action="store_true", help="collect/run: write scores even if pairs are missing")
    ap.add_argument("--workers", type=int, default=4, help="run: scenes processed in parallel")
    ap.add_argument("--structured", action="store_true",
                    help="Anthropic: constrain the reply to the judgement JSON schema (output_config.format)")
    a = ap.parse_args(argv)
    a.params = json.loads(a.params)
    if a.structured and a.provider == "anthropic":
        a.params.setdefault("output_config", {})["format"] = {"type": "json_schema", "schema": SCHEMA}
    a.qid_list = C.parse_qids(a.qids)
    a.tag = a.tag or f"{a.model}_{a.qids if a.qids == 'expert30' else 'custom'}"
    assert re.fullmatch(r"[A-Za-z0-9_.-]+", a.tag), a.tag
    d = E.load_work(a.work, a.corpus)
    prs = pairs(d, a.qid_list)
    {"dry-run": cmd_dry_run, "smoke": cmd_smoke, "submit": cmd_submit, "status": cmd_status,
     "collect": cmd_collect, "run": cmd_run}[a.command](a, d, prs)


if __name__ == "__main__":
    main()
