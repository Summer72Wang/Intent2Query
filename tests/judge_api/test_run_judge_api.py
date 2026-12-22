"""run_judge_api.py without network: a fake HTTP layer plays the OpenAI and Anthropic batch APIs."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "baselines"))
import common as C  # noqa: E402
import run_judge_api as A  # noqa: E402

SECRET = "sk-test-SECRET-do-not-print"


@pytest.fixture
def work(tmp_path):
    d = dict(sids=["s_a", "s_b", "s_c"], cap2=["Scene with 2 vehicles.", "Scene with 1 pedestrian.", "Empty."],
             intents=[dict(qid="Q01", nl="A vehicle brakes hard.", pos=["s_a"]),
                      dict(qid="Q02", nl="A car makes a sharp stop.", pos=["s_b"]),
                      dict(qid="Q031", nl="Not selected.", pos=[])])
    with open(tmp_path / "laddms.pkl", "wb") as f:
        pickle.dump(d, f)
    return tmp_path


def answer_for(custom_id):
    """Deterministic fake judgement: Q01 says yes to scene 0 only, Q02 says no everywhere."""
    q, s = custom_id.split("__")
    yes = q == "Q01" and int(s) == 0
    return json.dumps({"answer": "yes" if yes else "no", "confidence": 90 if yes else 70})


class FakeAPI:
    """Routes the calls run_judge_api makes; fails one request the first time to test resubmission."""

    def __init__(self, fail_first=("Q02__0002",)):
        self.batches, self.files, self.calls = {}, {}, []
        self.fail = set(fail_first)

    def __call__(self, method, url, headers, body=None, raw=False, timeout=600):
        self.calls.append((method, url))
        assert SECRET in json.dumps(headers)  # the key goes in a header, nowhere else
        if body is not None:
            assert SECRET.encode() not in (body if isinstance(body, bytes) else json.dumps(body).encode())
        # OpenAI
        if url.endswith("/v1/files") and method == "POST":
            lines = [json.loads(x) for x in body.split(b"\r\n\r\n", 2)[-1].split(b"\r\n--")[0].decode().splitlines()
                     if x.strip()]
            fid = f"file-{len(self.files)}"
            self.files[fid] = lines
            return {"id": fid}
        if url.endswith("/v1/batches") and method == "POST":
            bid = f"batch_{len(self.batches)}"
            self.batches[bid] = ("openai", [r["custom_id"] for r in self.files[body["input_file_id"]]])
            return {"id": bid, "status": "validating"}
        if "/v1/batches/" in url:
            bid = url.rsplit("/", 1)[1]
            return {"status": "completed", "request_counts": {"total": len(self.batches[bid][1])},
                    "output_file_id": f"out-{bid}", "error_file_id": None}
        if "/v1/files/out-" in url:
            bid = url.split("/v1/files/out-")[1].split("/")[0]
            out = []
            for c in self.batches[bid][1]:
                if c in self.fail:
                    self.fail.discard(c)
                    out.append({"custom_id": c, "response": {"status_code": 500, "body": {"error": "boom"}}})
                else:
                    out.append({"custom_id": c, "response": {"status_code": 200, "body": {
                        "model": "gpt-6.1-sol-2026-11-01",
                        "choices": [{"message": {"content": answer_for(c)}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 12,
                                  "completion_tokens_details": {"reasoning_tokens": 0}}}}})
            return "\n".join(json.dumps(x) for x in out).encode()
        # Anthropic
        if url.endswith("/v1/messages/batches") and method == "POST":
            bid = f"msgbatch_{len(self.batches)}"
            self.batches[bid] = ("anthropic", [r["custom_id"] for r in body["requests"]])
            assert all(r["params"]["model"] == "claude-opus-5-5" for r in body["requests"])
            return {"id": bid, "processing_status": "in_progress"}
        if "/v1/messages/batches/" in url and not url.endswith("/results"):
            bid = url.rsplit("/", 1)[1]
            return {"processing_status": "ended", "request_counts": {"succeeded": len(self.batches[bid][1])},
                    "results_url": f"https://api.anthropic.com/v1/messages/batches/{bid}/results"}
        if url.endswith("/results"):
            bid = url.split("/")[-2]
            out = []
            for c in self.batches[bid][1]:
                if c in self.fail:
                    self.fail.discard(c)
                    out.append({"custom_id": c, "result": {"type": "errored", "error": {"type": "overloaded"}}})
                else:
                    out.append({"custom_id": c, "result": {"type": "succeeded", "message": {
                        "model": "claude-opus-5-5", "stop_reason": "end_turn",
                        "content": [{"type": "text", "text": answer_for(c)}],
                        "usage": {"input_tokens": 110, "output_tokens": 14}}}})
            return "\n".join(json.dumps(x) for x in out).encode()
        raise AssertionError(f"unexpected call {method} {url}")


def run(work, *args):
    A.main(["--work", str(work), "--qids", "Q01,Q02", *args])


@pytest.mark.parametrize("provider,model", [("openai", "gpt-6.1-sol"), ("anthropic", "claude-opus-5-5")])
def test_batch_round_trip(work, monkeypatch, capsys, provider, model):
    monkeypatch.setenv(A.KEY_NAME[provider], SECRET)
    fake = FakeAPI()
    monkeypatch.setattr(A, "http", fake)
    base = ["--provider", provider, "--model", model, "--tag", "t"]

    run(work, "submit", *base, "--max-usd", "1", "--data-approved")
    run(work, "status", *base)
    run(work, "collect", *base)
    assert not (work / "scores" / "judge_t__laddms.npz").exists()  # one pair failed, so no scores yet

    capsys.readouterr()
    run(work, "submit", *base, "--max-usd", "1", "--data-approved")  # resubmits only the failed pair
    assert "1 to submit" in capsys.readouterr().out
    run(work, "collect", *base)

    z = np.load(work / "scores" / "judge_t__laddms.npz")
    PY = z["p_yes"]
    assert PY.shape == (3, 3) and np.isnan(PY[2]).all()  # Q031 was not selected
    assert np.allclose(PY[0], [0.9, 0.3, 0.3]) and np.allclose(PY[1], 0.3)
    assert ((PY[:2] > 0.5) == (z["answer"][:2] == 1)).all()  # the decision is the model's answer
    rec = json.loads((work / "api_judge" / "t" / "run_record.json").read_text())
    assert rec["answered"] == 6 and rec["pairs"] == 6 and rec["usage_of_answered_pairs"]["input"] > 0 and rec["cost_usd_all_calls"] > 0
    assert SECRET not in capsys.readouterr().out


class FakeMessages:
    """Synchronous Anthropic /v1/messages with prompt caching: the first call per cached block writes it."""

    def __init__(self):
        self.seen, self.n = set(), 0

    def __call__(self, method, url, headers, body=None, raw=False, timeout=600):
        assert url.endswith("/v1/messages") and method == "POST"
        blocks = body["messages"][0]["content"]
        assert blocks[0]["cache_control"] == {"type": "ephemeral"} and blocks[1]["text"].startswith("Query:\n")
        assert body["output_config"]["format"]["schema"] == A.SCHEMA  # --structured
        cached = blocks[0]["text"] in self.seen
        self.seen.add(blocks[0]["text"])
        self.n += 1
        q = "Q01" if "brakes hard" in blocks[1]["text"] else "Q02"
        s = ["2 vehicles", "1 pedestrian", "Empty"].index(
            next(k for k in ["2 vehicles", "1 pedestrian", "Empty"] if k in blocks[0]["text"]))
        return {"model": "claude-opus-5-5", "stop_reason": "end_turn",
                "content": [{"type": "text", "text": answer_for(f"{q}__{s:04d}")}],
                "usage": {"input_tokens": 20, "output_tokens": 17,
                          "cache_creation_input_tokens": 0 if cached else 2000,
                          "cache_read_input_tokens": 2000 if cached else 0}}


def test_sync_cached_run_stops_at_cap_and_resumes(work, monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    fake = FakeMessages()
    monkeypatch.setattr(A, "http", fake)
    base = ["--provider", "anthropic", "--model", "claude-opus-5-5", "--tag", "r", "--structured", "--workers", "1",
            "--data-approved"]
    run(work, "run", *base, "--max-usd", "0.015")  # scene 0 (write + read) then scene 1's write crosses the cap
    assert fake.n == 3 and not (work / "scores" / "judge_r__laddms.npz").exists()
    run(work, "run", *base, "--max-usd", "1")
    assert fake.n == 6  # only the three unanswered pairs
    z = np.load(work / "scores" / "judge_r__laddms.npz")
    assert np.allclose(z["p_yes"][0], [0.9, 0.3, 0.3]) and np.allclose(z["p_yes"][1], 0.3)
    rec = json.loads((work / "api_judge" / "r" / "run_record.json").read_text())
    want = 3 * (2000 * 5 + 20 * 4 + 17 * 20) / 1e6 + 3 * (2000 * 0.2 + 20 * 4 + 17 * 20) / 1e6
    assert rec["cost_usd_all_calls"] == pytest.approx(want)
    assert SECRET not in capsys.readouterr().out


def test_refuses_without_approval_or_over_budget(work, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    monkeypatch.setattr(A, "http", FakeAPI())
    base = ["--provider", "openai", "--model", "gpt-6.1-sol"]
    with pytest.raises(SystemExit, match="data-approved"):
        run(work, "submit", *base, "--max-usd", "1")
    with pytest.raises(SystemExit, match="data-approved"):
        run(work, "smoke", *base)
    with pytest.raises(SystemExit, match="max-usd"):
        run(work, "submit", *base, "--max-usd", "0", "--data-approved")


def test_dry_run_makes_no_calls(work, monkeypatch, capsys):
    fake = FakeAPI()
    monkeypatch.setattr(A, "http", fake)
    run(work, "dry-run", "--provider", "anthropic", "--model", "claude-opus-5-5")
    assert fake.calls == [] and "6 requests" in capsys.readouterr().out
    assert not (work / "api_judge").exists()


def test_key_file(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    env = tmp_path / "env"
    env.write_text("# keys\nOPENAI_API_KEY=sk-other\nexport ANTHROPIC_API_KEY=\"sk-ant-x\"\n")
    env.chmod(0o600)
    assert A.load_key("anthropic", str(env)) == "sk-ant-x"
    with pytest.raises(SystemExit, match="does not exist"):
        A.load_key("anthropic", str(tmp_path / "nope"))
    env.write_text("OPENAI_API_KEY=sk-other\n")
    with pytest.raises(SystemExit, match="was not found"):
        A.load_key("anthropic", str(env))


@pytest.mark.parametrize("text,want", [
    ('{"answer": "yes", "confidence": 85}', ("yes", 85.0)),
    ('```json\n{"answer": "No", "confidence": 60}\n```', ("no", 60.0)),
    ('Sure. {"answer": "yes", "confidence": "high"}', ("yes", None)),
    ('{"answer": "maybe", "confidence": 50}', None),
    ("", None),
    ("yes", None),
])
def test_parse_judgement(text, want):
    assert A.parse_judgement(text) == want


def test_p_yes_keeps_decision():
    for conf in (None, 0, 49, 50, 50.4, 75, 100, 130):
        assert A.p_yes_of("yes", conf) > 0.5 > A.p_yes_of("no", conf)
    assert A.p_yes_of("yes", 80) == pytest.approx(0.8) and A.p_yes_of("no", 80) == pytest.approx(0.2)


def test_prompt_matches_local_judge_layout():
    """Same layout as run_judge.build's user message: instruction, Scene:, caption, Query:, quoted intent."""
    p = A.prompt("CAPTION", "INTENT")
    assert p == f"{A.INSTRUCTION}\n\nScene:\nCAPTION\n\nQuery:\n\"INTENT\""


def test_parse_qids():
    assert C.parse_qids("expert30") == [f"Q{i:02d}" for i in range(1, 31)]
    assert C.parse_qids("Q01-Q03,Q07,Q01") == ["Q01", "Q02", "Q03", "Q07"]
    assert C.parse_qids("Q031-Q033") == ["Q031", "Q032", "Q033"]
