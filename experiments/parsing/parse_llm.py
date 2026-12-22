"""LLM front ends of Table 2: Qwen2.5 through Ollama (temperature 0), on all 300 LADDMS intents.

Configurations:
  qwen2.5:0.5b, qwen2.5:1.5b, qwen2.5:7b              zero-shot prompt (intent2query.parser.ollama_parser)
  qwen2.5:0.5b+gcd, qwen2.5:1.5b+gcd, qwen2.5:7b+gcd  grammar-checked decoding: JSON mode, a character-level check
                                                      against the DSL grammar, up to 3 retries (gcd_ollama_parser)
  fewshot30                                           Qwen2.5-7B, same system prompt and decoding as zero-shot, with
                                                      30 worked examples: the hand-written intents Q01-Q30 and their
                                                      gold programs; each of Q01-Q30 is parsed leave-one-out (every
                                                      example except itself and any example with the same gold
                                                      program). Needs a 16k context:
                                                        printf 'FROM qwen2.5:7b\\nPARAMETER num_ctx 16384\\n' > Modelfile
                                                        ollama create qwen2.5-7b-ctx16k -f Modelfile

    python experiments/parsing/parse_llm.py --config qwen2.5:1.5b+gcd --out results/parsing/qwen2.5_1.5b_gcd.json

Output (resumable): {query_id: {success, query (DSL dict or null), latency_ms, errors[, loo, n_examples]}}.
parse_metrics.py turns the programs into the metrics of Table 2.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PKG / "src"))

from intent2query.dsl import to_dict  # noqa: E402
from intent2query.parser.parser_interface import ParseResult  # noqa: E402

CONFIGS = ("qwen2.5:0.5b", "qwen2.5:0.5b+gcd", "qwen2.5:1.5b", "qwen2.5:1.5b+gcd", "qwen2.5:7b", "qwen2.5:7b+gcd",
           "fewshot30")


def fewshot_parser(bench):
    import intent2query.parser.ollama_parser as OP
    from intent2query.parser.llm_prompt import SYSTEM_PROMPT
    examples = [b for b in bench if int(b["query_id"][1:]) <= 30]

    def shots(exclude=None):
        key = json.dumps(exclude["gold_dsl"], sort_keys=True) if exclude else None
        out = []
        for e in examples:
            if key is None or json.dumps(e["gold_dsl"], sort_keys=True) != key:
                out += [{"role": "user", "content": e["nl_query"]},
                        {"role": "assistant", "content": json.dumps(e["gold_dsl"], separators=(",", ":"))}]
        return out

    current = {"shots": shots()}
    OP.build_messages = lambda nl: ([{"role": "system", "content": SYSTEM_PROMPT}] + current["shots"]
                                    + [{"role": "user", "content": nl}])
    parser = OP.OllamaParser(model="qwen2.5-7b-ctx16k", timeout=300.0)

    def parse(b):
        loo = int(b["query_id"][1:]) <= 30
        current["shots"] = shots(exclude=b) if loo else shots()
        return parser.parse(b["nl_query"]), dict(loo=loo, n_examples=len(current["shots"]) // 2)
    return parse


def make_parser(cfg, bench):
    if cfg == "fewshot30":
        return fewshot_parser(bench)
    model, gcd = cfg.split("+")[0], cfg.endswith("+gcd")
    if gcd:
        from intent2query.parser.gcd_ollama_parser import GCDOllamaParser
        p = GCDOllamaParser(model=model, temperature=0.0)
    else:
        from intent2query.parser.ollama_parser import OllamaParser
        p = OllamaParser(model=model, temperature=0.0)
    return lambda b: (p.parse(b["nl_query"]), {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=CONFIGS)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bench = json.load(open(PKG / "benchmark" / "laddms.json"))
    out = Path(a.out)
    done = json.load(open(out)) if out.exists() else {}
    parse = make_parser(a.config, bench)
    for k, b in enumerate(bench, 1):
        q = b["query_id"]
        if q in done:
            continue
        try:
            pr, extra = parse(b)
        except Exception as e:  # a malformed program that makes the validator raise is rejected like any other
            pr, extra = ParseResult(success=False, errors=[f"rejected ({type(e).__name__}: {e})"]), {}
        done[q] = dict(success=bool(pr.success), query=to_dict(pr.query) if pr.success and pr.query else None,
                       latency_ms=pr.latency_ms, errors=[str(e)[:200] for e in (pr.errors or [])][:3], **extra)
        if k % 25 == 0 or k == len(bench):
            json.dump(done, open(out, "w"), indent=1)
            print(f"{a.config}: {k}/{len(bench)}", flush=True)
    json.dump(done, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
