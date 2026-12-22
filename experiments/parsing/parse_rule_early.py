"""The "Rule" row of Table 2: the rule-based parser with its earlier lexicon.

That lexicon was written for the 30 hand-written intents (Q01-Q30), before the other 270 intents existed. Its three
files (rule_early/lexicon.py, extractor.py, compiler.py) replace the current ones in a temporary copy of the package;
the DSL, validator and the rest of the parser are the current ones.

    python experiments/parsing/parse_rule_early.py --out results/parsing/rule_early.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

PKG = Path(__file__).resolve().parents[2]
EARLY = Path(__file__).resolve().parent / "rule_early"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(PKG / "src" / "intent2query", Path(tmp) / "intent2query")
        for f in ("lexicon.py", "extractor.py", "compiler.py"):
            shutil.copy(EARLY / f, Path(tmp) / "intent2query" / "parser" / f)
        sys.path.insert(0, tmp)
        from intent2query.dsl import to_dict
        from intent2query.parser.rule_parser import RuleBasedParser
        import intent2query.parser.lexicon as LX
        assert LX.__file__.startswith(tmp), LX.__file__
        parser = RuleBasedParser()
        out = {}
        for b in json.load(open(PKG / "benchmark" / "laddms.json")):
            t0 = time.perf_counter()
            pr = parser.parse(b["nl_query"])
            out[b["query_id"]] = dict(success=bool(pr.success), query=to_dict(pr.query) if pr.success and pr.query else None,
                                      latency_ms=(time.perf_counter() - t0) * 1000)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"{len(out)} intents parsed; valid programs: {sum(r['query'] is not None for r in out.values())}")


if __name__ == "__main__":
    main()
