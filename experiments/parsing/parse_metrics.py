"""Parsing metrics of Table 2, computed from a predicted program and the gold program.

  DSLV  the program deserializes and passes the DSL validator
  Exec  the program is executable (here: the same check as DSLV)
  PAF1  F1 between the predicate-argument atoms of the canonicalized predicted and gold programs
        (it ignores temporal operators, i.e. durations and order)
  FrAc  frame accuracy: mean agreement on the agent types, the predicate set and the temporal operators
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from intent2query.dsl import validate_query  # noqa: E402
from intent2query.dsl.serializer import from_dict  # noqa: E402
from intent2query.eval.canonicalize import canonicalize_dsl  # noqa: E402
from intent2query.eval.parse_metrics import _atom_key, _prf, extract_atoms, extract_frame  # noqa: E402


def program_metrics(pred_dsl: dict | None, gold_dsl: dict | None) -> dict:
    valid = False
    if pred_dsl:
        try:
            valid = validate_query(from_dict(pred_dsl)).ok
        except Exception:
            pass
    paf1 = frac = 0.0
    if pred_dsl and gold_dsl:
        cp, cg = canonicalize_dsl(pred_dsl), canonicalize_dsl(gold_dsl)
        pa, ga = {_atom_key(a) for a in extract_atoms(cp)}, {_atom_key(a) for a in extract_atoms(cg)}
        _, _, paf1 = _prf(len(pa & ga), len(pa - ga), len(ga - pa))
        pf, gf = extract_frame(cp), extract_frame(cg)
        frac = sum([pf["agent_types"] == gf["agent_types"], pf["predicates"] == gf["predicates"],
                    pf["temporal_ops"] == gf["temporal_ops"]]) / 3
    return dict(dsl_valid=valid, executable=valid, pred_arg_f1=paf1, frame_accuracy=frac)
