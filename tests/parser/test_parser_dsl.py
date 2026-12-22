"""Tests for the parser emitting the new DSL (rule-based and LLM paths)."""

import json

import pytest

from intent2query.dsl import (
    And,
    Binding,
    EventAtom,
    Eventually,
    Query,
    RelationalAtom,
    Until,
    pretty,
    to_dict,
    validate_query,
)
from intent2query.parser import extract, nl_to_ir, compile_frame
from intent2query.parser.frame import QueryFrame
from intent2query.parser.llm_pipeline import MockLLM, llm_to_ir
from intent2query.parser.llm_schema import extract_json, normalize_query_dict


# ---------------------------------------------------------------------------
# Rule-based parser -> DSL tests
# ---------------------------------------------------------------------------

class TestRuleBasedParser:
    def test_extract_finds_mentions(self):
        frame = extract("a vehicle is moving")
        assert len(frame.mentions) == 1
        assert frame.mentions[0].agent_class == "vehicle"
        assert frame.mentions[0].name == "V1"

    def test_unary_moving_compiles(self):
        cq = nl_to_ir("a car is moving")
        assert cq.ok
        assert isinstance(cq.query, Query)
        assert len(cq.query.bindings) == 1
        assert cq.query.bindings[0].agent_type == "Vehicle"

    def test_unary_brake_hard_compiles(self):
        cq = nl_to_ir("the truck brakes hard")
        assert cq.ok
        # "brakes" and "hard" yield hard_brake together with decelerating
        assert isinstance(cq.query.body, And)
        assert {i.name for i in cq.query.body.items if isinstance(i, EventAtom)} == {"hard_brake", "decelerating"}

    def test_pairwise_near_miss(self):
        cq = nl_to_ir("a vehicle has a near miss with a pedestrian")
        assert cq.ok
        assert len(cq.query.bindings) == 2
        types = {b.agent_type for b in cq.query.bindings}
        assert types == {"Vehicle", "Pedestrian"}

    def test_pairwise_follow(self):
        cq = nl_to_ir("a car follows a truck")
        assert cq.ok

    def test_temporal_before(self):
        cq = nl_to_ir("a car is moving before it brakes hard")
        assert cq.ok
        # the rule front end compiles each clause as an eventually-atom and conjoins them (no Until)
        assert isinstance(cq.query.body, And)
        assert all(isinstance(i, Eventually) for i in cq.query.body.items)

    def test_conjunction(self):
        cq = nl_to_ir("a car is moving and a pedestrian is moving")
        assert cq.ok
        assert isinstance(cq.query.body, And)

    def test_validates_clean_for_supported(self):
        queries = [
            "a car is moving",
            "a vehicle turns left",
            "a vehicle turns right",
            "a pedestrian stops",
            "a vehicle accelerates",
            "a car follows a truck",
        ]
        for q in queries:
            cq = nl_to_ir(q)
            assert cq.ok, f"Failed: {q} -> {cq.report.errors}"

    def test_raises_on_no_atoms(self):
        with pytest.raises(ValueError, match="could not extract"):
            nl_to_ir("the weather is nice today")

    def test_pretty_and_serialize(self):
        cq = nl_to_ir("a car is moving")
        output = pretty(cq.query)
        assert "Vehicle" in output
        d = to_dict(cq.query)
        assert "bindings" in d
        assert "body" in d


# ---------------------------------------------------------------------------
# LLM parser -> DSL tests
# ---------------------------------------------------------------------------

class TestLLMParser:
    def test_extract_json_from_fenced(self):
        text = '```json\n{"bindings": [], "body": {"kind": "EventAtom", "name": "stop", "args": ["v"]}}\n```'
        d = extract_json(text)
        assert d is not None
        assert "body" in d

    def test_extract_json_bare(self):
        text = '{"bindings": [{"name": "v", "type": "Vehicle"}], "body": {"kind": "EventAtom", "name": "stop", "args": ["v"]}}'
        d = extract_json(text)
        assert d is not None

    def test_normalize_agent_type_aliases(self):
        d = {
            "bindings": [{"name": "v", "type": "car"}],
            "body": {"kind": "EventAtom", "name": "stop", "args": ["v"]},
        }
        normalized = normalize_query_dict(d)
        assert normalized["bindings"][0]["type"] == "Vehicle"

    def test_normalize_kind_casing(self):
        d = {
            "bindings": [],
            "body": {"kind": "eventatom", "name": "stop", "args": ["v"]},
        }
        normalized = normalize_query_dict(d)
        assert normalized["body"]["kind"] == "EventAtom"

    def test_mock_llm_pipeline(self):
        response = json.dumps({
            "bindings": [{"name": "v", "type": "Vehicle"}],
            "body": {"kind": "EventAtom", "name": "moving", "args": ["v"]},
        })
        mock = MockLLM({"a car moves": response})
        cq = llm_to_ir("a car moves", mock)
        assert cq.ok
        assert isinstance(cq.query, Query)

    def test_repair_auto_declares_binding(self):
        response = json.dumps({
            "bindings": [],  # missing binding
            "body": {"kind": "EventAtom", "name": "moving", "args": ["v"]},
        })
        mock = MockLLM({"test": response})
        cq = llm_to_ir("test", mock, repair=True)
        # Repair should auto-declare 'v'
        assert any(b.name == "v" for b in cq.query.bindings)
