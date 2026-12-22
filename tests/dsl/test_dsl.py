"""Tests for the new STL-backbone DSL: AST, registry, validation, serialization, macros."""

import json

import pytest

from intent2query.dsl import (
    Always,
    And,
    Binding,
    Constraint,
    EventAtom,
    Eventually,
    MapAtom,
    Not,
    NumericAtom,
    Or,
    Query,
    RelationalAtom,
    Until,
    ValidationReport,
    expand,
    from_dict,
    from_json,
    pretty,
    to_dict,
    to_json,
    validate_query,
)
from intent2query.dsl.registry import (
    EVENT_MACROS,
    MAP_PREDICATES,
    RELATIONAL_PREDICATES,
    SIGNALS,
    get_macro,
    get_signal,
    list_macros,
    list_signals,
)


# ---------------------------------------------------------------------------
# Registry tests
# ---------------------------------------------------------------------------

class TestRegistry:
    def test_signals_registered(self):
        assert len(SIGNALS) >= 7
        assert "speed" in SIGNALS
        assert "distance" in SIGNALS
        assert "ttc" in SIGNALS

    def test_relational_predicates_registered(self):
        assert len(RELATIONAL_PREDICATES) >= 6
        assert "near" in RELATIONAL_PREDICATES
        assert "follow" in RELATIONAL_PREDICATES

    def test_map_predicates_registered(self):
        assert len(MAP_PREDICATES) >= 4
        assert "in_crosswalk" in MAP_PREDICATES
        assert "on_stopbar" in MAP_PREDICATES

    def test_event_macros_registered(self):
        assert len(EVENT_MACROS) >= 10
        for name in ["moving", "stop", "hard_brake", "turn_left", "near_miss",
                      "cross_from_sidewalk", "stop_at_stopbar", "yield_to"]:
            assert name in EVENT_MACROS, f"Missing macro: {name}"

    def test_signal_spec_fields(self):
        s = get_signal("speed")
        assert s is not None
        assert s.arity == 1
        assert s.unit == "m/s"

    def test_macro_spec_fields(self):
        m = get_macro("near_miss")
        assert m is not None
        assert m.arity == 2
        assert len(m.params) >= 2


# ---------------------------------------------------------------------------
# Validation tests
# ---------------------------------------------------------------------------

class TestValidation:
    def _simple_query(self):
        return Query(
            bindings=[Binding("v", "Vehicle")],
            body=EventAtom(name="moving", args=["v"]),
        )

    def test_valid_simple_query(self):
        report = validate_query(self._simple_query())
        assert report.ok
        assert not report.errors

    def test_duplicate_binding(self):
        q = Query(
            bindings=[Binding("v", "Vehicle"), Binding("v", "Pedestrian")],
            body=EventAtom(name="moving", args=["v"]),
        )
        report = validate_query(q)
        assert not report.ok
        assert any("Duplicate" in e for e in report.errors)

    def test_invalid_agent_type(self):
        q = Query(
            bindings=[Binding("v", "Truck")],  # type: ignore
            body=EventAtom(name="moving", args=["v"]),
        )
        report = validate_query(q)
        assert not report.ok

    def test_undeclared_variable(self):
        q = Query(
            bindings=[Binding("v", "Vehicle")],
            body=EventAtom(name="moving", args=["x"]),
        )
        report = validate_query(q)
        assert not report.ok
        assert any("Undeclared" in e for e in report.errors)

    def test_unknown_signal(self):
        q = Query(
            bindings=[Binding("v", "Vehicle")],
            body=NumericAtom(signal="magic_signal", args=["v"], op=">", value=0),
        )
        report = validate_query(q)
        assert not report.ok

    def test_unknown_event_macro(self):
        q = Query(
            bindings=[Binding("v", "Vehicle")],
            body=EventAtom(name="fly_away", args=["v"]),
        )
        report = validate_query(q)
        assert not report.ok

    def test_arity_mismatch_signal(self):
        q = Query(
            bindings=[Binding("v", "Vehicle"), Binding("p", "Pedestrian")],
            body=NumericAtom(signal="speed", args=["v", "p"], op=">", value=0),
        )
        report = validate_query(q)
        assert not report.ok

    def test_invalid_interval(self):
        q = Query(
            bindings=[Binding("v", "Vehicle")],
            body=Eventually(
                interval=[5.0, 2.0],  # b < a
                child=EventAtom(name="moving", args=["v"]),
            ),
        )
        report = validate_query(q)
        assert not report.ok

    def test_unused_binding_warning(self):
        q = Query(
            bindings=[Binding("v", "Vehicle"), Binding("p", "Pedestrian")],
            body=EventAtom(name="moving", args=["v"]),
        )
        report = validate_query(q)
        assert report.ok  # unused is a warning, not error
        assert any("never used" in w for w in report.warnings)

    def test_contradiction_detection(self):
        q = Query(
            bindings=[Binding("v", "Vehicle")],
            body=And(items=[
                EventAtom(name="moving", args=["v"]),
                EventAtom(name="stop", args=["v"]),
            ]),
        )
        report = validate_query(q)
        assert any("contradiction" in w.lower() for w in report.warnings)

    def test_empty_body(self):
        q = Query(
            bindings=[Binding("v", "Vehicle")],
            body=None,  # type: ignore
        )
        report = validate_query(q)
        assert not report.ok


# ---------------------------------------------------------------------------
# Serialization tests
# ---------------------------------------------------------------------------

class TestSerialization:
    def _complex_query(self):
        return Query(
            bindings=[
                Binding("v", "Vehicle"),
                Binding("p", "Pedestrian"),
            ],
            constraints=[Constraint("distinct", "v", "p")],
            body=Eventually(
                interval=[0.0, 10.0],
                child=And(items=[
                    NumericAtom(signal="distance", args=["v", "p"], op="<=", value=3.0),
                    NumericAtom(signal="ttc", args=["v", "p"], op="<=", value=1.5),
                ]),
            ),
        )

    def test_round_trip_json(self):
        q = self._complex_query()
        j = to_json(q)
        q2 = from_json(j)
        assert to_json(q2) == j

    def test_round_trip_dict(self):
        q = self._complex_query()
        d = to_dict(q)
        q2 = from_dict(d)
        assert to_dict(q2) == d

    def test_all_node_types(self):
        """Test serialization of every formula node type."""
        q = Query(
            bindings=[Binding("v", "Vehicle"), Binding("p", "Pedestrian")],
            body=And(items=[
                NumericAtom(signal="speed", args=["v"], op=">", value=0.5),
                RelationalAtom(predicate="near", args=["v", "p"], params={"threshold_m": 5.0}),
                MapAtom(predicate="in_crosswalk", args=["p"]),
                EventAtom(name="hard_brake", args=["v"]),
                Not(child=EventAtom(name="stop", args=["v"])),
                Or(items=[
                    EventAtom(name="turn_left", args=["v"]),
                    EventAtom(name="turn_right", args=["v"]),
                ]),
                Eventually(interval=[0, 5], child=EventAtom(name="moving", args=["v"])),
                Always(interval=[0, 3], child=NumericAtom(signal="speed", args=["v"], op=">=", value=0.1)),
                Until(
                    interval=[0, 10],
                    left=EventAtom(name="moving", args=["v"]),
                    right=EventAtom(name="stop", args=["v"]),
                ),
            ]),
        )
        j = to_json(q)
        q2 = from_json(j)
        assert to_json(q2) == j

    def test_invalid_kind_raises(self):
        with pytest.raises(ValueError, match="Unknown formula kind"):
            from_dict({
                "bindings": [],
                "body": {"kind": "Nonsense", "args": []},
            })


# ---------------------------------------------------------------------------
# Macro expansion tests
# ---------------------------------------------------------------------------

class TestMacros:
    def test_moving_expands_to_numeric(self):
        node = EventAtom(name="moving", args=["v"])
        expanded = expand(node)
        assert isinstance(expanded, NumericAtom)
        assert expanded.signal == "speed"
        assert expanded.op == ">"

    def test_hard_brake_expands(self):
        node = EventAtom(name="hard_brake", args=["v"])
        expanded = expand(node)
        assert isinstance(expanded, NumericAtom)
        assert expanded.signal == "accel"
        assert expanded.op == "<="
        assert expanded.value == -2.5

    def test_near_miss_expands_to_eventually(self):
        node = EventAtom(name="near_miss", args=["v", "p"])
        expanded = expand(node)
        assert isinstance(expanded, Eventually)
        assert isinstance(expanded.child, And)

    def test_cross_from_sidewalk_expands_to_until(self):
        node = EventAtom(name="cross_from_sidewalk", args=["p"])
        expanded = expand(node)
        assert isinstance(expanded, Until)
        assert isinstance(expanded.left, MapAtom)
        assert isinstance(expanded.right, MapAtom)

    def test_yield_to_expands(self):
        node = EventAtom(name="yield_to", args=["v", "p"])
        expanded = expand(node)
        assert isinstance(expanded, Eventually)

    def test_unknown_macro_raises(self):
        node = EventAtom(name="nonexistent_macro", args=["v"])
        with pytest.raises(ValueError, match="Unknown event macro"):
            expand(node)

    def test_custom_params(self):
        node = EventAtom(name="moving", args=["v"], params={"speed_thresh": 2.0})
        expanded = expand(node)
        assert isinstance(expanded, NumericAtom)
        assert expanded.value == 2.0


# ---------------------------------------------------------------------------
# Pretty printer tests
# ---------------------------------------------------------------------------

class TestPrettyPrint:
    def test_simple_query(self):
        q = Query(
            bindings=[Binding("v", "Vehicle")],
            body=EventAtom(name="moving", args=["v"]),
        )
        output = pretty(q)
        assert "Query {" in output
        assert "v: Vehicle" in output
        assert "moving(v)" in output

    def test_temporal_query(self):
        q = Query(
            bindings=[Binding("v", "Vehicle")],
            body=Eventually(
                interval=[0, 10],
                child=EventAtom(name="hard_brake", args=["v"]),
            ),
        )
        output = pretty(q)
        assert "F[0,10]" in output or "F[0.0,10.0]" in output
