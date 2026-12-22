"""Tests for the DSL JSON grammar state machine.

Verifies that the grammar correctly constrains generation to produce
only valid DSL JSON, and that the incremental parser state machine
reports correct valid-next-bytes at each position.
"""

import json

import pytest

from intent2query.gcd.dsl_grammar import (
    AGENT_TYPES,
    COMPARATORS,
    FORMULA_KINDS,
    MACRO_NAMES,
    SIGNAL_NAMES,
    GrammarState,
)


class TestGrammarBasicStructure:
    """Test that the grammar generates valid JSON structure."""

    def test_initial_state_expects_open_brace(self):
        state = GrammarState()
        valid = state.valid_next_bytes()
        assert ord("{") in valid
        assert not state.is_complete()

    def test_feed_valid_simple_query(self):
        """Feed a complete simple EventAtom query character by character."""
        query_json = '{"bindings":[{"name":"V1","type":"Vehicle"}],"body":{"kind":"EventAtom","name":"hard_brake","args":["V1"]}}'
        state = GrammarState()
        for i, c in enumerate(query_json):
            valid = state.valid_next_bytes()
            assert ord(c) in valid, (
                f"Char {i} '{c}' not in valid set at position {i}. "
                f"Valid: {set(chr(b) for b in valid)}"
            )
            state.feed_byte(ord(c))
        assert state.is_complete()

    def test_feed_valid_pairwise_query(self):
        """Feed a pairwise query with constraints."""
        query_json = '{"bindings":[{"name":"V1","type":"Vehicle"},{"name":"P1","type":"Pedestrian"}],"constraints":[{"kind":"distinct","left":"V1","right":"P1"}],"body":{"kind":"EventAtom","name":"near_miss","args":["V1","P1"]}}'
        state = GrammarState()
        for i, c in enumerate(query_json):
            valid = state.valid_next_bytes()
            assert ord(c) in valid, (
                f"Char {i} '{c}' not valid. "
                f"Valid: {set(chr(b) for b in valid)}"
            )
            state.feed_byte(ord(c))
        assert state.is_complete()

    def test_feed_temporal_until(self):
        """Feed an Until formula."""
        query_json = '{"bindings":[{"name":"V1","type":"Vehicle"}],"body":{"kind":"Until","interval":[0.0,30.0],"left":{"kind":"EventAtom","name":"moving","args":["V1"]},"right":{"kind":"EventAtom","name":"stop","args":["V1"]}}}'
        state = GrammarState()
        for i, c in enumerate(query_json):
            valid = state.valid_next_bytes()
            assert ord(c) in valid, (
                f"Char {i} '{c}' not valid. "
                f"Valid: {set(chr(b) for b in valid)}"
            )
            state.feed_byte(ord(c))
        assert state.is_complete()

    def test_feed_numeric_atom(self):
        """Feed a NumericAtom formula."""
        query_json = '{"bindings":[{"name":"V1","type":"Vehicle"}],"body":{"kind":"NumericAtom","signal":"speed","args":["V1"],"op":">","value":0.5}}'
        state = GrammarState()
        for i, c in enumerate(query_json):
            valid = state.valid_next_bytes()
            assert ord(c) in valid, (
                f"Char {i} '{c}' not valid. "
                f"Valid: {set(chr(b) for b in valid)}"
            )
            state.feed_byte(ord(c))
        assert state.is_complete()

    def test_feed_and_formula(self):
        """Feed an And formula with multiple items."""
        query_json = '{"bindings":[{"name":"V1","type":"Vehicle"}],"body":{"kind":"And","items":[{"kind":"EventAtom","name":"moving","args":["V1"]},{"kind":"EventAtom","name":"hard_brake","args":["V1"]}]}}'
        state = GrammarState()
        for i, c in enumerate(query_json):
            valid = state.valid_next_bytes()
            assert ord(c) in valid, (
                f"Char {i} '{c}' not valid. "
                f"Valid: {set(chr(b) for b in valid)}"
            )
            state.feed_byte(ord(c))
        assert state.is_complete()


class TestGrammarConstraints:
    """Test that the grammar enforces DSL-specific constraints."""

    def test_agent_type_constrained(self):
        """Only valid agent types should be allowed."""
        state = GrammarState()
        prefix = '{"bindings":[{"name":"V1","type":"'
        for c in prefix:
            state.feed_byte(ord(c))
        valid = state.valid_next_bytes()
        # First chars of agent types: C, P, V
        valid_chars = {chr(b) for b in valid}
        assert "V" in valid_chars  # Vehicle
        assert "P" in valid_chars  # Pedestrian
        assert "C" in valid_chars  # Cyclist
        assert "X" not in valid_chars  # Not a valid type

    def test_formula_kind_constrained(self):
        """Only valid formula kinds should be allowed."""
        state = GrammarState()
        prefix = '{"bindings":[{"name":"V1","type":"Vehicle"}],"body":{"kind":"'
        for c in prefix:
            state.feed_byte(ord(c))
        valid = state.valid_next_bytes()
        valid_chars = {chr(b) for b in valid}
        # First chars of formula kinds
        assert "E" in valid_chars  # EventAtom, Eventually
        assert "N" in valid_chars  # NumericAtom, Not
        assert "A" in valid_chars  # And, Always
        assert "X" not in valid_chars

    def test_event_macro_name_constrained(self):
        """Only valid macro names should be allowed."""
        state = GrammarState()
        prefix = '{"bindings":[{"name":"V1","type":"Vehicle"}],"body":{"kind":"EventAtom","name":"'
        for c in prefix:
            state.feed_byte(ord(c))
        valid = state.valid_next_bytes()
        valid_chars = {chr(b) for b in valid}
        # First chars of macro names
        assert "h" in valid_chars  # hard_brake
        assert "m" in valid_chars  # moving
        assert "s" in valid_chars  # stop
        assert "z" not in valid_chars  # no macro starts with z

    def test_signal_name_constrained(self):
        """Only valid signal names should be allowed."""
        state = GrammarState()
        prefix = '{"bindings":[{"name":"V1","type":"Vehicle"}],"body":{"kind":"NumericAtom","signal":"'
        for c in prefix:
            state.feed_byte(ord(c))
        valid = state.valid_next_bytes()
        valid_chars = {chr(b) for b in valid}
        assert "s" in valid_chars  # speed
        assert "a" in valid_chars  # accel
        assert "z" not in valid_chars

    def test_comparator_constrained(self):
        """Only valid comparators should be allowed."""
        state = GrammarState()
        prefix = '{"bindings":[{"name":"V1","type":"Vehicle"}],"body":{"kind":"NumericAtom","signal":"speed","args":["V1"],"op":"'
        for c in prefix:
            state.feed_byte(ord(c))
        valid = state.valid_next_bytes()
        valid_chars = {chr(b) for b in valid}
        assert ">" in valid_chars
        assert "<" in valid_chars
        assert "=" in valid_chars
        assert "!" in valid_chars
        assert "x" not in valid_chars

    def test_invalid_byte_raises(self):
        """Feeding an invalid byte should raise ValueError."""
        state = GrammarState()
        # First byte must be {
        with pytest.raises(ValueError):
            state.feed_byte(ord("["))

    def test_required_keys_must_be_present(self):
        """Object cannot close if required keys are missing."""
        state = GrammarState()
        prefix = '{"bindings":[{"name":"V1","type":"Vehicle"}]'
        for c in prefix:
            state.feed_byte(ord(c))
        valid = state.valid_next_bytes()
        # After bindings array ], we need comma for body (required)
        assert ord(",") in valid
        # Cannot close root object yet (body is required)
        assert ord("}") not in valid


class TestGrammarClone:
    """Test state cloning for token mask computation."""

    def test_clone_is_independent(self):
        state = GrammarState()
        prefix = '{"bindings":['
        for c in prefix:
            state.feed_byte(ord(c))

        clone = state.clone()
        # Feed more bytes to clone
        clone.feed_byte(ord("{"))

        # Original should still be at the same position
        valid_original = state.valid_next_bytes()
        valid_clone = clone.valid_next_bytes()
        assert valid_original != valid_clone


class TestInputDependentGrammar:
    """Test input-dependent grammar narrowing."""

    def test_allowed_var_names(self):
        """Variable names should be restricted when specified."""
        state = GrammarState(allowed_var_names=["V1", "P1"])
        prefix = '{"bindings":[{"name":"'
        for c in prefix:
            state.feed_byte(ord(c))
        valid = state.valid_next_bytes()
        valid_chars = {chr(b) for b in valid}
        assert "V" in valid_chars  # V1
        assert "P" in valid_chars  # P1
        # C would normally be valid for var names but we restricted
        assert "C" not in valid_chars

    def test_allowed_formula_kinds(self):
        """Formula kinds should be restricted when specified."""
        state = GrammarState(allowed_formula_kinds=["EventAtom", "And"])
        prefix = '{"bindings":[{"name":"V1","type":"Vehicle"}],"body":{"kind":"'
        for c in prefix:
            state.feed_byte(ord(c))
        valid = state.valid_next_bytes()
        valid_chars = {chr(b) for b in valid}
        assert "E" in valid_chars  # EventAtom
        assert "A" in valid_chars  # And
        assert "U" not in valid_chars  # Until not allowed


class TestGrammarCompleteness:
    """Test that grammar-valid strings are actually valid DSL JSON."""

    def _generate_closing(self, state: GrammarState, max_chars: int = 2000) -> str:
        """Generate a string preferring closing/terminating characters.

        Priority: closing quotes/braces/brackets > commas > others.
        This produces the shortest valid output for testing.
        """
        PRIORITY = {'"': 0, '}': 1, ']': 2, ',': 5}
        result = []
        for _ in range(max_chars):
            if state.is_complete():
                break
            valid = sorted(state.valid_next_bytes())
            if not valid:
                break
            # Pick the byte with highest priority (lowest number)
            chosen = min(valid, key=lambda b: PRIORITY.get(chr(b), 10))
            state.feed_byte(chosen)
            result.append(chr(chosen))
        return "".join(result)

    def test_closing_output_is_valid_json(self):
        """Closing-priority generation should produce valid JSON."""
        # Use only leaf formula kinds to avoid deep recursion
        state = GrammarState(
            allowed_formula_kinds=["EventAtom", "NumericAtom", "RelationalAtom", "MapAtom"]
        )
        output = self._generate_closing(state)
        parsed = json.loads(output)
        assert "bindings" in parsed
        assert "body" in parsed

    def test_closing_output_is_valid_dsl(self):
        """Closing-priority generation should produce valid DSL."""
        from intent2query.dsl.serializer import from_dict
        from intent2query.dsl.validator import validate_query

        # Use only leaf formula kinds to avoid deep recursion
        state = GrammarState(
            allowed_formula_kinds=["EventAtom", "NumericAtom"]
        )
        output = self._generate_closing(state)
        parsed = json.loads(output)
        query = from_dict(parsed)
        report = validate_query(query)
        assert report.ok, f"Validation errors: {report.errors}"
