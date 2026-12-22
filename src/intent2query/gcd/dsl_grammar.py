"""DSL JSON grammar state machine for grammar-constrained decoding.

Implements a character-level pushdown automaton (PDA) that tracks the parse
state of a DSL JSON string being generated incrementally. At each character
position, it reports the set of valid next bytes.

The grammar encodes both JSON structural syntax and DSL semantic constraints
(valid keys, node kinds, predicate names, variable names, comparators, etc.).

Design principles (following Baranowski & Hochgeschwender 2021, Geng et al. 2023):
  - Constrain decoding at the token level, not just validate outputs
  - Use an incremental parser as a completion engine
  - Make the grammar as restrictive as possible
  - Support input-dependent grammar narrowing
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Optional

from intent2query.dsl.registry import (
    EVENT_MACROS,
    MAP_PREDICATES,
    RELATIONAL_PREDICATES,
    SIGNALS,
)

# ---------------------------------------------------------------------------
# DSL vocabulary sets (derived from registry)
# ---------------------------------------------------------------------------

AGENT_TYPES = ["Cyclist", "Pedestrian", "Vehicle"]
FORMULA_KINDS = [
    "Always", "And", "EventAtom", "Eventually",
    "MapAtom", "Not", "NumericAtom", "Or",
    "RelationalAtom", "Until",
]
SIGNAL_NAMES = sorted(SIGNALS.keys())
COMPARATORS = ["!=", "<", "<=", "==", ">", ">="]
RELATIONAL_NAMES = sorted(RELATIONAL_PREDICATES.keys())
MAP_PRED_NAMES = sorted(MAP_PREDICATES.keys())
MACRO_NAMES = sorted(EVENT_MACROS.keys())

# Variable name pattern: uppercase letter followed by digits (V1, P1, C1, etc.)
_VAR_FIRST = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
_VAR_REST = set("0123456789abcdefghijklmnopqrstuvwxyz")
_DIGIT = set("0123456789")
_DIGIT_OR_DOT = _DIGIT | {"."}


# ---------------------------------------------------------------------------
# Schema definitions: what keys and value types are valid at each position
# ---------------------------------------------------------------------------

@dataclass
class StringSchema:
    """Constrains a string value to an enum or pattern."""
    enum: Optional[list[str]] = None  # if set, must be one of these
    var_name: bool = False  # if True, allow variable name pattern
    free: bool = False  # if True, any string allowed


@dataclass
class ValueSchema:
    """Describes what type of value is expected."""
    vtype: str  # "object", "array", "string", "number", "formula"
    string_schema: Optional[StringSchema] = None
    object_schema_id: Optional[str] = None  # for nested objects
    array_element: Optional["ValueSchema"] = None  # for arrays
    array_min: int = 0
    array_max: int = 20


@dataclass
class ObjectSchema:
    """Schema for a JSON object: ordered keys with value types."""
    keys: list[tuple[str, bool]]  # (key_name, required) in generation order
    values: dict[str, ValueSchema] = field(default_factory=dict)


# Build formula-kind-specific schemas
def _build_formula_schemas() -> dict[str, ObjectSchema]:
    """Build object schemas for each formula kind."""
    var_ref_array = ValueSchema(
        vtype="array",
        array_element=ValueSchema(vtype="string", string_schema=StringSchema(var_name=True)),
        array_min=0, array_max=5,
    )
    formula_val = ValueSchema(vtype="formula")
    formula_array = ValueSchema(
        vtype="array", array_element=formula_val, array_min=1, array_max=10,
    )
    interval_array = ValueSchema(
        vtype="array",
        array_element=ValueSchema(vtype="number"),
        array_min=2, array_max=2,
    )

    return {
        "NumericAtom": ObjectSchema(
            keys=[("kind", True), ("signal", True), ("args", True), ("op", True), ("value", True)],
            values={
                "kind": ValueSchema(vtype="string", string_schema=StringSchema(enum=["NumericAtom"])),
                "signal": ValueSchema(vtype="string", string_schema=StringSchema(enum=SIGNAL_NAMES)),
                "args": var_ref_array,
                "op": ValueSchema(vtype="string", string_schema=StringSchema(enum=COMPARATORS)),
                "value": ValueSchema(vtype="number"),
            },
        ),
        "RelationalAtom": ObjectSchema(
            keys=[("kind", True), ("predicate", True), ("args", True)],
            values={
                "kind": ValueSchema(vtype="string", string_schema=StringSchema(enum=["RelationalAtom"])),
                "predicate": ValueSchema(vtype="string", string_schema=StringSchema(enum=RELATIONAL_NAMES)),
                "args": var_ref_array,
            },
        ),
        "MapAtom": ObjectSchema(
            keys=[("kind", True), ("predicate", True), ("args", True)],
            values={
                "kind": ValueSchema(vtype="string", string_schema=StringSchema(enum=["MapAtom"])),
                "predicate": ValueSchema(vtype="string", string_schema=StringSchema(enum=MAP_PRED_NAMES)),
                "args": var_ref_array,
            },
        ),
        "EventAtom": ObjectSchema(
            keys=[("kind", True), ("name", True), ("args", True)],
            values={
                "kind": ValueSchema(vtype="string", string_schema=StringSchema(enum=["EventAtom"])),
                "name": ValueSchema(vtype="string", string_schema=StringSchema(enum=MACRO_NAMES)),
                "args": var_ref_array,
            },
        ),
        "Not": ObjectSchema(
            keys=[("kind", True), ("child", True)],
            values={
                "kind": ValueSchema(vtype="string", string_schema=StringSchema(enum=["Not"])),
                "child": formula_val,
            },
        ),
        "And": ObjectSchema(
            keys=[("kind", True), ("items", True)],
            values={
                "kind": ValueSchema(vtype="string", string_schema=StringSchema(enum=["And"])),
                "items": formula_array,
            },
        ),
        "Or": ObjectSchema(
            keys=[("kind", True), ("items", True)],
            values={
                "kind": ValueSchema(vtype="string", string_schema=StringSchema(enum=["Or"])),
                "items": formula_array,
            },
        ),
        "Eventually": ObjectSchema(
            keys=[("kind", True), ("interval", True), ("child", True)],
            values={
                "kind": ValueSchema(vtype="string", string_schema=StringSchema(enum=["Eventually"])),
                "interval": interval_array,
                "child": formula_val,
            },
        ),
        "Always": ObjectSchema(
            keys=[("kind", True), ("interval", True), ("child", True)],
            values={
                "kind": ValueSchema(vtype="string", string_schema=StringSchema(enum=["Always"])),
                "interval": interval_array,
                "child": formula_val,
            },
        ),
        "Until": ObjectSchema(
            keys=[("kind", True), ("interval", True), ("left", True), ("right", True)],
            values={
                "kind": ValueSchema(vtype="string", string_schema=StringSchema(enum=["Until"])),
                "interval": interval_array,
                "left": formula_val,
                "right": formula_val,
            },
        ),
    }


FORMULA_SCHEMAS = _build_formula_schemas()

# Root and sub-object schemas
BINDING_SCHEMA = ObjectSchema(
    keys=[("name", True), ("type", True)],
    values={
        "name": ValueSchema(vtype="string", string_schema=StringSchema(var_name=True)),
        "type": ValueSchema(vtype="string", string_schema=StringSchema(enum=AGENT_TYPES)),
    },
)

CONSTRAINT_SCHEMA = ObjectSchema(
    keys=[("kind", True), ("left", True), ("right", True)],
    values={
        "kind": ValueSchema(vtype="string", string_schema=StringSchema(enum=["distinct"])),
        "left": ValueSchema(vtype="string", string_schema=StringSchema(var_name=True)),
        "right": ValueSchema(vtype="string", string_schema=StringSchema(var_name=True)),
    },
)

ROOT_SCHEMA = ObjectSchema(
    keys=[("bindings", True), ("constraints", False), ("body", True)],
    values={
        "bindings": ValueSchema(
            vtype="array",
            array_element=ValueSchema(vtype="object", object_schema_id="binding"),
            array_min=1, array_max=3,
        ),
        "constraints": ValueSchema(
            vtype="array",
            array_element=ValueSchema(vtype="object", object_schema_id="constraint"),
            array_min=0, array_max=3,
        ),
        "body": ValueSchema(vtype="formula"),
    },
)

OBJECT_SCHEMAS: dict[str, ObjectSchema] = {
    "root": ROOT_SCHEMA,
    "binding": BINDING_SCHEMA,
    "constraint": CONSTRAINT_SCHEMA,
    **FORMULA_SCHEMAS,
}


# ---------------------------------------------------------------------------
# Grammar state machine
# ---------------------------------------------------------------------------

@dataclass
class _ObjFrame:
    """Stack frame for an object being parsed."""
    schema: ObjectSchema
    keys_done: list[str] = field(default_factory=list)
    current_key: str = ""
    formula_kind: str = ""  # set when "kind" value is read in formula objects
    is_formula: bool = False


@dataclass
class _ArrFrame:
    """Stack frame for an array being parsed."""
    element_schema: ValueSchema
    count: int = 0
    min_elements: int = 0
    max_elements: int = 20


class GrammarState:
    """Pushdown automaton for DSL JSON grammar-constrained decoding.

    Tracks the incremental parse state of a DSL JSON string and reports
    valid next bytes at each position. Used by the constrained decoder
    to mask LLM logits.

    Usage::

        state = GrammarState()
        while not state.is_complete():
            valid = state.valid_next_bytes()
            # ... select byte from valid set ...
            state.feed_byte(chosen_byte)
    """

    def __init__(
        self,
        *,
        max_formula_depth: int = 5,
        allowed_var_names: Optional[list[str]] = None,
        allowed_formula_kinds: Optional[list[str]] = None,
    ):
        self._max_depth = max_formula_depth
        self._formula_depth = 0
        self._allowed_vars = allowed_var_names
        self._allowed_kinds = allowed_formula_kinds or FORMULA_KINDS

        # Parse state
        self._stack: list[_ObjFrame | _ArrFrame] = []
        self._phase = "expect_value"
        self._value_schema = ValueSchema(vtype="object", object_schema_id="root")
        self._str_buf = ""
        self._str_schema: Optional[StringSchema] = None
        self._num_buf = ""
        self._done = False

    # -- Public API ----------------------------------------------------------

    def valid_next_bytes(self) -> frozenset[int]:
        """Return the set of byte values (0-255) that are valid next."""
        if self._done:
            return frozenset()
        handler = _PHASE_VALID.get(self._phase)
        if handler:
            return handler(self)
        return frozenset()

    def feed_byte(self, b: int) -> None:
        """Consume one byte and advance state. Raises ValueError if invalid."""
        if self._done:
            raise ValueError("Grammar complete, cannot feed more bytes")
        c = chr(b)
        handler = _PHASE_FEED.get(self._phase)
        if handler:
            handler(self, c)
        else:
            raise ValueError(f"Unknown phase: {self._phase}")

    def is_complete(self) -> bool:
        return self._done

    def clone(self) -> "GrammarState":
        return copy.deepcopy(self)

    # -- Phase: expect_value -------------------------------------------------

    def _valid_expect_value(self) -> frozenset[int]:
        vt = self._value_schema.vtype
        if vt == "object" or vt == "formula":
            return frozenset({ord("{")})
        if vt == "array":
            return frozenset({ord("[")})
        if vt == "string":
            return frozenset({ord('"')})
        if vt == "number":
            return frozenset({ord(c) for c in "0123456789-"})
        return frozenset()

    def _feed_expect_value(self, c: str) -> None:
        vt = self._value_schema.vtype
        if c == "{" and vt in ("object", "formula"):
            self._enter_object()
        elif c == "[" and vt == "array":
            self._enter_array()
        elif c == '"' and vt == "string":
            self._str_buf = ""
            self._str_schema = self._value_schema.string_schema
            self._phase = "in_string"
        elif c in "0123456789-" and vt == "number":
            self._num_buf = c
            self._phase = "in_number"
        else:
            raise ValueError(f"Unexpected '{c}' in expect_value (vtype={vt})")

    # -- Phase: in_string ----------------------------------------------------

    def _valid_in_string(self) -> frozenset[int]:
        ss = self._str_schema
        if ss and ss.enum is not None:
            # Constrain to enum prefixes
            valid = set()
            for opt in ss.enum:
                if opt.startswith(self._str_buf) and len(opt) > len(self._str_buf):
                    valid.add(ord(opt[len(self._str_buf)]))
            # Also allow closing quote if buffer matches an option
            if self._str_buf in ss.enum:
                valid.add(ord('"'))
            return frozenset(valid)
        if ss and ss.var_name:
            valid = set()
            if self._allowed_vars is not None:
                # Constrained variable names
                for v in self._allowed_vars:
                    if v.startswith(self._str_buf) and len(v) > len(self._str_buf):
                        valid.add(ord(v[len(self._str_buf)]))
                if self._str_buf in self._allowed_vars:
                    valid.add(ord('"'))
            else:
                # Pattern: [A-Z][0-9a-z]*
                if len(self._str_buf) == 0:
                    valid = {ord(c) for c in _VAR_FIRST}
                else:
                    valid = {ord(c) for c in _VAR_REST} | {ord('"')}
            return frozenset(valid)
        # Free string (shouldn't occur in DSL, but handle gracefully)
        valid = set(range(0x20, 0x7F)) - {ord("\\"), ord('"')}
        valid.add(ord('"'))
        return frozenset(valid)

    def _feed_in_string(self, c: str) -> None:
        if c == '"':
            # End of string
            self._complete_value()
        else:
            self._str_buf += c

    # -- Phase: in_number ----------------------------------------------------

    def _valid_in_number(self) -> frozenset[int]:
        buf = self._num_buf
        valid = set()
        # Digits are almost always valid in a number
        if buf == "-" or buf == "" or buf[-1] in "0123456789.eE+-":
            valid |= {ord(c) for c in _DIGIT}
        # Decimal point: only if no dot yet and we have digits
        if "." not in buf and "e" not in buf.lower() and any(c in _DIGIT for c in buf):
            valid.add(ord("."))
        # End: the number is complete if it forms a valid number
        if self._is_valid_number(buf):
            end_chars = self._valid_after_value_chars()
            valid |= {ord(c) for c in end_chars}
        return frozenset(valid)

    def _feed_in_number(self, c: str) -> None:
        if c in "0123456789.eE+-":
            self._num_buf += c
        else:
            # Number ends. Don't consume the char; complete value and re-feed.
            if not self._is_valid_number(self._num_buf):
                raise ValueError(f"Invalid number: {self._num_buf}")
            self._complete_value()
            # Re-feed the non-number char in the new phase
            self.feed_byte(ord(c))

    @staticmethod
    def _is_valid_number(s: str) -> bool:
        if not s or s == "-" or s == ".":
            return False
        try:
            float(s)
            return True
        except ValueError:
            return False

    # -- Phase: obj_key_or_end -----------------------------------------------

    def _valid_obj_key_or_end(self) -> frozenset[int]:
        frame = self._stack[-1]
        assert isinstance(frame, _ObjFrame)
        valid = set()
        # Can we close the object? Only if all required keys are done
        remaining_required = [
            k for k, req in frame.schema.keys if req and k not in frame.keys_done
        ]
        if not remaining_required:
            valid.add(ord("}"))
        # Can we add a key? Only if there are keys left
        remaining = [k for k, _ in frame.schema.keys if k not in frame.keys_done]
        if remaining:
            valid.add(ord('"'))
        return frozenset(valid)

    def _feed_obj_key_or_end(self, c: str) -> None:
        if c == "}":
            self._exit_container()
        elif c == '"':
            self._str_buf = ""
            # Schema for key selection
            frame = self._stack[-1]
            assert isinstance(frame, _ObjFrame)
            remaining = [k for k, _ in frame.schema.keys if k not in frame.keys_done]
            self._str_schema = StringSchema(enum=remaining)
            self._phase = "in_obj_key"
        else:
            raise ValueError(f"Unexpected '{c}' in obj_key_or_end")

    # -- Phase: in_obj_key ---------------------------------------------------

    def _valid_in_obj_key(self) -> frozenset[int]:
        # Same as enum string
        ss = self._str_schema
        valid = set()
        if ss and ss.enum:
            for opt in ss.enum:
                if opt.startswith(self._str_buf) and len(opt) > len(self._str_buf):
                    valid.add(ord(opt[len(self._str_buf)]))
            if self._str_buf in ss.enum:
                valid.add(ord('"'))
        return frozenset(valid)

    def _feed_in_obj_key(self, c: str) -> None:
        if c == '"':
            # Key complete
            frame = self._stack[-1]
            assert isinstance(frame, _ObjFrame)
            frame.current_key = self._str_buf
            frame.keys_done.append(self._str_buf)
            self._phase = "obj_colon"
        else:
            self._str_buf += c

    # -- Phase: obj_colon ----------------------------------------------------

    def _valid_obj_colon(self) -> frozenset[int]:
        return frozenset({ord(":")})

    def _feed_obj_colon(self, c: str) -> None:
        if c == ":":
            frame = self._stack[-1]
            assert isinstance(frame, _ObjFrame)
            key = frame.current_key
            # Determine value schema
            if frame.is_formula and key == "kind":
                # Formula kind: enum of allowed formula kinds
                self._value_schema = ValueSchema(
                    vtype="string",
                    string_schema=StringSchema(enum=self._allowed_kinds),
                )
            elif frame.is_formula and frame.formula_kind:
                # Look up field schema from the resolved formula schema
                fschema = FORMULA_SCHEMAS.get(frame.formula_kind)
                if fschema and key in fschema.values:
                    self._value_schema = fschema.values[key]
                else:
                    raise ValueError(f"Unknown field {key} for {frame.formula_kind}")
            elif key in frame.schema.values:
                self._value_schema = frame.schema.values[key]
            else:
                raise ValueError(f"No schema for key {key}")
            self._phase = "expect_value"
        else:
            raise ValueError(f"Expected ':' got '{c}'")

    # -- Phase: obj_comma_or_end ---------------------------------------------

    def _valid_obj_comma_or_end(self) -> frozenset[int]:
        frame = self._stack[-1]
        assert isinstance(frame, _ObjFrame)
        valid = set()
        remaining_required = [
            k for k, req in frame.schema.keys if req and k not in frame.keys_done
        ]
        if not remaining_required:
            valid.add(ord("}"))
        remaining = [k for k, _ in frame.schema.keys if k not in frame.keys_done]
        if remaining:
            valid.add(ord(","))
        return frozenset(valid)

    def _feed_obj_comma_or_end(self, c: str) -> None:
        if c == "}":
            self._exit_container()
        elif c == ",":
            self._phase = "obj_next_key"
        else:
            raise ValueError(f"Expected ',' or '}}' got '{c}'")

    # -- Phase: obj_next_key (expecting " after ,) --------------------------

    def _valid_obj_next_key(self) -> frozenset[int]:
        return frozenset({ord('"')})

    def _feed_obj_next_key(self, c: str) -> None:
        if c == '"':
            self._str_buf = ""
            frame = self._stack[-1]
            assert isinstance(frame, _ObjFrame)
            remaining = [k for k, _ in frame.schema.keys if k not in frame.keys_done]
            self._str_schema = StringSchema(enum=remaining)
            self._phase = "in_obj_key"
        else:
            raise ValueError(f"Expected '\"' got '{c}'")

    # -- Phase: arr_val_or_end -----------------------------------------------

    def _valid_arr_val_or_end(self) -> frozenset[int]:
        frame = self._stack[-1]
        assert isinstance(frame, _ArrFrame)
        valid = set()
        if frame.count >= frame.min_elements:
            valid.add(ord("]"))
        if frame.count < frame.max_elements:
            # Can add element; determine what byte starts a value
            self._value_schema = frame.element_schema
            valid |= set(self._valid_expect_value())
        return frozenset(valid)

    def _feed_arr_val_or_end(self, c: str) -> None:
        if c == "]":
            self._exit_container()
        else:
            frame = self._stack[-1]
            assert isinstance(frame, _ArrFrame)
            if frame.count >= frame.max_elements:
                raise ValueError(
                    f"Array max elements ({frame.max_elements}) exceeded"
                )
            self._value_schema = frame.element_schema
            self._phase = "expect_value"
            self.feed_byte(ord(c))  # re-feed to expect_value

    # -- Phase: arr_comma_or_end ---------------------------------------------

    def _valid_arr_comma_or_end(self) -> frozenset[int]:
        frame = self._stack[-1]
        assert isinstance(frame, _ArrFrame)
        valid = set()
        if frame.count >= frame.min_elements:
            valid.add(ord("]"))
        if frame.count < frame.max_elements:
            valid.add(ord(","))
        return frozenset(valid)

    def _feed_arr_comma_or_end(self, c: str) -> None:
        if c == "]":
            self._exit_container()
        elif c == ",":
            frame = self._stack[-1]
            assert isinstance(frame, _ArrFrame)
            if frame.count >= frame.max_elements:
                raise ValueError(
                    f"Array max elements ({frame.max_elements}) exceeded"
                )
            self._value_schema = frame.element_schema
            self._phase = "expect_value"
        else:
            raise ValueError(f"Expected ',' or ']' got '{c}'")

    # -- Container management ------------------------------------------------

    def _enter_object(self) -> None:
        vs = self._value_schema
        if vs.vtype == "formula":
            self._formula_depth += 1
            # Determine allowed kinds: at max depth, only leaf kinds (no nesting)
            _LEAF_KINDS = {"NumericAtom", "RelationalAtom", "MapAtom", "EventAtom"}
            if self._formula_depth >= self._max_depth:
                allowed = [k for k in self._allowed_kinds if k in _LEAF_KINDS]
            else:
                allowed = list(self._allowed_kinds)
            # Start a formula object; kind is the first key
            # We use a generic schema; once kind is known, we specialize
            generic = ObjectSchema(
                keys=[("kind", True)],  # Only kind initially
                values={
                    "kind": ValueSchema(
                        vtype="string",
                        string_schema=StringSchema(enum=allowed),
                    ),
                },
            )
            frame = _ObjFrame(schema=generic, is_formula=True)
            self._stack.append(frame)
        else:
            schema_id = vs.object_schema_id or "root"
            schema = OBJECT_SCHEMAS[schema_id]
            frame = _ObjFrame(schema=schema)
            self._stack.append(frame)
        self._phase = "obj_key_or_end"

    def _enter_array(self) -> None:
        vs = self._value_schema
        elem = vs.array_element or ValueSchema(vtype="string", string_schema=StringSchema(free=True))
        frame = _ArrFrame(
            element_schema=elem,
            min_elements=vs.array_min,
            max_elements=vs.array_max,
        )
        self._stack.append(frame)
        self._phase = "arr_val_or_end"

    def _exit_container(self) -> None:
        frame = self._stack.pop()
        if isinstance(frame, _ObjFrame) and frame.is_formula:
            self._formula_depth -= 1
        self._complete_value()

    def _complete_value(self) -> None:
        """Called when a value (string, number, object, array) is complete."""
        if not self._stack:
            self._done = True
            self._phase = "done"
            return
        top = self._stack[-1]
        if isinstance(top, _ObjFrame):
            # Check if this was the "kind" field of a formula
            if top.is_formula and top.current_key == "kind" and not top.formula_kind:
                kind = self._str_buf
                top.formula_kind = kind
                # Specialize schema based on kind
                fschema = FORMULA_SCHEMAS.get(kind)
                if fschema:
                    # Add remaining keys from the kind-specific schema
                    for k, req in fschema.keys:
                        if k != "kind" and k not in [kk for kk, _ in top.schema.keys]:
                            top.schema.keys.append((k, req))
                    top.schema.values.update(fschema.values)
            self._phase = "obj_comma_or_end"
        elif isinstance(top, _ArrFrame):
            top.count += 1
            self._phase = "arr_comma_or_end"
        else:
            raise ValueError(f"Unexpected stack frame: {type(top)}")

    def _valid_after_value_chars(self) -> set[str]:
        """Return chars valid after the current value completes."""
        if not self._stack:
            return set()  # root value complete
        top = self._stack[-1]
        if isinstance(top, _ObjFrame):
            # After value in object: , or }
            remaining_req = [
                k for k, req in top.schema.keys if req and k not in top.keys_done
            ]
            chars = set()
            if not remaining_req:
                chars.add("}")
            remaining = [k for k, _ in top.schema.keys if k not in top.keys_done]
            if remaining:
                chars.add(",")
            return chars
        if isinstance(top, _ArrFrame):
            chars = set()
            if top.count + 1 >= top.min_elements:
                chars.add("]")
            if top.count + 1 < top.max_elements:
                chars.add(",")
            return chars
        return set()


# Phase dispatch tables
_PHASE_VALID: dict[str, Any] = {
    "expect_value": GrammarState._valid_expect_value,
    "in_string": GrammarState._valid_in_string,
    "in_number": GrammarState._valid_in_number,
    "obj_key_or_end": GrammarState._valid_obj_key_or_end,
    "in_obj_key": GrammarState._valid_in_obj_key,
    "obj_colon": GrammarState._valid_obj_colon,
    "obj_comma_or_end": GrammarState._valid_obj_comma_or_end,
    "obj_next_key": GrammarState._valid_obj_next_key,
    "arr_val_or_end": GrammarState._valid_arr_val_or_end,
    "arr_comma_or_end": GrammarState._valid_arr_comma_or_end,
}

_PHASE_FEED: dict[str, Any] = {
    "expect_value": GrammarState._feed_expect_value,
    "in_string": GrammarState._feed_in_string,
    "in_number": GrammarState._feed_in_number,
    "obj_key_or_end": GrammarState._feed_obj_key_or_end,
    "in_obj_key": GrammarState._feed_in_obj_key,
    "obj_colon": GrammarState._feed_obj_colon,
    "obj_comma_or_end": GrammarState._feed_obj_comma_or_end,
    "obj_next_key": GrammarState._feed_obj_next_key,
    "arr_val_or_end": GrammarState._feed_arr_val_or_end,
    "arr_comma_or_end": GrammarState._feed_arr_comma_or_end,
}
