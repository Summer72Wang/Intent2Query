"""DSL JSON Schema for Gemini structured output.

Defines the JSON Schema that constrains the LLM's output to valid
DSL AST structures. Used by Gemini's response_schema parameter.

The schema is kept as a Python dict (not a .json file) so it stays
synchronized with the DSL implementation.
"""

from __future__ import annotations


def get_dsl_response_schema() -> dict:
    """Return the JSON Schema for Gemini structured output.

    This schema defines the top-level DSL Query structure with
    bindings, optional constraints, and a formula body.

    Note: Gemini's structured output has limitations on recursive
    schemas. We use a flattened approach with 'kind' discriminators
    and represent the recursive formula as a generic object that
    we validate post-hoc.
    """
    return {
        "type": "object",
        "properties": {
            "bindings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "type": {
                            "type": "string",
                            "enum": ["Vehicle", "Pedestrian", "Cyclist"],
                        },
                    },
                    "required": ["name", "type"],
                },
            },
            "constraints": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "kind": {"type": "string"},
                        "left": {"type": "string"},
                        "right": {"type": "string"},
                    },
                    "required": ["kind", "left", "right"],
                },
            },
            "body": {
                "type": "object",
                "description": "Formula AST node. Must have a 'kind' field.",
            },
        },
        "required": ["bindings", "body"],
    }


def get_full_validation_schema() -> dict:
    """Return a more detailed schema for post-hoc validation.

    This is used after receiving the response to deeply validate
    the formula tree structure.
    """
    formula_kinds = [
        "NumericAtom", "RelationalAtom", "MapAtom", "EventAtom",
        "Not", "And", "Or", "Eventually", "Always", "Until",
    ]
    comparators = [">", ">=", "<", "<=", "==", "!="]
    agent_types = ["Vehicle", "Pedestrian", "Cyclist"]

    return {
        "formula_kinds": formula_kinds,
        "comparators": comparators,
        "agent_types": agent_types,
    }
