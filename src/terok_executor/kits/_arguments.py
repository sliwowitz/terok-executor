# SPDX-FileCopyrightText: 2027 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Resolve create-phase Kit arguments without expanding shell variables or host env."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

_REFERENCE = re.compile(r"\$\{\{\s*kit\.(args|env)\.([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ARG_FIELDS = {"default", "required", "description", "enum", "pattern", "env", "buildArg"}
_EXPANSION_NODES = 100_000


def arguments(
    declarations: dict[str, Any], supplied: Mapping[str, str]
) -> tuple[dict[str, str], dict[str, str]]:
    """Validate literal create values; published build-phase arguments are already fixed."""
    if not all(isinstance(name, str) for name in {*declarations, *supplied}):
        raise ValueError("Kit argument names must be strings")
    if set(supplied) - set(declarations):
        raise ValueError(
            f"Undeclared Kit arguments: {', '.join(sorted(set(supplied) - set(declarations)))}"
        )
    values: dict[str, str] = {}
    exports: dict[str, str] = {}
    for name, declaration in declarations.items():
        if not _ENV_NAME.fullmatch(name) or not isinstance(declaration, dict):
            raise ValueError(f"Invalid Kit argument declaration: {name}")
        unknown = set(declaration) - _ARG_FIELDS
        if unknown:
            raise ValueError(f"Unknown Kit argument fields for {name}: {sorted(unknown)}")
        if type(declaration.get("required", False)) is not bool:
            raise ValueError(f"Kit argument {name} required must be boolean")
        if "enum" in declaration and (
            not isinstance(declaration["enum"], list)
            or not all(isinstance(item, str) for item in declaration["enum"])
        ):
            raise ValueError(f"Kit argument {name} enum must list strings")
        if "buildArg" in declaration:
            if name in supplied:
                raise ValueError(f"Cannot change published build argument: {name}")
            continue
        if name not in supplied and declaration.get("required"):
            raise ValueError(f"Missing required Kit argument: {name}")
        if name not in supplied and "default" not in declaration:
            continue
        value = supplied.get(name, declaration.get("default"))
        if not isinstance(value, str) or "\0" in value or "${{" in value:
            raise ValueError(f"Kit argument {name} must be a literal string")
        if "enum" in declaration and "pattern" in declaration:
            raise ValueError(f"Kit argument {name} cannot have both enum and pattern")
        if "enum" in declaration and value not in declaration["enum"]:
            raise ValueError(f"Kit argument {name} is outside its enum")
        if "pattern" in declaration:
            pattern = declaration["pattern"]
            # RE2 is the Kit contract. Reject features Python would interpret
            # differently and repeated groups that could backtrack on the host.
            if not isinstance(pattern, str) or re.search(r"\(\?|\\[1-9]|\)[*+{]", pattern):
                raise ValueError(f"Kit argument {name} uses an unsupported regex pattern")
            try:
                matches = re.fullmatch(pattern, value)
            except re.error as exc:
                raise ValueError(f"Kit argument {name} has an invalid pattern") from exc
            if matches is None:
                raise ValueError(f"Kit argument {name} does not match its pattern")
        values[name] = value
        if exported := declaration.get("env"):
            if not isinstance(exported, str) or not _ENV_NAME.fullmatch(exported):
                raise ValueError(f"Invalid exported environment name for Kit argument {name}")
            merge_env(exports, {exported: value})
    return values, exports


def expand(value: Any, namespace: str, values: Mapping[str, str], *, typed: bool = True) -> Any:
    """Expand only the named Kit namespace, leaving shell substitutions literal."""
    remaining = _EXPANSION_NODES

    def visit(node: Any, depth: int = 0) -> Any:
        nonlocal remaining
        remaining -= 1
        if remaining < 0 or depth > 64:
            raise ValueError("Kit argument expansion exceeds its structural limit")
        if isinstance(node, dict):
            if any(not isinstance(key, str) or "${{" in key for key in node):
                raise ValueError("Kit mapping keys must be literal strings")
            return {key: visit(child, depth + 1) for key, child in node.items()}
        if isinstance(node, list):
            return [visit(child, depth + 1) for child in node]
        if not isinstance(node, str):
            return node

        def substitute(match: re.Match[str]) -> str:
            if match[1] != namespace:
                return match[0]
            if match[2] not in values:
                raise ValueError(f"Unresolved kit.{namespace}.{match[2]}")
            replacement = values[match[2]]
            if "${{" in replacement or "\0" in replacement:
                raise ValueError(f"kit.{namespace}.{match[2]} must be literal")
            return replacement

        expanded = _REFERENCE.sub(substitute, node)
        if re.search(r"\$\{\{\s*kit\." + namespace + r"\b", expanded):
            raise ValueError(f"Malformed kit.{namespace} placeholder")
        # Whole argument nodes adopt scalar types in capability configuration.
        match = _REFERENCE.fullmatch(node)
        if typed and namespace == "args" and match and match[1] == namespace:
            if expanded in ("true", "false"):
                return expanded == "true"
            if re.fullmatch(r"-?(0|[1-9][0-9]*)", expanded):
                return int(expanded)
        return expanded

    return visit(value)


def merge_env(target: dict[str, str], contribution: Mapping[str, str]) -> None:
    """Reject contradictory exports instead of letting composition order choose."""
    for name, value in contribution.items():
        if name in target and target[name] != value:
            raise ValueError(f"Conflicting Kit environment variable: {name}")
        target[name] = value
