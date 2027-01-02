# SPDX-FileCopyrightText: 2027 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Order a closed Kit set using declared providers, not an agent-name registry."""

from __future__ import annotations

import operator
import re
from collections.abc import Mapping
from graphlib import CycleError, TopologicalSorter
from itertools import zip_longest

from ._types import Unit

_NAME = r"(?:[a-z0-9.-]+/)?[a-z0-9][a-z0-9+.-]*"
_VERSION = r"[0-9]+(?:\.[0-9A-Za-z-]+)*"
_RELATION = re.compile(rf"({_NAME})\s*(.*)")
_CONSTRAINT = re.compile(rf"(>=|<=|>|<|=)\s*({_VERSION})")
_COMPARE = {
    ">=": operator.ge,
    "<=": operator.le,
    ">": operator.gt,
    "<": operator.lt,
    "=": operator.eq,
}


def order(units: list[Unit], base_provides: Mapping[str, str]) -> tuple[list[Unit], dict[str, str]]:
    """Validate ownership, requirements, integrations and conflicts before sorting."""
    owners: dict[str, Unit | None] = {normalize(name): None for name in base_provides}
    versions = {normalize(name): version for name, version in base_provides.items()}
    offered: dict[str, str] = {}
    for unit in units:
        for item in unit.descriptor.get("provides", []):
            name, version = _provide(item, unit)
            if name in owners:
                raise ValueError(f"{unit.source}: duplicate provider of {name}")
            owners[name], versions[name], offered[name] = unit, version, version
    dependencies: dict[str, set[str]] = {unit.source: set() for unit in units}
    for unit in units:
        for field in ("requires", "integrates"):
            for requirement in unit.descriptor.get(field, []):
                name, constraints = _requirement(requirement)
                if name not in owners:
                    if field == "integrates":
                        continue
                    raise ValueError(f"{unit.source}: unsatisfied requirement {requirement}")
                if not _satisfies(versions[name], constraints):
                    raise ValueError(
                        f"{unit.source}: {requirement} is not satisfied by {versions[name] or 'unversioned provider'}"
                    )
                owner = owners[name]
                if owner is not None and owner is not unit and owner.image is not None:
                    dependencies[unit.source].add(owner.source)
        for conflict in unit.descriptor.get("conflicts", []):
            if normalize(conflict) in owners:
                raise ValueError(f"{unit.source}: conflicts with provided {conflict}")
        if unit.image is None:
            dependencies[unit.source].update(other.source for other in units if other is not unit)
    sorter = TopologicalSorter(dependencies)
    by_source = {unit.source: unit for unit in units}
    result: list[Unit] = []
    try:
        sorter.prepare()
        while sorter.is_active():
            ready = sorted(sorter.get_ready())
            result.extend(by_source[source] for source in ready)
            sorter.done(*ready)
    except CycleError as exc:
        raise ValueError(f"Kit dependency cycle: {exc}") from exc
    return result, offered


def normalize(name: str) -> str:
    """Treat bare and default-namespace names as the same capability identity."""
    if not isinstance(name, str) or not re.fullmatch(_NAME, name):
        raise ValueError(f"Invalid Kit capability name: {name!r}")
    return name.removeprefix("com.docker.kit/")


def _provide(item: str, unit: Unit) -> tuple[str, str]:
    """Prefer an explicit provide version, then the consumed tag, then descriptor version."""
    if not isinstance(item, str):
        raise ValueError(f"{unit.source}: provides must contain strings")
    name, separator, version = item.partition("@")
    if not separator:
        tag = (unit.reference or unit.source).split("@", 1)[0].rsplit("/", 1)[-1].partition(":")[2]
        version = tag if re.fullmatch(_VERSION, tag) else unit.descriptor.get("version", "")
    if version and not re.fullmatch(_VERSION, version):
        raise ValueError(f"{unit.source}: invalid provide version {version!r}")
    return normalize(name), version


def _requirement(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Decode the spec's comma-AND comparison grammar without semver reinterpretation."""
    match = _RELATION.fullmatch(text.strip())
    if match is None:
        raise ValueError(f"Invalid Kit requirement: {text!r}")
    constraints = []
    for entry in match[2].split(",") if match[2] else []:
        constraint = _CONSTRAINT.fullmatch(entry.strip())
        if constraint is None:
            raise ValueError(f"Invalid Kit version constraint: {entry!r}")
        constraints.append((constraint[1], constraint[2]))
    return normalize(match[1]), constraints


def _satisfies(version: str, constraints: list[tuple[str, str]]) -> bool:
    """Match numeric segments numerically and other segments lexically, as upstream does."""
    for op, required in constraints:
        if not version:
            return False
        comparison = 0
        for left, right in zip_longest(version.split("."), required.split("."), fillvalue=""):
            if left.isascii() and right.isascii() and left.isdigit() and right.isdigit():
                a, b = left.lstrip("0"), right.lstrip("0")
                comparison = (len(a) > len(b)) - (len(a) < len(b)) or (a > b) - (a < b)
            else:
                comparison = (left > right) - (left < right)
            if comparison:
                break
        if not _COMPARE[op](comparison, 0):
            return False
    return True
