# SPDX-FileCopyrightText: 2027 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Resolved content and capability selections, independent of container mechanics."""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class KitPlan:
    """Immutable content references and a declarative, provenance-bearing launch plan.

    ``grants`` are requested network destinations, not credentials or host
    authorization. ``credential_services`` records candidates only: optional
    stock credential requests remain unselected for the native broker.
    """

    sources: tuple[str, ...]
    env: dict[str, str]
    provides: dict[str, str]
    acp: dict[str, dict[str, Any]]
    lifecycle: dict[str, list[dict[str, Any]]]
    grants: tuple[str, ...]
    mounts: tuple[dict[str, Any], ...]
    warnings: tuple[str, ...]
    credential_services: tuple[str, ...]
    selections: tuple[dict[str, Any], ...] = ()


@dataclass
class Unit:
    """A descriptor consumed once, with create values separate from image defaults."""

    source: str
    descriptor: dict[str, Any]
    reference: str = ""
    image: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    exports: dict[str, str] = field(default_factory=dict)
