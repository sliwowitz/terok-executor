# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Bind shared agent directories to the storage layout declared by an image."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping

AGENTS_LABEL = "ai.terok.agents"
"""OCI label naming the roster entries baked into an L1 image."""

STORAGE_GENERATIONS_LABEL = "ai.terok.storage-generations"
"""OCI label mapping installed roster entries to their shared storage generations."""


def image_generations(labels: Mapping[str, str], supported: Mapping[str, int]) -> dict[str, int]:
    """Resolve the image's claims; unlabelled images keep their original directories."""
    if STORAGE_GENERATIONS_LABEL not in labels:
        return dict.fromkeys(supported, 0)
    try:
        claims = json.loads(labels[STORAGE_GENERATIONS_LABEL], object_pairs_hook=_unique_entries)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {STORAGE_GENERATIONS_LABEL}: {exc}") from exc
    if not isinstance(claims, dict):
        raise ValueError(f"Invalid {STORAGE_GENERATIONS_LABEL}: expected a JSON object")
    if AGENTS_LABEL in labels:
        installed = set(filter(None, labels[AGENTS_LABEL].split(",")))
        if installed != claims.keys():
            raise ValueError(f"{STORAGE_GENERATIONS_LABEL} does not match {AGENTS_LABEL}")
    for name, generation in claims.items():
        if (
            name not in supported
            or type(generation) is not int
            or not 0 <= generation <= supported[name]
        ):
            raise ValueError(f"Unsupported storage generation for {name!r}: {generation!r}")
    return claims


def _unique_entries(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject ambiguous generation labels instead of silently taking the last value."""
    entries = dict(pairs)
    if len(entries) != len(pairs):
        raise ValueError("duplicate storage generation")
    return entries


def directory_name(name: str, generation: int) -> str:
    """Generation zero uses the original mount; later generations get separate directories."""
    return f"{name}.g{generation}" if generation else name


def has_generation_suffix(name: str) -> bool:
    """Reserve physical mount names for the image-selected storage layout."""
    return re.fullmatch(r".+\.g[1-9]\d*", name, re.ASCII) is not None
