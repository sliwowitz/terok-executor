# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Bind shared vendor state to the storage format promised by a built image."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from pathlib import Path

from terok_util import open_untrusted_directory

AGENTS_LABEL = "ai.terok.agents"
"""OCI label naming the roster entries baked into an L1 image."""

STORAGE_GENERATIONS_LABEL = "ai.terok.storage-generations"
"""OCI label mapping installed roster entries to their writable storage formats."""


def image_generations(labels: Mapping[str, str], supported: Mapping[str, int]) -> dict[str, int]:
    """Resolve the image's claims; a pre-contract image only understands generation zero."""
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
    """Generation zero uses the original mount; later formats get stable, disjoint stores."""
    return f"{name}.g{generation}" if generation else name


def split_directory(name: str) -> tuple[str, int]:
    """Recover the logical mount and generation from a managed directory name."""
    match = re.fullmatch(r"(.+)\.g([1-9][0-9]*)", name)
    return (match[1], int(match[2])) if match else (name, 0)


def has_previous_state(base: Path, names: list[str], generation: int) -> bool:
    """Warn while an old mount has data but its replacement does not, even after a partial setup."""
    if not generation or not names:
        return False
    try:
        with open_untrusted_directory(base) as root:
            entries = os.listdir(root)
    except FileNotFoundError:
        return False
    for entry in entries:
        name, prior = split_directory(entry)
        if name in names and prior < generation and _nonempty(base / entry):
            if not _nonempty(base / directory_name(name, generation)):
                return True
    return False


def _nonempty(path: Path) -> bool:
    """Inspect only entry names; never descend into vendor content or follow mount links."""
    try:
        with open_untrusted_directory(path) as directory, os.scandir(directory) as children:
            return next(children, None) is not None
    except FileNotFoundError:
        return False
