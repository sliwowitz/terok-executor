# SPDX-FileCopyrightText: 2027 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Resolve the adapter selected at image build time, never from a mutable guest file."""

from __future__ import annotations

import json
from collections.abc import Mapping

from ..guest import KIT_LABEL
from .endpoint import AcpEndpoint


def acp_from_labels(labels: Mapping[str, str]) -> dict[str, AcpEndpoint]:
    """Return one complete guest command per agent from the pinned Kit composition."""
    try:
        entries = json.loads(labels.get(KIT_LABEL, "{}")).get("acp", {})
        return {agent: _endpoint(entry) for agent, entry in entries.items()}
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid Kit ACP metadata: {exc}") from exc


def _endpoint(entry: dict) -> AcpEndpoint:
    """Preserve exec argv; only the string form requests a shell."""
    cmd = entry["command"]
    if isinstance(cmd, str) and cmd.strip():
        cmd = ["sh", "-c", cmd]
    if (
        not isinstance(cmd, list)
        or not cmd
        or not all(isinstance(arg, str) for arg in cmd)
        or not cmd[0].strip()
    ):
        raise ValueError("missing ACP command")
    env = entry.get("env", {})
    if not isinstance(env, dict) or not all(isinstance(value, str) for value in env.values()):
        raise ValueError("invalid ACP environment")
    version = entry.get("protocolVersion", 1)
    if type(version) is not int or version < 1:
        raise ValueError("ACP protocolVersion must be a positive integer")
    return AcpEndpoint(tuple(cmd), env, version)
