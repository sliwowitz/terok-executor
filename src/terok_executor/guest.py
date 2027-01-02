# SPDX-FileCopyrightText: 2027 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Resolve the workload account before installing anything into its home."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from terok_util import GuestIdentity

DEFAULT_GUEST = GuestIdentity()
KIT_GUEST = GuestIdentity("agent", "/home/agent")
CODEX_KIT_HOME = "/var/lib/terok/codex"
CODEX_KIT_TASK_CONFIG = "/var/lib/terok/codex-task.json"
KIT_LABEL = "ai.terok.kit"


def guest_path(path: str, guest: GuestIdentity) -> str:
    """Map a bundled roster's home-relative destination, not arbitrary host bindings."""
    if path == DEFAULT_GUEST.home or path.startswith(DEFAULT_GUEST.home + "/"):
        return guest.home + path.removeprefix(DEFAULT_GUEST.home)
    return path


def image_guest(base: str, user: str | dict[str, Any] | None = None) -> GuestIdentity:
    """Use the declared account, the supported base's account, or create dev.

    A custom base may supply an account with a non-standard home and independent
    IDs. The build verifies those facts rather than changing another account.
    """
    if user is None:
        name = base.removeprefix("docker.io/").removeprefix("library/").split("@")[0]
        if name.startswith("quay.io/podman/"):
            user = "podman"
        elif re.fullmatch(r"ubuntu:(24\.04|noble|25\.\d+|26\.\d+|latest)", name):
            user = "ubuntu"
        else:
            return DEFAULT_GUEST
    fields = {"name": user} if isinstance(user, str) else dict(user)
    if "name" not in fields:
        raise ValueError("image.user needs a login name")
    fields.setdefault("home", f"/home/{fields['name']}")
    try:
        guest = GuestIdentity(**fields)
    except TypeError as exc:
        raise ValueError(f"Invalid image.user: {exc}") from exc
    # These literals appear in Dockerfile, shell, passwd and sudoers syntax.
    if (
        guest.name == "root"
        or not guest.uid
        or not guest.gid
        or not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_-]*", guest.name)
        or not re.fullmatch(r"(?:/[a-zA-Z0-9._-]+)+", guest.home)
    ):
        raise ValueError(f"Expected a non-root image account and a simple absolute home: {guest}")
    return guest


def kit_metadata(labels: Mapping[str, str]) -> dict[str, Any]:
    """Read the launch contract from the exact selected image, never from a guest file."""
    if KIT_LABEL not in labels:
        return {}
    try:
        contract = json.loads(labels[KIT_LABEL])
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid image Kit label") from exc
    if not isinstance(contract, dict) or not isinstance(contract.get("provides"), dict):
        raise ValueError("Invalid image Kit contract: expected a provides mapping")
    return contract
