# SPDX-FileCopyrightText: 2027 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Compose public Kit content with a native workload, never a second entrypoint."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import replace
from importlib import resources
from pathlib import Path

from terok_util import GuestIdentity

from terok_executor.guest import CODEX_KIT_HOME, KIT_GUEST, KIT_LABEL
from terok_executor.kits import KitPlan, resolve_kit

_logger = logging.getLogger(__name__)
_BASE_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
_BASE_TOOLS = ("git", "bash", "coreutils", "sed", "jq", "flock", "curl", "python3")
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")


def kit_path(selection: str) -> Path:
    """Resolve the bundled shorthand or a trusted host-authored definition."""
    if selection == "codex":
        return Path(str(resources.files("terok_executor.resources") / "kits" / "codex.yaml"))
    return Path(selection).expanduser().resolve()


def kit_key(selection: str) -> str:
    """Track local definition changes without registry I/O in previews and cache checks."""
    path = kit_path(selection)
    try:
        # The path scopes local storage declarations, too.
        identity = selection if selection == "codex" else str(path)
        return hashlib.sha256(identity.encode() + b"\0" + path.read_bytes()).hexdigest()
    except OSError as exc:
        raise ValueError(f"Cannot read image.kit {path}: {exc}") from exc


def plan_image(selection: str, guest: GuestIdentity) -> KitPlan:
    """Apply workload policy after dependency ordering and argument expansion."""
    path = kit_path(selection)
    base_path = ":".join(
        [f"{guest.home}/{directory}/bin" for directory in (".npm-packages", ".local", ".opencode")]
        + [_BASE_PATH]
    )
    base_env = {"HOME": guest.home, "USER": guest.name, "PATH": base_path}
    plan = resolve_kit(
        path, base_provides={**dict.fromkeys(_BASE_TOOLS, ""), "glibc": "2.17"}, base_env=base_env
    )
    env = {k: v for k, v in plan.env.items() if base_env.get(k) != v or k == "PATH"}
    warnings = list(plan.warnings)
    acp = dict(plan.acp)
    if "codex" in plan.provides:
        if guest.home != KIT_GUEST.home or guest.name != KIT_GUEST.name:
            raise ValueError("The Codex Kit requires the agent login and /home/agent home")
        env["CODEX_HOME"] = CODEX_KIT_HOME
        env["CODEX_PATH"] = "/usr/local/bin/codex"
        # A Kit's desktop default is not the task owner's approval choice.
        if (endpoint := acp.get("codex")) and "codex-acp" in plan.provides:
            session_env = endpoint.get("env", {}).copy()
            session_env.pop("INITIAL_AGENT_MODE", None)
            acp["codex"] = {
                **endpoint,
                "command": ["terok-codex-acp", "--kit", *endpoint["command"]],
                "env": session_env,
            }
        warnings.append(
            "Codex: using terok's broker, task policy and shared profile instead of Kit login and full-access defaults"
        )
    if "opencode" in plan.provides:
        # The task policy, not a publisher's yolo default, controls permission.
        env.pop("OPENCODE_CONFIG_CONTENT", None)
        warnings.append(
            "OpenCode: using task permissions and private Kit state, not the native shared profile"
        )
    for key, value in env.items():
        if (
            not _ENV_NAME.fullmatch(key)
            or key in {"USER", "HOME", "BASH_ENV", "REPO_ROOT"}
            or key.startswith("TEROK_")
            or any(c in value for c in "\x00\r\n")
        ):
            raise ValueError(f"Unsupported or reserved Kit environment variable {key!r}")
    for warning in warnings:
        _logger.warning("%s", warning)
    return replace(plan, env=env, acp=acp, warnings=tuple(warnings))


def kit_environment(plan: KitPlan) -> dict[str, str]:
    """Quote literal Dockerfile values; only registry references are build instructions."""
    return {
        key: json.dumps(value, ensure_ascii=False).replace("$", r"\$")
        for key, value in plan.env.items()
    }


def stage_kit(context: Path, plan: KitPlan) -> dict[str, str]:
    """Keep executable lifecycle data inside the image, launch metadata in OCI labels."""
    # Hooks may read their own create-time exports, never the runtime
    # credential environment. Codex's seed and shared home are independent.
    hook_env = plan.env.copy()
    if "codex" in plan.provides:
        hook_env.pop("CODEX_HOME", None)
    (context / "kit.json").write_text(json.dumps({"lifecycle": plan.lifecycle, "env": hook_env}))
    metadata = {
        k: getattr(plan, k)
        for k in (
            "sources",
            "provides",
            "acp",
            "grants",
            "mounts",
            "warnings",
            "credential_services",
            "selections",
        )
    }
    root = any(
        item.get("user", default) != "agent"
        for phase, default in (("install", "0"), ("startup", "agent"))
        for item in plan.lifecycle[phase]
    )
    return {
        KIT_LABEL: json.dumps(metadata, separators=(",", ":")),
        "ai.terok.kit-root": str(root).lower(),
    }
