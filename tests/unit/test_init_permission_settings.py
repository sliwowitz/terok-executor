# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""The per-task permission block of ``init-ssh-and-repo.sh``.

Only that block runs, with Claude's managed-settings directory redirected
into ``tmp_path``: the whole script would write the real ``/etc/claude-code``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.constants import CONTAINER_CLAUDE_MANAGED_DIR

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="bash is required")

SCRIPT = (
    Path(__file__).parents[2]
    / "src"
    / "terok_executor"
    / "resources"
    / "scripts"
    / "init-ssh-and-repo.sh"
)
_BLOCK_START = 'if [[ "${TEROK_UNRESTRICTED:-}" == "1" && -d /etc/claude-code ]]; then'


def _permission_block() -> str:
    """Cut the permission block out of the script, from its guard to its ``fi``."""
    text = SCRIPT.read_text()
    start = text.index(_BLOCK_START)
    end = text.index("\nfi\n", start) + len("\nfi\n")
    return text[start:end]


def _run_block(tmp_path: Path, *, unrestricted: bool) -> Path:
    """Run the block against a scratch managed directory; return its settings path."""
    managed = tmp_path / "claude-code"
    managed.mkdir()
    block = _permission_block().replace(CONTAINER_CLAUDE_MANAGED_DIR, str(managed))
    env = {"PATH": os.environ["PATH"]}
    if unrestricted:
        env["TEROK_UNRESTRICTED"] = "1"
    subprocess.run(["bash", "-c", block], env=env, check=True)
    return managed / "managed-settings.json"


def test_unrestricted_task_grants_claude_the_whole_container(tmp_path: Path) -> None:
    """Managed settings bypass permission prompts and grant ``/`` without a trust prompt."""
    settings = json.loads(_run_block(tmp_path, unrestricted=True).read_text())
    assert settings == {
        "permissions": {"defaultMode": "bypassPermissions", "additionalDirectories": ["/"]}
    }


def test_restricted_task_grants_claude_nothing(tmp_path: Path) -> None:
    """A restricted task writes no managed settings, so no directory beyond the start one."""
    assert not _run_block(tmp_path, unrestricted=False).exists()
