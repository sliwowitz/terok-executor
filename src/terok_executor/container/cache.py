# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Clone-cache workspace seeding for faster task startup.

When a project gate has been synced, a non-bare clone cache may exist on the
host.  Copying that cache into the task workspace before container
launch replaces the slow in-container ``git clone`` with a fast file
copy followed by a best-effort fetch.

The public entry point is [`seed_workspace_from_clone_cache`][terok_executor.container.cache.seed_workspace_from_clone_cache].
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from terok_util import UnsafePathError, open_untrusted_directory, require_host_tool

if TYPE_CHECKING:
    from terok_executor.integrations.sandbox import SandboxConfig

_logger = logging.getLogger(__name__)


def seed_workspace_from_clone_cache(
    workspace_path: Path,
    scope: str,
    *,
    origin_url: str | None = None,
    branch: str | None = None,
    cfg: SandboxConfig | None = None,
) -> bool:
    """Pre-populate *workspace_path* from the clone cache for *scope*.

    The caller must exclusively own a newly allocated, unmounted
    destination: publication replaces the directory inode. All Git
    commands run on a private copy of the host cache, never on a task's
    writable tree. A miss or failure leaves the workspace alone.
    """
    if (workspace_path / ".git").is_dir():
        return False

    cache_dir = _resolve_cache_dir(scope, cfg)
    if cache_dir is None or not (cache_dir / ".git").is_dir():
        return False

    try:
        with tempfile.TemporaryDirectory(prefix=".terok-seed-", dir=workspace_path.parent) as tmp:
            staged = Path(tmp)
            _copy_tree(cache_dir, staged)
            # Archive copies inherit the cache mode. Restrict access before
            # writing a per-task credential into the staged origin.
            staged.chmod(0o700)
            if not (staged / ".git").is_dir():
                return False
            if branch:
                _staged_git(staged, "switch", "--", branch)
            if origin_url:
                _staged_git(staged, "remote", "set-url", "--", "origin", origin_url)
            # rename(2) refuses to replace a nonempty directory, even if a
            # writer raced the cache copy. Never clean up the destination.
            staged.replace(workspace_path)
    except UnsafePathError:
        raise
    except (OSError, subprocess.SubprocessError) as exc:
        _logger.warning("Clone cache seed failed (%s); keeping workspace", type(exc).__name__)
        return False
    return True


# ── Private helpers ──────────────────────────────────────────────────────


def _resolve_cache_dir(scope: str, cfg: SandboxConfig | None) -> Path | None:
    """Derive the clone cache directory from config and scope."""
    if cfg is None:
        from terok_executor.integrations.sandbox import SandboxConfig as _SC

        cfg = _SC()
    cache_dir = cfg.clone_cache_base_path / scope
    return cache_dir if cache_dir.is_dir() else None


def _copy_tree(src: Path, dst: Path) -> None:
    """Copy the host cache into an empty private staging directory."""
    with open_untrusted_directory(dst, create=True) as destination:
        if os.listdir(destination):
            raise UnsafePathError(f"Refusing to seed a nonempty directory: {dst}")
    try:
        subprocess.run(
            [require_host_tool("cp"), "--reflink=auto", "-a", f"{src}/.", str(dst)],
            check=True,
            capture_output=True,
            timeout=300,
        )
    except FileNotFoundError:
        shutil.copytree(src, dst, symlinks=True, dirs_exist_ok=True)


def _staged_git(staged: Path, *args: str) -> None:
    """Keep caller repository overrides and checkout hooks out of the private copy."""
    subprocess.run(  # nosec B603 - resolved git, no shell, user values follow --
        [require_host_tool("git"), "-C", str(staged), "-c", f"core.hooksPath={os.devnull}", *args],
        env={key: value for key, value in os.environ.items() if not key.startswith("GIT_")},
        check=True,
        capture_output=True,
        timeout=30,
    )
