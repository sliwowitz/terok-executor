# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""End-to-end tests for ``init-ssh-and-repo.sh``'s repo-sync section.

The script runs for real in a scratch ``HOME`` with ``file://`` fixture
repos and a no-op ``ensure-bridges.sh`` stub on ``PATH`` (``source``
resolves it via ``PATH`` lookup).  No podman involved — this exercises
exactly the git logic a task container runs at start.

The regression pinned here: terok-managed remotes must be re-asserted
from the launch env *before* the first fetch.  Gate URLs embed a
per-task auth token, so a workspace surviving a container recreate
holds a dead origin URL — historically only fixed up for ``file://``
gates, so the HTTP gate 403'd forever.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from terok_executor.container.cache import seed_workspace_from_clone_cache

SCRIPT = (
    Path(__file__).parents[2]
    / "src"
    / "terok_executor"
    / "resources"
    / "scripts"
    / "init-ssh-and-repo.sh"
)


def _git(*args: str | Path, cwd: Path | None = None) -> str:
    """Run a git command for fixture setup, returning stripped stdout."""
    result = subprocess.run(
        ["git", *map(str, args)],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _make_source_repo(path: Path) -> None:
    """Create a commit-bearing repo at *path* to serve as clone source."""
    _git("init", "-b", "main", path)
    (path / "file.txt").write_text("v1\n")
    _git("add", ".", cwd=path)
    _git(
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@t",
        "commit",
        "-m",
        "v1",
        cwd=path,
    )


@pytest.fixture()
def script_env(tmp_path: Path) -> dict[str, str]:
    """Minimal env the script needs: scratch HOME + stubbed ensure-bridges.sh."""
    home = tmp_path / "home"
    home.mkdir()
    stub_bin = tmp_path / "stub-bin"
    stub_bin.mkdir()
    (stub_bin / "ensure-bridges.sh").write_text("true\n")
    return {
        "HOME": str(home),
        "PATH": f"{stub_bin}:{os.environ['PATH']}",
    }


def _run_script(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SCRIPT)],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_restarted_task_reasserts_origin_before_fetch(
    tmp_path: Path, script_env: dict[str, str]
) -> None:
    """A stale origin (dead per-task gate URL) is replaced by CODE_REPO pre-fetch.

    The old origin points at a repo that no longer answers — like a gate
    URL embedding a revoked token.  Under ``set -e`` the script only
    survives if the re-assert happens before the fetch.
    """
    gate = tmp_path / "gate.git"
    _make_source_repo(gate)
    workspace = tmp_path / "workspace"
    _git("clone", gate.as_uri(), workspace)
    dead_url = (tmp_path / "gone.git").as_uri()
    _git("remote", "set-url", "origin", dead_url, cwd=workspace)

    result = _run_script({**script_env, "REPO_ROOT": str(workspace), "CODE_REPO": gate.as_uri()})

    assert result.returncode == 0, result.stderr
    assert ">> fixing origin remote" in result.stdout
    assert _git("remote", "get-url", "origin", cwd=workspace) == gate.as_uri()
    assert _git("remote", "get-url", "--push", "origin", cwd=workspace) == gate.as_uri()


def test_restarted_task_fetch_skips_secondary_remotes(
    tmp_path: Path, script_env: dict[str, str]
) -> None:
    """The init fetch targets origin only — external/gate remotes may be unreachable."""
    gate = tmp_path / "gate.git"
    _make_source_repo(gate)
    workspace = tmp_path / "workspace"
    _git("clone", gate.as_uri(), workspace)
    _git("remote", "add", "external", (tmp_path / "unreachable.git").as_uri(), cwd=workspace)

    result = _run_script({**script_env, "REPO_ROOT": str(workspace), "CODE_REPO": gate.as_uri()})

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("legacy_marker", [True, False])
def test_gate_to_online_preserves_workspace(tmp_path, script_env, legacy_marker):
    """Changing the gate token and origin cannot turn old work into a cache."""
    upstream, gate, workspace = (tmp_path / name for name in ("upstream", "gate", "workspace"))
    _make_source_repo(upstream)
    _git("clone", upstream, gate)
    _git("clone", gate.as_uri(), workspace)
    _git("switch", "-c", "wip", cwd=workspace)
    tracked = workspace / "file.txt"
    tracked.write_text("staged")
    _git("add", ".", cwd=workspace)
    tracked.write_text("unstaged")
    (workspace / "notes").write_text("private")
    if legacy_marker:
        (workspace / ".new-task-marker").touch()
    before = _git("status", "--porcelain", cwd=workspace)
    new_gate = (tmp_path / "new-gate").as_uri()
    result = _run_script(
        {
            **script_env,
            "REPO_ROOT": str(workspace),
            "CODE_REPO": upstream.as_uri(),
            "CLONE_FROM": new_gate,
            "GATE_REMOTE_URL": new_gate,
            "GIT_BRANCH": "main",
        }
    )
    assert result.returncode == 0, result.stderr
    assert _git("status", "--porcelain", cwd=workspace) == before
    assert _git("branch", "--show-current", cwd=workspace) == "wip"
    assert _git("show", ":file.txt", cwd=workspace) == "staged"
    assert tracked.read_text() == "unstaged"
    assert (workspace / "notes").read_text() == "private"
    assert _git("remote", "get-url", "origin", cwd=workspace) == upstream.as_uri()
    assert _git("remote", "get-url", "gate", cwd=workspace) == new_gate


def test_offline_initial_clone_is_not_replayed(tmp_path, script_env):
    """A retained container replays its environment, not its first clone."""
    workspace, upstream = tmp_path / "workspace", tmp_path / "offline"
    workspace.mkdir()
    env = {
        **script_env,
        "REPO_ROOT": str(workspace),
        "CODE_REPO": upstream.as_uri(),
        "TEROK_INITIAL_CLONE": "1",
        "GIT_BRANCH": "main",
    }
    result = _run_script(env)
    assert result.returncode == 0
    assert ">> init complete" in result.stdout
    assert "WARNING" in result.stderr
    _make_source_repo(upstream)
    assert _run_script(env).returncode == 0
    assert not list(workspace.iterdir())


def test_initial_clone_uses_gate_and_sets_online_origin(tmp_path, script_env):
    """An unavailable upstream still leaves a usable checkout of the requested branch."""
    workspace, gate = tmp_path / "workspace", tmp_path / "gate"
    workspace.mkdir()
    _make_source_repo(gate)
    _git("branch", "feature", cwd=gate)
    upstream = (tmp_path / "offline").as_uri()
    result = _run_script(
        {
            **script_env,
            "REPO_ROOT": str(workspace),
            "CODE_REPO": upstream,
            "CLONE_FROM": gate.as_uri(),
            "GIT_BRANCH": "feature",
            "TEROK_INITIAL_CLONE": "1",
        }
    )
    assert result.returncode == 0, result.stderr
    assert _git("branch", "--show-current", cwd=workspace) == "feature"
    assert _git("remote", "get-url", "origin", cwd=workspace) == upstream
    assert ">> init complete" in result.stdout


@pytest.mark.parametrize("empty", [False, True])
def test_recreate_does_not_clone_even_without_git(tmp_path, script_env, empty):
    """An empty or manually populated directory is not proof of a new task."""
    workspace, upstream = tmp_path / "workspace", tmp_path / "upstream"
    workspace.mkdir()
    _make_source_repo(upstream)
    if not empty:
        (workspace / "notes").write_text("keep")
    result = _run_script(
        {**script_env, "REPO_ROOT": str(workspace), "CODE_REPO": upstream.as_uri()}
    )
    assert result.returncode == 0
    assert not (workspace / ".git").exists()
    if not empty:
        assert (workspace / "notes").read_text() == "keep"


def test_seed_selects_branch_before_publishing(tmp_path):
    """Branch selection and remote setup happen on the private staging tree."""
    upstream, cache, workspace = tmp_path / "source", tmp_path / "cache", tmp_path / "workspace"
    _make_source_repo(upstream)
    _git("branch", "feature", cwd=upstream)
    _git("clone", upstream, cache / "project")
    workspace.mkdir()
    assert seed_workspace_from_clone_cache(
        workspace,
        "project",
        branch="feature",
        origin_url=upstream.as_uri(),
        cfg=SimpleNamespace(clone_cache_base_path=cache),
    )
    assert _git("branch", "--show-current", cwd=workspace) == "feature"
    assert _git("remote", "get-url", "origin", cwd=workspace) == upstream.as_uri()
    assert _git("branch", "--show-current", cwd=cache / "project") == "main"


def test_failed_fetch_does_not_prevent_readiness_or_change_branch(tmp_path, script_env):
    """An offline cached repository remains usable even with a legacy marker."""
    workspace = tmp_path / "workspace"
    _make_source_repo(workspace)
    (workspace / "notes").write_text("keep")
    (workspace / ".new-task-marker").touch()
    offline = (tmp_path / "offline").as_uri()
    _git("remote", "add", "origin", offline, cwd=workspace)
    result = _run_script({**script_env, "REPO_ROOT": str(workspace), "CODE_REPO": offline})
    assert result.returncode == 0
    assert ">> init complete" in result.stdout
    assert "WARNING: fetch failed" in result.stderr
    assert (workspace / "notes").read_text() == "keep"
