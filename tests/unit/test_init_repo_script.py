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
import shutil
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
    _commit_all(path, "v1")


def _commit_all(path: Path, message: str) -> None:
    """Commit a change in a scratch repo without relying on the caller's identity."""
    _git("add", ".", cwd=path)
    _git(
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@t",
        "commit",
        "-m",
        message,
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


@pytest.mark.parametrize("prune_key", ["fetch.prune", "remote.origin.prune"])
def test_startup_fetch_updates_only_origin_tracking_refs(tmp_path, script_env, prune_key):
    """A retained refmap must never redirect startup fetches to local branches."""
    upstream, workspace = tmp_path / "source", tmp_path / "workspace"
    _make_source_repo(upstream)
    _git("clone", upstream, workspace)
    before = _git("rev-parse", "HEAD", cwd=workspace)
    _git("branch", "topic", cwd=workspace)
    _git("update-ref", "refs/remotes/origin/only-here", before, cwd=workspace)
    _git("config", prune_key, "true", cwd=workspace)
    mapping = "+refs/heads/topic:refs/heads/topic"
    _git("config", "--add", "remote.origin.fetch", mapping, cwd=workspace)
    (upstream / "file.txt").write_text("upstream change")
    _commit_all(upstream, "advance")
    _git("branch", "topic", cwd=upstream)
    result = _run_script(
        {**script_env, "REPO_ROOT": str(workspace), "CODE_REPO": upstream.as_uri()}
    )
    assert result.returncode == 0, result.stderr
    assert _git("rev-parse", "origin/topic", cwd=workspace) == _git(
        "rev-parse", "HEAD", cwd=upstream
    )
    assert _git("rev-parse", "topic", cwd=workspace) == before
    assert _git("rev-parse", "origin/only-here", cwd=workspace) == before
    assert mapping in _git("config", "--get-all", "remote.origin.fetch", cwd=workspace)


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


@pytest.mark.parametrize("branch", ["", "main"])
def test_failed_clone_cannot_clean_concurrent_writes(tmp_path, script_env, branch):
    """Run a real failing clone whose transport simulates a concurrent host writer."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    transport = tmp_path / "stub-bin" / "ssh"
    transport.write_text('#!/bin/sh\necho keep > "$REPO_ROOT/notes"\nexit 1\n')
    transport.chmod(0o700)
    result = _run_script(
        {
            **script_env,
            "REPO_ROOT": str(workspace),
            "CODE_REPO": "git@unreachable.invalid:project.git",
            "GIT_SSH_VARIANT": "ssh",
            "GIT_BRANCH": branch,
            "TEROK_INITIAL_CLONE": "1",
        }
    )
    assert result.returncode == 0
    assert "initial clone failed" in result.stderr
    assert (workspace / "notes").read_text() == "keep\n"


def test_checkout_guard_does_not_reserve_a_tracked_path(tmp_path, script_env):
    """A tracked directory with the old guard name works on first start and restart."""
    workspace, source = tmp_path / "workspace", tmp_path / "source"
    workspace.mkdir()
    _make_source_repo(source)
    tracked = Path(".terok-checkout-incomplete") / "notes"
    (source / tracked).parent.mkdir()
    (source / tracked).write_text("tracked")
    _commit_all(source, "tracked directory")
    env = {
        **script_env,
        "REPO_ROOT": str(workspace),
        "CODE_REPO": source.as_uri(),
        "TEROK_INITIAL_CLONE": "1",
    }
    for _ in range(2):
        result = _run_script(env)
        assert result.returncode == 0, result.stderr
        assert (workspace / tracked).read_text() == "tracked"
        assert not _git("status", "--porcelain", cwd=workspace)


def test_publish_never_overwrites_a_file_created_after_the_empty_check(tmp_path, script_env):
    """A collision after one move blocks readiness, even across recreation."""
    workspace, source = tmp_path / "workspace", tmp_path / "source"
    workspace.mkdir()
    _make_source_repo(source)
    (source / "aaa").write_text("first")
    _commit_all(source, "first")
    move = tmp_path / "stub-bin" / "mv"
    move.write_text('#!/bin/sh\necho keep > "$REPO_ROOT/file.txt"\nexec "$REAL_MV" "$@"\n')
    move.chmod(0o700)
    env = {
        **script_env,
        "REPO_ROOT": str(workspace),
        "CODE_REPO": source.as_uri(),
        "TEROK_INITIAL_CLONE": "1",
        "REAL_MV": shutil.which("mv"),
    }
    result = _run_script(env)
    assert result.returncode != 0
    assert ">> init complete" not in result.stdout
    assert "could not finish publishing" in result.stderr
    assert (workspace / "aaa").read_text() == "first"
    for retry in (
        env,
        {**script_env, "HOME": str(tmp_path / "new-home"), "REPO_ROOT": str(workspace)},
    ):
        result = _run_script(retry)
        assert result.returncode != 0
        assert "incomplete checkout" in result.stderr
        assert ">> init complete" not in result.stdout
    assert (workspace / "file.txt").read_text() == "keep\n"
    assert (workspace / ".git" / "terok-checkout-incomplete").is_dir()
    assert not (workspace / ".git" / "HEAD").exists()


@pytest.mark.parametrize("failure", ["included-push", "included-fetch", "locked"])
def test_unrepairable_managed_remote_blocks_readiness(tmp_path, script_env, failure):
    """Local overrides cannot neutralize an additional destination from an include."""
    source, workspace = tmp_path / "source", tmp_path / "workspace"
    _make_source_repo(source)
    url = source.as_uri()
    _git("clone", url, workspace)
    stale = (tmp_path / "stale").as_uri()
    _git("remote", "add", "gate", url, cwd=workspace)
    if failure == "locked":
        _git("remote", "set-url", "origin", stale, cwd=workspace)
        (workspace / ".git" / "config.lock").touch()
        name = "origin"
    else:
        name = "gate"
        include = tmp_path / "included"
        key = "pushurl" if failure == "included-push" else "url"
        _git("config", "--file", include, f"remote.{name}.{key}", stale)
        _git("config", "--local", "include.path", include, cwd=workspace)
    result = _run_script(
        {**script_env, "REPO_ROOT": str(workspace), "CODE_REPO": url, "GATE_REMOTE_URL": url}
    )
    assert result.returncode != 0
    assert f"cannot verify {name}" in result.stderr
    assert ">> init complete" not in result.stdout
    assert (workspace / "file.txt").read_text() == "v1\n"


@pytest.mark.parametrize("name", ["gate", "external", "origin"])
@pytest.mark.parametrize("stale_first", [False, True])
def test_managed_remote_has_only_one_push_destination(tmp_path, script_env, name, stale_first):
    """Replacing every stale push URL must not delete existing tracking refs."""
    source, workspace = tmp_path / "source", tmp_path / "workspace"
    _make_source_repo(source)
    url = source.as_uri()
    _git("clone", url, workspace)
    if name != "origin":
        _git("remote", "add", name, url, cwd=workspace)
    ref = f"refs/remotes/{name}/only-here"
    _git("update-ref", ref, "HEAD", cwd=workspace)
    destinations = [url, (tmp_path / "stale").as_uri()]
    for destination in reversed(destinations) if stale_first else destinations:
        _git("remote", "set-url", "--add", "--push", name, destination, cwd=workspace)
    result = _run_script(
        {
            **script_env,
            "REPO_ROOT": str(workspace),
            "CODE_REPO": url,
            "GATE_REMOTE_URL": url,
            "EXTERNAL_REMOTE_URL": url,
        }
    )
    assert result.returncode == 0
    assert _git("remote", "get-url", "--push", "--all", name, cwd=workspace) == url
    assert _git("rev-parse", ref, cwd=workspace) == _git("rev-parse", "HEAD", cwd=workspace)


@pytest.mark.parametrize("on_upstream", [True, False])
def test_initial_clone_looks_for_missing_gate_branch_upstream(tmp_path, script_env, on_upstream):
    """An out-of-date gate cannot silently select its default instead of the requested branch."""
    workspace, gate, upstream = (tmp_path / name for name in ("workspace", "gate", "upstream"))
    workspace.mkdir()
    _make_source_repo(gate)
    _git("clone", gate, upstream)
    if on_upstream:
        _git("branch", "feature", cwd=upstream)
    result = _run_script(
        {
            **script_env,
            "REPO_ROOT": str(workspace),
            "CODE_REPO": upstream.as_uri(),
            "CLONE_FROM": gate.as_uri(),
            "GIT_BRANCH": "feature",
            "TEROK_INITIAL_CLONE": "1",
        }
    )
    assert result.returncode == 0
    expected = "feature" if on_upstream else "main"
    assert _git("branch", "--show-current", cwd=workspace) == expected
    assert ("cloning default branch" in result.stderr) is not on_upstream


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


def test_seed_selects_branch_before_publishing(tmp_path, monkeypatch):
    """Caller Git overrides must not redirect either staged operation."""
    upstream, cache, workspace = tmp_path / "source", tmp_path / "cache", tmp_path / "workspace"
    _make_source_repo(upstream)
    _git("branch", "feature", cwd=upstream)
    _git("clone", upstream, cache / "project")
    workspace.mkdir()
    _git("remote", "add", "origin", cache.as_uri(), cwd=upstream)
    with monkeypatch.context() as caller:
        caller.setenv("GIT_DIR", str(upstream / ".git"))
        caller.setenv("GIT_WORK_TREE", str(upstream))
        caller.setenv("GIT_COMMON_DIR", str(upstream / ".git"))
        caller.setenv("GIT_INDEX_FILE", str(upstream / ".git" / "index"))
        caller.setenv("GIT_OBJECT_DIRECTORY", str(upstream / ".git" / "objects"))
        assert seed_workspace_from_clone_cache(
            workspace,
            "project",
            branch="feature",
            origin_url=upstream.as_uri(),
            cfg=SimpleNamespace(clone_cache_base_path=cache),
        )
    assert _git("branch", "--show-current", cwd=upstream) == "main"
    assert _git("remote", "get-url", "origin", cwd=upstream) == cache.as_uri()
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
