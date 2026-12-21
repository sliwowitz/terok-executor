# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Tests for clone-cache workspace seeding."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from terok_executor.container.cache import (
    _copy_tree,
    _resolve_cache_dir,
    seed_workspace_from_clone_cache,
)


class TestResolveCacheDir:
    """Verify cache directory resolution."""

    def test_returns_path_when_exists(self, tmp_path: Path) -> None:
        cache_base = tmp_path / "clone-cache"
        proj_cache = cache_base / "myproj"
        proj_cache.mkdir(parents=True)

        cfg = SimpleNamespace(clone_cache_base_path=cache_base)
        assert _resolve_cache_dir("myproj", cfg) == proj_cache

    def test_returns_none_when_missing(self, tmp_path: Path) -> None:
        cfg = SimpleNamespace(clone_cache_base_path=tmp_path / "clone-cache")
        assert _resolve_cache_dir("no-such-scope", cfg) is None


class TestCopyTree:
    """Verify copy with reflink fallback."""

    def test_uses_cp_reflink(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        dst = tmp_path / "dst"
        src.mkdir()
        dst.mkdir()

        with patch("terok_executor.container.cache.subprocess.run") as mock_run:
            mock_run.return_value.returncode = 0
            _copy_tree(src, dst)

        cmd = mock_run.call_args[0][0]
        assert "--reflink=auto" in cmd

    def test_falls_back_to_shutil(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        dst = tmp_path / "dst"
        src.mkdir()
        dst.mkdir()
        (src / "file.txt").write_text("hello")

        with patch(
            "terok_executor.container.cache.subprocess.run",
            side_effect=FileNotFoundError("cp"),
        ):
            _copy_tree(src, dst)

        assert (dst / "file.txt").read_text() == "hello"


class TestSeedWorkspaceFromCloneCache:
    """Verify the public seed entry point."""

    def test_seeds_from_cache(self, tmp_path: Path) -> None:
        cache_base = tmp_path / "clone-cache"
        cache_dir = cache_base / "proj"
        cache_dir.mkdir(parents=True)
        (cache_dir / ".git").mkdir()
        (cache_dir / ".git" / "HEAD").write_text("ref: refs/heads/main")
        (cache_dir / "README.md").write_text("# Hello")

        ws = tmp_path / "workspace"
        ws.mkdir()

        cfg = SimpleNamespace(clone_cache_base_path=cache_base)

        with (
            patch("terok_executor.container.cache._copy_tree") as mock_copy,
            patch("terok_executor.container.cache._staged_git") as staged_git,
        ):
            # Simulate _copy_tree creating .git in workspace
            def fake_copy(src, dst):
                (dst / ".git").mkdir(parents=True, exist_ok=True)

            mock_copy.side_effect = fake_copy
            result = seed_workspace_from_clone_cache(
                ws, "proj", origin_url="git@github.com:org/repo.git", cfg=cfg
            )

        assert result is True
        mock_copy.assert_called_once()
        staged = mock_copy.call_args.args[1]
        assert staged != ws
        staged_git.assert_called_once_with(
            staged, "remote", "set-url", "--", "origin", "git@github.com:org/repo.git"
        )
        assert (ws / ".git").is_dir()

    def test_incomplete_cache_copy_is_not_published(self, tmp_path: Path) -> None:
        """A missing .git in staging must not turn a partial checkout into a seed."""
        cache = tmp_path / "cache"
        (cache / "project" / ".git").mkdir(parents=True)
        workspace = tmp_path / "workspace"
        workspace.mkdir()

        def copy_without_git(src, staged):
            (staged / "partial").touch()

        with patch("terok_executor.container.cache._copy_tree", side_effect=copy_without_git):
            assert not seed_workspace_from_clone_cache(
                workspace, "project", cfg=SimpleNamespace(clone_cache_base_path=cache)
            )
        assert not list(workspace.iterdir())

    def test_skips_when_git_exists(self, tmp_path: Path) -> None:
        ws = tmp_path / "workspace"
        ws.mkdir()
        (ws / ".git").mkdir()

        cfg = SimpleNamespace(clone_cache_base_path=tmp_path / "clone-cache")
        assert seed_workspace_from_clone_cache(ws, "proj", cfg=cfg) is False

    def test_skips_when_no_cache(self, tmp_path: Path) -> None:
        ws = tmp_path / "workspace"
        ws.mkdir()

        cfg = SimpleNamespace(clone_cache_base_path=tmp_path / "clone-cache")
        assert seed_workspace_from_clone_cache(ws, "proj", cfg=cfg) is False

    def test_cleans_up_on_failure(self, tmp_path: Path) -> None:
        cache_base = tmp_path / "clone-cache"
        cache_dir = cache_base / "proj"
        cache_dir.mkdir(parents=True)
        (cache_dir / ".git").mkdir()

        ws = tmp_path / "workspace"
        ws.mkdir()

        cfg = SimpleNamespace(clone_cache_base_path=cache_base)

        def partial_copy(src, dst):
            """Simulate a partial copy that leaves files before failing."""
            (dst / "README.md").write_text("partial")
            raise OSError("disk full")

        with patch("terok_executor.container.cache._copy_tree", side_effect=partial_copy):
            result = seed_workspace_from_clone_cache(ws, "proj", cfg=cfg)

        assert result is False
        # Entire workspace must be empty for fallback clone
        assert not any(ws.iterdir())


def test_fallback_refuses_existing_destination_symlink(tmp_path):
    """The shutil fallback cannot copy through task-planted destination links."""
    import pytest
    from terok_util import UnsafePathError

    source = tmp_path / "source"
    source.mkdir()
    (source / "file").write_text("Replacement")
    target = tmp_path / "target"
    target.mkdir()
    outside = tmp_path / "outside"
    outside.write_text("Unchanged")
    (target / "file").symlink_to(outside)
    with patch("terok_executor.container.cache.subprocess.run", side_effect=FileNotFoundError):
        with pytest.raises(UnsafePathError, match="nonempty"):
            _copy_tree(source, target)
    assert outside.read_text() == "Unchanged"


def test_fallback_preserves_source_symlinks_instead_of_dereferencing(tmp_path):
    """A repository symlink is copied as a symlink, not as outside file contents."""
    source = tmp_path / "source"
    source.mkdir()
    outside = tmp_path / "outside"
    outside.write_text("Private")
    (source / "link").symlink_to(outside)
    target = tmp_path / "target"
    target.mkdir()
    with patch("terok_executor.container.cache.subprocess.run", side_effect=FileNotFoundError):
        _copy_tree(source, target)
    assert (target / "link").is_symlink()


def test_publish_never_replaces_concurrent_work(tmp_path):
    """Files arriving while a seed is being prepared survive the failed publish."""
    cache = tmp_path / "cache"
    (cache / "project" / ".git").mkdir(parents=True)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    notes = workspace / "notes"

    def concurrent_write(src, staged):
        (staged / ".git").mkdir()
        notes.write_text("keep")

    with patch("terok_executor.container.cache._copy_tree", side_effect=concurrent_write):
        assert not seed_workspace_from_clone_cache(
            workspace, "project", cfg=SimpleNamespace(clone_cache_base_path=cache)
        )
    assert notes.read_text() == "keep"
    assert not (workspace / ".git").exists()
