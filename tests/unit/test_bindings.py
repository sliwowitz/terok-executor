# SPDX-FileCopyrightText: 2027 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Operator host bindings retain explicit access and never create missing sources."""

from pathlib import Path

import pytest

from terok_executor.bindings import WORKSPACE_MOUNT, HostBindings
from terok_executor.integrations.sandbox import CONTAINER_RUNTIME_DIR, Sharing, VolumeSpec

_DATA = "/data"
_NESTED = "/workspace/cache"


def test_relative_sources_roundtrip_without_relabel(tmp_path: Path) -> None:
    """Project-relative files and dirs resolve once and preserve access in metadata."""
    (tmp_path / "work").mkdir()
    (tmp_path / "notes").write_text("hello")
    binds = HostBindings.resolve("work", [f"notes:{_DATA}:ro"], base_dir=tmp_path)
    assert binds.workspace == tmp_path / "work"
    assert binds.volumes[0].host_path == tmp_path / "notes"
    assert binds.volumes[0].sharing is Sharing.NONE
    assert binds.volumes[0].read_only
    assert HostBindings.restore(binds.metadata()) == binds
    assert binds.metadata()["workspace_container_path"] == WORKSPACE_MOUNT
    assert binds.metadata()["volumes"] == [f"{tmp_path / 'notes'}:{_DATA}:ro"]


@pytest.mark.parametrize(
    "options, sharing, readonly",
    [
        ("", Sharing.NONE, False),
        (":rw", Sharing.NONE, False),
        (":ro,z", Sharing.SHARED, True),
        (":rw,Z", Sharing.PRIVATE, False),
    ],
)
def test_access_and_relabel_are_explicit(
    tmp_path: Path, options: str, sharing: Sharing, readonly: bool
) -> None:
    """An explicit relabel is preserved; omitted relabel never changes host labels."""
    (bind,) = HostBindings.resolve(volumes=[f"{tmp_path}:{_DATA}{options}"]).volumes
    assert bind.sharing is sharing
    assert bind.read_only is readonly
    assert bind.live


@pytest.mark.parametrize("suffix", [":ro,rw", ":z,Z", ":ro,ro", ":U", ":", ":ro:Z"])
def test_unsupported_options_fail(tmp_path: Path, suffix: str) -> None:
    """Do not silently forward flags with unrelated host-side effects."""
    with pytest.raises(ValueError):
        HostBindings.resolve(volumes=[f"{tmp_path}:{_DATA}{suffix}"])


@pytest.mark.parametrize(
    "target",
    [
        "relative",
        "/",
        "//",
        "/data/../elsewhere",
        WORKSPACE_MOUNT,
        CONTAINER_RUNTIME_DIR,
        "/run",
        f"{CONTAINER_RUNTIME_DIR}/child",
    ],
)
def test_invalid_or_reserved_targets_fail(tmp_path: Path, target: str) -> None:
    """Operator binds cannot replace workspace or framework runtime channels."""
    with pytest.raises(ValueError):
        HostBindings.resolve(volumes=[f"{tmp_path}:{target}"])


def test_normalized_duplicate_targets_fail(tmp_path: Path) -> None:
    """Equivalent guest paths cannot grant two different sources."""
    with pytest.raises(ValueError, match="Duplicate"):
        HostBindings.resolve(volumes=[f"{tmp_path}:{_DATA}", f"{tmp_path}://data/."])


def test_missing_sources_are_not_created(tmp_path: Path) -> None:
    """Recreation fails if the operator removed the chosen source."""
    source = tmp_path / "gone"
    source.mkdir()
    saved = HostBindings.resolve(source).metadata()
    source.rmdir()
    with pytest.raises(FileNotFoundError):
        HostBindings.restore(saved)
    assert not source.exists()


def test_operator_workspace_replaces_only_managed_workspace(tmp_path: Path) -> None:
    """Explicit parent and child binds are live and ordered parent-first."""
    binds = HostBindings.resolve(tmp_path, [f"{tmp_path}:{_NESTED}:ro"])
    result = binds.apply([VolumeSpec(tmp_path, WORKSPACE_MOUNT)])
    assert [v.container_path for v in result] == [WORKSPACE_MOUNT, _NESTED]
    assert all(v.live and v.sharing is Sharing.NONE for v in result)
    assert result[1].read_only


def test_typed_volumes_are_live_and_managed_agent_mounts_protected(tmp_path: Path) -> None:
    """API callers cannot accidentally turn an explicit host grant into a sealed snapshot."""
    binds = HostBindings(volumes=(VolumeSpec(tmp_path, _DATA),))
    assert binds.apply(())[0].live
    with pytest.raises(ValueError, match="overlaps managed"):
        binds.apply([VolumeSpec(tmp_path, f"{_DATA}/agent-config")])


def test_cli_forwards_workspace_and_typed_binds(tmp_path: Path) -> None:
    """The CLI resolves host selections before invoking the runner."""
    from unittest.mock import patch

    from terok_executor.commands import _handle_run

    with (
        patch("terok_executor.commands._setup_verdict_or_exit"),
        patch("terok_executor.commands._preflight_or_exit", return_value=True),
        patch("terok_executor.container.runner.AgentRunner") as runner,
    ):
        _handle_run(
            agent="codex",
            interactive=True,
            workspace=str(tmp_path),
            volume=[f"{tmp_path}:{_DATA}:ro"],
        )
    call = runner.return_value.run_interactive.call_args
    assert call.args == ("codex", None)
    assert call.kwargs["workspace"] == tmp_path
    assert call.kwargs["volumes"][0].read_only
    assert call.kwargs["volumes"][0].live


def test_workspace_must_be_a_directory(tmp_path: Path) -> None:
    """An arbitrary file is a valid extra bind, not a designated workspace."""
    source = tmp_path / "file"
    source.write_text("keep")
    with pytest.raises(ValueError, match="directory"):
        HostBindings.resolve(source)


def test_typed_bind_cannot_hide_managed_config_via_alternate_spelling(tmp_path: Path) -> None:
    """Typed callers get the same normalized overlap checks as CLI callers."""
    binds = HostBindings(volumes=(VolumeSpec(tmp_path, f"/{_DATA}"),))
    with pytest.raises(ValueError, match="overlaps managed"):
        binds.apply([VolumeSpec(tmp_path, f"{_DATA}/agent-config")])


def test_cli_without_gate_does_not_assign_current_repo() -> None:
    """No Gate means no implicit request to initialize the current repository."""
    from unittest.mock import patch

    from terok_executor.commands import _handle_run

    with (
        patch("terok_executor.commands._setup_verdict_or_exit"),
        patch("terok_executor.commands._preflight_or_exit", return_value=True),
        patch("terok_executor.container.runner.AgentRunner") as runner,
    ):
        _handle_run(agent="codex", interactive=True, no_gate=True)
    call = runner.return_value.run_interactive.call_args
    assert call.args == ("codex", None)
    assert not call.kwargs["gate"]
