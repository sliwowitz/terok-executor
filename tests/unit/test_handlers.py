# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the CLI handler functions in ``commands.py``.

Each handler is invoked with the deepest collaborator mocked at the
ImageBuilder / Authenticator boundary so the test exercises the
W5.A class-API call sites added in this PR without paying for a real
podman / vault / OAuth stack.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from terok_executor.commands import (
    _build_images_with_banner,
    _handle_agents_set,
    _handle_auth,
    _handle_build,
    _handle_list,
    _handle_rm,
    _handle_start,
    _handle_stop,
    _remove_images,
)
from terok_executor.container.build import ImageBuilder, ImageSet

# ── _handle_auth ────────────────────────────────────────────


def test_handle_auth_api_key_path_stores_directly() -> None:
    """``_handle_auth(api_key=…)`` short-circuits to ``store_api_key`` without container."""
    with (
        mock.patch("terok_executor.credentials.auth.store_api_key") as store,
        mock.patch("terok_executor.credentials.auth.AUTH_PROVIDERS", {"claude": object()}),
    ):
        _handle_auth(agent="claude", api_key="sk-test-key")
    store.assert_called_once_with("claude", "sk-test-key")


def test_handle_auth_oauth_path_routes_through_authenticator() -> None:
    """``_handle_auth`` (no api_key) constructs an Authenticator and runs it."""
    with (
        mock.patch("terok_executor.credentials.auth.Authenticator") as cls,
        mock.patch("terok_executor.credentials.vault_config.write_vault_config"),
    ):
        _handle_auth(agent="claude")
    cls.assert_called_once_with("claude")
    cls.return_value.run.assert_called_once()


def test_handle_auth_device_auth_forwards_to_run() -> None:
    """``--device-auth`` rides through to ``Authenticator.run(device_auth=True)``."""
    with (
        mock.patch("terok_executor.credentials.auth.Authenticator") as cls,
        mock.patch("terok_executor.credentials.vault_config.write_vault_config"),
    ):
        _handle_auth(agent="codex", device_auth=True)
    assert cls.return_value.run.call_args.kwargs["device_auth"] is True


def test_handle_auth_api_key_and_device_auth_warns_and_takes_api_key(capsys) -> None:
    """Both flags given → API key wins, `--device-auth` is ignored with a warning."""
    with (
        mock.patch("terok_executor.credentials.auth.store_api_key") as store,
        mock.patch("terok_executor.credentials.auth.Authenticator") as cls,
        mock.patch("terok_executor.credentials.vault_config.write_vault_config"),
    ):
        _handle_auth(agent="codex", api_key="sk-test", device_auth=True)
    store.assert_called_once()  # API-key route taken
    cls.return_value.run.assert_not_called()  # no auth container
    assert "--device-auth is ignored" in capsys.readouterr().err


def test_handle_auth_empty_api_key_raises() -> None:
    """Empty api_key surfaces as a clean SystemExit, not an obscure failure."""
    with pytest.raises(SystemExit, match="cannot be empty"):
        _handle_auth(agent="claude", api_key="   ")


# ── _handle_build ───────────────────────────────────────────


def test_storage_warning_distinguishes_cached_image_from_rebuild(tmp_path: Path) -> None:
    """Reusing a v1 cache is safe; refreshing its agents starts a separate history."""
    data = tmp_path / "_opencode-data"
    data.mkdir()
    (data / "history").write_text("v1")
    builder = ImageBuilder()
    with (
        mock.patch("terok_executor.container.build._image_exists", return_value=True),
        mock.patch("terok_executor.integrations.sandbox.PodmanRuntime") as runtime,
    ):
        cached = runtime.return_value.image.return_value.inspect
        cached.return_value.labels = {}
        assert builder.storage_transition_warning(tmp_path, ("blablador",)) is None
        warning = builder.storage_transition_warning(tmp_path, ("blablador",), rebuild=True)
        assert warning and "OpenCode" in warning
        assert builder.storage_transition_warning(tmp_path, ("claude",), rebuild=True) is None
        cached.assert_called_once()
    assert not (tmp_path / "_opencode-data.g1").exists()


def test_postponing_storage_change_keeps_old_image() -> None:
    """Non-interactive builds require a deliberate opt-in to fresh storage."""
    with (
        mock.patch("terok_executor.container.build.ImageBuilder") as cls,
        mock.patch("sys.stdin.isatty", return_value=False),
    ):
        builder = cls.return_value
        builder.storage_transition_warning.return_value = "Fresh storage"
        with pytest.raises(SystemExit, match="postponed"):
            _handle_build(rebuild=True)
        builder.build_base.assert_not_called()
        _handle_build(rebuild=True, yes=True)
        builder.build_base.assert_called_once()


def test_first_run_storage_change_requires_an_explicit_answer() -> None:
    """End of input postpones an interactive build; a later yes permits it."""
    with (
        mock.patch("terok_executor.container.build.ImageBuilder") as cls,
        mock.patch("sys.stdin.isatty", return_value=True),
        mock.patch("builtins.input", side_effect=[EOFError, "yes"]),
    ):
        builder = cls.return_value
        builder.storage_transition_warning.return_value = "Fresh storage"
        with pytest.raises(SystemExit, match="postponed"):
            _build_images_with_banner("fedora:44", "rpm")
        builder.build_base.assert_not_called()
        _build_images_with_banner("fedora:44", "rpm")
        builder.build_base.assert_called_once()


def test_handle_build_routes_through_image_builder() -> None:
    """``_handle_build`` calls ``ImageBuilder(base, family).build_base()``."""
    images = ImageSet(l0="l0:tag", l1="l1:tag")
    with mock.patch("terok_executor.container.build.ImageBuilder") as cls:
        cls.return_value.storage_transition_warning.return_value = None
        cls.return_value.build_base.return_value = images
        _handle_build(base="fedora:44", family="rpm", agents="claude", sidecar=False)
    cls.assert_called_once_with("fedora:44", family="rpm")
    cls.return_value.build_base.assert_called_once()


def test_handle_build_sidecar_flag_builds_sidecar() -> None:
    """``sidecar=True`` triggers ``build_sidecar`` after the L0/L1 build."""
    images = ImageSet(l0="l0", l1="l1")
    with mock.patch("terok_executor.container.build.ImageBuilder") as cls:
        cls.return_value.storage_transition_warning.return_value = None
        cls.return_value.build_base.return_value = images
        cls.return_value.build_sidecar.return_value = "sidecar:tag"
        _handle_build(base="fedora:44", family=None, agents="all", sidecar=True)
    cls.return_value.build_sidecar.assert_called_once()


# ── _handle_agents_set ──────────────────────────────────────


def test_handle_agents_set_writes_through_config_view() -> None:
    """``_handle_agents_set`` validates then writes via ExecutorConfigView."""
    from pathlib import Path

    with (
        mock.patch(
            "terok_executor.roster.loader.AgentRoster.validate_selection", return_value=None
        ),
        mock.patch(
            "terok_executor.config_schema.ExecutorConfigView.set_image_agents",
            return_value=Path("/tmp/cfg.yml"),
        ) as setter,
    ):
        _handle_agents_set(selection="claude,codex")
    setter.assert_called_once_with("claude,codex")


# ── _build_images_with_banner ───────────────────────────────


def test_build_images_with_banner_routes_through_image_builder(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Friendly first-run wrapper calls ``ImageBuilder.build_base()``."""
    with mock.patch("terok_executor.container.build.ImageBuilder") as cls:
        cls.return_value.storage_transition_warning.return_value = None
        cls.return_value.build_base.return_value = ImageSet(l0="L0", l1="L1")
        _build_images_with_banner("fedora:44", None)
    cls.assert_called_once_with("fedora:44", family=None)
    out = capsys.readouterr().out
    assert "Building agent images" in out


# ── _remove_images ──────────────────────────────────────────


def test_remove_images_uses_image_builder_tags(fake_podman: Path) -> None:
    """``_remove_images`` resolves L0 / L1 tags via ``ImageBuilder``."""
    with mock.patch("subprocess.run") as run:
        _remove_images("fedora:44")
    run.assert_called_once()
    argv = run.call_args.args[0]
    assert argv[:4] == [str(fake_podman), "image", "rm", "--force"]
    # L0 / L1 tags come from the ImageBuilder properties.
    assert "terok-l0:fedora-44" in argv
    assert "terok-l1-cli:fedora-44" in argv


# ── lifecycle verbs: start / stop / rm ──────────────────────


@mock.patch("terok_executor.commands._setup_verdict_or_exit")
def test_handle_start_delegates_to_sandbox_start(_setup) -> None:
    """``start`` routes through the facade so host scaffolding is rebuilt."""
    with mock.patch("terok_executor.integrations.sandbox.Sandbox") as sandbox_cls:
        _handle_start(name="ctr")
    sandbox_cls.return_value.start.assert_called_once_with("ctr")


@mock.patch("terok_executor.commands._setup_verdict_or_exit")
def test_handle_start_maps_runtime_error_to_exit(_setup) -> None:
    """A failed podman start surfaces as a clean SystemExit, not a traceback."""
    with mock.patch("terok_executor.integrations.sandbox.Sandbox") as sandbox_cls:
        sandbox_cls.return_value.start.side_effect = RuntimeError("no such container")
        with pytest.raises(SystemExit, match="no such container"):
            _handle_start(name="ctr")


def test_handle_stop_stops_and_retains() -> None:
    """``stop`` halts via the facade's retain-stop with the chosen timeout."""
    with (
        mock.patch("terok_executor.integrations.sandbox.PodmanRuntime"),
        mock.patch("terok_executor.integrations.sandbox.Sandbox") as sandbox_cls,
    ):
        _handle_stop(name="ctr", timeout=5)
    sandbox_cls.return_value.stop.assert_called_once_with(["ctr"], timeout=5)


def test_handle_stop_missing_container_exits() -> None:
    """A missing container errors, exactly as ``podman stop`` treats it."""
    with (
        mock.patch("terok_executor.integrations.sandbox.PodmanRuntime"),
        mock.patch("terok_executor.integrations.sandbox.Sandbox") as sandbox_cls,
    ):
        sandbox_cls.return_value.stop.side_effect = RuntimeError("no such container: ctr")
        with pytest.raises(SystemExit, match="no such container"):
            _handle_stop(name="ctr")


def test_handle_rm_removes_container_and_host_state(tmp_path) -> None:
    """``rm`` composes container removal with both host-state sweeps."""
    removed = SimpleNamespace(name="ctr", removed=True, error=None)
    state_dir = tmp_path / "run" / "ctr"
    state_dir.mkdir(parents=True)
    with (
        mock.patch("terok_executor.integrations.sandbox.PodmanRuntime"),
        mock.patch("terok_executor.integrations.sandbox.Sandbox") as sandbox_cls,
        mock.patch("terok_executor.integrations.sandbox.remove_container_state") as state,
        mock.patch("terok_executor.paths.container_state_dir", return_value=state_dir),
    ):
        sandbox_cls.return_value.rm.return_value = [removed]
        _handle_rm(name="ctr")
    sandbox_cls.return_value.rm.assert_called_once_with(["ctr"])
    state.assert_called_once_with("ctr", cfg=sandbox_cls.return_value.config)
    assert not state_dir.exists()


def test_handle_rm_failure_exits_without_state_sweep(tmp_path) -> None:
    """A live container that can't be removed keeps its host state intact."""
    failed = SimpleNamespace(name="ctr", removed=False, error="container is in use")
    with (
        mock.patch("terok_executor.integrations.sandbox.PodmanRuntime"),
        mock.patch("terok_executor.integrations.sandbox.Sandbox") as sandbox_cls,
        mock.patch("terok_executor.integrations.sandbox.remove_container_state") as state,
    ):
        sandbox_cls.return_value.rm.return_value = [failed]
        with pytest.raises(SystemExit, match="in use"):
            _handle_rm(name="ctr")
    state.assert_not_called()


# ── list ─────────────────────────────────────────────────────


def test_handle_list_includes_named_containers(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys
) -> None:
    """Containers with --name overrides surface via their state dirs."""
    monkeypatch.setenv("TEROK_EXECUTOR_STATE_DIR", str(tmp_path))
    (tmp_path / "run" / "my-named-run").mkdir(parents=True)
    with mock.patch("terok_executor.integrations.sandbox.PodmanRuntime") as runtime_cls:
        runtime = runtime_cls.return_value
        runtime.container_states.return_value = {"terok-executor-abc": "running"}
        runtime.container.return_value.state = "exited"
        _handle_list()
    runtime.container.assert_called_once_with("my-named-run")
    out = capsys.readouterr().out
    assert "terok-executor-abc  running" in out
    assert "my-named-run  exited" in out


def test_handle_list_skips_state_dirs_without_containers(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys
) -> None:
    """A stale state dir (container removed out-of-band) is not listed."""
    monkeypatch.setenv("TEROK_EXECUTOR_STATE_DIR", str(tmp_path))
    (tmp_path / "run" / "gone").mkdir(parents=True)
    with mock.patch("terok_executor.integrations.sandbox.PodmanRuntime") as runtime_cls:
        runtime = runtime_cls.return_value
        runtime.container_states.return_value = {}
        runtime.container.return_value.state = None
        _handle_list()
    assert "No containers." in capsys.readouterr().out


def test_handle_list_reports_runtime_query_failure() -> None:
    """A failed batch query (``None``) exits with a message, not "No containers."."""
    with mock.patch("terok_executor.integrations.sandbox.PodmanRuntime") as runtime_cls:
        runtime_cls.return_value.container_states.return_value = None
        with pytest.raises(SystemExit, match="runtime unavailable"):
            _handle_list()
