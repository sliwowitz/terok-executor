# SPDX-FileCopyrightText: 2027 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Kit-backed Codex shares preferences, not another task's endpoints or daemon."""

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from terok_executor.credentials.vault_config import (
    ConfigPatchError,
    apply_shared_config_patches,
    codex_kit_volumes,
    resolve_vault_location,
)
from terok_executor.guest import CODEX_KIT_HOME, CODEX_KIT_TASK_CONFIG
from terok_executor.roster import AgentRoster

SCRIPT = Path(__file__).parents[2] / "src/terok_executor/resources/scripts/kit-codex"
REAL_CODEX = "/usr/local/lib/terok/codex-real"
PRIVATE_CHILDREN = {"app-server-control", "app-server-daemon", "packages"}


@pytest.fixture
def roster(monkeypatch):
    """Use native Codex routing, selecting auth type without opening a credential DB."""
    monkeypatch.setattr(
        "terok_executor.credentials.vault_config._stored_credential_type",
        lambda scope, _provider: "oauth" if scope == "subscription" else "api_key",
    )
    return AgentRoster.shared()


def _settings(volumes):
    """Read the host-authored per-task settings backing the read-only mount."""
    mount = next(v for v in volumes if v.container_path == CODEX_KIT_TASK_CONFIG)
    assert mount.read_only and not mount.live
    return json.loads(mount.host_path.read_text())


def test_two_tasks_keep_routes_and_process_state_separate(tmp_path, roster):
    """A different credential mode does not rewrite a live native or Kit shared profile."""
    mounts = tmp_path / "mounts"
    apply_shared_config_patches(roster, mounts, providers=frozenset({"codex"}))
    shared = mounts / roster.auth_providers["codex"].host_dir_name
    config = shared / "config.toml"
    config.write_text(config.read_text() + 'model = "user-choice"\n')
    auth = shared / "auth.json"
    auth.write_text('"must-not-copy-host-credential"')
    before = {path.name: path.read_bytes() for path in shared.iterdir()}
    first = codex_kit_volumes(roster, mounts, tmp_path / "a", credential_set="subscription")
    second = codex_kit_volumes(roster, mounts, tmp_path / "b", credential_set="api-key")
    location = resolve_vault_location()
    assert _settings(first)["openai_base_url"] == location.tls_url + "/backend-api/codex"
    assert _settings(second)["openai_base_url"] == location.url + "/v1"
    assert {path.name: path.read_bytes() for path in shared.iterdir()} == before
    for volumes in (first, second):
        children = [v for v in volumes if v.host_path.is_dir()]
        assert {Path(v.container_path).name for v in children} == PRIVATE_CHILDREN
        assert all(v.container_path.startswith(CODEX_KIT_HOME + "/") for v in children)
        assert all(not list(v.host_path.iterdir()) for v in children)
        assert all(v.container_path != CODEX_KIT_HOME + "/auth.json" for v in volumes)
    assert {v.host_path for v in first}.isdisjoint(v.host_path for v in second)


@pytest.mark.parametrize("edited", [False, True])
def test_explicit_disabled_provider_removes_only_unchanged_managed_values(tmp_path, roster, edited):
    """Unrouted Codex uses the existing native opt-out semantics, preserving manual edits."""
    mounts = tmp_path / "mounts"
    apply_shared_config_patches(roster, mounts, providers=frozenset({"codex"}))
    config = mounts / roster.auth_providers["codex"].host_dir_name / "config.toml"
    if edited:
        config.write_text('openai_base_url = "https://operator.example"\nmodel = "user"\n')
    volumes = codex_kit_volumes(
        roster, mounts, tmp_path / "task", disabled_providers=frozenset({"codex"})
    )
    assert _settings(volumes) == {}
    values = tomllib.loads(config.read_text())
    assert values == (
        {"openai_base_url": "https://operator.example", "model": "user"} if edited else {}
    )


def test_unselected_provider_leaves_shared_values_untouched(tmp_path, roster):
    """A subset filter isn't an explicit request to disable another task's shared routing."""
    volumes = codex_kit_volumes(
        roster, tmp_path / "mounts", tmp_path / "task", providers=frozenset()
    )
    assert _settings(volumes) == {}


def test_private_daemon_source_refuses_indirection(tmp_path, roster):
    """Private state cannot be redirected into a different task through a host symlink."""
    private = tmp_path / "task/codex-private"
    private.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (private / "app-server-control").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ConfigPatchError):
        codex_kit_volumes(roster, tmp_path / "mounts", tmp_path / "task")
    assert not list(outside.iterdir())


@pytest.fixture
def shim(tmp_path):
    """Invoke the actual guest shim against an argv recorder, never a vendor service."""
    home = tmp_path / "home"
    (home / ".codex").mkdir(parents=True)
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    settings = tmp_path / "settings.json"
    real = tmp_path / "codex-real"
    real.write_text(
        f"#!{sys.executable}\nimport json,sys,os\n"
        'json.dump({"argv":sys.argv[1:],"home":os.environ["CODEX_HOME"]},sys.stdout)\n'
    )
    real.chmod(0o755)
    script = tmp_path / "codex"
    script.write_text(
        SCRIPT.read_text()
        .replace(REAL_CODEX, str(real))
        .replace(CODEX_KIT_TASK_CONFIG, str(settings))
    )
    env = {"PATH": os.environ["PATH"], "HOME": str(home), "CODEX_HOME": str(runtime)}

    def run(*args):
        result = subprocess.run(
            [sys.executable, str(script), *args],
            env=env,
            text=True,
            capture_output=True,
            timeout=10,
        )
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)

    return home, runtime, settings, run


@pytest.mark.parametrize("subcommand", ["exec", "app-server"])
def test_shim_uses_global_flags_before_cli_or_acp_subcommand(shim, subcommand):
    """The real CLI receives each override before the verb; prompt and flags stay unchanged."""
    home, runtime, settings, run = shim
    settings.write_text(json.dumps({"openai_base_url": "https://task.example/v1"}))
    (home / ".codex/config.toml").write_text(
        'model = "kit-model"\nmodel_reasoning_effort = "high"\napproval_policy = "never"\n'
        'sandbox_mode = "danger-full-access"\n'
    )
    # Authentication seed is intentionally unusable; the shim never reads it.
    (home / ".codex/auth.json").mkdir()
    args = [subcommand, "--", "literal prompt ; $(must not run)"]
    reply = run(*args)
    assert reply["home"] == str(runtime)
    assert reply["argv"] == [
        "-c",
        'openai_base_url="https://task.example/v1"',
        "-c",
        'model="kit-model"',
        "-c",
        'model_reasoning_effort="high"',
        *args,
    ]


def test_shared_preferences_are_read_live_on_every_invocation(shim):
    """Task B's next client launch sees a setting saved through the shared profile in A."""
    home, runtime, settings, run = shim
    settings.write_text("{}")
    (home / ".codex/config.toml").write_text(
        'model = "kit-model"\nmodel_reasoning_effort = "high"\n'
    )
    config = runtime / "config.toml"
    config.write_text('model = "user-model"\n')
    assert run("exec")["argv"] == ["-c", 'model_reasoning_effort="high"', "exec"]
    config.write_text('model = "user-model"\nmodel_reasoning_effort = "low"\n')
    assert run("exec")["argv"] == ["exec"]


@pytest.mark.parametrize("profile_args", [["-p", "work"], ["--profile=work"], ["-pwork"]])
def test_profile_preferences_and_explicit_command_flags_win(shim, profile_args):
    """A hook default cannot silently override the selected user's model profile."""
    home, runtime, _, run = shim
    (home / ".codex/config.toml").write_text(
        'model = "kit-model"\nmodel_reasoning_effort = "high"\n'
    )
    (runtime / "config.toml").write_text(
        '[profiles.work]\nmodel = "user"\nmodel_reasoning_effort = "low"\n'
    )
    args = [*profile_args, "-c", 'model="explicit"', "exec", "prompt"]
    assert run(*args)["argv"] == args


@pytest.mark.parametrize("scope, brokered", [("api-key", True), ("subscription", False)])
def test_api_grant_independent_of_subscription_opt_in(tmp_path, roster, scope, brokered):
    """Turning off subscription support must not suppress an issued API-key route."""
    volumes = codex_kit_volumes(
        roster,
        tmp_path / "mounts",
        tmp_path / "task",
        providers=frozenset(),
        disabled_providers=frozenset({"codex"}),
        credential_set=scope,
        broker_api_key=True,
    )
    expected = resolve_vault_location().url + "/v1" if brokered else None
    assert _settings(volumes).get("openai_base_url") == expected
