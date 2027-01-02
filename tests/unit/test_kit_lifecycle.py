# SPDX-FileCopyrightText: 2027 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Run Kit lifecycle hooks against scratch guest paths without a container runtime."""

import importlib.machinery
import importlib.util
import json
import os
import pwd
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

SCRIPT = Path(__file__).parents[2] / "src/terok_executor/resources/scripts/kit-start"
SOURCE = "registry.example/fixture@sha256:pinned"


@pytest.fixture
def lifecycle(tmp_path, monkeypatch):
    """Load the guest-only runner with all writable state under a test home."""
    loader = importlib.machinery.SourceFileLoader("kit_lifecycle_test", str(SCRIPT))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    home = tmp_path / "home"
    home.mkdir()
    user = pwd.struct_passwd(("builder", "", os.getuid(), os.getgid(), "", str(home), "/bin/sh"))
    module.PLAN = tmp_path / "kit.json"
    module.INSTALLED = tmp_path / "installed"
    monkeypatch.setattr(module, "account", lambda _user: user)
    return module, home, user


def _hook(command, phase="install", **kwargs):
    """Retain resolved source provenance on fixture hooks."""
    return {
        "command": ["sh", "-c", command],
        "user": "agent",
        "env": [],
        "source": SOURCE,
        "location": f"capabilities[0].config.{phase}[0]",
        **kwargs,
    }


def _plan(module, *, install=(), startup=(), files=()):
    """Write a host-resolved plan rather than asking the guest to parse Kits."""
    module.PLAN.write_text(
        json.dumps(
            {
                "lifecycle": {
                    "install": list(install),
                    "startup": list(startup),
                    "files": list(files),
                }
            }
        )
    )


def test_install_once_startup_every_boot_and_file_overwrite_rules(lifecycle):
    """Files precede hooks; restarts preserve install state and overwrite=false content."""
    module, home, _ = lifecycle
    files = [
        {"path": str(home / "nested/settings"), "content": "managed", "mode": "0600"},
        {"path": str(home / "keep"), "content": "default", "overwrite": False},
    ]
    files = [dict(entry, source=SOURCE, location=f"files[{i}]") for i, entry in enumerate(files)]
    _plan(
        module,
        files=files,
        install=[
            _hook('test "$(cat "$HOME/nested/settings")" = managed; printf i >> "$HOME/trace"')
        ],
        startup=[_hook('printf s >> "$HOME/trace"', "startup")],
    )
    module.main()
    assert module.INSTALLED.is_file()
    (home / "keep").write_text("operator state")
    (home / "nested/settings").write_text("changed")
    module.main()
    assert (home / "trace").read_text() == "iss"
    assert (home / "keep").read_text() == "operator state"
    assert (home / "nested/settings").read_text() == "managed"
    assert (home / "nested/settings").stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("phase", ["install", "startup"])
def test_failed_hook_stops_boot_and_names_source(lifecycle, phase):
    """Only a completed install gets a marker; a failed startup never reruns install."""
    module, home, _ = lifecycle
    hooks = {
        "install": [_hook('printf i >> "$HOME/trace"')],
        "startup": [_hook('printf s >> "$HOME/trace"', "startup")],
    }
    hooks[phase] = [_hook("exit 7", phase)]
    _plan(module, **hooks)
    with pytest.raises(
        RuntimeError, match=r"registry.example/fixture.*capabilities\[0\].*status 7"
    ):
        module.main()
    assert module.INSTALLED.exists() is (phase == "startup")
    assert (
        not (home / "trace").exists() if phase == "install" else (home / "trace").read_text() == "i"
    )


def test_hook_environment_never_inherits_runtime_tokens_or_codex_home(lifecycle, monkeypatch):
    """Even explicitly requested credentials are unavailable to unsupported Kit plumbing."""
    module, home, user = lifecycle
    monkeypatch.setenv("OPENAI_API_KEY", "real-secret")
    monkeypatch.setenv("CODEX_HOME", str(home / "runtime-codex"))
    monkeypatch.setenv("SBX_CRED_OPENAI_MODE", "oauth")
    monkeypatch.setenv("REPO_ROOT", str(home / "workspace"))
    hook = _hook(
        "true", env=["OPENAI_API_KEY", "CODEX_HOME", "SBX_CRED_OPENAI_MODE", "WORKSPACE_DIR"]
    )
    assert module.hook_env(hook, user) == {
        "PATH": module.HOOK_PATH,
        "HOME": str(home),
        "SBX_CRED_OPENAI_MODE": "none",
        "WORKSPACE_DIR": str(home / "workspace"),
    }
    monkeypatch.delenv("REPO_ROOT")
    assert module.hook_env(hook, user)["WORKSPACE_DIR"] == module.WORKSPACE


def test_root_bootstrap_drops_all_process_identity_fields(lifecycle, monkeypatch):
    """Independent UID/GID and supplementary groups are selected before a hook executes."""
    module, home, _ = lifecycle
    user = pwd.struct_passwd(("builder", "", 2301, 3402, "", str(home), "/bin/sh"))
    monkeypatch.setattr(module, "account", lambda _user: user)
    monkeypatch.setattr(module.os, "geteuid", lambda: 0)
    monkeypatch.setattr(module.os, "getgrouplist", lambda _name, _gid: [3402, 55])
    run = Mock(return_value=subprocess.CompletedProcess([], 0))
    monkeypatch.setattr(module.subprocess, "run", run)
    module.run_hooks([_hook("true")], default_user="0")
    assert run.call_args.kwargs["user"] == 2301
    assert run.call_args.kwargs["group"] == 3402
    assert run.call_args.kwargs["extra_groups"] == [3402, 55]
    assert run.call_args.kwargs["cwd"] == str(home)
    assert run.call_args.kwargs["stdin"] == subprocess.DEVNULL


def test_files_and_created_parents_remain_guest_owned_under_root(lifecycle, monkeypatch):
    """A root install phase does not make startup configuration inaccessible to the agent."""
    module, home, user = lifecycle
    monkeypatch.setattr(module.os, "geteuid", lambda: 0)
    chown = Mock()
    monkeypatch.setattr(module.os, "chown", chown)
    path = home / "nested/file"
    module.write_file({"path": str(path), "content": "value"}, user)
    assert {call.args for call in chown.call_args_list} == {
        (path.parent, user.pw_uid, user.pw_gid),
        (path, user.pw_uid, user.pw_gid),
    }


def test_wrong_user_requires_root_bootstrap(lifecycle, monkeypatch):
    """A required root hook is refused rather than silently run as the agent."""
    module, home, _ = lifecycle
    root = pwd.struct_passwd(("root", "", 0, 0, "", str(home), "/bin/sh"))
    monkeypatch.setattr(module, "account", lambda _user: root)
    monkeypatch.setattr(module.os, "geteuid", lambda: 1000)
    with pytest.raises(RuntimeError, match="root bootstrap was not selected"):
        module.run_hooks([_hook("true", user="0")], default_user="0")


def test_agent_role_resolves_selected_image_account(monkeypatch):
    """The Kit role is not a dependency on a literal account called agent."""
    loader = importlib.machinery.SourceFileLoader("kit_account_test", str(SCRIPT))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    monkeypatch.setenv("TEROK_GUEST_USER", "builder")
    lookup = Mock()
    monkeypatch.setattr(module.pwd, "getpwnam", lookup)
    module.account("agent")
    lookup.assert_called_once_with("builder")
    numeric = Mock()
    monkeypatch.setattr(module.pwd, "getpwuid", numeric)
    module.account("0")
    numeric.assert_called_once_with(0)


def test_declared_image_values_never_come_from_inherited_runtime_environment(
    lifecycle, monkeypatch
):
    """A runtime secret cannot shadow composed inputs, even when the hook names its key."""
    module, home, user = lifecycle
    monkeypatch.setenv("KIT_SETTING", "runtime-secret")
    monkeypatch.setenv("RUNTIME_ONLY", "another-secret")
    stage_env = {"KIT_SETTING": "declared-value", "PATH": "/image/bin", "HOME": "/wrong-home"}
    hook = _hook("true", env=["KIT_SETTING", "RUNTIME_ONLY", "HOME"])
    assert module.hook_env(hook, user, image_env=stage_env) == {
        "PATH": "/image/bin",
        "HOME": str(home),
        "KIT_SETTING": "declared-value",
    }


def test_stage_environment_reaches_install_and_startup_hooks(lifecycle, monkeypatch):
    """Both phases use the resolved payload rather than the enclosing process env."""
    module, home, _ = lifecycle
    monkeypatch.setenv("KIT_SETTING", "runtime-secret")
    hook = _hook('printf "%s\\n" "$KIT_SETTING" >> "$HOME/trace"', env=["KIT_SETTING"])
    _plan(module, install=[hook], startup=[hook])
    stage = json.loads(module.PLAN.read_text())
    stage["env"] = {"KIT_SETTING": "image-value", "PATH": module.HOOK_PATH}
    module.PLAN.write_text(json.dumps(stage))
    module.main()
    assert (home / "trace").read_text().splitlines() == ["image-value", "image-value"]
