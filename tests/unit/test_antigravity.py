# SPDX-FileCopyrightText: 2026 Tim Hanel
# SPDX-License-Identifier: Apache-2.0

"""Antigravity: where its two credentials may go, and how the shim picks one."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from terok_executor.container.env import _materialize_exposed_providers, _shared_config_mounts
from terok_executor.credentials.auth import (
    _capture_credentials,
    exposed_logins,
    prepare_login_session,
)
from terok_executor.credentials.extractors import extract_credential
from terok_executor.credentials.vendor_files import ANTIGRAVITY_SESSION_FILE, ANTIGRAVITY_TOKEN_FILE
from terok_executor.provider.wrappers import EXPOSED_LOGINS_ENV
from terok_executor.roster.loader import AgentRoster

_EXPOSED = frozenset({"antigravity"})
_SHIM = Path(__file__).parents[2] / "src/terok_executor/resources/scripts/terok-agy"


def _write_login(base: Path, refresh_token: str = "refresh") -> bytes:
    """Write a token file shaped like the one ``agy login`` leaves behind."""
    token = {"access_token": "real-access", "refresh_token": refresh_token}
    path = base / ANTIGRAVITY_TOKEN_FILE
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"token": token, "auth_method": "consumer"}))
    (base / ANTIGRAVITY_SESSION_FILE).touch()
    return path.read_bytes()


class TestLoginStaysOutOfTheVault:
    """The Google login works in exposed mode only."""

    def test_login_is_refused_without_exposed_mode(self, tmp_path: Path) -> None:
        auth = AgentRoster.shared().auth_providers["antigravity"]
        with pytest.raises(SystemExit, match="cannot be stored in the vault"):
            prepare_login_session(auth, None, mounts_dir=tmp_path, image="img")

    def test_exposed_capture_copies_the_file_and_skips_the_vault(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _no_vault(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("the login must not reach the vault")

        monkeypatch.setattr(
            "terok_executor.integrations.sandbox.SandboxConfig.open_credential_db", _no_vault
        )
        content = _write_login(tmp_path / "auth")
        _capture_credentials(
            "antigravity",
            tmp_path / "auth",
            "default",
            mounts_base=tmp_path / "mounts",
            auth_provider=AgentRoster.shared().auth_providers["antigravity"],
            expose_token=True,
            route_refresher=lambda: tmp_path,
        )
        copied = tmp_path / "mounts/_antigravity-config" / ANTIGRAVITY_TOKEN_FILE
        assert copied.read_bytes() == content
        assert copied.stat().st_mode & 0o077 == 0
        assert (tmp_path / "mounts/_antigravity-config" / ANTIGRAVITY_SESSION_FILE).is_file()

    def test_exposed_login_is_not_handed_to_other_harnesses(self, tmp_path: Path) -> None:
        """The task names the agent, and never gets a provider handle with the token."""
        named = {EXPOSED_LOGINS_ENV: "antigravity"}
        assert _materialize_exposed_providers(AgentRoster.shared(), tmp_path, _EXPOSED) == named
        _write_login(tmp_path / "_antigravity-config")
        assert _materialize_exposed_providers(AgentRoster.shared(), tmp_path, _EXPOSED) == named

    def test_a_listing_finds_the_login_in_the_folder(self, tmp_path: Path) -> None:
        """No handle stands for it, so terok's launch check depends on this reading."""
        roster = AgentRoster.shared()
        assert exposed_logins(roster, tmp_path, _EXPOSED) == frozenset()
        _write_login(tmp_path / "_antigravity-config")
        assert exposed_logins(roster, tmp_path, _EXPOSED) == _EXPOSED

    def test_unfinished_login_is_rejected(self, tmp_path: Path) -> None:
        _write_login(tmp_path, refresh_token="")
        with pytest.raises(ValueError, match="No finished Antigravity login"):
            extract_credential("antigravity", tmp_path)


def test_login_directory_exists_before_the_shadow_mount(tmp_path: Path) -> None:
    """Podman must not create it: it would belong to the container's root."""
    specs = _shared_config_mounts(
        AgentRoster.shared(), tmp_path / "mounts", inputs_dir=tmp_path / "inputs"
    )
    target = f"/home/dev/.gemini/{ANTIGRAVITY_TOKEN_FILE}"
    assert [s.read_only for s in specs if s.container_path == target] == [True]
    directory = (tmp_path / "mounts/_antigravity-config" / ANTIGRAVITY_TOKEN_FILE).parent
    assert directory.is_dir()


def test_login_hosts_open_only_in_exposed_mode() -> None:
    """The login's hosts are allowed for the exposed agent, and for nothing else."""
    roster = AgentRoster.shared()
    login_host = "daily-cloudcode-pa.googleapis.com"
    assert login_host not in roster.compose_egress().provider_allow
    exposed = roster.compose_egress(exposed_credential_providers=_EXPOSED)
    assert login_host in exposed.provider_allow


def test_gemini_api_host_is_never_denied() -> None:
    """The deny works by address, and Google serves Drive, Sheets, Gmail… from the same ones."""
    assert "generativelanguage.googleapis.com" not in AgentRoster.shared().deny_to_vault_hosts()


class TestShim:
    """``terok-agy`` selects the API key only when the task holds no login."""

    def _run(self, tmp_path: Path, *args: str, key: str = "", login: bool = False) -> list[str]:
        """Run the shim against a fake ``agy`` and return the arguments that reached it."""
        fake = tmp_path / "agy"
        fake.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
        fake.chmod(0o755)
        shim = tmp_path / "shim"
        shim.write_text(
            _SHIM.read_text().replace("/home/dev/.local/share/antigravity/agy", str(fake))
        )
        if login:
            _write_login(tmp_path / ".gemini")
        env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "GEMINI_API_KEY": key}
        out = subprocess.run(
            ["bash", str(shim), *args], env=env, capture_output=True, text=True, check=True
        )
        return out.stdout.split()

    def test_api_key_uses_the_gemini_api(self, tmp_path: Path) -> None:
        settings = '{"modelProvider":"gemini"}'
        assert self._run(tmp_path, "-p", "hi", key="phantom") == [
            "--settings",
            settings,
            "-p",
            "hi",
        ]
        assert self._run(tmp_path, "models", key="phantom") == ["models"]

    def test_api_key_acp_uses_its_own_settings_directory(self, tmp_path: Path) -> None:
        args = self._run(tmp_path, "acp", "--x", key="phantom")
        assert args == ["acp", "--cli_dir_name", "terok-api-key", "--x"]
        settings = tmp_path / ".gemini/antigravity-cli/terok-api-key/settings.json"
        assert json.loads(settings.read_text()) == {"modelProvider": "gemini"}

    def test_login_wins_over_the_key(self, tmp_path: Path) -> None:
        assert self._run(tmp_path, "acp", key="phantom", login=True) == ["acp"]
