# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Tests for the credential capture path in the auth interceptor."""

from __future__ import annotations

import base64
import errno
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from terok_sandbox import CODEX_SHARED_OAUTH_MARKER, PHANTOM_CREDENTIALS_MARKER, CredentialDB
from terok_util import UnsafePathError

from terok_executor.credentials.auth import (
    _apply_post_capture_state,
    _capture_credentials,
    _claude_oauth_mount_writer,
    _codex_oauth_mount_writer,
    _refresh_vault_routes,
    _write_claude_credentials_file,
    exposed_logins,
    load_auth_providers,
    store_api_key,
    write_login_state,
)
from terok_executor.roster import AgentRoster
from tests.constants import EXAMPLE_PROVIDER_UPSTREAM
from tests.unit.conftest import TEST_VAULT_PASSPHRASE


@pytest.fixture(autouse=True)
def _use_static_auth_context(_bootstrap_agent_registry: None):
    """Keep legacy registry-patching tests independent of the fresh loader."""
    with patch("terok_executor.credentials.auth._auth_context_loader", None):
        yield


def _fake_jwt(payload: dict | None = None) -> str:
    """Return a syntactically valid unsigned JWT for tests."""
    header = {"alg": "none", "typ": "JWT"}
    data = payload or {"email": "codex@example.com"}

    def _b64url(obj: dict) -> str:
        encoded = json.dumps(obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
        return base64.urlsafe_b64encode(encoded).decode("ascii").rstrip("=")

    return ".".join((_b64url(header), _b64url(data), "test"))


def _jwt_payload(token: str) -> dict:
    """Decode the unsigned JWT payload used in tests."""
    _header, payload, _sig = token.split(".", 2)
    padded = payload + "=" * (-len(payload) % 4)
    return json.loads(base64.urlsafe_b64decode(padded.encode("ascii")))


class TestCaptureCredentials:
    """Verify _capture_credentials stores extracted credentials in the DB."""

    def test_captures_claude_credentials(self, tmp_path: Path) -> None:
        """Successful extraction stores credentials in the DB."""
        # Create a fake Claude credential file
        cred = {"claudeAiOauth": {"accessToken": "sk-test-123"}}
        (tmp_path / ".credentials.json").write_text(json.dumps(cred))

        db_path = tmp_path / "proxy" / "credentials.db"
        with patch("terok_executor.integrations.sandbox.SandboxConfig") as mock_cfg_cls:
            mock_cfg_cls.return_value.db_path = db_path
            mock_cfg_cls.return_value.open_credential_db = lambda **_kw: CredentialDB(
                db_path, passphrase=TEST_VAULT_PASSPHRASE
            )
            _capture_credentials("claude", tmp_path, "default")

        # Verify it's in the DB — stored under the resolved provider (anthropic).
        db = CredentialDB(db_path, passphrase=TEST_VAULT_PASSPHRASE)
        stored = db.load_credential("default", "anthropic")
        db.close()
        assert stored is not None
        assert stored["access_token"] == "sk-test-123"

    def test_fresh_auth_descriptor_controls_credential_key(self, tmp_path: Path) -> None:
        """Delayed capture does not resolve the credential key from the static registry."""
        from terok_executor.credentials.auth import AuthProvider

        provider = AuthProvider(
            name="claude",
            label="Claude",
            host_dir_name="_claude-config",
            container_mount="/home/dev/.claude",
            command=["claude"],
            banner_hint="",
            credential_provider="current",
        )
        (tmp_path / ".credentials.json").write_text(
            json.dumps({"claudeAiOauth": {"accessToken": "sk-test-123"}})
        )
        db_path = tmp_path / "proxy" / "credentials.db"
        refresh_routes = MagicMock()
        with (
            patch("terok_executor.integrations.sandbox.SandboxConfig") as mock_cfg_cls,
            patch(
                "terok_executor.credentials.auth.credential_provider",
                side_effect=AssertionError("stale registry lookup"),
            ),
        ):
            mock_cfg_cls.return_value.open_credential_db = lambda **_kw: CredentialDB(
                db_path, passphrase=TEST_VAULT_PASSPHRASE
            )
            _capture_credentials(
                "claude",
                tmp_path,
                "default",
                mounts_base=tmp_path / "mounts",
                auth_provider=provider,
                route_refresher=refresh_routes,
            )

        refresh_routes.assert_called_once_with()
        db = CredentialDB(db_path, passphrase=TEST_VAULT_PASSPHRASE)
        try:
            assert db.load_credential("default", "current") is not None
        finally:
            db.close()

    def test_oauth_capture_refreshes_vault_routes(self, tmp_path: Path) -> None:
        """A durable OAuth credential publishes the current provider roster."""
        cred = {"claudeAiOauth": {"accessToken": "sk-test-123"}}
        (tmp_path / ".credentials.json").write_text(json.dumps(cred))
        db_path = tmp_path / "proxy" / "credentials.db"
        with (
            patch("terok_executor.integrations.sandbox.SandboxConfig") as mock_cfg_cls,
            patch("terok_executor.credentials.auth._refresh_vault_routes") as refresh_routes,
        ):
            mock_cfg_cls.return_value.open_credential_db = lambda **_kw: CredentialDB(
                db_path, passphrase=TEST_VAULT_PASSPHRASE
            )
            _capture_credentials("claude", tmp_path, "default")

        refresh_routes.assert_called_once_with(None)

    def test_failed_mount_update_is_only_a_warning(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """The credential is stored already, so the login still counts."""
        cred = {"claudeAiOauth": {"accessToken": "sk-test-123"}}
        (tmp_path / ".credentials.json").write_text(json.dumps(cred))
        with (
            patch("terok_executor.integrations.sandbox.SandboxConfig") as mock_cfg_cls,
            patch("terok_executor.credentials.auth._refresh_vault_routes") as refresh_routes,
            patch.dict(
                "terok_executor.credentials.auth._OAUTH_MOUNT_WRITERS",
                {"claude": MagicMock(side_effect=OSError("disk full"))},
            ),
        ):
            mock_cfg_cls.return_value.open_credential_db = lambda **_kw: CredentialDB(
                tmp_path / "proxy" / "credentials.db", passphrase=TEST_VAULT_PASSPHRASE
            )
            _capture_credentials("claude", tmp_path, "default", mounts_base=tmp_path / "mounts")

        output = capsys.readouterr()
        assert "could not reconcile claude mount: disk full" in output.err
        assert "Stored credentials for claude" in output.out
        refresh_routes.assert_called_once()

    def test_route_failure_does_not_report_oauth_success(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Route publication errors propagate after storage and before success output."""
        cred = {"claudeAiOauth": {"accessToken": "sk-test-123"}}
        (tmp_path / ".credentials.json").write_text(json.dumps(cred))
        db_path = tmp_path / "proxy" / "credentials.db"

        with (
            patch("terok_executor.integrations.sandbox.SandboxConfig") as mock_cfg_cls,
            patch(
                "terok_executor.credentials.auth._refresh_vault_routes",
                side_effect=OSError("route write failed"),
            ),
            pytest.raises(OSError, match="route write failed"),
        ):
            mock_cfg_cls.return_value.open_credential_db = lambda **_kw: CredentialDB(
                db_path, passphrase=TEST_VAULT_PASSPHRASE
            )
            _capture_credentials("claude", tmp_path, "default")

        assert "Credentials captured" not in capsys.readouterr().out
        db = CredentialDB(db_path, passphrase=TEST_VAULT_PASSPHRASE)
        try:
            assert db.load_credential("default", "anthropic") is not None
        finally:
            db.close()

    def test_captures_json_api_key(self, tmp_path: Path) -> None:
        """API key extraction works for JSON-based providers."""
        (tmp_path / "config.json").write_text(json.dumps({"api_key": "blab-key"}))

        db_path = tmp_path / "proxy" / "credentials.db"
        with patch("terok_executor.integrations.sandbox.SandboxConfig") as mock_cfg_cls:
            mock_cfg_cls.return_value.db_path = db_path
            mock_cfg_cls.return_value.open_credential_db = lambda **_kw: CredentialDB(
                db_path, passphrase=TEST_VAULT_PASSPHRASE
            )
            _capture_credentials("blablador", tmp_path, "default")

        db = CredentialDB(db_path, passphrase=TEST_VAULT_PASSPHRASE)
        stored = db.load_credential("default", "blablador")
        db.close()
        assert stored["key"] == "blab-key"

    def test_captures_vibe_sign_in_key(self, tmp_path: Path) -> None:
        """Vibe's sign-in key, saved to .env with no desktop keyring, is stored under mistral."""
        (tmp_path / ".env").write_text("MISTRAL_API_KEY='plan-key'\n")

        db_path = tmp_path / "proxy" / "credentials.db"
        with patch("terok_executor.integrations.sandbox.SandboxConfig") as mock_cfg_cls:
            mock_cfg_cls.return_value.db_path = db_path
            mock_cfg_cls.return_value.open_credential_db = lambda **_kw: CredentialDB(
                db_path, passphrase=TEST_VAULT_PASSPHRASE
            )
            _capture_credentials(
                "vibe", tmp_path, "default", auth_provider=load_auth_providers()["vibe"]
            )

        db = CredentialDB(db_path, passphrase=TEST_VAULT_PASSPHRASE)
        stored = db.load_credential("default", "mistral")
        db.close()
        assert stored == {"type": "api_key", "key": "plan-key"}

    def test_extraction_failure_prints_error(self, tmp_path: Path, capsys) -> None:
        """Failed extraction prints an error mentioning the provider."""
        # Empty dir — no credential file to extract
        _capture_credentials("claude", tmp_path, "default")

        err = capsys.readouterr().err
        assert "Error" in err
        assert "claude" in err
        assert "not captured" in err

    def test_unknown_provider_prints_error(self, tmp_path: Path, capsys) -> None:
        """Unknown provider prints an error mentioning the provider name."""
        _capture_credentials("unknown-agent", tmp_path, "default")

        err = capsys.readouterr().err
        assert "Error" in err
        assert "unknown-agent" in err

    def test_db_failure_prints_error(self, tmp_path: Path, capsys) -> None:
        """If DB storage fails, prints error but doesn't raise."""
        cred = {"claudeAiOauth": {"accessToken": "sk-test"}}
        (tmp_path / ".credentials.json").write_text(json.dumps(cred))

        with patch(
            "terok_executor.integrations.sandbox.SandboxConfig",
            side_effect=RuntimeError("DB broken"),
        ):
            _capture_credentials("claude", tmp_path, "default")

        err = capsys.readouterr().err
        assert "Error" in err
        assert "not saved" in err

    def test_custom_credential_set(self, tmp_path: Path) -> None:
        """Credentials can be stored under a custom credential set."""
        (tmp_path / "config.json").write_text(json.dumps({"api_key": "work-key"}))

        db_path = tmp_path / "proxy" / "credentials.db"
        with patch("terok_executor.integrations.sandbox.SandboxConfig") as mock_cfg_cls:
            mock_cfg_cls.return_value.db_path = db_path
            mock_cfg_cls.return_value.open_credential_db = lambda **_kw: CredentialDB(
                db_path, passphrase=TEST_VAULT_PASSPHRASE
            )
            _capture_credentials("kisski", tmp_path, "work-project")

        db = CredentialDB(db_path, passphrase=TEST_VAULT_PASSPHRASE)
        stored = db.load_credential("work-project", "kisski")
        db.close()
        assert stored["key"] == "work-key"


class TestWriteLoginState:
    """A launch derives the login files of any folder tree from the stored credentials."""

    _CLAUDE = {"type": "oauth", "access_token": "secret-a", "subscription_type": "max"}
    _CODEX = {"type": "oauth", "access_token": "secret-b", "account_id": "account-a"}

    @staticmethod
    def _claude_plan(mounts: Path) -> str:
        """The plan Claude reads from its folder in *mounts*."""
        cred = json.loads((mounts / "_claude-config" / ".credentials.json").read_text())
        return cred["claudeAiOauth"]["subscriptionType"]

    def test_covers_every_agent_with_a_stored_login(self, tmp_path: Path) -> None:
        """Both CLIs find a login without a token in it; an agent without one gets no folder."""
        credentials = {"anthropic": self._CLAUDE, "openai": self._CODEX}
        write_login_state(AgentRoster.shared(), credentials, tmp_path)
        assert self._claude_plan(tmp_path) == "max"
        codex = json.loads((tmp_path / "_codex-config" / "auth.json").read_text())
        assert codex["tokens"]["account_id"] == "account-a"
        assert "secret" not in "".join(p.read_text() for p in tmp_path.rglob("*") if p.is_file())
        assert {p.name for p in tmp_path.iterdir()} == {"_claude-config", "_codex-config"}

    def test_generated_login_obeys_the_snapshot_limit(self, tmp_path: Path) -> None:
        """Keeping the login in memory does not bypass the credential file size limit."""
        with (
            patch("terok_executor.credentials.auth.MAX_CREDENTIAL_BYTES", 1),
            pytest.raises(UnsafePathError, match="exceeds"),
        ):
            write_login_state(AgentRoster.shared(), {"openai": self._CODEX}, tmp_path)
        assert not (tmp_path / "_codex-config" / "auth.json").exists()

    def test_follows_a_later_login(self, tmp_path: Path) -> None:
        """A tree written for the previous login is brought up to date, not kept."""
        for plan in ("pro", "max"):
            credential = {**self._CLAUDE, "subscription_type": plan}
            write_login_state(AgentRoster.shared(), {"anthropic": credential}, tmp_path)
            assert self._claude_plan(tmp_path) == plan

    def test_an_api_key_finishes_onboarding_without_a_login_file(self, tmp_path: Path) -> None:
        """No OAuth login, so no plan to show — but no first-run dialogue either."""
        key = {"type": "api_key", "key": "secret-k"}
        write_login_state(AgentRoster.shared(), {"anthropic": key}, tmp_path)
        assert [p.name for p in (tmp_path / "_claude-config").iterdir()] == [".claude.json"]

    def test_keeps_the_credential_file_of_a_named_agent(self, tmp_path: Path) -> None:
        """An exposed login stays, and the folder still gets its onboarding."""
        real = tmp_path / "_claude-config" / ".credentials.json"
        real.parent.mkdir()
        real.write_text("real")
        write_login_state(
            AgentRoster.shared(), {"anthropic": self._CLAUDE}, tmp_path, keep={"claude"}
        )
        assert real.read_text() == "real"
        assert (real.parent / ".claude.json").is_file()

    @pytest.mark.parametrize("content", ['{"half": ', '{"theme": "dark"}', "x" * (2 << 20)])
    def test_never_touches_an_agents_own_state(self, tmp_path: Path, content: str) -> None:
        """Half-written, not onboarded, or past the read limit: a launch leaves it and goes on."""
        state = tmp_path / "_claude-config" / ".claude.json"
        state.parent.mkdir()
        state.write_text(content)
        write_login_state(AgentRoster.shared(), {"anthropic": self._CLAUDE}, tmp_path)
        assert state.read_text() == content


class TestExposedLogins:
    """A listing names an exposed login exactly when the folder holds a bearer."""

    _BOTH = frozenset({"claude", "codex"})
    _CLAUDE_LOGIN = '{"claudeAiOauth": {"accessToken": "real", "refreshToken": "real-r"}}'
    _CODEX_LOGIN = '{"tokens": {"access_token": "real", "refresh_token": "real-r"}}'

    @staticmethod
    def _hold(mounts: Path, agent: str, content: str) -> Path:
        """Put *content* where *agent* keeps its login under *mounts*."""
        name = {"claude": ".credentials.json", "codex": "auth.json"}[agent]
        login = mounts / f"_{agent}-config" / name
        login.parent.mkdir(parents=True, exist_ok=True)
        login.write_text(content)
        return login

    def test_names_the_agents_that_hold_a_login(self, tmp_path: Path) -> None:
        """Each agent is read from its own folder with its own file format."""
        self._hold(tmp_path, "claude", self._CLAUDE_LOGIN)
        assert exposed_logins(AgentRoster.shared(), tmp_path, self._BOTH) == {"claude"}
        self._hold(tmp_path, "codex", self._CODEX_LOGIN)
        assert exposed_logins(AgentRoster.shared(), tmp_path, self._BOTH) == self._BOTH

    def test_asks_only_about_the_given_entries(self, tmp_path: Path) -> None:
        """A login of an agent that was not asked about is not reported."""
        self._hold(tmp_path, "claude", self._CLAUDE_LOGIN)
        self._hold(tmp_path, "codex", self._CODEX_LOGIN)
        assert exposed_logins(AgentRoster.shared(), tmp_path, frozenset({"codex"})) == {"codex"}
        assert exposed_logins(AgentRoster.shared(), tmp_path, frozenset({"no-such"})) == frozenset()

    @pytest.mark.parametrize(
        "content",
        [
            pytest.param("{}", id="logged-out"),
            pytest.param('{"mcpOAuth": {"server": {"accessToken": "mcp"}}}', id="other-state-only"),
            pytest.param('{"claudeAiOauth": {"accessToken": ""}}', id="empty-bearer"),
            pytest.param('{"claudeAiOauth": null}', id="null-block"),
            pytest.param(
                '{"claudeAiOauth": {"accessToken": "real", "refreshToken": null}}', id="drift"
            ),
            pytest.param('{"claudeAiOauth": ', id="half-written"),
            pytest.param("", id="empty-file"),
        ],
    )
    def test_a_file_without_a_bearer_is_no_login(self, tmp_path: Path, content: str) -> None:
        """A file is not a login by being there: the agent cannot authenticate with it."""
        self._hold(tmp_path, "claude", content)
        assert exposed_logins(AgentRoster.shared(), tmp_path, self._BOTH) == frozenset()

    def test_a_folder_without_a_file_holds_no_login(self, tmp_path: Path) -> None:
        """Neither a missing file nor a missing folder is an error."""
        (tmp_path / "_claude-config").mkdir()
        assert exposed_logins(AgentRoster.shared(), tmp_path, self._BOTH) == frozenset()

    def test_the_marker_of_a_vault_login_is_no_login(self, tmp_path: Path) -> None:
        """The file terok writes for a login the vault holds carries no bearer of its own."""
        stored = {"anthropic": {"type": "oauth", "access_token": "secret-a"}}
        stored["openai"] = {"type": "oauth", "access_token": "secret-b", "account_id": "a"}
        written = write_login_state(AgentRoster.shared(), stored, tmp_path)
        assert {path.name for path in written} == {".credentials.json", "auth.json"}
        assert exposed_logins(AgentRoster.shared(), tmp_path, self._BOTH) == frozenset()

    def test_an_unsafe_file_is_named_and_is_no_login(self, tmp_path: Path, capsys) -> None:
        """A linked login file is refused, and the listing still answers for the rest."""
        target = tmp_path / "elsewhere.json"
        target.write_text(self._CLAUDE_LOGIN)
        (tmp_path / "_claude-config").mkdir()
        (tmp_path / "_claude-config" / ".credentials.json").symlink_to(target)
        self._hold(tmp_path, "codex", self._CODEX_LOGIN)
        assert exposed_logins(AgentRoster.shared(), tmp_path, self._BOTH) == {"codex"}
        assert "no usable login for 'claude'" in capsys.readouterr().err

    def test_a_refused_read_is_no_login_and_the_reason_is_named(
        self, tmp_path: Path, capsys
    ) -> None:
        """A login file that the host user may not read is told apart from a missing one."""
        login = self._hold(tmp_path, "claude", self._CLAUDE_LOGIN)
        denied = os.strerror(errno.EACCES)

        def refuse_the_login(path: Path, **_limits: int) -> str:
            raise PermissionError(errno.EACCES, denied) if path == login else FileNotFoundError

        with patch("terok_executor.credentials.vendor_files.read_untrusted_text", refuse_the_login):
            assert exposed_logins(AgentRoster.shared(), tmp_path, self._BOTH) == frozenset()
        assert capsys.readouterr().err == f"Warning [credentials]: cannot read {login}: {denied}\n"


class TestWriteClaudeCredentialsFile:
    """Verify _write_claude_credentials_file produces the correct static file."""

    def test_writes_phantom_token(self, tmp_path: Path) -> None:
        """Written file has the phantom marker as accessToken, not real credentials."""
        cred_data = {
            "type": "oauth",
            "scopes": "user:inference user:profile",
            "subscription_type": "max",
            "rate_limit_tier": "max_5x",
        }
        _write_claude_credentials_file(cred_data, tmp_path)

        cred_file = tmp_path / "_claude-config" / ".credentials.json"
        assert cred_file.is_file()
        data = json.loads(cred_file.read_text())
        oauth = data["claudeAiOauth"]
        assert oauth["accessToken"] == PHANTOM_CREDENTIALS_MARKER
        assert oauth["refreshToken"] == ""
        assert oauth["expiresAt"] is None

    def test_includes_subscription_metadata(self, tmp_path: Path) -> None:
        """Written file preserves scopes, subscriptionType, and rateLimitTier."""
        cred_data = {
            "scopes": "user:inference user:profile",
            "subscription_type": "max",
            "rate_limit_tier": "max_5x",
        }
        _write_claude_credentials_file(cred_data, tmp_path)

        data = json.loads((tmp_path / "_claude-config" / ".credentials.json").read_text())
        oauth = data["claudeAiOauth"]
        assert oauth["scopes"] == "user:inference user:profile"
        assert oauth["subscriptionType"] == "max"
        assert oauth["rateLimitTier"] == "max_5x"

    def test_missing_metadata_defaults(self, tmp_path: Path) -> None:
        """Missing subscription fields default to empty/None in the written file."""
        _write_claude_credentials_file({"type": "oauth"}, tmp_path)

        data = json.loads((tmp_path / "_claude-config" / ".credentials.json").read_text())
        oauth = data["claudeAiOauth"]
        assert oauth["scopes"] == ""
        assert oauth["subscriptionType"] is None
        assert oauth["rateLimitTier"] is None

    def test_creates_directory_if_absent(self, tmp_path: Path) -> None:
        """Creates the _claude-config directory if it doesn't exist."""
        target = tmp_path / "nested" / "mounts"
        _write_claude_credentials_file({"type": "oauth"}, target)
        assert (target / "_claude-config" / ".credentials.json").is_file()

    def test_rejects_symlink_without_touching_target(self, tmp_path: Path) -> None:
        """No-follow writes replace a hostile mount symlink instead of following it."""
        victim = tmp_path / "victim.json"
        victim.write_text("do not overwrite")
        cred_dir = tmp_path / "_claude-config"
        cred_dir.mkdir()
        dest = cred_dir / ".credentials.json"
        dest.symlink_to(victim)

        with pytest.raises(UnsafePathError):
            _write_claude_credentials_file({"type": "oauth"}, tmp_path)

        assert victim.read_text() == "do not overwrite"
        assert dest.is_symlink()


class TestApplyPostCaptureState:
    """Verify _apply_post_capture_state writes declarative JSON state files."""

    def test_writes_state(self, tmp_path: Path) -> None:
        """post_capture_state creates the declared JSON file."""
        _apply_post_capture_state(
            "_test-config",
            {".state.json": {"setupDone": True}},
            tmp_path,
        )
        state_path = tmp_path / "_test-config" / ".state.json"
        assert state_path.is_file()
        assert json.loads(state_path.read_text()) == {"setupDone": True}

    def test_merges_with_existing_state(self, tmp_path: Path) -> None:
        """Existing keys are preserved when merging post-capture state."""
        target_dir = tmp_path / "_test-config"
        target_dir.mkdir(parents=True)
        (target_dir / ".state.json").write_text(json.dumps({"theme": "dark"}))

        _apply_post_capture_state(
            "_test-config",
            {".state.json": {"setupDone": True}},
            tmp_path,
        )
        state = json.loads((target_dir / ".state.json").read_text())
        assert state == {"theme": "dark", "setupDone": True}

    def test_skips_when_already_current(self, tmp_path: Path) -> None:
        """Does not rewrite file when state already matches."""
        target_dir = tmp_path / "_test-config"
        target_dir.mkdir(parents=True)
        state_path = target_dir / ".state.json"
        original = json.dumps({"setupDone": True, "extra": "keep"})
        state_path.write_text(original)
        _apply_post_capture_state(
            "_test-config",
            {".state.json": {"setupDone": True}},
            tmp_path,
        )
        assert state_path.read_text() == original

    def test_recovers_from_corrupt_json(self, tmp_path: Path) -> None:
        """Corrupt JSON in existing file is discarded; patch is applied fresh."""
        target_dir = tmp_path / "_test-config"
        target_dir.mkdir(parents=True)
        (target_dir / ".state.json").write_text("{corrupt!!!")

        _apply_post_capture_state(
            "_test-config",
            {".state.json": {"setupDone": True}},
            tmp_path,
        )
        state = json.loads((target_dir / ".state.json").read_text())
        assert state == {"setupDone": True}

    def test_replaces_non_dict_json(self, tmp_path: Path) -> None:
        """Non-dict JSON (e.g. a list) in existing file is discarded."""
        target_dir = tmp_path / "_test-config"
        target_dir.mkdir(parents=True)
        (target_dir / ".state.json").write_text("[1, 2, 3]")

        _apply_post_capture_state(
            "_test-config",
            {".state.json": {"setupDone": True}},
            tmp_path,
        )
        state = json.loads((target_dir / ".state.json").read_text())
        assert state == {"setupDone": True}

    def test_rejects_traversal_in_host_dir_name(self, tmp_path: Path) -> None:
        """Path traversal in host_dir_name is rejected."""
        import pytest

        with pytest.raises(ValueError, match="Invalid host_dir_name"):
            _apply_post_capture_state("../../etc", {".x": {"a": 1}}, tmp_path)

    def test_rejects_traversal_in_filename(self, tmp_path: Path) -> None:
        """Path traversal in a patch filename is rejected."""
        import pytest

        with pytest.raises(ValueError, match="Invalid post_capture_state filename"):
            _apply_post_capture_state("_ok", {"../escape.json": {"a": 1}}, tmp_path)

    def test_rejects_absolute_host_dir_name(self, tmp_path: Path) -> None:
        """Absolute host_dir_name is rejected."""
        import pytest

        with pytest.raises(ValueError, match="Invalid host_dir_name"):
            _apply_post_capture_state("/etc/shadow", {".x": {"a": 1}}, tmp_path)

    def test_rejects_absolute_filename(self, tmp_path: Path) -> None:
        """Absolute patch filename is rejected."""
        import pytest

        with pytest.raises(ValueError, match="Invalid post_capture_state filename"):
            _apply_post_capture_state("_ok", {"/etc/shadow": {"a": 1}}, tmp_path)


class TestCaptureAppliesPostCaptureState:
    """Verify _capture_credentials invokes post-capture state when provider is given."""

    def test_capture_triggers_post_capture_state(self, tmp_path: Path) -> None:
        """When auth_provider has post_capture_state, it is applied after capture."""
        from terok_executor.credentials.auth import AuthProvider

        provider = AuthProvider(
            name="claude",
            label="Claude",
            host_dir_name="_claude-config",
            container_mount="/home/dev/.claude",
            command=["claude"],
            banner_hint="",
            modes=("api_key",),
            post_capture_state={".claude.json": {"hasCompletedOnboarding": True}},
            credential_provider="anthropic",
        )

        # Set up a valid credential file so capture succeeds
        cred = {"claudeAiOauth": {"accessToken": "sk-test"}}
        (tmp_path / ".credentials.json").write_text(json.dumps(cred))

        mounts = tmp_path / "mounts"
        db_path = tmp_path / "proxy" / "credentials.db"
        with patch("terok_executor.integrations.sandbox.SandboxConfig") as mock_cfg_cls:
            mock_cfg_cls.return_value.db_path = db_path
            mock_cfg_cls.return_value.open_credential_db = lambda **_kw: CredentialDB(
                db_path, passphrase=TEST_VAULT_PASSPHRASE
            )
            _capture_credentials(
                "claude", tmp_path, "default", mounts_base=mounts, auth_provider=provider
            )

        state_path = mounts / "_claude-config" / ".claude.json"
        assert state_path.is_file()
        assert json.loads(state_path.read_text()) == {"hasCompletedOnboarding": True}

    def test_capture_skips_post_capture_when_empty(self, tmp_path: Path) -> None:
        """No post_capture_state means no extra files are written."""
        from terok_executor.credentials.auth import AuthProvider

        provider = AuthProvider(
            name="claude",
            label="Claude",
            host_dir_name="_claude-config",
            container_mount="/home/dev/.claude",
            command=["claude"],
            banner_hint="",
            modes=("api_key",),
            credential_provider="anthropic",
        )

        cred = {"claudeAiOauth": {"accessToken": "sk-test"}}
        (tmp_path / ".credentials.json").write_text(json.dumps(cred))

        mounts = tmp_path / "mounts"
        db_path = tmp_path / "proxy" / "credentials.db"
        with patch("terok_executor.integrations.sandbox.SandboxConfig") as mock_cfg_cls:
            mock_cfg_cls.return_value.db_path = db_path
            mock_cfg_cls.return_value.open_credential_db = lambda **_kw: CredentialDB(
                db_path, passphrase=TEST_VAULT_PASSPHRASE
            )
            _capture_credentials(
                "claude", tmp_path, "default", mounts_base=mounts, auth_provider=provider
            )

        # No .claude.json should exist — post_capture_state is empty
        assert not (mounts / "_claude-config" / ".claude.json").exists()

    def test_capture_refuses_unsafe_post_capture_entry(self, tmp_path: Path, capsys) -> None:
        """Post-capture state failure logs a warning but doesn't abort capture."""
        from terok_executor.credentials.auth import AuthProvider

        provider = AuthProvider(
            name="claude",
            label="Claude",
            host_dir_name="_claude-config",
            container_mount="/home/dev/.claude",
            command=["claude"],
            banner_hint="",
            modes=("api_key",),
            # Target file is a directory — write will fail
            post_capture_state={".claude.json": {"hasCompletedOnboarding": True}},
            credential_provider="anthropic",
        )

        cred = {"claudeAiOauth": {"accessToken": "sk-test"}}
        (tmp_path / ".credentials.json").write_text(json.dumps(cred))

        mounts = tmp_path / "mounts"
        # Pre-create the target as a directory so the JSON write fails
        blocker = mounts / "_claude-config" / ".claude.json"
        blocker.mkdir(parents=True)

        db_path = tmp_path / "proxy" / "credentials.db"
        with patch("terok_executor.integrations.sandbox.SandboxConfig") as mock_cfg_cls:
            mock_cfg_cls.return_value.db_path = db_path
            mock_cfg_cls.return_value.open_credential_db = lambda **_kw: CredentialDB(
                db_path, passphrase=TEST_VAULT_PASSPHRASE
            )
            with pytest.raises(UnsafePathError, match="regular file"):
                _capture_credentials(
                    "claude", tmp_path, "default", mounts_base=mounts, auth_provider=provider
                )

        # Verify credentials were still stored in the DB (under provider key).
        db = CredentialDB(db_path, passphrase=TEST_VAULT_PASSPHRASE)
        stored = db.load_credential("default", "anthropic")
        db.close()
        assert stored is not None


class TestCaptureWritesCredentialsFile:
    """Verify _capture_credentials writes .credentials.json for Claude OAuth."""

    def test_capture_claude_oauth_writes_credentials_file(self, tmp_path: Path) -> None:
        """Capturing Claude OAuth triggers .credentials.json creation."""
        cred = {
            "claudeAiOauth": {
                "accessToken": "sk-test-oauth",
                "refreshToken": "rt-test",
                "scopes": "user:inference",
                "subscriptionType": "pro",
            }
        }
        (tmp_path / ".credentials.json").write_text(json.dumps(cred))

        db_path = tmp_path / "proxy" / "credentials.db"
        mounts = tmp_path / "mounts"
        with patch("terok_executor.integrations.sandbox.SandboxConfig") as mock_cfg_cls:
            mock_cfg_cls.return_value.db_path = db_path
            mock_cfg_cls.return_value.open_credential_db = lambda **_kw: CredentialDB(
                db_path, passphrase=TEST_VAULT_PASSPHRASE
            )
            _capture_credentials("claude", tmp_path, "default", mounts_base=mounts)

        cred_file = mounts / "_claude-config" / ".credentials.json"
        assert cred_file.is_file()
        data = json.loads(cred_file.read_text())
        assert data["claudeAiOauth"]["accessToken"] == PHANTOM_CREDENTIALS_MARKER
        assert data["claudeAiOauth"]["subscriptionType"] == "pro"

    def test_capture_claude_api_key_skips_credentials_file(self, tmp_path: Path) -> None:
        """API key auth does NOT write .credentials.json (only OAuth needs it)."""
        (tmp_path / "config.json").write_text(json.dumps({"api_key": "sk-ant-key"}))

        db_path = tmp_path / "proxy" / "credentials.db"
        mounts = tmp_path / "mounts"
        with patch("terok_executor.integrations.sandbox.SandboxConfig") as mock_cfg_cls:
            mock_cfg_cls.return_value.db_path = db_path
            mock_cfg_cls.return_value.open_credential_db = lambda **_kw: CredentialDB(
                db_path, passphrase=TEST_VAULT_PASSPHRASE
            )
            _capture_credentials("claude", tmp_path, "default", mounts_base=mounts)

        assert not (mounts / "_claude-config" / ".credentials.json").exists()

    def test_capture_codex_default_writes_phantom(self, tmp_path: Path) -> None:
        """Codex OAuth capture without expose writes a phantom auth.json."""
        real_id_token = _fake_jwt(
            {
                "email": "coder@example.com",
                "https://api.openai.com/auth": {
                    "chatgpt_plan_type": "pro",
                    "chatgpt_account_id": "org-42",
                },
            }
        )
        (tmp_path / "auth.json").write_text(
            json.dumps(
                {
                    "tokens": {
                        "access_token": "sk-oai",
                        "refresh_token": "rt",
                        "id_token": real_id_token,
                    }
                }
            )
        )

        db_path = tmp_path / "proxy" / "credentials.db"
        mounts = tmp_path / "mounts"
        with patch("terok_executor.integrations.sandbox.SandboxConfig") as mock_cfg_cls:
            mock_cfg_cls.return_value.db_path = db_path
            mock_cfg_cls.return_value.open_credential_db = lambda **_kw: CredentialDB(
                db_path, passphrase=TEST_VAULT_PASSPHRASE
            )
            _capture_credentials("codex", tmp_path, "default", mounts_base=mounts)

        phantom = mounts / "_codex-config" / "auth.json"
        assert phantom.is_file()
        data = json.loads(phantom.read_text())
        assert data["tokens"]["access_token"] == CODEX_SHARED_OAUTH_MARKER
        assert data["tokens"]["refresh_token"] == CODEX_SHARED_OAUTH_MARKER
        # The file carries a synthetic JWT, not the original opaque id_token.
        assert data["tokens"]["id_token"] != real_id_token


class TestClaudeOAuthMountWriter:
    """Verify the Claude mount reconciler preserves or phantomises creds."""

    def test_expose_copies_real_file(self, tmp_path: Path) -> None:
        """Real .credentials.json is copied verbatim when exposed."""
        auth_dir = tmp_path / "auth"
        auth_dir.mkdir()
        real_creds = {"claudeAiOauth": {"accessToken": "real-token-abc"}}
        (auth_dir / ".credentials.json").write_text(json.dumps(real_creds))

        mounts = tmp_path / "mounts"
        _claude_oauth_mount_writer(auth_dir, mounts, real_creds, expose_token=True)

        dest = mounts / "_claude-config" / ".credentials.json"
        assert dest.is_file()
        assert json.loads(dest.read_text()) == real_creds

    def test_expose_raises_when_file_missing(self, tmp_path: Path) -> None:
        """Raises FileNotFoundError when exposed and no .credentials.json."""
        import pytest

        with pytest.raises(FileNotFoundError):
            _claude_oauth_mount_writer(tmp_path, tmp_path / "mounts", {}, expose_token=True)


class TestCodexOAuthMountWriter:
    """Verify the Codex mount reconciler copies-or-wipes auth.json."""

    def test_expose_copies_real_auth_json(self, tmp_path: Path) -> None:
        """expose_token=True copies auth.json into _codex-config."""
        auth_dir = tmp_path / "auth"
        auth_dir.mkdir()
        payload = {"tokens": {"access_token": "sk-oai", "refresh_token": "rt"}}
        (auth_dir / "auth.json").write_text(json.dumps(payload))

        mounts = tmp_path / "mounts"
        _codex_oauth_mount_writer(auth_dir, mounts, payload, expose_token=True)

        dest = mounts / "_codex-config" / "auth.json"
        assert dest.is_file()
        assert json.loads(dest.read_text()) == payload

    def test_default_writes_phantom_preserving_id_token(self, tmp_path: Path) -> None:
        """expose_token=False writes a phantom auth.json with synthetic id_token claims.

        Codex's TUI bootstrap calls ``account/read`` (an internal
        JSON-RPC), which fails unless both ``email`` AND
        ``chatgpt_plan_type`` parse out of the id_token JWT — see
        ``codex-rs/login/src/token_data.rs:139`` and
        ``model-provider/src/provider.rs::account_state``.  The
        synthetic JWT must therefore preserve the top-level ``email``
        claim alongside the ``chatgpt_*`` namespace; everything else
        (PII outside that contract, opaque internal claims) is dropped.
        """
        mounts = tmp_path / "mounts"
        real_id_token = _fake_jwt(
            {
                "email": "coder@example.com",
                "extra_internal_claim": "dropped",
                "https://api.openai.com/auth": {
                    "chatgpt_plan_type": "pro",
                    "chatgpt_account_id": "org-42",
                },
            }
        )
        cred = {"id_token": real_id_token, "account_id": "org-42"}

        _codex_oauth_mount_writer(tmp_path, mounts, cred, expose_token=False)

        data = json.loads((mounts / "_codex-config" / "auth.json").read_text())
        tokens = data["tokens"]
        assert tokens["id_token"] != real_id_token
        assert len(tokens["id_token"].split(".")) == 3
        synthetic_claims = _jwt_payload(tokens["id_token"])
        # Email survives — required by Codex's account/read.
        assert synthetic_claims["email"] == "coder@example.com"
        # The ``auth`` namespace stays minimal: only the well-known keys.
        assert "https://api.openai.com/profile" not in synthetic_claims
        assert synthetic_claims["https://api.openai.com/auth"]["chatgpt_account_id"] == "org-42"
        assert synthetic_claims["https://api.openai.com/auth"]["chatgpt_plan_type"] == "pro"
        # Anything outside the documented surface is dropped.
        assert "extra_internal_claim" not in synthetic_claims
        assert tokens["account_id"] == "org-42"
        assert tokens["access_token"] == CODEX_SHARED_OAUTH_MARKER
        assert tokens["refresh_token"] == CODEX_SHARED_OAUTH_MARKER
        assert data["OPENAI_API_KEY"] is None
        # last_refresh is pinned far in the future so the CLI's 8-day
        # staleness check never fires an in-container refresh attempt.
        assert data["last_refresh"] == "9999-01-01T00:00:00Z"

    def test_default_omits_email_when_upstream_lacks_it(self, tmp_path: Path) -> None:
        """If the upstream JWT has no email claim, the synthetic JWT also omits it.

        Forwarding ``email: null`` would fail Codex's ``Option<String>``
        deserializer; just leave the field out entirely.
        """
        mounts = tmp_path / "mounts"
        real_id_token = _fake_jwt(
            {
                "https://api.openai.com/auth": {"chatgpt_plan_type": "pro"},
            }
        )
        cred = {"id_token": real_id_token}

        _codex_oauth_mount_writer(tmp_path, mounts, cred, expose_token=False)

        synthetic_claims = _jwt_payload(
            json.loads((mounts / "_codex-config" / "auth.json").read_text())["tokens"]["id_token"]
        )
        assert "email" not in synthetic_claims

    def test_default_overwrites_stale_real_auth_json(self, tmp_path: Path) -> None:
        """expose_token=False replaces a prior real auth.json with the phantom."""
        mounts = tmp_path / "mounts"
        codex_dir = mounts / "_codex-config"
        codex_dir.mkdir(parents=True)
        (codex_dir / "auth.json").write_text(
            json.dumps({"tokens": {"access_token": "leaked-real"}})
        )

        _codex_oauth_mount_writer(tmp_path, mounts, {}, expose_token=False)

        data = json.loads((codex_dir / "auth.json").read_text())
        assert data["tokens"]["access_token"] == CODEX_SHARED_OAUTH_MARKER

    def test_expose_rejects_symlink_without_touching_target(self, tmp_path: Path) -> None:
        """Exposed copy mode writes through the same no-follow destination helper."""
        auth_dir = tmp_path / "auth"
        auth_dir.mkdir()
        payload = {"tokens": {"access_token": "sk-oai", "refresh_token": "rt"}}
        (auth_dir / "auth.json").write_text(json.dumps(payload))

        mounts = tmp_path / "mounts"
        codex_dir = mounts / "_codex-config"
        codex_dir.mkdir(parents=True)
        victim = tmp_path / "victim.json"
        victim.write_text("do not overwrite")
        dest = codex_dir / "auth.json"
        dest.symlink_to(victim)

        with pytest.raises(UnsafePathError):
            _codex_oauth_mount_writer(auth_dir, mounts, payload, expose_token=True)

        assert victim.read_text() == "do not overwrite"
        assert dest.is_symlink()

    def test_expose_raises_when_file_missing(self, tmp_path: Path) -> None:
        """Raises FileNotFoundError when exposed and no auth.json."""
        import pytest

        with pytest.raises(FileNotFoundError):
            _codex_oauth_mount_writer(tmp_path, tmp_path / "mounts", {}, expose_token=True)


class TestCaptureWithExposeToken:
    """Verify _capture_credentials with expose_token=True copies the real file."""

    def test_expose_token_copies_real_credentials(self, tmp_path: Path) -> None:
        """expose_token=True copies the real .credentials.json instead of phantom."""
        real_creds = {"claudeAiOauth": {"accessToken": "real-oauth-token", "scopes": "all"}}
        (tmp_path / ".credentials.json").write_text(json.dumps(real_creds))

        db_path = tmp_path / "proxy" / "credentials.db"
        mounts = tmp_path / "mounts"
        with patch("terok_executor.integrations.sandbox.SandboxConfig") as mock_cfg_cls:
            mock_cfg_cls.return_value.db_path = db_path
            mock_cfg_cls.return_value.open_credential_db = lambda **_kw: CredentialDB(
                db_path, passphrase=TEST_VAULT_PASSPHRASE
            )
            _capture_credentials(
                "claude", tmp_path, "default", mounts_base=mounts, expose_token=True
            )

        dest = mounts / "_claude-config" / ".credentials.json"
        assert dest.is_file()
        data = json.loads(dest.read_text())
        # Real token, NOT the phantom marker
        assert data["claudeAiOauth"]["accessToken"] == "real-oauth-token"

    def test_expose_token_false_writes_phantom(self, tmp_path: Path) -> None:
        """expose_token=False (default) writes the phantom marker as before."""
        real_creds = {"claudeAiOauth": {"accessToken": "real-token", "scopes": "all"}}
        (tmp_path / ".credentials.json").write_text(json.dumps(real_creds))

        db_path = tmp_path / "proxy" / "credentials.db"
        mounts = tmp_path / "mounts"
        with patch("terok_executor.integrations.sandbox.SandboxConfig") as mock_cfg_cls:
            mock_cfg_cls.return_value.db_path = db_path
            mock_cfg_cls.return_value.open_credential_db = lambda **_kw: CredentialDB(
                db_path, passphrase=TEST_VAULT_PASSPHRASE
            )
            _capture_credentials(
                "claude", tmp_path, "default", mounts_base=mounts, expose_token=False
            )

        data = json.loads((mounts / "_claude-config" / ".credentials.json").read_text())
        assert data["claudeAiOauth"]["accessToken"] == PHANTOM_CREDENTIALS_MARKER

    def test_expose_token_prints_warning(self, tmp_path: Path, capsys) -> None:
        """expose_token=True prints an EXPOSED warning."""
        real_creds = {"claudeAiOauth": {"accessToken": "tok"}}
        (tmp_path / ".credentials.json").write_text(json.dumps(real_creds))

        db_path = tmp_path / "proxy" / "credentials.db"
        mounts = tmp_path / "mounts"
        with patch("terok_executor.integrations.sandbox.SandboxConfig") as mock_cfg_cls:
            mock_cfg_cls.return_value.db_path = db_path
            mock_cfg_cls.return_value.open_credential_db = lambda **_kw: CredentialDB(
                db_path, passphrase=TEST_VAULT_PASSPHRASE
            )
            _capture_credentials(
                "claude", tmp_path, "default", mounts_base=mounts, expose_token=True
            )

        out = capsys.readouterr().out
        assert "EXPOSED" in out

    def test_expose_token_skips_vault_db(self, tmp_path: Path) -> None:
        """expose_token=True does NOT store in vault DB -- avoids refresh conflict."""
        real_creds = {"claudeAiOauth": {"accessToken": "real-tok"}}
        (tmp_path / ".credentials.json").write_text(json.dumps(real_creds))

        db_path = tmp_path / "proxy" / "credentials.db"
        mounts = tmp_path / "mounts"
        with (
            patch("terok_executor.integrations.sandbox.SandboxConfig") as mock_cfg_cls,
            patch("terok_executor.credentials.auth._refresh_vault_routes") as refresh_routes,
        ):
            mock_cfg_cls.return_value.db_path = db_path
            mock_cfg_cls.return_value.open_credential_db = lambda **_kw: CredentialDB(
                db_path, passphrase=TEST_VAULT_PASSPHRASE
            )
            _capture_credentials(
                "claude", tmp_path, "default", mounts_base=mounts, expose_token=True
            )

        refresh_routes.assert_called_once_with(None)
        db = CredentialDB(db_path, passphrase=TEST_VAULT_PASSPHRASE)
        stored = db.load_credential("default", "claude")
        db.close()
        assert stored is None


class TestRouteRefreshComposition:
    """Bind authentication to route publication without a roster import cycle."""

    def test_bootstrap_registers_shared_roster(self) -> None:
        """The package composition root injects the shared roster operation."""
        from terok_executor import _bootstrap_roster
        from terok_executor.roster import AgentRoster

        roster = AgentRoster.shared()
        with (
            patch("terok_executor.credentials.auth._set_vault_route_refresher") as register_refresh,
            patch("terok_executor.credentials.auth._set_auth_context_loader") as register_context,
        ):
            _bootstrap_roster()

        register_refresh.assert_called_once_with(roster.ensure_vault_routes)
        context_loader = register_context.call_args.args[0]
        current = MagicMock()
        current.auth_providers = {"current": object()}
        with patch.object(AgentRoster, "load", return_value=current) as load:
            providers, refresh_routes = context_loader()

        load.assert_called_once_with()
        assert providers == current.auth_providers
        assert refresh_routes == current.ensure_vault_routes

    def test_public_accessor_loads_current_context(self) -> None:
        """The public accessor does not expose the initial compatibility snapshot."""
        from terok_executor import load_auth_providers

        current = {"current": object()}
        loader = MagicMock(return_value=(current, MagicMock()))

        with patch("terok_executor.credentials.auth._auth_context_loader", loader):
            loaded = load_auth_providers()

        loader.assert_called_once_with()
        assert loaded == current
        assert loaded is not current

    def test_missing_bootstrap_fails_clearly(self) -> None:
        """Direct submodule use cannot silently skip route publication."""
        with (
            patch("terok_executor.credentials.auth._vault_route_refresher", None),
            pytest.raises(RuntimeError, match="roster is not initialized"),
        ):
            _refresh_vault_routes()


class TestStoreApiKey:
    """Verify direct API key storage (--api-key flag)."""

    def test_stores_key(self, tmp_path: Path) -> None:
        """store_api_key writes to the DB without a container."""
        db_path = tmp_path / "proxy" / "credentials.db"
        with patch("terok_executor.integrations.sandbox.SandboxConfig") as mock_cfg_cls:
            mock_cfg_cls.return_value.db_path = db_path
            mock_cfg_cls.return_value.open_credential_db = lambda **_kw: CredentialDB(
                db_path, passphrase=TEST_VAULT_PASSPHRASE
            )
            store_api_key("vibe", "sk-test-key-123")

        db = CredentialDB(db_path, passphrase=TEST_VAULT_PASSPHRASE)
        stored = db.load_credential("default", "mistral")  # vibe → mistral
        db.close()
        assert stored == {"type": "api_key", "key": "sk-test-key-123"}

    def test_custom_credential_set(self, tmp_path: Path) -> None:
        """store_api_key supports custom credential sets."""
        db_path = tmp_path / "proxy" / "credentials.db"
        with patch("terok_executor.integrations.sandbox.SandboxConfig") as mock_cfg_cls:
            mock_cfg_cls.return_value.db_path = db_path
            mock_cfg_cls.return_value.open_credential_db = lambda **_kw: CredentialDB(
                db_path, passphrase=TEST_VAULT_PASSPHRASE
            )
            store_api_key("claude", "sk-ant-key", credential_set="work")

        db = CredentialDB(db_path, passphrase=TEST_VAULT_PASSPHRASE)
        stored = db.load_credential("work", "anthropic")  # claude → anthropic
        db.close()
        assert stored["key"] == "sk-ant-key"

    def test_custom_provider_refreshes_routes(self, tmp_path: Path) -> None:
        """Authenticating a user provider immediately publishes its vault route."""
        from terok_executor.credentials.auth import AUTH_PROVIDERS
        from terok_executor.roster import AgentRoster

        providers_dir = tmp_path / "providers"
        providers_dir.mkdir()
        (providers_dir / "example.yaml").write_text(
            f"upstream: {EXAMPLE_PROVIDER_UPSTREAM}\n"
            "auth:\n  api_key: {}\n"
            "serves:\n  openai-chat: /v1\n",
            encoding="utf-8",
        )
        db_path = tmp_path / "vault" / "credentials.db"
        routes_path = tmp_path / "vault" / "routes.json"
        cfg = SimpleNamespace(
            routes_path=routes_path,
            open_credential_db=lambda **_kw: CredentialDB(
                db_path, passphrase=TEST_VAULT_PASSPHRASE
            ),
        )

        def load_current_context():
            roster = AgentRoster.load()
            return roster.auth_providers, roster.ensure_vault_routes

        context_loader = MagicMock(side_effect=load_current_context)
        with (
            patch(
                "terok_executor.roster.loader._legacy_user_providers_dir",
                return_value=tmp_path / "legacy-providers",
            ),
            patch(
                "terok_executor.roster.loader.providers_config_dir",
                return_value=providers_dir,
            ),
            patch("terok_executor.integrations.sandbox.SandboxConfig", return_value=cfg),
            patch("terok_executor.roster.loader.SandboxConfig", return_value=cfg),
            patch(
                "terok_executor.credentials.auth._auth_context_loader",
                context_loader,
            ),
        ):
            store_api_key("example", "sk-test-key")

        context_loader.assert_called_once_with()
        assert "example" not in AUTH_PROVIDERS
        routes = json.loads(routes_path.read_text(encoding="utf-8"))
        assert routes["example"] == {
            "upstream": EXAMPLE_PROVIDER_UPSTREAM,
            "auth_header": "Authorization",
            "auth_prefix": "Bearer ",
        }

    def test_route_failure_does_not_report_api_key_success(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A stored key survives route failure without a false success message."""
        db_path = tmp_path / "proxy" / "credentials.db"
        with (
            patch("terok_executor.integrations.sandbox.SandboxConfig") as mock_cfg_cls,
            patch(
                "terok_executor.credentials.auth._refresh_vault_routes",
                side_effect=OSError("route write failed"),
            ),
            pytest.raises(OSError, match="route write failed"),
        ):
            mock_cfg_cls.return_value.open_credential_db = lambda **_kw: CredentialDB(
                db_path, passphrase=TEST_VAULT_PASSPHRASE
            )
            store_api_key("vibe", "sk-test-key")

        assert "API key stored" not in capsys.readouterr().out
        db = CredentialDB(db_path, passphrase=TEST_VAULT_PASSPHRASE)
        try:
            assert db.load_credential("default", "mistral") is not None
        finally:
            db.close()


class TestAuthenticateImageLaziness:
    """Verify ``authenticate(image=callable)`` defers L1 build to the login path.

    Picking API key from the login-or-API-key prompt must short-circuit
    before the lazy resolver fires — otherwise users who only ever use
    API keys still pay for an L1 image build they don't need.
    """

    def test_api_key_choice_skips_image_resolution(self, tmp_path: Path) -> None:
        """User picks ``2`` (API key) → resolver is never called."""
        from unittest.mock import MagicMock, patch

        from terok_executor.credentials.auth import AuthProvider, authenticate

        provider = AuthProvider(
            name="claude",
            label="Claude",
            host_dir_name="_claude-config",
            container_mount="/home/dev/.claude",
            command=["claude"],
            banner_hint="",
            modes=("login", "api_key"),
            api_key_hint="hint",
        )
        resolver = MagicMock()
        with (
            patch.dict(
                "terok_executor.credentials.auth.AUTH_PROVIDERS",
                {"claude": provider},
                clear=True,
            ),
            patch("builtins.input", return_value="2"),
            patch(
                "terok_executor.credentials.auth._prompt_api_key",
                return_value="sk-ant-test",
            ),
            patch("terok_executor.credentials.auth._store_api_key") as mock_store,
        ):
            authenticate(None, "claude", mounts_dir=tmp_path, image=resolver)

        resolver.assert_not_called()
        assert mock_store.call_args.args == ("claude", "sk-ant-test")
        assert mock_store.call_args.kwargs["credential_set"] == "default"

    def test_login_choice_resolves_image(self, tmp_path: Path) -> None:
        """User picks ``1`` (login) → resolver is called exactly once."""
        from unittest.mock import MagicMock, patch

        from terok_executor.credentials.auth import AuthProvider, authenticate

        provider = AuthProvider(
            name="claude",
            label="Claude",
            host_dir_name="_claude-config",
            container_mount="/home/dev/.claude",
            command=["claude"],
            banner_hint="",
            modes=("login", "api_key"),
        )
        resolver = MagicMock(return_value="terok-l1-cli:ubuntu-24.04")
        with (
            patch.dict(
                "terok_executor.credentials.auth.AUTH_PROVIDERS",
                {"claude": provider},
                clear=True,
            ),
            patch("builtins.input", return_value="1"),
            patch("terok_executor.credentials.auth._run_auth_container") as mock_run,
        ):
            authenticate(None, "claude", mounts_dir=tmp_path, image=resolver)

        resolver.assert_called_once()
        # The resolved tag is what reaches _run_auth_container, not the callable.
        assert mock_run.call_args.kwargs["image"] == "terok-l1-cli:ubuntu-24.04"

    def test_login_only_provider_resolves_image(self, tmp_path: Path) -> None:
        """Login-only providers don't show the prompt — image resolves immediately."""
        from unittest.mock import MagicMock, patch

        from terok_executor.credentials.auth import AuthProvider, authenticate

        provider = AuthProvider(
            name="codex",
            label="Codex",
            host_dir_name="_codex-config",
            container_mount="/home/dev/.codex",
            command=["setup-codex-auth.sh"],
            banner_hint="",
            modes=("login",),
        )
        resolver = MagicMock(return_value="terok-l1-cli:ubuntu-24.04")
        with (
            patch.dict(
                "terok_executor.credentials.auth.AUTH_PROVIDERS",
                {"codex": provider},
                clear=True,
            ),
            patch("terok_executor.credentials.auth._run_auth_container"),
        ):
            authenticate(None, "codex", mounts_dir=tmp_path, image=resolver)

        resolver.assert_called_once()

    def test_api_key_only_provider_ignores_image(self, tmp_path: Path) -> None:
        """API-key-only providers never resolve the image, even if one is given."""
        from unittest.mock import MagicMock, patch

        from terok_executor.credentials.auth import AuthProvider, authenticate

        provider = AuthProvider(
            name="blablador",
            label="Blablador",
            host_dir_name="_blablador-config",
            container_mount="/home/dev/.blablador",
            command=[],
            banner_hint="",
            modes=("api_key",),
            api_key_hint="hint",
        )
        resolver = MagicMock()
        with (
            patch.dict(
                "terok_executor.credentials.auth.AUTH_PROVIDERS",
                {"blablador": provider},
                clear=True,
            ),
            patch(
                "terok_executor.credentials.auth._prompt_api_key",
                return_value="sk-bbl-test",
            ),
            patch("terok_executor.credentials.auth._store_api_key"),
        ):
            authenticate(None, "blablador", mounts_dir=tmp_path, image=resolver)

        resolver.assert_not_called()

    def test_eager_string_image_still_works(self, tmp_path: Path) -> None:
        """Backwards compatibility: a plain string image is accepted and used as-is."""
        from unittest.mock import patch

        from terok_executor.credentials.auth import AuthProvider, authenticate

        provider = AuthProvider(
            name="codex",
            label="Codex",
            host_dir_name="_codex-config",
            container_mount="/home/dev/.codex",
            command=["setup-codex-auth.sh"],
            banner_hint="",
            modes=("login",),
        )
        with (
            patch.dict(
                "terok_executor.credentials.auth.AUTH_PROVIDERS",
                {"codex": provider},
                clear=True,
            ),
            patch("terok_executor.credentials.auth._run_auth_container") as mock_run,
        ):
            authenticate(None, "codex", mounts_dir=tmp_path, image="my-l1:tag")

        assert mock_run.call_args.kwargs["image"] == "my-l1:tag"

    def test_login_path_with_no_image_raises(self, tmp_path: Path) -> None:
        """Login path without an image (or callable) is a programming error."""
        from unittest.mock import patch

        import pytest

        from terok_executor.credentials.auth import AuthProvider, authenticate

        provider = AuthProvider(
            name="codex",
            label="Codex",
            host_dir_name="_codex-config",
            container_mount="/home/dev/.codex",
            command=["setup-codex-auth.sh"],
            banner_hint="",
            modes=("login",),
        )
        with patch.dict(
            "terok_executor.credentials.auth.AUTH_PROVIDERS",
            {"codex": provider},
            clear=True,
        ):
            with pytest.raises(ValueError, match="needs an L1 image"):
                authenticate(None, "codex", mounts_dir=tmp_path, image=None)


class TestAuthenticateLoginGate:
    """Verify ``login_enabled=False`` collapses dual-mode providers to API-key.

    The roster declares which modes a provider supports; deployments
    sometimes have to clamp that down (terok's ``experimental`` +
    ``allow_oauth`` gating for Codex/Claude).  When the gate is closed,
    the login must not be offered — even though the roster says
    it is supported.
    """

    def test_login_disabled_skips_prompt_and_goes_to_api_key(self, tmp_path: Path) -> None:
        """Dual-mode provider with ``login_enabled=False`` short-circuits to API key."""
        from unittest.mock import MagicMock, patch

        from terok_executor.credentials.auth import AuthProvider, authenticate

        provider = AuthProvider(
            name="claude",
            label="Claude",
            host_dir_name="_claude-config",
            container_mount="/home/dev/.claude",
            command=["claude"],
            banner_hint="",
            modes=("login", "api_key"),  # roster says both
        )
        # No ``input`` patch — if the login-or-API-key prompt fires the
        # test will hang (catching that regression too).
        with (
            patch.dict(
                "terok_executor.credentials.auth.AUTH_PROVIDERS",
                {"claude": provider},
                clear=True,
            ),
            patch(
                "terok_executor.credentials.auth._prompt_api_key",
                return_value="sk-ant-test",
            ),
            patch("terok_executor.credentials.auth._store_api_key") as mock_store,
            patch("terok_executor.credentials.auth._run_auth_container") as mock_run,
        ):
            authenticate(
                None,
                "claude",
                mounts_dir=tmp_path,
                image=MagicMock(),
                login_enabled=False,
            )

        assert mock_store.call_args.args == ("claude", "sk-ant-test")
        assert mock_store.call_args.kwargs["credential_set"] == "default"
        mock_run.assert_not_called()

    def test_login_enabled_default_keeps_dual_prompt(self, tmp_path: Path) -> None:
        """``login_enabled`` defaults to True so existing callers see the prompt."""
        from unittest.mock import patch

        from terok_executor.credentials.auth import AuthProvider, authenticate

        provider = AuthProvider(
            name="claude",
            label="Claude",
            host_dir_name="_claude-config",
            container_mount="/home/dev/.claude",
            command=["claude"],
            banner_hint="",
            modes=("login", "api_key"),
        )
        with (
            patch.dict(
                "terok_executor.credentials.auth.AUTH_PROVIDERS",
                {"claude": provider},
                clear=True,
            ),
            patch("builtins.input", return_value="2") as mock_input,  # picks API key
            patch(
                "terok_executor.credentials.auth._prompt_api_key",
                return_value="sk-ant",
            ),
            patch("terok_executor.credentials.auth._store_api_key"),
        ):
            authenticate(None, "claude", mounts_dir=tmp_path, image="img:tag")
        # Default ``login_enabled=True`` ⇒ user is asked to choose.
        mock_input.assert_called_once()

    def test_login_only_provider_with_gate_closed_raises(self, tmp_path: Path) -> None:
        """A provider that only declares the login raises when the gate forbids it."""
        from unittest.mock import patch

        import pytest

        from terok_executor.credentials.auth import AuthProvider, authenticate

        provider = AuthProvider(
            name="some-future-login-only",
            label="Future",
            host_dir_name="_future-config",
            container_mount="/home/dev/.future",
            command=["future"],
            banner_hint="",
            modes=("login",),  # no api_key fallback
        )
        with patch.dict(
            "terok_executor.credentials.auth.AUTH_PROVIDERS",
            {"some-future-login-only": provider},
            clear=True,
        ):
            with pytest.raises(SystemExit, match="vendor login.*disabled"):
                authenticate(
                    None,
                    "some-future-login-only",
                    mounts_dir=tmp_path,
                    image="img:tag",
                    login_enabled=False,
                )


@pytest.fixture
def podman_free(monkeypatch: pytest.MonkeyPatch, fake_podman: Path) -> list[list[str]]:
    """Neutralise the auth module's raw podman subprocess calls.

    ``prepare_login_session`` pre-cleans a stale auth container and
    ``AuthSession.cleanup`` force-removes it on exit. Unit tests must not depend on a
    host podman (CI runners happen to ship one; dev containers don't),
    and must never reach a real one: the pre-clean would ``podman rm -f``
    a genuine ``host-auth-claude`` container if the operator had one.
    The stub records each argv and answers returncode 1 ("no such
    container"), so both call sites take their nothing-to-remove path.

    ``podman_userns_args`` is stubbed separately: since terok-util
    0.3.1a2 it probes ``podman version`` through the same (stubbed)
    ``subprocess.run``, and the recorder's bare namespace has no
    ``stdout`` for it to parse.
    """
    calls: list[list[str]] = []

    def _record(argv: list[str], **_kwargs: object) -> object:
        calls.append(list(argv))
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr("terok_executor.credentials.auth.subprocess.run", _record)
    monkeypatch.setattr(
        "terok_executor.credentials.auth.podman_userns_args",
        lambda *, guest: [f"--userns=keep-id:uid={guest.uid},gid={guest.gid}"],
    )
    from terok_executor.integrations.sandbox import ImageInspection

    runtime = MagicMock()
    runtime.image.return_value.inspect.return_value = ImageInspection("auth-image-id", {})
    monkeypatch.setattr("terok_executor.credentials.auth.PodmanRuntime", lambda: runtime)
    return calls


class TestPrepareLoginSession:
    """Verify the hold-don't-call session API the TUI dispatches against."""

    def _provider(self) -> object:
        from terok_executor.credentials.auth import AuthProvider

        return AuthProvider(
            name="claude",
            label="Claude",
            host_dir_name="_claude-config",
            container_mount="/home/dev/.claude",
            command=["claude"],
            banner_hint="Banner line one.\nBanner line two.",
            modes=("login", "api_key"),
        )

    def test_argv_includes_provider_command_and_mount(
        self, tmp_path: Path, podman_free: list[list[str]]
    ) -> None:
        """``argv`` ends with the provider command and contains the temp-dir mount."""
        from terok_executor.credentials.auth import prepare_login_session

        with patch("terok_executor.credentials.auth._check_podman"):
            with prepare_login_session(
                self._provider(), None, mounts_dir=tmp_path, image="terok-l1:test"
            ) as session:
                assert Path(session.argv[0]).is_absolute()
                assert Path(session.argv[0]).name == "podman"
                assert "auth-image-id" in session.argv
                assert session.argv[-1] == "claude"
                mount_arg = f"{session.auth_dir}:/home/dev/.claude:Z"
                assert mount_arg in session.argv
                assert session.auth_dir.is_dir()
        assert not session.auth_dir.exists()  # cleanup ran

    def test_title_and_banner_reflect_scope(
        self, tmp_path: Path, podman_free: list[list[str]]
    ) -> None:
        """Banner mentions the provider label and either the project or host-wide scope."""
        from terok_executor.credentials.auth import prepare_login_session

        with patch("terok_executor.credentials.auth._check_podman"):
            with prepare_login_session(
                self._provider(), "myproj", mounts_dir=tmp_path, image="img"
            ) as session:
                assert "Claude" in session.title
                assert "myproj" in session.title
                assert "Banner line one." in session.banner
                assert f"$ {session.argv[0]} run" in session.banner

    def test_capture_delegates_to_capture_credentials(
        self, tmp_path: Path, podman_free: list[list[str]]
    ) -> None:
        """``session.capture()`` forwards to ``_capture_credentials`` with stored kwargs."""
        from terok_executor.credentials.auth import prepare_login_session

        route_refresher = MagicMock()
        context_loader = MagicMock(return_value=({}, route_refresher))
        with (
            patch("terok_executor.credentials.auth._auth_context_loader", context_loader),
            patch("terok_executor.credentials.auth._check_podman"),
        ):
            with prepare_login_session(
                self._provider(),
                "myproj",
                mounts_dir=tmp_path,
                image="img",
                credential_set="work",
                expose_token=True,
            ) as session:
                with patch("terok_executor.credentials.auth._capture_credentials") as mock_cap:
                    session.capture()
                mock_cap.assert_called_once_with(
                    "claude",
                    session.auth_dir,
                    "work",
                    mounts_base=tmp_path,
                    auth_provider=session.provider,
                    expose_token=True,
                    route_refresher=route_refresher,
                )
        context_loader.assert_called_once_with()

    def test_authenticator_keeps_one_context_through_delayed_capture(
        self, tmp_path: Path, podman_free: list[list[str]]
    ) -> None:
        """OAuth lookup and delayed route publication use one roster snapshot."""
        from terok_executor.credentials.auth import Authenticator

        provider = self._provider()
        refresh_routes = MagicMock()
        context_loader = MagicMock(return_value=({"claude": provider}, refresh_routes))
        with (
            patch("terok_executor.credentials.auth._auth_context_loader", context_loader),
            patch("terok_executor.credentials.auth._check_podman"),
            Authenticator("claude").prepare_login(
                None, mounts_dir=tmp_path, image="img"
            ) as session,
            patch("terok_executor.credentials.auth._capture_credentials") as capture,
        ):
            session.capture()

        context_loader.assert_called_once_with()
        assert capture.call_args.kwargs["route_refresher"] is refresh_routes

    def test_cleanup_is_idempotent(self, tmp_path: Path, podman_free: list[list[str]]) -> None:
        """Calling ``cleanup`` twice does not raise; the temp dir is released once."""
        from terok_executor.credentials.auth import prepare_login_session

        with patch("terok_executor.credentials.auth._check_podman"):
            session = prepare_login_session(
                self._provider(), None, mounts_dir=tmp_path, image="img"
            )
        session.cleanup()
        session.cleanup()
        assert not session.auth_dir.exists()

    @pytest.mark.parametrize(
        ("failure_point", "error"),
        [
            ("require_host_tool", FileNotFoundError("podman unavailable")),
            ("subprocess.run", PermissionError("podman cannot start")),
        ],
    )
    def test_cleanup_removes_credentials_when_podman_fails(
        self,
        tmp_path: Path,
        podman_free: list[list[str]],
        failure_point: str,
        error: OSError,
    ) -> None:
        """Runtime failures cannot retain temporary credentials or mask an auth error."""
        from terok_executor.credentials.auth import AuthSession

        tmpdir = tempfile.TemporaryDirectory(dir=tmp_path)
        auth_dir = Path(tmpdir.name)
        (auth_dir / "credentials.json").write_text("temporary credentials")
        session = AuthSession(
            provider=self._provider(),
            project_id=None,
            container_name="host-auth-test",
            argv=[],
            banner="",
            auth_dir=auth_dir,
            mounts_dir=tmp_path,
            _tmpdir=tmpdir,
        )
        auth_error = RuntimeError("authentication failed")
        with patch(f"terok_executor.credentials.auth.{failure_point}", side_effect=error):
            with pytest.raises(RuntimeError, match="authentication failed") as raised:
                with session:
                    raise auth_error
            session.cleanup()

        assert raised.value is auth_error
        assert not auth_dir.exists()
        assert session._tmpdir is None

    def test_authenticator_prepare_login_rejects_api_key_only_provider(
        self, tmp_path: Path
    ) -> None:
        """API-key-only providers can't be prepared for a login — early failure."""
        from terok_executor.credentials.auth import Authenticator, AuthProvider

        api_only = AuthProvider(
            name="blablador",
            label="Blablador",
            host_dir_name="_blablador-config",
            container_mount="/home/dev/.blablador",
            command=["true"],
            banner_hint="",
            modes=("api_key",),
        )
        with patch.dict(
            "terok_executor.credentials.auth.AUTH_PROVIDERS",
            {"blablador": api_only},
            clear=True,
        ):
            with pytest.raises(SystemExit, match="has no vendor login"):
                Authenticator("blablador").prepare_login(None, mounts_dir=tmp_path, image="img")


class TestDeviceAuth:
    """Headless device-code login, offered as a method in the auth prompt."""

    def _codex(self) -> object:
        from terok_executor.credentials.auth import AuthProvider

        return AuthProvider(
            name="codex",
            label="Codex",
            host_dir_name="_codex-config",
            container_mount="/home/dev/.codex",
            command=["setup-codex-auth.sh"],
            banner_hint="",
            modes=("login", "api_key"),
            extra_run_args=("-p", "127.0.0.1:1455:1455"),
            device_auth=True,
        )

    def test_roster_marks_codex_device_auth_capable(self) -> None:
        """The bundled roster declares device-auth for codex but not claude/vibe."""
        from terok_executor import AUTH_PROVIDERS

        assert AUTH_PROVIDERS["codex"].supports_device_auth
        assert not AUTH_PROVIDERS["claude"].supports_device_auth
        assert not AUTH_PROVIDERS["vibe"].supports_device_auth

    def test_session_appends_flag_and_drops_port(
        self, tmp_path: Path, podman_free: list[list[str]]
    ) -> None:
        """Device-auth runs ``<command> --device-auth`` with no port forwarding."""
        from terok_executor.credentials.auth import prepare_login_session

        with patch("terok_executor.credentials.auth._check_podman"):
            with prepare_login_session(
                self._codex(), None, mounts_dir=tmp_path, image="img", device_auth=True
            ) as session:
                assert session.argv[-2:] == ["setup-codex-auth.sh", "--device-auth"]
                assert "-p" not in session.argv  # the device-code flow needs no callback port

    def test_browser_flow_keeps_port_and_plain_command(
        self, tmp_path: Path, podman_free: list[list[str]]
    ) -> None:
        """Without device-auth the browser flow keeps its port-forward and command."""
        from terok_executor.credentials.auth import prepare_login_session

        with patch("terok_executor.credentials.auth._check_podman"):
            with prepare_login_session(
                self._codex(), None, mounts_dir=tmp_path, image="img"
            ) as session:
                assert session.argv[-1] == "setup-codex-auth.sh"
                assert "-p" in session.argv

    def test_menu_device_code_choice_runs_with_device_auth(self, tmp_path: Path) -> None:
        """A device-auth-capable provider offers device-code as a method (here choice 2:
        1=OAuth, 2=device-code, 3=API key); picking it runs the container device_auth=True."""
        from terok_executor.credentials.auth import authenticate

        with (
            patch.dict(
                "terok_executor.credentials.auth.AUTH_PROVIDERS",
                {"codex": self._codex()},
                clear=True,
            ),
            patch("terok_executor.credentials.auth._run_auth_container") as mock_run,
            patch("builtins.input", return_value="2"),
        ):
            authenticate(None, "codex", mounts_dir=tmp_path, image="img")
        assert mock_run.call_args.kwargs["device_auth"] is True

    def test_menu_plain_login_choice_no_device_auth(self, tmp_path: Path) -> None:
        """Choosing the plain login method (choice 1) runs the container device_auth=False."""
        from terok_executor.credentials.auth import authenticate

        with (
            patch.dict(
                "terok_executor.credentials.auth.AUTH_PROVIDERS",
                {"codex": self._codex()},
                clear=True,
            ),
            patch("terok_executor.credentials.auth._run_auth_container") as mock_run,
            patch("builtins.input", return_value="1"),
        ):
            authenticate(None, "codex", mounts_dir=tmp_path, image="img")
        assert mock_run.call_args.kwargs["device_auth"] is False

    def test_menu_omits_device_code_for_unsupported_provider(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A provider without device-auth shows no device-code method (just OAuth/API key)."""
        from terok_executor.credentials.auth import AuthProvider, authenticate

        claude = AuthProvider(
            name="claude",
            label="Claude",
            host_dir_name="_claude-config",
            container_mount="/home/dev/.claude",
            command=["claude"],
            banner_hint="",
            modes=("login", "api_key"),
        )
        with (
            patch.dict(
                "terok_executor.credentials.auth.AUTH_PROVIDERS", {"claude": claude}, clear=True
            ),
            patch("terok_executor.credentials.auth._run_auth_container"),
            patch("builtins.input", return_value="1"),
        ):
            authenticate(None, "claude", mounts_dir=tmp_path, image="img")
        assert "device code" not in capsys.readouterr().out.lower()


class TestAuthenticateCredentialSet:
    """``credential_set`` must flow from ``authenticate`` to every leaf storage call.

    Both the API-key fast path and the OAuth container path need it, in both
    the dual-prompt mode and the single-mode shortcuts — otherwise opting
    in to per-project credentials would silently write to the shared
    ``"default"`` set and the runtime would read back nothing.
    """

    def test_dual_mode_api_key_choice_threads_set(self, tmp_path: Path) -> None:
        """Dual-prompt + ``2`` (API key) → ``store_api_key`` sees the set."""
        from unittest.mock import patch

        from terok_executor.credentials.auth import AuthProvider, authenticate

        provider = AuthProvider(
            name="claude",
            label="Claude",
            host_dir_name="_claude-config",
            container_mount="/home/dev/.claude",
            command=["claude"],
            banner_hint="",
            modes=("login", "api_key"),
            api_key_hint="hint",
        )
        with (
            patch.dict(
                "terok_executor.credentials.auth.AUTH_PROVIDERS",
                {"claude": provider},
                clear=True,
            ),
            patch("builtins.input", return_value="2"),
            patch(
                "terok_executor.credentials.auth._prompt_api_key",
                return_value="sk-ant",
            ),
            patch("terok_executor.credentials.auth._store_api_key") as mock_store,
        ):
            authenticate(None, "claude", mounts_dir=tmp_path, credential_set="my-proj")
        assert mock_store.call_args.args == ("claude", "sk-ant")
        assert mock_store.call_args.kwargs["credential_set"] == "my-proj"

    def test_dual_mode_login_choice_threads_set(self, tmp_path: Path) -> None:
        """Dual-prompt + ``1`` (login) → ``_run_auth_container`` sees the set."""
        from unittest.mock import patch

        from terok_executor.credentials.auth import AuthProvider, authenticate

        provider = AuthProvider(
            name="claude",
            label="Claude",
            host_dir_name="_claude-config",
            container_mount="/home/dev/.claude",
            command=["claude"],
            banner_hint="",
            modes=("login", "api_key"),
        )
        with (
            patch.dict(
                "terok_executor.credentials.auth.AUTH_PROVIDERS",
                {"claude": provider},
                clear=True,
            ),
            patch("builtins.input", return_value="1"),
            patch("terok_executor.credentials.auth._run_auth_container") as mock_run,
        ):
            authenticate(
                None, "claude", mounts_dir=tmp_path, image="img:tag", credential_set="my-proj"
            )
        assert mock_run.call_args.kwargs["credential_set"] == "my-proj"

    def test_api_key_only_threads_set(self, tmp_path: Path) -> None:
        """API-key-only provider → ``store_api_key`` sees the set, no prompt."""
        from unittest.mock import patch

        from terok_executor.credentials.auth import AuthProvider, authenticate

        provider = AuthProvider(
            name="vibe",
            label="Vibe",
            host_dir_name="_vibe-config",
            container_mount="/home/dev/.vibe",
            command=["vibe"],
            banner_hint="",
            modes=("api_key",),
        )
        with (
            patch.dict(
                "terok_executor.credentials.auth.AUTH_PROVIDERS",
                {"vibe": provider},
                clear=True,
            ),
            patch(
                "terok_executor.credentials.auth._prompt_api_key",
                return_value="sk-vibe",
            ),
            patch("terok_executor.credentials.auth._store_api_key") as mock_store,
        ):
            authenticate(None, "vibe", mounts_dir=tmp_path, credential_set="my-proj")
        assert mock_store.call_args.args == ("vibe", "sk-vibe")
        assert mock_store.call_args.kwargs["credential_set"] == "my-proj"

    def test_login_only_threads_set(self, tmp_path: Path) -> None:
        """Login-only provider → ``_run_auth_container`` sees the set."""
        from unittest.mock import patch

        from terok_executor.credentials.auth import AuthProvider, authenticate

        provider = AuthProvider(
            name="codex",
            label="Codex",
            host_dir_name="_codex-config",
            container_mount="/home/dev/.codex",
            command=["setup-codex-auth.sh"],
            banner_hint="",
            modes=("login",),
        )
        with (
            patch.dict(
                "terok_executor.credentials.auth.AUTH_PROVIDERS",
                {"codex": provider},
                clear=True,
            ),
            patch("terok_executor.credentials.auth._run_auth_container") as mock_run,
        ):
            authenticate(
                None, "codex", mounts_dir=tmp_path, image="img:tag", credential_set="my-proj"
            )
        assert mock_run.call_args.kwargs["credential_set"] == "my-proj"

    def test_default_keeps_backcompat(self, tmp_path: Path) -> None:
        """Callers that don't pass ``credential_set`` still hit the ``"default"`` bucket."""
        from unittest.mock import patch

        from terok_executor.credentials.auth import AuthProvider, authenticate

        provider = AuthProvider(
            name="vibe",
            label="Vibe",
            host_dir_name="_vibe-config",
            container_mount="/home/dev/.vibe",
            command=["vibe"],
            banner_hint="",
            modes=("api_key",),
        )
        with (
            patch.dict(
                "terok_executor.credentials.auth.AUTH_PROVIDERS",
                {"vibe": provider},
                clear=True,
            ),
            patch(
                "terok_executor.credentials.auth._prompt_api_key",
                return_value="sk",
            ),
            patch("terok_executor.credentials.auth._store_api_key") as mock_store,
        ):
            authenticate(None, "vibe", mounts_dir=tmp_path)
        assert mock_store.call_args.args == ("vibe", "sk")
        assert mock_store.call_args.kwargs["credential_set"] == "default"


class TestDeviceAuthForcePath:
    """``authenticate(device_auth=True)`` skips the chooser and forces device-code."""

    @staticmethod
    def _codex(*, device_auth: bool = True) -> object:
        from terok_executor.credentials.auth import AuthProvider

        return AuthProvider(
            name="codex",
            label="Codex",
            host_dir_name="_codex-config",
            container_mount="/home/dev/.codex",
            command=["setup-codex-auth.sh"],
            banner_hint="",
            modes=("login", "api_key"),
            api_key_hint="hint",
            device_auth=device_auth,
        )

    def test_forces_device_login_without_prompt(self, tmp_path: Path) -> None:
        """No ``input`` is read and the container runs with ``device_auth=True``."""
        from terok_executor.credentials.auth import authenticate

        def _boom(*_a: object, **_k: object) -> str:
            raise AssertionError("device_auth must not prompt")

        with (
            patch.dict(
                "terok_executor.credentials.auth.AUTH_PROVIDERS",
                {"codex": self._codex()},
                clear=True,
            ),
            patch("builtins.input", _boom),
            patch("terok_executor.credentials.auth._run_auth_container") as mock_run,
        ):
            authenticate(None, "codex", mounts_dir=tmp_path, image="l1:tag", device_auth=True)

        assert mock_run.call_args.kwargs["device_auth"] is True

    def test_unsupported_provider_raises(self, tmp_path: Path) -> None:
        """Forcing device-auth on a provider that lacks it is a hard error."""
        from terok_executor.credentials.auth import authenticate

        with (
            patch.dict(
                "terok_executor.credentials.auth.AUTH_PROVIDERS",
                {"codex": self._codex(device_auth=False)},
                clear=True,
            ),
            pytest.raises(SystemExit, match="no device-code login"),
        ):
            authenticate(None, "codex", mounts_dir=tmp_path, image="l1:tag", device_auth=True)

    def test_login_gated_off_raises(self, tmp_path: Path) -> None:
        """A closed login gate blocks the device-code variant too."""
        from terok_executor.credentials.auth import authenticate

        with (
            patch.dict(
                "terok_executor.credentials.auth.AUTH_PROVIDERS",
                {"codex": self._codex()},
                clear=True,
            ),
            pytest.raises(SystemExit, match="needs the vendor login"),
        ):
            authenticate(
                None,
                "codex",
                mounts_dir=tmp_path,
                image="l1:tag",
                login_enabled=False,
                device_auth=True,
            )
