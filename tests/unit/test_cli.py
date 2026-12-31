# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Tests for the terok-executor CLI."""

from __future__ import annotations

import dataclasses
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pytest

from terok_executor.cli import main
from terok_executor.roster import AgentRoster
from terok_executor.roster.types import Provider, ProviderAuth
from tests.constants import EXAMPLE_PROVIDER_UPSTREAM


def _run_cli(*args: str) -> tuple[str, str, int]:
    """Run CLI in-process, capturing stdout/stderr and exit code."""
    stdout, stderr = StringIO(), StringIO()
    code = 0
    with (
        patch("sys.argv", ["terok-executor", *args]),
        patch("sys.stdout", stdout),
        patch("sys.stderr", stderr),
    ):
        try:
            main()
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else 1
    return stdout.getvalue(), stderr.getvalue(), code


class TestAgentsListCommand:
    """Verify ``terok-executor agents list`` output."""

    def test_agents_lists_agents_only(self) -> None:
        out, _, rc = _run_cli("agents", "list")
        assert rc == 0
        assert "claude" in out
        assert "codex" in out
        # Tools should NOT appear without --all — check data lines only
        data_lines = out.strip().split("\n")[1:]
        assert not any(line.startswith("gh ") for line in data_lines)

    def test_agents_all_includes_tools(self) -> None:
        out, _, rc = _run_cli("agents", "list", "--all")
        assert rc == 0
        assert "gh" in out
        assert "glab" in out
        assert "tool" in out

    def test_agents_shows_kind_types(self) -> None:
        out, _, _ = _run_cli("agents", "list", "--all")
        assert "native" in out
        assert "harness" in out
        assert "tool" in out

    def test_agents_keeps_installable_provider_aliases_as_harnesses(self) -> None:
        out, _, _ = _run_cli("agents", "list", "--all")
        row = next(line for line in out.splitlines() if line.startswith("blablador "))

        assert row.endswith("harness")

    def test_agents_classifies_noninstallable_providers_as_providers(self) -> None:
        roster = AgentRoster.shared()
        provider = Provider(
            name="example",
            upstream=EXAMPLE_PROVIDER_UPSTREAM,
            api_key_auth=ProviderAuth(header="Authorization", prefix="Bearer "),
            serves={"openai-chat": "/v1"},
        )
        custom = dataclasses.replace(
            roster,
            _providers=roster.providers | {"example": provider},
            _all_names=(*roster.all_names, "example"),
        )

        with patch.object(AgentRoster, "shared", return_value=custom):
            out, _, _ = _run_cli("agents", "list", "--all")

        row = next(line for line in out.splitlines() if line.startswith("example "))
        assert row.endswith("provider")

    def test_agents_has_header(self) -> None:
        out, _, _ = _run_cli("agents", "list")
        assert "NAME" in out
        assert "LABEL" in out
        assert "TYPE" in out

    def test_no_command_shows_help(self) -> None:
        out, err, rc = _run_cli()
        assert rc == 1
        combined = (out + err).lower()
        assert "usage:" in combined
        assert "agents" in combined

    def test_bare_agents_shows_group_help(self) -> None:
        """``terok-executor agents`` with no subverb prints the group's help."""
        out, err, _ = _run_cli("agents")
        combined = (out + err).lower()
        assert "list" in combined
        assert "set" in combined

    def test_agents_column_alignment(self) -> None:
        """Header and data columns should be aligned."""
        out, _, _ = _run_cli("agents", "list")
        lines = out.strip().split("\n")
        assert "LABEL" in lines[0], "Header missing LABEL column"
        label_col = lines[0].index("LABEL")
        for line in lines[1:]:
            assert len(line) >= label_col, f"Short line: {line!r}"

    def test_unknown_subcommand_exits_nonzero(self) -> None:
        _, _, rc = _run_cli("nonexistent")
        assert rc != 0


class TestAgentsSetCommand:
    """Verify ``terok-executor agents set`` writes and validates."""

    @pytest.fixture
    def override_config(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        """Route writes through a per-test config.yml and clear sandbox's cache."""
        cfg = tmp_path / "config.yml"
        monkeypatch.setenv("TEROK_CONFIG_FILE", str(cfg))

        from terok_util.paths import _reset_config_caches_for_tests

        _reset_config_caches_for_tests()
        return cfg

    def test_set_writes_selection(self, override_config: Path) -> None:
        out, _, rc = _run_cli("agents", "set", "claude")
        assert rc == 0
        assert override_config.read_text(encoding="utf-8").strip().endswith("agents: claude")
        assert str(override_config) in out

    def test_set_accepts_all(self, override_config: Path) -> None:
        _, _, rc = _run_cli("agents", "set", "all")
        assert rc == 0
        assert "agents: all" in override_config.read_text(encoding="utf-8")

    def test_set_accepts_exclude_form(self, override_config: Path) -> None:
        _, _, rc = _run_cli("agents", "set", "all,-vibe")
        assert rc == 0
        # ruamel may quote the value because of the comma; check substring.
        assert "all,-vibe" in override_config.read_text(encoding="utf-8")

    def test_set_rejects_unknown_agent(self, override_config: Path) -> None:
        _, err, rc = _run_cli("agents", "set", "nonexistent-agent")
        assert rc != 0
        assert "Invalid agent selection" in err
        # File should not be created on validation failure.
        assert not override_config.exists()

    def test_set_prompts_when_no_arg(
        self, override_config: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Empty positional → interactive prompt; empty input falls back to ``all``."""
        monkeypatch.setattr("builtins.input", lambda _prompt="": "")
        _, _, rc = _run_cli("agents", "set")
        assert rc == 0
        assert "agents: all" in override_config.read_text(encoding="utf-8")


class TestSharedDirArgs:
    """Verify --shared-dir and --shared-mount are accepted by the run command."""

    def test_shared_dir_arg_accepted(self) -> None:
        """--shared-dir is recognized by the argument parser."""
        from terok_executor.commands import RUN_COMMAND

        arg_names = [a.name for a in RUN_COMMAND.args]
        assert "--shared-dir" in arg_names

    def test_shared_mount_default(self) -> None:
        """--shared-mount defaults to /shared."""
        from terok_executor.commands import RUN_COMMAND

        for a in RUN_COMMAND.args:
            if a.name == "--shared-mount":
                assert a.default == "/shared"
                break
        else:
            pytest.fail("--shared-mount not found in RUN_COMMAND args")

    def test_handle_run_forwards_shared_dir(self) -> None:
        """_handle_run passes shared_dir to runner, omits shared_mount when no dir."""
        from terok_executor.commands import _handle_run

        with (
            patch("terok_executor.commands._setup_verdict_or_exit"),
            patch("terok_executor.commands._preflight_or_exit", return_value=True),
            patch("terok_executor.container.runner.AgentRunner") as mock_cls,
        ):
            mock_runner = mock_cls.return_value
            mock_runner.run_headless.return_value = "terok-executor-test"
            _handle_run(
                agent="claude",
                repo=".",
                prompt="test",
                shared_dir="/tmp/terok-testing/shared",
                shared_mount="/data",
            )
        call_kwargs = mock_runner.run_headless.call_args
        assert call_kwargs.kwargs["shared_dir"] == Path("/tmp/terok-testing/shared")
        assert call_kwargs.kwargs["shared_mount"] == "/data"

    def test_handle_run_forwards_debug_as_allow_debugger(self) -> None:
        """``--debug`` reaches the runner as ``allow_debugger``; default is False."""
        from terok_executor.commands import _handle_run

        with (
            patch("terok_executor.commands._setup_verdict_or_exit"),
            patch("terok_executor.commands._preflight_or_exit", return_value=True),
            patch("terok_executor.container.runner.AgentRunner") as mock_cls,
        ):
            mock_runner = mock_cls.return_value
            mock_runner.run_headless.return_value = "terok-executor-test"
            _handle_run(agent="claude", repo=".", prompt="test", debug=True)
        assert mock_runner.run_headless.call_args.kwargs["allow_debugger"] is True

        with (
            patch("terok_executor.commands._setup_verdict_or_exit"),
            patch("terok_executor.commands._preflight_or_exit", return_value=True),
            patch("terok_executor.container.runner.AgentRunner") as mock_cls,
        ):
            mock_runner = mock_cls.return_value
            mock_runner.run_headless.return_value = "terok-executor-test"
            _handle_run(agent="claude", repo=".", prompt="test")
        assert mock_runner.run_headless.call_args.kwargs["allow_debugger"] is False

    @pytest.mark.parametrize("verb", ["run", "run-tool"])
    def test_debug_flag_parses_on_run_verbs(self, verb: str) -> None:
        """The actual CLI parser maps ``--debug`` to ``args.debug`` and defaults False.

        Complements the ``_handle_run`` tests above, which bypass the parser:
        this exercises the real ``RUN_COMMAND`` / ``RUN_TOOL_COMMAND`` token
        mapping so a missing/mis-``dest``ed ``--debug`` ArgDef would fail here.
        """
        import argparse

        from terok_executor._tree import COMMANDS

        def parse(argv: list[str]) -> argparse.Namespace:
            parser = argparse.ArgumentParser(prog="terok-executor")
            COMMANDS.wire(parser, argv=argv)
            return parser.parse_args(argv)

        assert parse([verb, "claude", ".", "--debug"]).debug is True
        assert parse([verb, "claude", "."]).debug is False

    def test_handle_run_tool_forwards_debug_as_allow_debugger(self) -> None:
        """``run-tool --debug`` reaches ``run_tool`` as ``allow_debugger``."""
        from terok_executor.commands import _handle_run_tool

        with (
            patch("terok_executor.commands._setup_verdict_or_exit"),
            patch("terok_executor.commands._preflight_or_exit", return_value=True),
            patch("terok_executor.container.runner.AgentRunner") as mock_cls,
        ):
            mock_runner = mock_cls.return_value
            mock_runner.run_tool.return_value = "terok-executor-tool"
            _handle_run_tool(tool="coderabbit", repo=".", debug=True)
        assert mock_runner.run_tool.call_args.kwargs["allow_debugger"] is True

    def test_handle_run_omits_shared_mount_when_no_dir(self) -> None:
        """_handle_run omits shared_mount from common dict when shared_dir is None."""
        from terok_executor.commands import _handle_run

        with (
            patch("terok_executor.commands._setup_verdict_or_exit"),
            patch("terok_executor.commands._preflight_or_exit", return_value=True),
            patch("terok_executor.container.runner.AgentRunner") as mock_cls,
        ):
            mock_runner = mock_cls.return_value
            mock_runner.run_headless.return_value = "terok-executor-test"
            _handle_run(agent="claude", repo=".", prompt="test")
        call_kwargs = mock_runner.run_headless.call_args
        assert call_kwargs.kwargs["shared_dir"] is None
        assert "shared_mount" not in call_kwargs.kwargs


class TestPassphraseTerminology:
    """The executor exposes the desktop-keyring and session-cache vocabulary."""

    def test_setup_help_names_logical_passphrase_tiers(self) -> None:
        """Desktop storage and the temporary cache are separate choices."""
        out, _, rc = _run_cli("setup", "--help")
        assert rc == 0
        help_text = "".join(out.split())
        assert "desktop-keyring" in help_text
        assert "session-cache" in help_text
        assert "kernel-keyring" not in help_text
        assert "|keyring|" not in help_text

    def test_vault_help_names_desktop_transfer(self) -> None:
        """The imported sandbox tree exposes the explicit desktop-transfer verb only."""
        out, _, rc = _run_cli("vault", "passphrase", "--help")
        assert rc == 0
        assert "to-desktop-keyring" in out
        assert "to-keyring" not in out


class TestShowConfigAndOverrides:
    """``show-config`` verb + top-level ``--config`` / ``--raw`` overrides."""

    @pytest.fixture(autouse=True)
    def _isolate_section_caches(self) -> None:
        """Reset the per-process lru_caches so TEROK_CONFIG_FILE changes take effect.

        ``_shield_section`` is ``@lru_cache``-decorated in ``terok_sandbox.config``
        — it holds whichever section was read first, ignoring later env changes.
        ``_credentials_section`` reads the file afresh on every call.
        """
        from terok_sandbox import config as _cfg
        from terok_util.paths import _reset_config_caches_for_tests

        _reset_config_caches_for_tests()
        _cfg._shield_section.cache_clear()

    def test_show_config_refuses_a_leftover_plaintext_passphrase_without_leaking_it(
        self, tmp_path: Path
    ) -> None:
        """A stale ``credentials.passphrase`` key fails closed in sandbox, and its value shows nowhere."""
        cfg_path = tmp_path / "config.yml"
        cfg_path.write_text(
            "services:\n  mode: tcp\ncredentials:\n  passphrase: secret-pw\n",
            encoding="utf-8",
        )
        stdout, stderr = StringIO(), StringIO()
        with (
            patch("sys.argv", ["terok-executor", "--config", str(cfg_path), "show-config"]),
            patch("sys.stdout", stdout),
            patch("sys.stderr", stderr),
            pytest.raises(RuntimeError, match="credentials configuration") as error,
        ):
            main()
        assert "secret-pw" not in stdout.getvalue() + stderr.getvalue() + str(error.value)

    def test_raw_flag_bypasses_config_file(self, tmp_path: Path) -> None:
        cfg_path = tmp_path / "config.yml"
        cfg_path.write_text("services:\n  mode: tcp\n", encoding="utf-8")
        with patch.dict("os.environ", {"TEROK_CONFIG_FILE": str(cfg_path)}):
            out, _, rc = _run_cli("--raw", "show-config")
        assert rc == 0
        # --raw points TEROK_CONFIG_FILE at /dev/null → sandbox defaults
        assert "services_mode: socket" in out
        assert "credentials_use_desktop_keyring: true" in out
        assert "credentials_use_keyring" not in out

    def test_show_config_orchestrator_injected_cfg_wins(self) -> None:
        """When a higher-layer orchestrator passes ``cfg=...`` directly, it's used verbatim."""
        from terok_sandbox import SandboxConfig

        from terok_executor.commands import _handle_show_config

        injected = SandboxConfig(services_mode="tcp", shield_audit=False)
        stdout = StringIO()
        with patch("sys.stdout", stdout):
            _handle_show_config(cfg=injected)
        out = stdout.getvalue()
        assert "services_mode: tcp" in out
        assert "shield_audit: false" in out


class TestResolveHostGitIdentity:
    """Verify _resolve_host_git_identity reads from host git config."""

    def test_reads_name_and_email(self) -> None:
        from terok_executor.commands import _resolve_host_git_identity

        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = [
                type("R", (), {"returncode": 0, "stdout": b"Jane Doe\n"})(),
                type("R", (), {"returncode": 0, "stdout": b"jane@example.com\n"})(),
            ]
            name, email = _resolve_host_git_identity()

        assert name == "Jane Doe"
        assert email == "jane@example.com"

    def test_returns_none_on_missing_config(self) -> None:
        from terok_executor.commands import _resolve_host_git_identity

        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = [
                type("R", (), {"returncode": 1, "stdout": b""})(),
                type("R", (), {"returncode": 1, "stdout": b""})(),
            ]
            name, email = _resolve_host_git_identity()

        assert name is None
        assert email is None

    def test_returns_none_when_git_not_found(self) -> None:
        from terok_executor.commands import _resolve_host_git_identity

        with patch("subprocess.run", side_effect=FileNotFoundError):
            name, email = _resolve_host_git_identity()

        assert name is None
        assert email is None


class TestHostAuthorship:
    """``--git-identity-from-host`` credits the host's git user, or says that it cannot."""

    def test_credits_the_host_user(self, capsys: pytest.CaptureFixture[str]) -> None:
        """The agent stays the author; the host's user is the committer."""
        from terok_executor.commands import _host_authorship

        with patch(
            "terok_executor.commands._resolve_host_git_identity",
            return_value=("Jane Doe", "jane@example.com"),
        ):
            assert _host_authorship() == {
                "human_name": "Jane Doe",
                "human_email": "jane@example.com",
                "authorship": "agent-human",
            }
        assert "Jane Doe <jane@example.com>" in capsys.readouterr().out

    def test_host_without_a_user_changes_nothing(self, capsys: pytest.CaptureFixture[str]) -> None:
        """Without ``user.name`` the run keeps its defaults, with a warning."""
        from terok_executor.commands import _host_authorship

        with patch("terok_executor.commands._resolve_host_git_identity", return_value=(None, None)):
            assert _host_authorship() == {}
        assert "user.name not set" in capsys.readouterr().out


class TestLockedVaultHint:
    """A locked vault must exit with a remediation hint, not a bare diagnostic."""

    def test_no_passphrase_error_gets_unlock_hint(self) -> None:
        """sandbox#278 keeps raise sites diagnostic-only; the CLI adds the verb to run."""
        from terok_executor.integrations.sandbox import NoPassphraseError

        with patch("terok_executor.cli.CommandTree") as tree:
            tree.dispatch.side_effect = NoPassphraseError("no SQLCipher passphrase available")
            out, err, rc = _run_cli("agents", "list")
        assert rc == 2
        assert "no SQLCipher passphrase available" in err
        assert "terok-executor vault unlock" in err


@pytest.mark.parametrize("downgrade", [False, True])
def test_setup_errors_keep_structured_exit_codes(downgrade: bool) -> None:
    """Setup/uninstall and late library faults receive the same CLI exit contract."""
    from terok_util import SetupDowngradeError, SetupRequiredError

    error = SetupDowngradeError if downgrade else SetupRequiredError
    with patch("terok_executor.cli.CommandTree") as tree:
        tree.dispatch.side_effect = error("setup diagnostic")
        _, err, rc = _run_cli("agents", "list")
    assert rc == (4 if downgrade else 3)
    assert "setup diagnostic" in err
    assert ("terok-executor setup" in err) is not downgrade
