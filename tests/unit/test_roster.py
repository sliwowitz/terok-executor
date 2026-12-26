# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Tests for the YAML agent roster loader."""

from __future__ import annotations

import json
import re
from importlib import resources
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from terok_executor.credentials.auth import AuthProvider
from terok_executor.provider.providers import Agent
from terok_executor.roster import (
    AgentRoster,
    SidecarSpec,
    load_roster,
)
from terok_executor.roster.loader import _load_bundled_agents
from terok_executor.roster.schema import RawAgentYaml
from terok_executor.roster.storage import AGENTS_LABEL, STORAGE_GENERATIONS_LABEL
from tests.constants import CONTAINER_BIN_DIR, CONTAINER_HOME, CONTAINER_TEROK_DIR, MOCK_BASE


def _agent_provider(name: str, data: dict) -> Agent:
    """Validate *data* through the schema and return its [`Agent`][]."""
    return RawAgentYaml.model_validate(data).to_agent(name)


def _auth_provider(name: str, data: dict) -> AuthProvider | None:
    """Validate *data* and project the ``auth:`` section to an [`AuthProvider`][]."""
    spec = RawAgentYaml.model_validate(data)
    if spec.auth is None:
        return None
    return spec.auth.to_dataclass(name=name, label=spec.resolve_label(name))


def _sidecar_spec(name: str, data: dict) -> SidecarSpec | None:
    """Validate *data* and project the ``sidecar:`` section to a [`SidecarSpec`][]."""
    spec = RawAgentYaml.model_validate(data)
    if spec.sidecar is None:
        return None
    return spec.sidecar.to_dataclass(default_name=name)


@pytest.fixture(autouse=True)
def _isolate_user_agents_dir(tmp_path: Path) -> None:
    """Prevent real ~/.config/terok/agent/agents/ from leaking into tests."""
    isolated = tmp_path / "empty-agents"
    with patch("terok_executor.roster.loader._user_agents_dir", return_value=isolated):
        yield


# ---------------------------------------------------------------------------
# Bundled YAML loading
# ---------------------------------------------------------------------------


class TestLoadBundledAgents:
    """Verify bundled agent YAML files are loadable and well-formed."""

    def test_loads_all_bundled_agents(self) -> None:
        agents = _load_bundled_agents()
        expected = {
            "antigravity",
            "caddy",
            "claude",
            "coderabbit",
            "codex",
            "copilot",
            "gh",
            "glab",
            "opencode",
            "pi",
            "sonar",
            "toad",
            "vibe",
        }
        assert set(agents.keys()) == expected

    def test_each_agent_has_kind(self) -> None:
        valid_kinds = {"native", "harness", "frontend", "tool", "infra"}
        for name, data in _load_bundled_agents().items():
            assert "kind" in data, f"{name}.yaml missing 'kind' field"
            assert data["kind"] in valid_kinds, f"{name}.yaml has invalid kind={data['kind']!r}"

    def test_agents_have_required_sections(self) -> None:
        for name, data in _load_bundled_agents().items():
            if data["kind"] in ("tool", "frontend", "infra"):
                continue
            assert "label" in data, f"{name}: missing label"
            assert "binary" in data, f"{name}: missing binary"
            assert "git_identity" in data, f"{name}: missing git_identity"
            assert "headless" in data, f"{name}: missing headless"
            assert "session" in data, f"{name}: missing session"
            assert "capabilities" in data, f"{name}: missing capabilities"

    def test_tools_have_auth(self) -> None:
        for name, data in _load_bundled_agents().items():
            if data["kind"] != "tool":
                continue
            assert "auth" in data, f"tool {name}: missing auth"
            auth = data["auth"]
            assert "host_dir" in auth, f"tool {name}: missing auth.host_dir"
            assert "container_mount" in auth, f"tool {name}: missing auth.container_mount"


class TestRosterVersion:
    """Roster-schema versioning lets in-container contracts evolve without
    silently breaking existing user overrides."""

    def test_every_bundled_yaml_declares_version(self) -> None:
        """Every shipped YAML declares ``roster_version: 1`` so the file
        is self-describing — readers (including sessions that pull raw
        YAML without the loader) know which contract it targets."""
        import importlib.resources

        from terok_executor.roster.loader import ROSTER_VERSION, _load_yaml

        pkg = importlib.resources.files("terok_executor.resources.agents")
        missing = []
        for item in pkg.iterdir():
            if not hasattr(item, "name") or not item.name.endswith(".yaml"):
                continue
            data = _load_yaml(item.read_text(encoding="utf-8"))
            if data.get("roster_version") != ROSTER_VERSION:
                missing.append(item.name)
        assert not missing, f"bundled YAMLs lacking roster_version={ROSTER_VERSION}: {missing}"

    def test_loader_accepts_current_version(self, capsys) -> None:
        """Version matching ``ROSTER_VERSION`` loads silently."""
        from terok_executor.roster.loader import ROSTER_VERSION, _check_roster_version

        _check_roster_version("x", {"roster_version": ROSTER_VERSION}, source="test")
        assert capsys.readouterr().err == ""

    def test_loader_accepts_missing_version(self, capsys) -> None:
        """Missing version is treated as the current version — existing
        user overrides written before the marker existed must keep working."""
        from terok_executor.roster.loader import _check_roster_version

        _check_roster_version("x", {"kind": "native"}, source="test")
        assert capsys.readouterr().err == ""

    def test_loader_accepts_older_version_silently(self, capsys) -> None:
        """A declared version *older* than the current loader is the
        backward-compat path — the loader knows how to read it, no warning."""
        from terok_executor.roster.loader import _check_roster_version

        _check_roster_version("x", {"roster_version": 0}, source="old.yaml")
        assert capsys.readouterr().err == ""

    def test_loader_warns_on_future_version(self, capsys) -> None:
        """A future version still loads but surfaces a warning — the host
        may not speak every field in the file."""
        from terok_executor.roster.loader import _check_roster_version

        _check_roster_version("x", {"roster_version": 99}, source="user.yaml")
        stderr = capsys.readouterr().err
        assert "roster_version=99" in stderr
        assert "user.yaml" in stderr

    def test_loader_warns_on_non_integer_version(self, capsys) -> None:
        """A non-integer version is malformed metadata; warn and treat
        as current so the file still loads."""
        from terok_executor.roster.loader import _check_roster_version

        _check_roster_version("x", {"roster_version": "one-point-oh"}, source="weird.yaml")
        stderr = capsys.readouterr().err
        assert "not a valid integer" in stderr

    def test_loader_strips_version_from_data(self) -> None:
        """``roster_version`` is metadata, not a field the deserializer
        should see — removed from the dict before it flows downstream."""
        from terok_executor.roster.loader import _check_roster_version

        data = {"roster_version": 1, "kind": "native"}
        _check_roster_version("x", data, source="test")
        assert "roster_version" not in data

    def test_metadata_only_file_is_skipped(self, capsys) -> None:
        """A YAML containing only ``roster_version`` has no agent to
        register — don't add an empty dict to the roster that would
        later confuse the deserializer."""
        from terok_executor.roster.loader import _add_agent

        agents: dict[str, dict] = {}
        _add_agent(agents, "meta_only", {"roster_version": 1}, source="meta.yaml")
        assert agents == {}
        assert "metadata-only" in capsys.readouterr().err

    def test_add_agent_preserves_real_content(self) -> None:
        """Non-empty agent definitions land in the map with their version
        marker stripped out."""
        from terok_executor.roster.loader import _add_agent

        agents: dict[str, dict] = {}
        _add_agent(
            agents,
            "claude",
            {"roster_version": 1, "kind": "native", "label": "Claude"},
            source="test.yaml",
        )
        assert "claude" in agents
        assert "roster_version" not in agents["claude"]
        assert agents["claude"]["label"] == "Claude"

    def test_add_agent_ignores_empty_input(self) -> None:
        """Empty or ``None`` data (parse error / blank file) is a no-op."""
        from terok_executor.roster.loader import _add_agent

        agents: dict[str, dict] = {}
        _add_agent(agents, "empty", None, source="blank.yaml")
        _add_agent(agents, "also_empty", {}, source="blank2.yaml")
        assert agents == {}


# ---------------------------------------------------------------------------
# Deserialization
# ---------------------------------------------------------------------------


class TestDeserializeProvider:
    """Verify YAML → Agent conversion."""

    def test_claude_full_fidelity(self) -> None:
        agents = _load_bundled_agents()
        p = _agent_provider("claude", agents["claude"])

        assert isinstance(p, Agent)
        assert p.name == "claude"
        assert p.label == "Claude"
        assert p.binary == "claude"
        assert p.git_author_name == "Claude"
        assert p.git_author_email == "noreply@anthropic.com"
        assert p.headless_subcommand is None
        assert p.prompt_flag == "-p"
        assert p.auto_approve_env == {}
        assert p.auto_approve_flags == ()
        assert p.output_format_flags == ("--output-format", "stream-json")
        assert p.model_flag == "--model"
        assert p.verbose_flag == "--verbose"
        assert p.supports_session_resume is True
        assert p.resume_flag == "--resume"
        assert p.continue_flag is None
        assert p.session_file is None
        assert p.supports_session_hook is True
        assert p.log_format == "claude-stream-json"

    def test_codex_subcommand_and_flags(self) -> None:
        agents = _load_bundled_agents()
        p = _agent_provider("codex", agents["codex"])

        assert p.headless_subcommand == "exec"
        assert p.prompt_flag == ""
        assert p.auto_approve_flags == ("--yolo",)
        assert p.supports_session_resume is True
        assert p.resume_flag is None
        assert p.resume_subcommand == "resume"
        assert p.session_file == "codex-session.txt"

    def test_blablador_opencode_config(self) -> None:
        # Blablador is a provider, not an agent — its OpenCode config drives the
        # opencode-provider wrapper the `blablador` command symlinks to.
        provider = load_roster().providers["blablador"]

        assert provider.opencode_config is not None
        assert provider.opencode_config.display_name == "Helmholtz Blablador"
        assert provider.opencode_config.env_var_prefix == "BLABLADOR"
        assert provider.opencode_config.config_dir == ".blablador"

    def test_vibe_session_support(self) -> None:
        agents = _load_bundled_agents()
        p = _agent_provider("vibe", agents["vibe"])

        assert p.supports_session_resume is True
        assert p.resume_flag == "--resume"
        assert p.continue_flag == "--continue"
        assert p.session_file == "vibe-session-id.txt"
        assert p.model_flag == "--agent"

    def test_pi_uses_json_mode_for_headless(self) -> None:
        """Pi has no verbose flag and emits its JSON event
        stream via positional prompt + ``--mode json``."""
        agents = _load_bundled_agents()
        p = _agent_provider("pi", agents["pi"])

        assert p.name == "pi"
        assert p.binary == "pi"
        assert p.prompt_flag == ""
        assert p.output_format_flags == ("--mode", "json")
        assert p.model_flag == "--model"
        assert p.verbose_flag is None
        assert p.supports_session_resume is True
        assert p.resume_flag == "--session"
        assert p.continue_flag == "--continue"
        assert p.session_file == "pi-session.txt"
        assert p.auto_approve_env == {}
        assert p.log_format == "plain"

    def test_defaults_for_omitted_fields(self) -> None:
        """Omitted optional fields get sensible defaults."""
        p = _agent_provider("minimal", {"label": "Test", "binary": "test"})

        assert p.headless_subcommand is None
        assert p.auto_approve_env == {}
        assert p.auto_approve_flags == ()
        assert p.output_format_flags == ()
        assert p.model_flag is None
        assert p.supports_session_resume is False
        assert p.log_format == "plain"


class TestDeserializeAuth:
    """Verify YAML → AuthProvider conversion."""

    def test_claude_auth_uses_native_cli(self) -> None:
        agents = _load_bundled_agents()
        ap = _auth_provider("claude", agents["claude"])

        assert isinstance(ap, AuthProvider)
        assert ap.name == "claude"
        assert ap.host_dir_name == "_claude-config"
        assert ap.container_mount == "/home/dev/.claude"
        assert ap.command == ["claude"]

    def test_codex_auth_command(self) -> None:
        agents = _load_bundled_agents()
        ap = _auth_provider("codex", agents["codex"])

        assert ap.command == ["setup-codex-auth.sh"]
        assert ap.extra_run_args == ("-p", "127.0.0.1:1455:1455")

    def test_gh_tool_auth(self) -> None:
        agents = _load_bundled_agents()
        ap = _auth_provider("gh", agents["gh"])

        assert ap.name == "gh"
        assert ap.command == ["gh", "auth", "login"]
        assert ap.host_dir_name == "_gh-config"

    def test_no_auth_section_returns_none(self) -> None:
        result = _auth_provider("test", {"label": "Test"})
        assert result is None

    def test_claude_post_capture_state(self) -> None:
        """Claude YAML declares post_capture_state for onboarding."""
        agents = _load_bundled_agents()
        ap = _auth_provider("claude", agents["claude"])
        assert ap.post_capture_state == {".claude.json": {"hasCompletedOnboarding": True}}

    def test_post_capture_state_rejects_non_dict_root(self) -> None:
        """Schema rejects post_capture_state that is not a mapping."""
        data = {
            "auth": {
                "host_dir": "_x",
                "container_mount": "/x",
                "post_capture_state": "invalid",
            },
        }
        with pytest.raises(ValidationError, match="post_capture_state"):
            _auth_provider("test", data)

    def test_post_capture_state_rejects_non_dict_value(self) -> None:
        """Schema rejects post_capture_state with a non-dict value."""
        data = {
            "auth": {
                "host_dir": "_x",
                "container_mount": "/x",
                "post_capture_state": {".foo.json": "not-a-dict"},
            },
        }
        with pytest.raises(ValidationError, match="post_capture_state"):
            _auth_provider("test", data)

    def test_post_capture_state_none_coerced_to_empty(self) -> None:
        """YAML null for post_capture_state is coerced to empty dict."""
        data = {
            "auth": {
                "host_dir": "_x",
                "container_mount": "/x",
                "post_capture_state": None,
            },
        }
        ap = _auth_provider("test", data)
        assert ap is not None
        assert ap.post_capture_state == {}


# ---------------------------------------------------------------------------
# Full registry
# ---------------------------------------------------------------------------


class TestLoadRegistry:
    """Integration tests for the complete registry load cycle."""

    def test_loads_all_agents(self) -> None:
        reg = load_roster()
        expected_agents = {
            "antigravity",
            "claude",
            "codex",
            "copilot",
            "vibe",
            "opencode",
            "pi",
        }
        assert set(reg.agent_names) == expected_agents

    def test_all_names_includes_tools(self) -> None:
        reg = load_roster()
        assert "gh" in reg.all_names
        assert "glab" in reg.all_names
        assert "claude" in reg.all_names

    def test_providers_only_agents(self) -> None:
        reg = load_roster()
        assert "gh" not in reg.agents
        assert "glab" not in reg.agents
        assert "claude" in reg.agents

    def test_auth_includes_tools(self) -> None:
        reg = load_roster()
        assert "gh" in reg.auth_providers
        assert "glab" in reg.auth_providers

    def test_auth_includes_opencode_derived(self) -> None:
        reg = load_roster()
        # blablador has no explicit auth section but has opencode config → auto-derived
        assert "blablador" in reg.auth_providers
        assert "kisski" in reg.auth_providers

    def test_mounts_include_auth_dirs(self) -> None:
        reg = load_roster()
        mount_dirs = {m.host_dir for m in reg.mounts}
        assert "_claude-config" in mount_dirs
        assert "_codex-config" in mount_dirs
        assert "_gh-config" in mount_dirs
        assert "_glab-config" in mount_dirs

    def test_mounts_include_extra_dirs(self) -> None:
        reg = load_roster()
        mount_dirs = {m.host_dir for m in reg.mounts}
        assert reg.mount_host_dir("_opencode-config") in mount_dirs
        assert reg.mount_host_dir("_opencode-data") in mount_dirs
        assert reg.mount_host_dir("_opencode-state") in mount_dirs
        assert "_toad-config" in mount_dirs

    def test_mounts_deduplicated(self) -> None:
        reg = load_roster()
        host_dirs = [m.host_dir for m in reg.mounts]
        assert len(host_dirs) == len(set(host_dirs))

    def test_get_provider_resolves(self) -> None:
        reg = load_roster()
        p = reg.get_agent("codex")
        assert p.name == "codex"

    def test_get_provider_fallback(self) -> None:
        reg = load_roster()
        p = reg.get_agent(None)
        assert p.name == "claude"

    def test_get_provider_unknown_exits(self) -> None:
        reg = load_roster()
        with pytest.raises(SystemExit, match="Unknown agent"):
            reg.get_agent("nonexistent")

    def test_get_auth_provider_unknown_exits(self) -> None:
        reg = load_roster()
        with pytest.raises(SystemExit, match="Unknown auth provider"):
            reg.get_auth_provider("nonexistent")

    def test_collect_all_auto_approve_env(self) -> None:
        reg = load_roster()
        env = reg.collect_all_auto_approve_env()
        assert "COPILOT_ALLOW_ALL" in env
        # Vibe's real yolo field — see vibe.yaml comment.
        assert "VIBE_BYPASS_TOOL_PERMISSIONS" in env
        assert "OPENCODE_PERMISSION" in env

    def test_collect_opencode_provider_env(self) -> None:
        reg = load_roster()
        env = reg.collect_opencode_provider_env()
        assert any(k.startswith("TEROK_OC_BLABLADOR_") for k in env)
        assert any(k.startswith("TEROK_OC_KISSKI_") for k in env)
        assert any(k.startswith("TEROK_OC_OPENROUTER_") for k in env)
        assert any(k.startswith("TEROK_OC_OPPER_") for k in env)


# ---------------------------------------------------------------------------
# Sidecar spec deserialization
# ---------------------------------------------------------------------------


class TestDeserializeSidecar:
    """Verify YAML → SidecarSpec conversion."""

    def test_coderabbit_sidecar_spec(self) -> None:
        agents = _load_bundled_agents()
        spec = _sidecar_spec("coderabbit", agents["coderabbit"])

        assert isinstance(spec, SidecarSpec)
        assert spec.tool_name == "coderabbit"
        assert spec.env_map == {"CODERABBIT_API_KEY": "key"}

    def test_no_sidecar_returns_none(self) -> None:
        result = _sidecar_spec("claude", {"label": "Claude", "binary": "claude"})
        assert result is None

    def test_roster_exposes_sidecar_specs(self) -> None:
        reg = load_roster()
        assert "coderabbit" in reg.sidecar_specs
        assert reg.sidecar_specs["coderabbit"].tool_name == "coderabbit"

    def test_get_sidecar_spec_resolves(self) -> None:
        reg = load_roster()
        spec = reg.get_sidecar_spec("coderabbit")
        assert spec.tool_name == "coderabbit"

    def test_get_sidecar_spec_unknown_exits(self) -> None:
        reg = load_roster()
        with pytest.raises(SystemExit, match="No sidecar config"):
            reg.get_sidecar_spec("nonexistent")


class TestWebIngress:
    """Verify the ``web_ingress`` flag is surfaced via the roster."""

    def test_toad_is_web_ingress(self) -> None:
        reg = load_roster()
        assert "toad" in reg.web_ingress

    def test_non_web_agents_absent(self) -> None:
        reg = load_roster()
        assert "claude" not in reg.web_ingress
        assert "caddy" not in reg.web_ingress

    def test_toad_depends_on_caddy(self) -> None:
        reg = load_roster()
        # resolve_selection returns the canonical alphabetical tuple.
        # Asserting the exact set guards against accidental extras creeping in.
        assert reg.resolve_selection(("toad",)) == ("caddy", "toad")


class TestSelectionExcludes:
    """The ``-name`` exclude prefix lets users subtract from a default-everything
    selection without having to spell out the full include list."""

    def test_exclude_with_all_token_drops_one_agent(self) -> None:
        reg = load_roster()
        full = set(reg.resolve_selection("all"))
        assert "vibe" in full, "test premise: vibe must be in the bundled roster"
        assert set(reg.resolve_selection(("all", "-vibe"))) == full - {"vibe"}

    def test_bare_exclude_seeds_from_full_roster(self) -> None:
        """``("-vibe",)`` is shorthand for ``("all", "-vibe")``."""
        reg = load_roster()
        assert reg.resolve_selection(("-vibe",)) == reg.resolve_selection(("all", "-vibe"))

    def test_exclude_outside_include_set_is_noop(self) -> None:
        """``claude,-vibe`` resolves to just claude — the exclude is harmless
        even though vibe was never selected.  Per the agreed semantics: named
        sets aren't a concept yet, so a stray exclude is a no-op, not an error."""
        reg = load_roster()
        assert reg.resolve_selection(("claude", "-vibe")) == ("claude",)

    def test_unknown_exclude_name_raises(self) -> None:
        reg = load_roster()
        with pytest.raises(ValueError, match="Unknown roster entries.*nosuchthing"):
            reg.resolve_selection(("all", "-nosuchthing"))

    def test_exclude_can_drop_a_dependency(self) -> None:
        """Excludes apply after dep expansion, so ``toad,-caddy`` yields just
        ``("toad",)`` — likely a broken image, but matches the literal request.
        We don't second-guess the user; the downstream build will surface it."""
        reg = load_roster()
        assert reg.resolve_selection(("toad", "-caddy")) == ("toad",)


class TestParseAgentSelection:
    """Parsing the user-facing string form into the tuple shape that
    ``resolve_selection`` consumes."""

    def test_all_passes_through(self) -> None:
        assert AgentRoster.parse_selection("all") == "all"

    def test_empty_string_collapses_to_all(self) -> None:
        assert AgentRoster.parse_selection("") == "all"
        assert AgentRoster.parse_selection("   ") == "all"

    def test_comma_list_becomes_tuple(self) -> None:
        assert AgentRoster.parse_selection("claude,codex") == ("claude", "codex")

    def test_preserves_exclude_prefix(self) -> None:
        assert AgentRoster.parse_selection("claude,-vibe") == ("claude", "-vibe")

    def test_bare_exclude_kept_as_single_token(self) -> None:
        assert AgentRoster.parse_selection("-vibe") == ("-vibe",)

    def test_all_and_exclude_combine(self) -> None:
        assert AgentRoster.parse_selection("all,-vibe") == ("all", "-vibe")

    def test_case_folded_and_whitespace_stripped(self) -> None:
        assert AgentRoster.parse_selection(" Claude , -VIBE ") == ("claude", "-vibe")

    def test_end_to_end_roundtrip_through_resolve(self) -> None:
        """The CLI/config string ``"-vibe"`` should install everything except vibe."""
        reg = load_roster()
        selection = AgentRoster.parse_selection("-vibe")
        full = set(reg.resolve_selection("all"))
        assert set(reg.resolve_selection(selection)) == full - {"vibe"}


# ---------------------------------------------------------------------------
# User override merging
# ---------------------------------------------------------------------------


class TestUserOverrides:
    """Verify user extension YAML files are deep-merged correctly."""

    def test_user_override_field(self, tmp_path: Path) -> None:
        """A user file can override a single field of a bundled agent."""
        user_dir = tmp_path / "agents"
        user_dir.mkdir()
        (user_dir / "claude.yaml").write_text("label: Claude Custom\n")

        with patch("terok_executor.roster.loader._user_agents_dir", return_value=user_dir):
            reg = load_roster()

        p = reg.get_agent("claude")
        assert p.name == "claude"
        assert p.label == "Claude Custom"

    def test_user_new_agent(self, tmp_path: Path) -> None:
        """A user can add an entirely new agent."""
        user_dir = tmp_path / "agents"
        user_dir.mkdir()
        (user_dir / "custom.yaml").write_text(
            "kind: native\nlabel: Custom Agent\nbinary: custom\n"
            "git_identity:\n  name: Custom\n  email: a@b.c\n"
            "headless:\n  prompt_flag: '-p'\n"
            "session:\n  supports_resume: false\n"
            "capabilities:\n  log_format: plain\n"
        )

        with patch("terok_executor.roster.loader._user_agents_dir", return_value=user_dir):
            reg = load_roster()

        assert "custom" in reg.agent_names
        p = reg.get_agent("custom")
        assert p.label == "Custom Agent"

    def test_user_new_tool(self, tmp_path: Path) -> None:
        """A user can add a new tool."""
        user_dir = tmp_path / "agents"
        user_dir.mkdir()
        (user_dir / "mytool.yaml").write_text(
            "kind: tool\nlabel: My Tool\nbinary: mytool\n"
            "auth:\n  host_dir: _mytool-config\n"
            "  container_mount: /home/dev/.mytool\n"
            "  command: ['mytool', 'auth']\n"
            "  banner_hint: Authenticate.\n"
        )

        with patch("terok_executor.roster.loader._user_agents_dir", return_value=user_dir):
            reg = load_roster()

        assert "mytool" in reg.all_names
        assert "mytool" not in reg.agent_names  # it's a tool, not an agent
        ap = reg.get_auth_provider("mytool")
        assert ap.command == ["mytool", "auth"]

    def test_user_override_with_legacy_oauth_mode_loads_as_login(self, tmp_path: Path) -> None:
        """A user override still spelling the login mode ``oauth`` keeps loading."""
        user_dir = tmp_path / "agents"
        user_dir.mkdir()
        (user_dir / "claude.yaml").write_text("auth:\n  modes: [oauth, api_key]\n")

        with patch("terok_executor.roster.loader._user_agents_dir", return_value=user_dir):
            reg = load_roster()

        assert reg.get_auth_provider("claude").modes == ("login", "api_key")

    def test_no_user_dir_ok(self, tmp_path: Path) -> None:
        """Missing user dir is fine — only bundled agents are loaded."""
        with patch(
            "terok_executor.roster.loader._user_agents_dir", return_value=tmp_path / "nonexistent"
        ):
            reg = load_roster()

        assert "claude" in reg.agent_names


# ---------------------------------------------------------------------------
# Behavioral validation — registry produces usable dataclasses
# ---------------------------------------------------------------------------


class TestRegistryBehavior:
    """Verify the registry produces well-formed, usable provider dataclasses."""

    def test_every_agent_has_valid_headless_provider(self) -> None:
        """Each agent deserializes into a Agent with required fields."""
        reg = load_roster()
        for name in reg.agent_names:
            p = reg.get_agent(name)
            assert isinstance(p, Agent)
            assert p.name == name
            assert p.binary  # non-empty binary
            assert p.label  # non-empty label
            assert p.git_author_name
            assert p.git_author_email
            assert p.log_format in {"plain", "claude-stream-json"}

    def test_every_auth_provider_has_valid_config(self) -> None:
        """Each auth provider has mount paths and at least one auth mode."""
        reg = load_roster()
        for name, ap in reg.auth_providers.items():
            assert isinstance(ap, AuthProvider)
            assert ap.host_dir_name, f"{name}: empty host_dir"
            assert ap.container_mount, f"{name}: empty container_mount"
            assert ap.modes, f"{name}: no auth modes"
            # Login providers must have a container command
            if ap.supports_login:
                assert ap.command, f"{name}: login mode but no command"

    def test_vibe_login_runs_vibe_setup(self) -> None:
        """Vibe's login is its own setup (browser sign-in); a pasted key stays the fallback."""
        ap = load_roster().get_auth_provider("vibe")
        assert ap.modes == ("login", "api_key")
        assert ap.command == ["vibe"]
        assert not ap.supports_device_auth

    def test_opencode_providers_have_complete_config(self) -> None:
        """Providers with opencode config have all required fields populated."""
        reg = load_roster()
        for name, p in reg.providers.items():
            if p.opencode_config is None:
                continue
            oc = p.opencode_config
            assert oc.display_name, f"{name}: empty display_name"
            assert oc.base_url.startswith("https://"), f"{name}: invalid base_url"
            assert oc.preferred_model, f"{name}: empty preferred_model"
            assert oc.fallback_model, f"{name}: empty fallback_model"
            assert oc.env_var_prefix, f"{name}: empty env_var_prefix"
            assert oc.config_dir, f"{name}: empty config_dir"

    def test_auto_approve_env_values_are_strings(self) -> None:
        """Auto-approve env values must be strings (injected into container env)."""
        reg = load_roster()
        for name, p in reg.agents.items():
            for k, v in p.auto_approve_env.items():
                assert isinstance(k, str), f"{name}: env key {k!r} not str"
                assert isinstance(v, str), f"{name}: env value {v!r} not str"

    def test_codex_hook_targets_the_roster_session_file(self) -> None:
        """Codex's SessionStart hook writes the file the roster resumes from.

        The hook lives in a static resource (installed as Codex's system
        config), so nothing binds its redirect target to the roster at build
        time — this test is that binding, keeping the two in sync by hand.
        """
        import tomllib
        from importlib import resources

        config = tomllib.loads(
            (
                resources.files("terok_executor")
                / "resources"
                / "scripts"
                / "codex-system-config.toml"
            ).read_text(encoding="utf-8")
        )
        command = config["hooks"]["SessionStart"][0]["hooks"][0]["command"]
        target = command.rsplit(">", 1)[1].strip()

        session_file = load_roster().agents["codex"].session_file
        assert target == f"{CONTAINER_TEROK_DIR}/{session_file}"

    def test_session_resume_consistency(self) -> None:
        """Providers with session resume must say how — a flag or a subcommand."""
        reg = load_roster()
        for name, p in reg.agents.items():
            if p.supports_session_resume:
                assert p.resume_flag or p.resume_subcommand, (
                    f"{name}: supports_resume but neither resume_flag nor resume_subcommand"
                )
                assert not (p.resume_flag and p.resume_subcommand), (
                    f"{name}: resume_flag and resume_subcommand are mutually exclusive"
                )


# ---------------------------------------------------------------------------
# Strict YAML validation
# ---------------------------------------------------------------------------


class TestStrictValidation:
    """Verify that the schema rejects typos, unknown keys, and bad values.

    The whole point of routing every YAML through Pydantic before
    projecting onto runtime dataclasses is to fail loud on mistakes —
    both in our own bundled files and in user overrides under
    ``~/.config/terok/agent/agents/``.
    """

    @pytest.mark.parametrize("section", ["auth", "mounts"])
    @pytest.mark.parametrize(
        "host_dir",
        [
            str(MOCK_BASE / "outside"),
            "..",
            "../outside",
            "nested/../safe",
            "nested/dir",
            "",
            ".",
            "_cfg/.",
            "./_cfg",
            "_cfg//",
            "_cfg/",
            "./_cfg/.",
        ],
    )
    def test_host_directory_requires_one_relative_segment(
        self, section: str, host_dir: str
    ) -> None:
        """Host mount roots cannot escape or replace the managed shared directory."""
        container_path = str(CONTAINER_HOME / ".custom")
        data = (
            {"auth": {"host_dir": host_dir, "container_mount": container_path}}
            if section == "auth"
            else {"mounts": [{"host_dir": host_dir, "container_path": container_path}]}
        )

        with pytest.raises(ValidationError, match="single directory segment"):
            RawAgentYaml.model_validate(data)

    @pytest.mark.parametrize(
        "credential_file",
        [str(MOCK_BASE / "secret.json"), "..", "../secret.json", "nested/../secret.json"],
    )
    def test_credential_file_cannot_escape_its_host_directory(self, credential_file: str) -> None:
        """Even normalized traversal is refused before credential paths reach host I/O."""
        data = {"provider": {"credential_file": credential_file}}

        with pytest.raises(ValidationError, match="credential_file"):
            RawAgentYaml.model_validate(data)

    @pytest.mark.parametrize("credential_file", [".", "./", "././"])
    def test_credential_file_cannot_name_the_shared_directory(self, credential_file: str) -> None:
        """Only an empty filename disables credential handling; directory aliases are invalid."""
        with pytest.raises(ValidationError, match="credential_file"):
            RawAgentYaml.model_validate({"provider": {"credential_file": credential_file}})

    @pytest.mark.parametrize("credential_file", ["", ".env", "nested/auth.json"])
    def test_relative_host_paths_preserve_absolute_container_paths(
        self, credential_file: str
    ) -> None:
        """Host containment does not constrain the independent container mount namespace."""
        container_path = str(CONTAINER_HOME / ".custom")
        spec = RawAgentYaml.model_validate(
            {
                "auth": {"host_dir": "_custom-config", "container_mount": container_path},
                "mounts": [{"host_dir": "_custom-data", "container_path": container_path}],
                "provider": {"credential_file": credential_file},
            }
        )

        assert spec.auth is not None
        assert spec.auth.host_dir == "_custom-config"
        assert spec.auth.container_mount == container_path
        assert spec.mounts[0].host_dir == "_custom-data"
        assert spec.mounts[0].container_path == container_path
        assert spec.provider is not None
        assert spec.provider.credential_file == credential_file

    def test_load_roster_rejects_escaping_host_mount(self, tmp_path: Path) -> None:
        """User overrides fail at schema loading, before their host paths are materialized."""
        user_dir = tmp_path / "agents"
        user_dir.mkdir()
        (user_dir / "escape.yaml").write_text(
            "kind: tool\nmounts:\n  - host_dir: ../outside\n"
            f"    container_path: {CONTAINER_HOME / '.custom'}\n"
        )
        with patch("terok_executor.roster.loader._user_agents_dir", return_value=user_dir):
            with pytest.raises(ValueError, match="escape.*invalid roster YAML"):
                load_roster()

    @pytest.mark.parametrize("alias", ["_cfg/.", "./_cfg", "_cfg//"])
    def test_load_roster_rejects_alias_of_credential_mount(
        self, tmp_path: Path, alias: str
    ) -> None:
        """A second raw directory spelling cannot bypass credential-mount deduplication."""
        user_dir = tmp_path / "agents"
        user_dir.mkdir()
        (user_dir / "aliased.yaml").write_text(
            "kind: tool\nauth:\n  host_dir: _cfg\n"
            f"  container_mount: {CONTAINER_HOME / '.custom'}\n"
            "provider:\n  credential_file: auth.json\nmounts:\n"
            f"  - host_dir: {alias}\n    container_path: {CONTAINER_HOME / '.alias'}\n"
        )
        with patch("terok_executor.roster.loader._user_agents_dir", return_value=user_dir):
            with pytest.raises(ValueError, match="aliased.*invalid roster YAML"):
                load_roster()

    @pytest.mark.parametrize(
        "bad_data",
        [
            pytest.param({"headles": {}}, id="top-level-section-typo"),
            pytest.param({"headless": {"prommpt_flag": "-p"}}, id="nested-field-typo"),
            pytest.param({"definitely_not_a_section": True}, id="unknown-root-key"),
            pytest.param(
                {"provider": {"default": "x", "tokn_env": {}}},
                id="nested-provider-typo",
            ),
        ],
    )
    def test_typos_and_unknowns_rejected(self, bad_data: dict) -> None:
        with pytest.raises(ValidationError, match="(Extra inputs|extra_forbidden)"):
            RawAgentYaml.model_validate(bad_data)

    @pytest.mark.parametrize(
        "session",
        [
            pytest.param({"supports_resume": True}, id="resume-without-mechanism"),
            pytest.param(
                {"supports_resume": True, "resume_flag": "--resume", "resume_subcommand": "resume"},
                id="both-flag-and-subcommand",
            ),
        ],
    )
    def test_invalid_resume_strategy_rejected(self, session: dict) -> None:
        """A resume claim needs exactly one mechanism — flag or subcommand, never both."""
        with pytest.raises(ValidationError, match="resume_flag|resume_subcommand"):
            RawAgentYaml.model_validate({"binary": "x", "session": session})

    def test_invalid_kind_rejected(self) -> None:
        with pytest.raises(ValidationError, match="kind"):
            RawAgentYaml.model_validate({"kind": "wizard"})

    def test_invalid_auth_mode_rejected(self) -> None:
        data = {
            "auth": {
                "host_dir": "_x",
                "container_mount": "/x",
                "modes": ["login", "telepathy"],
            }
        }
        with pytest.raises(ValidationError, match="modes"):
            RawAgentYaml.model_validate(data)

    def test_invalid_credential_type_rejected(self) -> None:
        data = {
            "provider": {
                "default": "x",
                "credential_type": "smoke-signal",
            }
        }
        with pytest.raises(ValidationError, match="credential_type"):
            RawAgentYaml.model_validate(data)

    def test_invalid_help_section_rejected(self) -> None:
        with pytest.raises(ValidationError, match="section"):
            RawAgentYaml.model_validate({"help": {"section": "elsewhere"}})

    def test_install_depends_on_accepts_string_shorthand(self) -> None:
        spec = RawAgentYaml.model_validate({"install": {"depends_on": "claude"}})
        assert spec.install is not None
        assert spec.install.depends_on == ["claude"]

    def test_install_depends_on_accepts_list(self) -> None:
        spec = RawAgentYaml.model_validate({"install": {"depends_on": ["claude", "codex"]}})
        assert spec.install is not None
        assert spec.install.depends_on == ["claude", "codex"]

    def test_load_roster_surfaces_bad_user_yaml(self, tmp_path: Path) -> None:
        """A user file with a typo aborts the load with a pointed error."""
        user_dir = tmp_path / "agents"
        user_dir.mkdir()
        (user_dir / "broken.yaml").write_text(
            "kind: native\nlabel: Broken\nbinary: broken\n"
            "git_identity:\n  name: B\n  email: b@b.b\n"
            "headless:\n  prommpt_flag: '-p'\n"  # typo
        )
        with patch("terok_executor.roster.loader._user_agents_dir", return_value=user_dir):
            with pytest.raises(ValueError, match="broken.*invalid roster YAML"):
                load_roster()

    @pytest.mark.parametrize(
        ("provider", "message"),
        [
            ("nosuch", "binds provider 'nosuch', which has no"),
            ("anthropic", "'anthropic' is bound by more than one agent"),
        ],
    )
    def test_agent_must_bind_a_free_provider(
        self, tmp_path: Path, provider: str, message: str
    ) -> None:
        """One provider is one vault route, so it must exist and have one owner."""
        (tmp_path / "zeta.yaml").write_text(
            f"kind: native\nlabel: Zeta\nbinary: zeta\nprovider:\n  default: {provider}\n"
        )
        with (
            patch("terok_executor.roster.loader._user_agents_dir", return_value=tmp_path),
            pytest.raises(ValueError, match=message),
        ):
            load_roster()

    def test_bad_provider_yaml_is_named(self, tmp_path: Path) -> None:
        """A user's provider file with an unknown field aborts the load with its name."""
        (tmp_path / "mine.yaml").write_text("upstraem: https://api.example.org\n")  # typo
        with (
            patch("terok_executor.roster.loader.providers_config_dir", return_value=tmp_path),
            pytest.raises(ValueError, match="'mine': invalid provider YAML"),
        ):
            load_roster()

    @pytest.mark.parametrize("name", sorted(_load_bundled_agents()))
    def test_every_bundled_yaml_validates(self, name: str) -> None:
        """Every shipped YAML must pass strict validation — guards against
        regressions where we'd ship a broken file."""
        from terok_executor.roster.loader import _check_roster_version

        data = _load_bundled_agents()[name]
        _check_roster_version(name, data, source=f"bundled {name}")
        RawAgentYaml.model_validate(data)


class TestToadWrapperCoverage:
    """The bundled toad launcher must know every toad alias the roster installs."""

    def test_launcher_maps_every_installed_alias(self) -> None:
        """A toad alias missing from the launcher's map installs but cannot run.

        ``openroutertoad`` shipped in exactly that state — symlinked by
        openrouter.yaml, absent from the map, dying with ``unknown toad
        wrapper``.  The alias names are per-provider coinages that cannot be
        derived, so only this check keeps the two lists in step.
        """
        script = (
            resources.files("terok_executor") / "resources" / "scripts" / "opencode-toad"
        ).read_text(encoding="utf-8")
        aliases = self._installed_toad_aliases()
        assert aliases, "expected the roster to install toad aliases"
        for alias in aliases:
            assert f'"{alias}":' in script, f"{alias} is symlinked but unmapped"

    @staticmethod
    def _installed_toad_aliases() -> set[str]:
        """Collect the ``*toad`` command names providers symlink to opencode-toad."""
        pattern = re.compile(rf"opencode-toad\s+{re.escape(CONTAINER_BIN_DIR)}/(\S+)")
        return {
            match
            for provider in AgentRoster.shared().providers.values()
            if provider.install_spec
            for match in pattern.findall(provider.install_spec.run_as_root)
        }


class TestImageStorageGenerations:
    """The image, not today's roster, chooses the shared directories a task uses."""

    @pytest.fixture
    def roster(self, tmp_path: Path) -> AgentRoster:
        """A newer host still supports the generations selected by older images."""
        overrides = tmp_path / "agents"
        overrides.mkdir()
        for name in ("claude", "opencode"):
            (overrides / f"{name}.yaml").write_text("storage_generation: 2\n")
        with patch("terok_executor.roster.loader._user_agents_dir", return_value=overrides):
            return load_roster()

    @pytest.mark.parametrize("value", [-1, True, 1.0, "2", None])
    def test_strict_storage_generation(self, value: object) -> None:
        with pytest.raises(ValidationError, match="storage_generation"):
            RawAgentYaml.model_validate({"storage_generation": value})

    def test_generation_suffix_is_reserved_for_physical_mounts(self) -> None:
        with pytest.raises(ValidationError, match="reserved storage-generation suffix"):
            RawAgentYaml.model_validate(
                {"mounts": [{"host_dir": "_x.g1", "container_path": str(CONTAINER_HOME / ".x")}]}
            )

    def test_two_entries_cannot_own_one_versioned_store(self, tmp_path: Path) -> None:
        overrides = tmp_path / "agents"
        overrides.mkdir()
        (overrides / "opencode.yaml").write_text("storage_generation: 1\n")
        (overrides / "other.yaml").write_text(
            "kind: tool\nmounts:\n  - host_dir: _opencode-data\n"
            f"    container_path: {CONTAINER_HOME / '.other'}\n"
        )
        with patch("terok_executor.roster.loader._user_agents_dir", return_value=overrides):
            with pytest.raises(ValueError, match="multiple owners"):
                load_roster()

    def test_resolves_auth_and_explicit_mounts_from_image(self, roster: AgentRoster) -> None:
        labels = {STORAGE_GENERATIONS_LABEL: '{"opencode":1,"claude":1}'}
        image = roster.for_image(labels)
        assert image.storage_generations == {"opencode": 1, "claude": 1}
        assert image.mount_host_dir("_opencode-data") == "_opencode-data.g1"
        assert image.get_auth_provider("claude").host_dir_name == "_claude-config.g1"
        mounts = {m.host_dir: m.container_path for m in image.mounts}
        assert mounts["_opencode-data.g1"] == str(CONTAINER_HOME / ".local/share/opencode")
        assert mounts["_claude-config.g1"] == image.get_auth_provider("claude").container_mount
        assert image.mount_host_dir("_blablador-config") == "_blablador-config"
        assert roster.mount_host_dir("_opencode-data") == "_opencode-data.g2"

    def test_uninstalled_agent_does_not_expose_a_versioned_store(self, roster: AgentRoster) -> None:
        image = roster.for_image({STORAGE_GENERATIONS_LABEL: '{"vibe":0}'})
        assert "opencode" not in image.storage_generations
        assert "claude" not in image.auth_providers
        assert all(m.storage_owner not in ("opencode", "claude") for m in image.mounts)
        with pytest.raises(ValueError, match="Unknown shared mount"):
            image.mount_host_dir("_opencode-config")

    def test_legacy_image_gets_only_original_paths(self, roster: AgentRoster) -> None:
        image = roster.for_image({AGENTS_LABEL: "opencode"})
        assert image.storage_generations["opencode"] == 0
        assert image.mount_host_dir("_opencode-data") == "_opencode-data"
        assert image.get_auth_provider("claude").host_dir_name == "_claude-config"
        assert all(not m.host_dir.endswith(".g2") for m in image.mounts)

    @pytest.mark.parametrize(
        "value",
        [
            "not-json",
            "null",
            "[]",
            '{"opencode":1,"opencode":0}',
            '{"unknown":0}',
            '{"opencode":true}',
            '{"opencode":"1"}',
            '{"opencode":-1}',
            '{"opencode":3}',
        ],
    )
    def test_invalid_claims_fail_closed(self, roster: AgentRoster, value: str) -> None:
        with pytest.raises(ValueError, match="Invalid|Unsupported"):
            roster.for_image({STORAGE_GENERATIONS_LABEL: value})

    def test_incomplete_image_manifest_fails_closed(self, roster: AgentRoster) -> None:
        labels = {
            AGENTS_LABEL: "opencode,vibe",
            STORAGE_GENERATIONS_LABEL: json.dumps({"vibe": 0}),
        }
        with pytest.raises(ValueError, match="does not match"):
            roster.for_image(labels)
