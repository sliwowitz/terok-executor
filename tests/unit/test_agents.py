# SPDX-FileCopyrightText: 2025 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Tests for agent configuration: wrapper generation, session hooks, and config dir."""

from __future__ import annotations

import json
import shlex
import tempfile
import unittest.mock
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from terok_executor.provider import wrappers as wrappers_module
from terok_executor.provider.agents import (
    AgentConfigSpec,
    _inject_opencode_instructions,
    _write_session_hook,
    prepare_agent_config_dir,
)
from terok_executor.provider.providers import AGENTS, OPENCODE_PROVIDERS
from terok_executor.provider.wrappers import (
    CLAUDE_OAUTH_UNROUTED_ENV,
    CLAUDE_OAUTH_UNROUTED_ON,
    IDENTITY_EMAIL_ENV,
    IDENTITY_NAME_ENV,
    OPENCODE_HARNESS,
    generate_agent_wrapper,
    generate_all_wrappers,
    generate_provider_shortcut,
)
from tests.constants import (
    CONTAINER_CLAUDE_MEMORY_OVERRIDE,
    CONTAINER_CLAUDE_SESSION_PATH,
    CONTAINER_TEROK_DIR,
    CONTAINER_TEROK_SHARE_DIR,
)


class TestGenerateClaudeWrapper:
    """Tests for _generate_claude_wrapper."""

    def test_basic_wrapper(self) -> None:
        """Wrapper applies git env vars and grants no directory on the command line."""
        wrapper = generate_agent_wrapper(AGENTS["claude"])
        assert "claude()" in wrapper
        assert "--add-dir" not in wrapper
        assert "_terok_apply_git_identity Claude noreply@anthropic.com" in wrapper

    def test_wrapper_does_not_synthesize_agents_flag(self) -> None:
        """terok no longer injects --agents; native .claude/agents/ is discovered by Claude."""
        wrapper = generate_agent_wrapper(AGENTS["claude"])
        assert "agents.json" not in wrapper
        assert "--agents" not in wrapper

    def test_wrapper_includes_append_system_prompt(self) -> None:
        """Wrapper injects --append-system-prompt via a runtime file guard."""
        wrapper = generate_agent_wrapper(AGENTS["claude"])
        assert "[ -f /home/dev/.terok/input/instructions.md ]" in wrapper
        assert "--append-system-prompt" in wrapper

    def test_wrapper_timeout_support(self) -> None:
        """Wrapper parses --terok-timeout and wraps claude with timeout."""
        wrapper = generate_agent_wrapper(AGENTS["claude"])
        assert "--terok-timeout" in wrapper
        assert 'timeout "$_timeout" claude' in wrapper
        assert 'command claude "${_args[@]}" "$@"' in wrapper

    def test_wrapper_resume_from_session_file(self) -> None:
        """Wrapper adds --resume from claude-session.txt unless --terok-new-session says not to."""
        wrapper = generate_agent_wrapper(AGENTS["claude"])
        assert "claude-session.txt" in wrapper
        assert '_args+=(--resume "$_resumed")' in wrapper
        assert "--terok-new-session) _new_session=1" in wrapper
        assert '[ -z "$_new_session" ] && [ -s' in wrapper

    def test_wrapper_hints_instead_of_retrying(self) -> None:
        """A failed resume ends in a hint — no timing guard, no retry, no file removal."""
        wrapper = generate_agent_wrapper(AGENTS["claude"])
        assert "_terok_resume_or_fresh" not in wrapper
        assert "_terok_resume_hint claude" in wrapper
        assert "rm -f" not in wrapper

    def test_wrapper_frames_help(self) -> None:
        """-h/--help route through the shared help framing with Claude's flag list."""
        wrapper = generate_agent_wrapper(AGENTS["claude"])
        assert "-h|--help) _terok_wrapper_help claude" in wrapper
        for flag in ("--terok-timeout SECS", "--provider NAME", "--terok-new-session"):
            assert flag in wrapper, flag

    def test_wrapper_sets_memory_override(self) -> None:
        """Wrapper exports CLAUDE_COWORK_MEMORY_PATH_OVERRIDE."""
        wrapper = generate_agent_wrapper(AGENTS["claude"])
        assert f'"{CONTAINER_CLAUDE_MEMORY_OVERRIDE}"' in wrapper

    def test_wrapper_picks_up_initial_prompt(self) -> None:
        """Wrapper consumes initial-prompt.txt one-shot, gated on no resume."""
        wrapper = generate_agent_wrapper(AGENTS["claude"])
        assert "/home/dev/.terok/input/initial-prompt.txt" in wrapper
        assert "terok-initial-prompt.py claim" in wrapper
        # Resume always wins — pickup is skipped if the session file is present.
        assert f"[ ! -s {CONTAINER_CLAUDE_SESSION_PATH} ]" in wrapper


class TestRuntimeProviderWrappers:
    """Wrappers honor a runtime-selected provider (TEROK_PROVIDER / --provider)."""

    def test_claude_routes_via_environment(self) -> None:
        """Claude resolves the provider's vault endpoint and exports it."""
        wrapper = generate_agent_wrapper(AGENTS["claude"])
        assert 'local _provider="${TEROK_PROVIDER:-}"' in wrapper
        assert "--provider) _provider=" in wrapper
        # Var name is built from Claude's own protocol; bearer is its oauth var.
        assert "TEROK_PROVIDER_${_pu}_BASE_ANTHROPIC_MESSAGES" in wrapper
        assert 'export ANTHROPIC_BASE_URL="$_prov_base"' in wrapper
        assert 'export CLAUDE_CODE_OAUTH_TOKEN="$_prov_token"' in wrapper

    def test_codex_runs_bare_until_a_provider_is_selected(self) -> None:
        """Codex runs its binary by default (its config_patch routes the default);
        a selected provider re-points it through codex-provider."""
        wrapper = generate_agent_wrapper(AGENTS["codex"])
        assert 'local _provider="${TEROK_PROVIDER:-}"' in wrapper
        assert "_runner=(codex)" in wrapper
        assert "_runner=(codex-provider)" not in wrapper
        assert '_runner=(codex-provider --provider "$_provider")' in wrapper

    def test_vibe_runs_bare_until_a_provider_is_selected(self) -> None:
        """Vibe runs its binary by default (its config_patch routes mistral);
        a selected provider re-points it through vibe-provider."""
        wrapper = generate_agent_wrapper(AGENTS["vibe"])
        assert "_runner=(vibe)" in wrapper
        assert "_runner=(vibe-provider)" not in wrapper
        assert '_runner=(vibe-provider --provider "$_provider")' in wrapper

    def test_opencode_launcher_unchanged(self) -> None:
        """OpenCode keeps routing through its existing launcher (regression)."""
        wrapper = generate_agent_wrapper(AGENTS["opencode"])
        assert '_runner=(opencode-provider --provider "$_provider")' in wrapper

    def test_pi_always_routes_through_its_launcher(self) -> None:
        """Pi (launcher mode ``always``) runs pi-provider every launch, no _runner array."""
        wrapper = generate_agent_wrapper(AGENTS["pi"])
        assert "pi-provider" in wrapper
        assert "_runner=(" not in wrapper

    def test_harnesses_declare_manifest_protocol(self) -> None:
        """opencode/pi declare openai-chat so the readiness manifest surfaces them
        paired with openai-chat providers — the universal cross-provider path."""
        assert AGENTS["opencode"].protocol == "openai-chat"
        assert AGENTS["pi"].protocol == "openai-chat"

    def test_codex_preflight_refuses_without_a_ready_provider(self) -> None:
        """Codex checks its effective provider's vault handle before launch, so an
        unauthenticated task fails with an actionable message instead of codex's
        opaque ``EOF while parsing a value`` on an empty credential file."""
        wrapper = generate_agent_wrapper(AGENTS["codex"])
        assert 'local _eff="${_provider:-openai}"' in wrapper
        assert 'local _handle="TEROK_PROVIDER_${_eff^^}_BASE_OPENAI_RESPONSES"' in wrapper
        assert 'if [ -z "${!_handle:-}" ] && [ -z "$_own_login" ]; then' in wrapper
        assert "codex has no authenticated openai-responses provider" in wrapper
        assert "terok auth codex" in wrapper

    def test_vibe_preflight_checks_its_own_default_and_protocol(self) -> None:
        """Vibe's guard resolves against its baked default (mistral) and wire
        protocol (openai-chat), independent of codex's."""
        wrapper = generate_agent_wrapper(AGENTS["vibe"])
        assert 'local _eff="${_provider:-mistral}"' in wrapper
        assert 'local _handle="TEROK_PROVIDER_${_eff^^}_BASE_OPENAI_CHAT"' in wrapper
        assert "vibe has no authenticated openai-chat provider" in wrapper

    def test_claude_preflight_refuses_without_an_authenticated_default(self) -> None:
        """Claude checks its default provider's vault handle before launch, so an
        unauthenticated task fails naming ``terok auth claude`` instead of a bare
        ConnectionRefused from its firewall-blocked first-run login (terok#1273).
        The check is a helper of its own, which the ACP launcher calls too."""
        wrapper = generate_agent_wrapper(AGENTS["claude"])
        helper = wrapper[wrapper.index("_terok_claude_ready() {") : wrapper.index("claude() {")]
        assert "local _eff=anthropic" in helper
        assert 'local _handle="TEROK_PROVIDER_${_eff^^}_BASE_ANTHROPIC_MESSAGES"' in helper
        assert 'if [ -z "${!_handle:-}" ]; then' in helper
        assert "claude has no authenticated anthropic-messages provider" in helper
        assert "Authenticate one on the host:  terok auth claude" in helper
        assert "In-container login is blocked by the egress firewall." in helper
        assert "_terok_claude_ready selectable || return 1" in wrapper

    def test_claude_preflight_checks_the_endpoint_it_will_use(self) -> None:
        """A selected provider is checked for a credential of its own (a token in
        the snapshot); only without a selection that routes — none, or one that
        falls back — is the default checked.  Both checks sit after ``--help``
        and before the one-shot initial-prompt pickup, so neither help nor a
        refusal consumes the prompt."""
        wrapper = generate_agent_wrapper(AGENTS["claude"])
        launch = wrapper[wrapper.index("claude() {") :]
        selection = launch.index('if [ -z "$_prov_token" ]; then')
        default = launch.index('if [ -z "$_prov_base" ]; then')
        assert launch.index("-h|--help)") < launch.index('local _prov_base=""') < selection
        assert selection < default < launch.index("initial-prompt.txt")

    def test_claude_refusal_names_each_bound_providers_auth_entry(self) -> None:
        """A provider an agent binds is authenticated under that agent's entry,
        so the selection refusal maps it there (``anthropic`` → ``terok auth
        claude``); any other provider is named as-is."""
        wrapper = generate_agent_wrapper(AGENTS["claude"])
        bound = {
            agent.provider_binding.default: agent.name
            for agent in AGENTS.values()
            if agent.provider_binding
            and agent.provider_binding.default
            and agent.provider_binding.default != agent.name
        }
        assert bound["anthropic"] == "claude"
        for provider, entry in bound.items():
            assert f"{provider}) _auth={entry} ;;" in wrapper, provider
        assert 'local _auth="${_provider,,}"' in wrapper
        assert 'echo "  Authenticate it on the host:  terok auth $_auth" >&2' in wrapper

    def test_claude_default_check_reads_the_exported_routing_flag(self) -> None:
        """A handle proves a stored login, not a route from Claude's default
        endpoint, so the default-path check goes on to the routing check once
        the handle is there, passing on whether its caller can select.  That
        check reads the flag by the exported name and compares it against the
        exported value, the two halves terok sets."""
        wrapper = generate_agent_wrapper(AGENTS["claude"])
        ready = wrapper[
            wrapper.index("_terok_claude_ready() {") : wrapper.index("_terok_claude_routed() {")
        ]
        routed = wrapper[wrapper.index("_terok_claude_routed() {") : wrapper.index("claude() {")]
        assert ready.index('if [ -z "${!_handle:-}" ]; then') < ready.index(
            '_terok_claude_routed "$_eff" "${1:-}"'
        )
        assert f"local _flag={shlex.quote(CLAUDE_OAUTH_UNROUTED_ENV)}" in routed
        on = shlex.quote(CLAUDE_OAUTH_UNROUTED_ON)
        assert f'[ "${{!_flag:-}}" = {on} ] || return 0' in routed

    def test_claude_routing_check_renders_the_exported_name_and_value(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The template spells neither half of the flag: it renders the name and
        the on-value the wrappers module exports, so a change to either constant
        reaches the shell, and terok, which reads the same constants, stays in
        step with it."""
        monkeypatch.setattr(wrappers_module, "CLAUDE_OAUTH_UNROUTED_ENV", "SENTINEL_UNROUTED")
        monkeypatch.setattr(wrappers_module, "CLAUDE_OAUTH_UNROUTED_ON", "sentinel-on")
        wrapper = generate_agent_wrapper(AGENTS["claude"])
        routed = wrapper[wrapper.index("_terok_claude_routed() {") : wrapper.index("claude() {")]
        assert "local _flag=SENTINEL_UNROUTED" in routed
        assert '[ "${!_flag:-}" = sentinel-on ] || return 0' in routed
        assert CLAUDE_OAUTH_UNROUTED_ENV not in wrapper

    def test_claude_routing_check_guards_the_default_endpoint_alone(self) -> None:
        """A routing selection, Claude's default provider named by hand
        included, goes through the selected provider's vault handle, so
        ``claude()`` reaches the routing check only through the default-path
        pre-flight, and tells it that a selection is open to the user."""
        wrapper = generate_agent_wrapper(AGENTS["claude"])
        launch = wrapper[wrapper.index("claude() {") :]
        assert "_terok_claude_routed" not in launch
        fallback = launch.index('if [ -z "$_prov_base" ]; then')
        assert fallback < launch.index("_terok_claude_ready selectable || return 1")

    def test_routing_flag_is_read_by_claude_alone(self) -> None:
        """No other agent's wrapper, provider alias or shared helper reads the
        flag: the stored login stays usable to OpenCode, Pi and the rest."""
        claude = generate_agent_wrapper(AGENTS["claude"])
        assert CLAUDE_OAUTH_UNROUTED_ENV in claude
        for name, agent in AGENTS.items():
            if name != "claude":
                assert CLAUDE_OAUTH_UNROUTED_ENV not in generate_agent_wrapper(agent), name
        for name in OPENCODE_PROVIDERS:
            assert CLAUDE_OAUTH_UNROUTED_ENV not in generate_provider_shortcut(name), name
        assert generate_all_wrappers().count(CLAUDE_OAUTH_UNROUTED_ENV) == claude.count(
            CLAUDE_OAUTH_UNROUTED_ENV
        )

    def test_preflight_guard_scoped_to_native_protocol_agents(self) -> None:
        """The guard is emitted only for native, protocol-routed CLIs (claude, codex,
        vibe).  Harnesses select a provider at runtime and bindingless CLIs have no
        default to check, so they must not carry it."""
        for name in ("opencode", "pi", "copilot"):
            wrapper = generate_agent_wrapper(AGENTS[name])
            assert 'local _handle="TEROK_PROVIDER_' not in wrapper, name
            assert "_terok_claude_ready" not in wrapper, name


class TestWriteSessionHook:
    """Tests for _write_session_hook."""

    def test_creates_settings_with_hook(self) -> None:
        """Creates settings.json with a SessionStart hook."""
        with tempfile.TemporaryDirectory() as td:
            settings_path = Path(td) / "settings.json"
            _write_session_hook(settings_path)
            data = json.loads(settings_path.read_text())
            assert "SessionStart" in data["hooks"]
            command = data["hooks"]["SessionStart"][0]["hooks"][0]["command"]
            assert "session_id" in command

    def test_merges_with_existing_settings(self) -> None:
        """Merges hook into existing settings.json without clobbering."""
        with tempfile.TemporaryDirectory() as td:
            settings_path = Path(td) / "settings.json"
            settings_path.write_text('{"permissions": {"allow": ["Read"]}}', encoding="utf-8")
            _write_session_hook(settings_path)
            data = json.loads(settings_path.read_text())
            assert data["permissions"] == {"allow": ["Read"]}
            assert "SessionStart" in data["hooks"]

    def test_idempotent_hook_write(self) -> None:
        """Calling twice doesn't create duplicate hooks."""
        with tempfile.TemporaryDirectory() as td:
            settings_path = Path(td) / "settings.json"
            _write_session_hook(settings_path)
            _write_session_hook(settings_path)
            data = json.loads(settings_path.read_text())
            assert len(data["hooks"]["SessionStart"]) == 1

    def test_does_not_rewrite_when_hook_present(self) -> None:
        """If equivalent hook exists, file is left untouched."""
        with tempfile.TemporaryDirectory() as td:
            settings_path = Path(td) / "settings.json"
            hook_command = (
                "python3 -c \"import json,sys; print(json.load(sys.stdin)['session_id'])\""
                ' > "$HOME/.terok/claude-session.txt"'
            )
            original = json.dumps(
                {
                    "hooks": {
                        "SessionStart": [{"hooks": [{"type": "command", "command": hook_command}]}]
                    }
                },
                separators=(",", ":"),
            )
            settings_path.write_text(original, encoding="utf-8")
            _write_session_hook(settings_path)
            assert settings_path.read_text(encoding="utf-8") == original

    def test_concurrent_writes_keep_single_hook(self) -> None:
        """Concurrent writes produce a single valid SessionStart entry."""
        with tempfile.TemporaryDirectory() as td:
            settings_path = Path(td) / "settings.json"
            with ThreadPoolExecutor(max_workers=8) as pool:
                futures = [pool.submit(_write_session_hook, settings_path) for _ in range(48)]
                for f in futures:
                    f.result()
            data = json.loads(settings_path.read_text())
            assert len(data["hooks"]["SessionStart"]) == 1


class TestPrepareAgentConfigDir:
    """Tests for prepare_agent_config_dir."""

    @staticmethod
    def _make_spec(tasks_root: Path, task_id: str, **kwargs: object) -> AgentConfigSpec:
        """Build a minimal AgentConfigSpec for testing."""
        return AgentConfigSpec(
            tasks_root=tasks_root,
            task_id=task_id,
            default_agent=None,
            mounts_base=kwargs.pop("mounts_base", None),
            instructions=kwargs.pop("instructions", None),
            **kwargs,
        )

    @unittest.mock.patch("terok_executor.provider.agents._write_session_hook")
    def test_writes_instructions(self, _mock: object, tmp_path: Path) -> None:
        """Instructions text is written to instructions.md."""
        with tempfile.TemporaryDirectory() as envs:
            spec = self._make_spec(
                tmp_path / "tasks", "t1", instructions="Custom.", mounts_base=Path(envs)
            )
            (tmp_path / "tasks" / "t1").mkdir(parents=True)
            d = prepare_agent_config_dir(spec)
            assert (d.parent / "agent-inputs" / "instructions.md").read_text(
                encoding="utf-8"
            ) == "Custom."

    @unittest.mock.patch("terok_executor.provider.agents._write_session_hook")
    def test_default_instructions_when_none(self, _mock: object, tmp_path: Path) -> None:
        """Default instructions.md written when instructions is None."""
        with tempfile.TemporaryDirectory() as envs:
            spec = self._make_spec(tmp_path / "tasks", "t2", mounts_base=Path(envs))
            (tmp_path / "tasks" / "t2").mkdir(parents=True)
            d = prepare_agent_config_dir(spec)
            assert "conventions" in (d.parent / "agent-inputs" / "instructions.md").read_text(
                encoding="utf-8"
            )

    @unittest.mock.patch("terok_executor.provider.agents._write_session_hook")
    def test_wrapper_has_append_system_prompt(self, _mock: object, tmp_path: Path) -> None:
        """Claude wrapper includes --append-system-prompt when instructions given."""
        with tempfile.TemporaryDirectory() as envs:
            spec = self._make_spec(
                tmp_path / "tasks", "t3", instructions="Test.", mounts_base=Path(envs)
            )
            (tmp_path / "tasks" / "t3").mkdir(parents=True)
            d = prepare_agent_config_dir(spec)
            wrapper = (d.parent / "agent-inputs" / "terok-executor.sh").read_text(encoding="utf-8")
            assert "--append-system-prompt" in wrapper


class TestInjectOpencodeInstructions:
    """Tests for _inject_opencode_instructions()."""

    def test_creates_file_if_missing(self) -> None:
        """Creates opencode.json with instructions entry and $schema."""
        with tempfile.TemporaryDirectory() as td:
            config_path = Path(td) / "opencode.json"
            _inject_opencode_instructions(config_path)
            data = json.loads(config_path.read_text(encoding="utf-8"))
            assert data["instructions"] == [
                str(CONTAINER_TEROK_SHARE_DIR / "task/input/instructions.md")
            ]
            assert data["$schema"] == "https://opencode.ai/config.json"

    def test_idempotent_when_already_present(self) -> None:
        """Does not duplicate the instructions entry on repeated calls."""
        with tempfile.TemporaryDirectory() as td:
            config_path = Path(td) / "opencode.json"
            _inject_opencode_instructions(config_path)
            _inject_opencode_instructions(config_path)
            data = json.loads(config_path.read_text(encoding="utf-8"))
            assert data["instructions"] == [
                str(CONTAINER_TEROK_SHARE_DIR / "task/input/instructions.md")
            ]

    def test_preserves_existing_instructions(self) -> None:
        """Appends to existing instructions list."""
        with tempfile.TemporaryDirectory() as td:
            config_path = Path(td) / "opencode.json"
            config_path.write_text(
                json.dumps({"instructions": ["/some/other/file.md"]}), encoding="utf-8"
            )
            _inject_opencode_instructions(config_path)
            data = json.loads(config_path.read_text(encoding="utf-8"))
            assert len(data["instructions"]) == 2

    def test_preserves_existing_config_keys(self) -> None:
        """Preserves other keys in the opencode.json file."""
        with tempfile.TemporaryDirectory() as td:
            config_path = Path(td) / "opencode.json"
            config_path.write_text(json.dumps({"model": "test/model"}), encoding="utf-8")
            _inject_opencode_instructions(config_path)
            data = json.loads(config_path.read_text(encoding="utf-8"))
            assert data["model"] == "test/model"

    def test_creates_parent_directories(self) -> None:
        """Creates parent directories if they do not exist."""
        with tempfile.TemporaryDirectory() as td:
            config_path = Path(td) / "nested" / "dir" / "opencode.json"
            _inject_opencode_instructions(config_path)
            assert config_path.is_file()

    def test_handles_invalid_json(self) -> None:
        """Overwrites file with valid config if existing JSON is invalid."""
        with tempfile.TemporaryDirectory() as td:
            config_path = Path(td) / "opencode.json"
            config_path.write_text("not valid json", encoding="utf-8")
            _inject_opencode_instructions(config_path)
            data = json.loads(config_path.read_text(encoding="utf-8"))
            assert data["instructions"] == [
                str(CONTAINER_TEROK_SHARE_DIR / "task/input/instructions.md")
            ]


class TestProviderShortcutWrappers:
    """Tests for the one-word aliases of curated OpenCode providers."""

    def test_alias_delegates_to_harness_wrapper(self) -> None:
        """Alias calls the harness wrapper with --provider, not the launcher symlink."""
        alias = generate_provider_shortcut("blablador")
        assert "blablador() {" in alias
        assert f'{OPENCODE_HARNESS} --provider blablador "$@"' in alias
        # Reaching opencode-provider directly is what stripped the alias of the
        # wrapper's session/prompt/timeout handling in the first place.
        assert "opencode-provider" not in alias

    def test_alias_carries_provider_git_identity(self) -> None:
        """Alias hands the harness wrapper the provider's identity, matching ACP."""
        alias = generate_provider_shortcut("blablador")
        assert f"export {IDENTITY_NAME_ENV}=Blablador" in alias
        assert f"export {IDENTITY_EMAIL_ENV}=noreply@blablador.localhost" in alias

    def test_alias_does_not_reimplement_wrapper_features(self) -> None:
        """Alias is pure delegation, so harness features are inherited, not copied."""
        alias = generate_provider_shortcut("kisski")
        code = "\n".join(line for line in alias.splitlines() if not line.lstrip().startswith("#"))
        for duplicated in ("initial-prompt.txt", "--terok-timeout", "_resume_args"):
            assert duplicated not in code

    def test_alias_owns_its_session_file_and_name(self) -> None:
        """The alias hands the wrapper its own session file and display name, unexported."""
        alias = generate_provider_shortcut("blablador")
        assert f"_terok_session_file={CONTAINER_TEROK_DIR}/blablador-session.txt" in alias
        assert "_terok_wrapper_name=blablador" in alias
        assert "export _terok_" not in alias

    def test_every_curated_provider_gets_an_alias(self) -> None:
        """Aliases are generated from the roster, so a new provider needs no wiring."""
        wrappers = generate_all_wrappers()
        assert OPENCODE_PROVIDERS, "expected curated OpenCode providers in the roster"
        for name in OPENCODE_PROVIDERS:
            assert f"{name}() {{" in wrappers

    def test_harness_wrapper_defaults_to_its_own_identity(self) -> None:
        """Without an override the harness commits as itself, not as a provider."""
        wrapper = generate_agent_wrapper(AGENTS[OPENCODE_HARNESS])
        assert f'_agent_name="${{{IDENTITY_NAME_ENV}:-}}"' in wrapper
        assert "_agent_name=opencode" in wrapper
        assert "_agent_email=noreply@opencode.ai" in wrapper

    def test_harness_wrapper_applies_resolved_identity(self) -> None:
        """The git identity call reads the resolved variables, not a baked literal."""
        wrapper = generate_agent_wrapper(AGENTS[OPENCODE_HARNESS])
        assert '_terok_apply_git_identity "$_agent_name" "$_agent_email"' in wrapper
        assert "_terok_apply_git_identity opencode noreply@opencode.ai" not in wrapper
