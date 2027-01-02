# SPDX-FileCopyrightText: 2025 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""terok-executor: single-agent task runner for hardened Podman containers.

Builds agent images, launches instrumented containers, and manages the
lifecycle of one AI coding agent at a time.  Designed for standalone use
(``terok-executor run claude .``) and as a library for terok orchestration.

The public surface is ``__all__`` below.  Key entry points:

- [`AgentRunner`][terok_executor.AgentRunner] — launch agents in containers
- [`Authenticator`][terok_executor.credentials.auth.Authenticator] — credential flow
- [`ImageBuilder`][terok_executor.ImageBuilder] — image construction
- [`AgentRoster.shared`][terok_executor.roster.loader.AgentRoster.shared] — YAML agent registry (process-wide cache)

Every public name is served lazily (PEP 562 ``__getattr__``): the
submodule that defines a symbol is imported only when that symbol is
first accessed, so a bare ``import terok_executor`` pays for neither the
``acp`` protocol stack nor ``terok_sandbox`` until something actually
reaches for a symbol that needs them.  The three ACP names
([`ACPEndpointStatus`][terok_executor.ACPEndpointStatus],
[`acp_socket_is_live`][terok_executor.acp_socket_is_live],
[`list_authenticated_agents`][terok_executor.list_authenticated_agents])
are deliberately kept off the roster-bootstrap path so the host-side
``acp list`` probe stays cheap.

Implementation-detail types (raw config schema fragments, ACP error
classes, internal result types, sidecar image / inject helpers) stay
in their submodules; reach into ``terok_executor.<sub>`` when you
need them.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

__version__: str = "0.0.0"  # placeholder; replaced at build time

from importlib.metadata import PackageNotFoundError, version as _meta_version

try:
    __version__ = _meta_version("terok-executor")
except PackageNotFoundError:
    pass  # editable install or running from source without metadata

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    # Names for type-checkers and IDEs only — never imported at runtime,
    # where ``__getattr__`` below resolves each on first use.  The
    # ``X as X`` redundant-alias form marks each as a deliberate
    # re-export (the ``py.typed`` contract for downstream consumers).
    from ._tree import COMMANDS as COMMANDS
    from .acp import (
        AcpEndpoint as AcpEndpoint,
        ACPEndpointStatus as ACPEndpointStatus,
        AcpPathBinding as AcpPathBinding,
        AcpPathMap as AcpPathMap,
        acp_socket_is_live as acp_socket_is_live,
        connect_acp as connect_acp,
        list_authenticated_agents as list_authenticated_agents,
    )
    from .acp.kit import KIT_LABEL as KIT_LABEL, acp_from_labels as acp_from_labels
    from .bindings import HostBindings as HostBindings
    from .commands import COMMANDS as AGENT_COMMANDS  # noqa: F401 - renamed re-export
    from .config_schema import (
        ExecutorConfigView as ExecutorConfigView,
        RawImageSection as RawImageSection,
    )
    from .container.build import (
        AGENTS_LABEL as AGENTS_LABEL,
        DEFAULT_BASE_IMAGE as DEFAULT_BASE_IMAGE,
        BuildError as BuildError,
        ImageBuilder as ImageBuilder,
        ImageSet as ImageSet,
        build_project_image as build_project_image,
        known_family as known_family,
        package_repo_hosts as package_repo_hosts,
    )
    from .container.cache import seed_workspace_from_clone_cache as seed_workspace_from_clone_cache
    from .container.env import (
        ContainerEnvSpec as ContainerEnvSpec,
        assemble_container_env as assemble_container_env,
    )
    from .container.inject import inject_prompt as inject_prompt
    from .container.runner import AgentRunner as AgentRunner
    from .credentials.auth import (
        AUTH_PROVIDERS as AUTH_PROVIDERS,
        Authenticator as Authenticator,
        AuthProvider as _AuthProvider,
        AuthSession as AuthSession,
        credential_provider as credential_provider,
        exposed_logins as exposed_logins,
        load_auth_providers as load_auth_providers,
        prepare_login_session as prepare_login_session,
        store_api_key as store_api_key,
    )
    from .credentials.vault_commands import (
        VAULT_COMMANDS as VAULT_COMMANDS,
        scan_leaked_credentials as scan_leaked_credentials,
    )
    from .krun import (
        KrunHost as KrunHost,
        KrunHostKeypair as KrunHostKeypair,
        ensure_krun_host_keypair as ensure_krun_host_keypair,
    )
    from .provider.agents import (
        AgentConfigSpec as AgentConfigSpec,
        prepare_agent_config_dir as prepare_agent_config_dir,
    )
    from .provider.instructions import (
        bundled_default_instructions as bundled_default_instructions,
        resolve_instructions as resolve_instructions,
    )
    from .provider.providers import (
        AGENT_NAMES as AGENT_NAMES,
        AGENTS as AGENTS,
        Agent as Agent,
        CLIOverrides as CLIOverrides,
        get_agent as get_agent,
        resolve_agent_value as resolve_agent_value,
    )
    from .provider.wrappers import (
        CLAUDE_OAUTH_UNROUTED_ENV as CLAUDE_OAUTH_UNROUTED_ENV,
        CLAUDE_OAUTH_UNROUTED_ON as CLAUDE_OAUTH_UNROUTED_ON,
    )
    from .roster import (
        AgentRoster as AgentRoster,
        EgressProjection as EgressProjection,
        providers_config_dir as providers_config_dir,
    )
    from .sandbox import check_setup as check_setup, ensure_sandbox_ready as ensure_sandbox_ready
    from .storage import (
        SharedMountStorageInfo as SharedMountStorageInfo,
        TaskStorageInfo as TaskStorageInfo,
    )
    from .task_files import (
        CONTAINER_AGENT_INPUTS as CONTAINER_AGENT_INPUTS,
        INITIAL_PROMPT_CONSUMED_FILENAME as INITIAL_PROMPT_CONSUMED_FILENAME,
        INITIAL_PROMPT_FILENAME as INITIAL_PROMPT_FILENAME,
        MAX_PROMPT_BYTES as MAX_PROMPT_BYTES,
        InputProtocolMismatch as InputProtocolMismatch,
        agent_config_volumes as agent_config_volumes,
        agent_event_dir as agent_event_dir,
        agent_input_dir as agent_input_dir,
        require_image_input_protocol as require_image_input_protocol,
        require_task_input_protocol as require_task_input_protocol,
        write_initial_prompt as write_initial_prompt,
    )


#: Public symbol → defining submodule (relative dotted path).  The single
#: source of truth for lazy resolution *and* ``__all__``.
_LAZY: dict[str, str] = {
    # ACP host-proxy (per-task multi-agent aggregator)
    "ACPEndpointStatus": ".acp",
    "AcpEndpoint": ".acp",
    "AcpPathBinding": ".acp",
    "AcpPathMap": ".acp",
    "acp_socket_is_live": ".acp",
    "connect_acp": ".acp",
    "list_authenticated_agents": ".acp",
    "KIT_LABEL": ".acp.kit",
    "acp_from_labels": ".acp.kit",
    # Provider registry + behaviour
    "AGENTS": ".provider.providers",
    "Agent": ".provider.providers",
    "AGENT_NAMES": ".provider.providers",
    "CLIOverrides": ".provider.providers",
    "get_agent": ".provider.providers",
    "resolve_agent_value": ".provider.providers",
    # Task input/state boundary
    **dict.fromkeys(
        (
            "CONTAINER_AGENT_INPUTS",
            "INITIAL_PROMPT_FILENAME",
            "INITIAL_PROMPT_CONSUMED_FILENAME",
            "MAX_PROMPT_BYTES",
            "InputProtocolMismatch",
            "agent_input_dir",
            "agent_event_dir",
            "agent_config_volumes",
            "write_initial_prompt",
            "require_task_input_protocol",
            "require_image_input_protocol",
        ),
        ".task_files",
    ),
    # Agent config preparation
    "AgentConfigSpec": ".provider.agents",
    "prepare_agent_config_dir": ".provider.agents",
    # In-container wrapper contract (env vars the host sets for the wrappers)
    "CLAUDE_OAUTH_UNROUTED_ENV": ".provider.wrappers",
    "CLAUDE_OAUTH_UNROUTED_ON": ".provider.wrappers",
    # Instructions
    "bundled_default_instructions": ".provider.instructions",
    "resolve_instructions": ".provider.instructions",
    # Auth
    "AUTH_PROVIDERS": ".credentials.auth",
    "Authenticator": ".credentials.auth",
    "AuthSession": ".credentials.auth",
    "credential_provider": ".credentials.auth",
    "exposed_logins": ".credentials.auth",
    "load_auth_providers": ".credentials.auth",
    "prepare_login_session": ".credentials.auth",
    "store_api_key": ".credentials.auth",
    # Vault credential scanning
    "scan_leaked_credentials": ".credentials.vault_commands",
    "VAULT_COMMANDS": ".credentials.vault_commands",
    # Config schema (executor-owned slice of the shared config.yml)
    "ExecutorConfigView": ".config_schema",
    "RawImageSection": ".config_schema",
    # Build: image construction + resource staging
    "AGENTS_LABEL": ".container.build",
    "DEFAULT_BASE_IMAGE": ".container.build",
    "BuildError": ".container.build",
    "ImageBuilder": ".container.build",
    "ImageSet": ".container.build",
    "build_project_image": ".container.build",
    "known_family": ".container.build",
    "package_repo_hosts": ".container.build",
    # Container environment assembly
    "HostBindings": ".bindings",
    "ContainerEnvSpec": ".container.env",
    "assemble_container_env": ".container.env",
    # Clone cache + injection helpers
    "inject_prompt": ".container.inject",
    "seed_workspace_from_clone_cache": ".container.cache",
    # Runner facade
    "AgentRunner": ".container.runner",
    # Roster (agent catalog + config resolution)
    **dict.fromkeys(("AgentRoster", "EgressProjection", "providers_config_dir"), ".roster"),
    # Command registries
    "COMMANDS": "._tree",
    "AGENT_COMMANDS": ".commands:COMMANDS",
    # Storage queries (filesystem footprint measurement)
    "SharedMountStorageInfo": ".storage",
    "TaskStorageInfo": ".storage",
    # Sandbox bootstrap composition
    "ensure_sandbox_ready": ".sandbox",
    "check_setup": ".sandbox",
    # Krun (KVM-microVM) provisioning + runtime factory
    "KrunHost": ".krun",
    "KrunHostKeypair": ".krun",
    "ensure_krun_host_keypair": ".krun",
}

#: Names that must resolve *without* triggering the roster bootstrap: the ACP
#: queries read a Unix socket / credential DB, the config-path accessor only
#: applies XDG resolution, and the wrapper env var's name and value are plain
#: strings.  None needs the agent registry.
_BOOTSTRAP_FREE = frozenset(
    {
        "ACPEndpointStatus",
        "AcpEndpoint",
        "AcpPathBinding",
        "AcpPathMap",
        "KIT_LABEL",
        "acp_from_labels",
        "acp_socket_is_live",
        "connect_acp",
        "list_authenticated_agents",
        "HostBindings",
        "providers_config_dir",
        "CLAUDE_OAUTH_UNROUTED_ENV",
        "CLAUDE_OAUTH_UNROUTED_ON",
    }
)

__all__ = ["__version__", *_LAZY]

_bootstrapped = False


def _bootstrap_roster() -> None:
    """Populate the module-level agent mappings from the YAML roster.

    The defining modules create empty ``AGENTS``, ``AUTH_PROVIDERS``, and
    ``OPENCODE_PROVIDERS`` mappings. This function fills the mappings one time
    from the shared roster. It also sets the callback that writes routes after
    authentication. The root package owns this setup to prevent the
    ``roster → auth/providers → roster`` import cycle. The leaf modules do not
    depend on the roster.
    """
    global AGENT_NAMES  # noqa: PLW0603 - tuple requires rebind

    import terok_executor.provider.providers as _reg
    from terok_executor.credentials.auth import (
        AUTH_PROVIDERS,
        _set_auth_context_loader,
        _set_vault_route_refresher,
    )
    from terok_executor.roster import AgentRoster

    roster = AgentRoster.shared()

    def _load_current_auth_context() -> tuple[dict[str, _AuthProvider], Callable[[], Path]]:
        """Load auth providers and route publication from one fresh roster."""
        current = AgentRoster.load()
        return current.auth_providers, current.ensure_vault_routes

    _set_auth_context_loader(_load_current_auth_context)
    _set_vault_route_refresher(roster.ensure_vault_routes)
    _reg.AGENTS.update(roster.agents)
    AUTH_PROVIDERS.update(roster.auth_providers)
    AGENT_NAMES = _reg.AGENT_NAMES = roster.agent_names
    _reg.OPENCODE_PROVIDERS.update(
        {
            p.name: p.opencode_config.config_dir
            for p in roster.providers.values()
            if p.opencode_config
        }
    )


def _ensure_bootstrapped() -> None:
    """Run [`_bootstrap_roster`][terok_executor._bootstrap_roster] exactly once.

    Deferred out of module import so a bare ``import terok_executor``
    doesn't pay for the roster YAML load (and its ``terok_sandbox``
    pull).  Triggered on the first access of any registry-backed public
    name and by the CLI entry point before it dispatches a command.
    """
    global _bootstrapped
    if _bootstrapped:
        return
    _bootstrapped = True
    _bootstrap_roster()


def __getattr__(name: str) -> object:
    """Resolve a public name to its defining submodule on first access (PEP 562).

    A ``"module:attr"`` target renames on the way through — the sole
    aliased export is ``AGENT_COMMANDS``, which is ``COMMANDS`` in
    [`.commands`][terok_executor.commands] (``COMMANDS`` at the package
    root is the *composed* tree from [`._tree`][terok_executor._tree]).
    """
    try:
        target = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    if name not in _BOOTSTRAP_FREE:
        _ensure_bootstrapped()
    module_path, _, source_name = target.partition(":")
    value = getattr(importlib.import_module(module_path, __name__), source_name or name)
    globals()[name] = value  # cache so subsequent lookups skip __getattr__
    return value


def __dir__() -> list[str]:
    """Expose the lazy names to ``dir()`` / autocompletion."""
    return sorted({*globals(), *_LAZY})
