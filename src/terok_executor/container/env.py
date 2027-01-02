# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Assembles container environment variables and volume mounts for agent launches.

Both ``terok-executor run`` (standalone) and ``terok`` (project orchestrator)
construct identical container environments — shared config mounts, vault
tokens, git identity, unrestricted-mode flags.  This module provides
the canonical assembly function so that logic lives in one place.

Usage::

    from terok_executor.container.env import ContainerEnvSpec, assemble_container_env
    from terok_executor import AgentRoster

    result = assemble_container_env(
        ContainerEnvSpec(
            task_id="abc", agent_name="claude", agent_config_dir=Path("task/agent-config")
        ),
        AgentRoster.shared(),
    )
    # result.env, result.volumes
"""

from __future__ import annotations

import json
import logging
import os
import stat
from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from terok_util import (
    UnsafePathError,
    open_untrusted_directory,
    read_untrusted_bytes,
    write_untrusted_bytes,
)

from terok_executor._util import detect_host_timezone
from terok_executor.bindings import HostBindings
from terok_executor.credentials.vendor_files import CODEX_LOGIN_FILE, MAX_CREDENTIAL_BYTES
from terok_executor.guest import CODEX_KIT_HOME
from terok_executor.integrations.sandbox import (
    CONTAINER_SSH_SIGNER_SOCKET,
    CONTAINER_VAULT_SOCKET,
    BrokerContext,
    Sharing,
    VolumeSpec,
)
from terok_executor.roster.types import EgressProjection
from terok_executor.task_files import (
    CONTAINER_SHARED_DIR,
    TASK_INPUT_PROTOCOL,
    agent_config_volumes,
    agent_input_dir,
)

CONTAINER_PROTOCOL = int(TASK_INPUT_PROTOCOL)
"""Version of the host↔container env/script contract.

Emitted to every container as ``TEROK_CONTAINER_PROTOCOL``, and stamped on
each container at creation, so an operator can read off which contract a
long-lived container was built against.  Bumped on breaking changes to the
env-var or script-interface contract, not on every release.  Old containers
on protocol N keep running; new containers get protocol N+1.

Protocol 4 separates host-authored inputs from writable task state and binds
credential services to the exact task authorization context. Retained tasks
must be recreated after rebuilding their images; restarting cannot change
their mount topology."""

if TYPE_CHECKING:
    from terok_executor.integrations.sandbox import (
        CredentialDB,
        PerContainerResources,
        SandboxConfig,
    )
    from terok_executor.roster.loader import AgentRoster
    from terok_executor.roster.types import Provider

_logger = logging.getLogger(__name__)

_INSTRUCTIONS_FILENAME = "instructions.md"
_VIBE_INSTRUCTIONS_FILENAME = "AGENTS.md"


# ── Vocabulary ──


@dataclass(frozen=True)
class ContainerEnvSpec:
    """Specification for container environment assembly.

    All fields use primitives or [`Path`][pathlib.Path] — no terok-specific
    types.  Callers pre-resolve domain-specific decisions (security class,
    authorship mode, SSH mount, gate mirror creation) and pass results here.
    """

    # -- Required ----------------------------------------------------------

    task_id: str
    """Unique task identifier."""

    agent_name: str
    """Agent name (e.g. ``"claude"``, ``"codex"``)."""

    agent_config_dir: Path
    """Prepared writable task state; its sibling inputs hold safe credential snapshots."""

    # -- Workspace location --------------------------------------------------

    host_bindings: HostBindings = field(default_factory=HostBindings)
    """Explicit live bindings chosen by the operator, separate from managed state."""

    workspace_host_path: Path | None = None
    """Host-side workspace directory — caller pre-creates, mounted as
    ``/workspace:Z``.  ``None`` (the default) keeps the workspace in the
    container's writable layer; the init script clones ``code_repo``
    there."""

    # -- Repository setup --------------------------------------------------

    initial_clone: bool = False
    """Request a single clone attempt for a newly allocated, unseeded workspace."""

    code_repo: str | None = None
    """Git URL to clone inside the container (→ ``CODE_REPO``)."""

    clone_from: str | None = None
    """Secondary clone source for online-mode gate optimization (→ ``CLONE_FROM``)."""

    branch: str | None = None
    """Git branch to check out (→ ``GIT_BRANCH``)."""

    # -- Git identity (container-level defaults) ---------------------------

    git_author_name: str | None = None
    """Resolved from roster provider if ``None``."""

    git_author_email: str | None = None
    git_committer_name: str | None = None
    git_committer_email: str | None = None

    # -- Authorship mode (for per-agent shell wrappers) --------------------

    authorship: str = "agent"
    """Authorship mode consumed by in-container wrappers (→ ``TEROK_GIT_AUTHORSHIP``)."""

    human_name: str = "Nobody"
    """Human operator name (→ ``HUMAN_GIT_NAME``).  terok resolves from project
    config / ``git config``; standalone uses the default or ``--git-identity-from-host``."""

    human_email: str = "nobody@localhost"
    """Human operator email (→ ``HUMAN_GIT_EMAIL``)."""

    # -- Vault --------------------------------------------------

    credential_scope: str = "standalone"
    """Scope for vault token creation.  terok passes ``project.id``."""

    credential_set: str = "default"
    """Vault storage namespace to read credentials from.  Pairs with
    [`Authenticator.run`][terok_executor.credentials.auth.Authenticator.run]'s
    ``credential_set`` — if the auth flow stored a token under set
    ``foo``, the runtime must read from set ``foo`` too or the container
    will see empty env.  Default ``"default"`` matches the shared
    host-wide bucket every standalone caller uses; terok overrides for
    per-project credentials."""

    vault_transport: Literal["direct", "socket"] = "direct"
    """Vault transport mode: ``"direct"`` (HTTP base URL) or ``"socket"``
    (Unix socket path via [`socket_env`][terok_executor.roster.types.VaultRoute.socket_env])."""

    vault_required: bool = False
    """When ``True``, raise ``SystemExit`` if the vault is
    unreachable.  When ``False`` (default), soft-fail to empty env."""

    scan_leaked_creds: bool = False
    """When ``True``, scan shared mounts for real credential files and emit
    warnings.  Standalone mode defaults to off; terok enables this."""

    enabled_vault_patch_providers: frozenset[str] | None = None
    """Provider subset whose shared config patches should be applied.

    ``None`` means "all providers with patches".  An empty set disables
    vault config patching entirely.  terok uses this to gate experimental
    OAuth routing without affecting standalone executor defaults.
    """

    disabled_vault_patch_providers: frozenset[str] | None = None
    """Provider subset whose previously managed config patch values should
    be removed if still owned by terok.  ``None`` removes nothing."""

    expose_credential_providers: frozenset[str] = frozenset()
    """Providers whose credential file should remain writable in-container.

    By default every provider with a [`vault.credential_file`][terok_executor.roster.types.VaultRoute.credential_file]
    gets the file mounted read-only on top of its shared config dir, so an
    in-container ``/login`` cannot taint the host copy
    ([terok-ai/terok#873](https://github.com/terok-ai/terok/issues/873)).
    Providers in this set keep the writable bind — used by terok's
    experimental ``expose_oauth_token`` mode where the agent intentionally
    manages its own token.  The task names them in
    [`EXPOSED_LOGINS_ENV`][terok_executor.provider.wrappers.EXPOSED_LOGINS_ENV],
    and their wrappers start them whether or not the launch found a login.
    """

    # -- Provider selection ------------------------------------------------

    provider: str | None = None
    """LLM endpoint provider the agent routes to at runtime (→ ``TEROK_PROVIDER``).

    ``None`` leaves the agent on its own default endpoint.  When set, harness
    wrappers (OpenCode today) select this provider unless overridden by an
    explicit ``--provider`` flag.  The per-provider credentials/URLs are
    materialized separately as ``TEROK_PROVIDER_{NAME}_*``."""

    # -- Permissions -------------------------------------------------------

    unrestricted: bool = True
    """Enable auto-approve flags for all agents."""

    # -- Locale ------------------------------------------------------------

    timezone: str | None = None
    """IANA timezone name propagated to the container as ``TZ``.

    ``None`` (the default) means *detect the host's timezone* via
    `terok_executor._util.detect_host_timezone` — the container
    then follows the host.  Pass an explicit string (``"UTC"``,
    ``"Europe/Prague"``) to override, including to pin the container to
    UTC for reproducible runs.  If neither detection nor an override
    yields a zone, ``TZ`` is not set and the image default applies."""

    # -- Shared task directory (multi-agent IPC) ---------------------------

    shared_dir: Path | None = None
    """Host-side shared directory.  Created by the assembly function if set."""

    shared_mount: str = CONTAINER_SHARED_DIR
    """Container-side mount point for the shared directory."""

    # -- Directories -------------------------------------------------------

    envs_dir: Path | None = None
    """Base directory for shared config mounts.  Uses [`paths.mounts_dir`][terok_executor.paths.mounts_dir]
    if ``None``."""

    # -- Caller-specific mounts --------------------------------------------

    extra_volumes: tuple[VolumeSpec, ...] = ()
    """Additional volume specs from the caller (e.g. SSH mounts from terok)."""


@dataclass(frozen=True)
class ContainerEnvResult:
    """Assembled container environment ready for RunSpec construction.

    Not a ``RunSpec`` — omits launch-time concerns (container name, image,
    command, GPU, shield kill-switch).  Callers add those and construct ``RunSpec``.
    """

    env: dict[str, str]
    """Environment variables for the container."""

    volumes: tuple[VolumeSpec, ...]
    """Typed volume specs — the sandbox decides whether to mount or inject."""

    broker_context: BrokerContext
    """Authorization namespace used for this task's credential token issuance."""

    egress: EgressProjection = field(default_factory=EgressProjection)
    """Roster-derived egress projection — shield's generated t20 / t30 tiers.

    The firewall half of credential containment: relayed provider endpoints
    denied direct (the vault relays them), exposed-credential providers left
    reachable.  Empty by construction when no provider is vault-routed."""


# ── Public API ──


def assemble_container_env(
    spec: ContainerEnvSpec,
    roster: AgentRoster,
    *,
    caller_manages_vault: bool = False,
    per_container: PerContainerResources | None = None,
) -> ContainerEnvResult:
    """Assemble container environment variables and volume mounts.

    This is the **single source of truth** for container env/volume assembly.
    Both ``AgentRunner._run()`` and terok's ``build_task_env_and_volumes()``
    delegate here.

    Args:
        spec: What the caller wants — all host↔container contract fields.
        roster: Agent roster for shared mounts, vault routes, provider identity.
        caller_manages_vault: When ``True``, skip phantom-token injection
            here — the caller injects richer vault tokens itself (e.g.
            terok's per-provider OAuth tiers, socket transport, SSH signer).
            Shared config patches (``api_base`` rewrites) still run because
            the vault **is** in use; only token injection is
            delegated.

    Returns:
        Assembled env dict, volume tuple, and the roster egress projection
        (shield's generated t20 / t30 tiers).
    """
    from terok_executor.paths import mounts_dir as _mounts_dir

    broker_context = BrokerContext(spec.credential_scope, spec.task_id, spec.credential_set)
    env: dict[str, str] = {}
    volumes: list[VolumeSpec] = []

    # 1. Base env
    env["TASK_ID"] = spec.task_id
    env["REPO_ROOT"] = "/workspace"
    env["TEROK_CONTAINER_PROTOCOL"] = str(CONTAINER_PROTOCOL)
    env["CLAUDE_CONFIG_DIR"] = f"{roster.guest.home}/.claude"

    # 1b. Timezone — explicit override wins, otherwise follow the host
    if tz := spec.timezone or detect_host_timezone():
        env["TZ"] = tz

    # 1c. Selected provider — harness wrappers default their runtime --provider
    # to this when no explicit flag is passed (see agent-wrappers.sh.j2).
    if spec.provider:
        env["TEROK_PROVIDER"] = spec.provider

    # 2. OpenCode provider env
    env.update(roster.collect_opencode_provider_env())

    # 3. Git identity
    env.update(_resolve_git_identity(spec, roster))

    # 4. Authorship env (for per-agent wrappers inside container)
    env["TEROK_GIT_AUTHORSHIP"] = spec.authorship
    env["HUMAN_GIT_NAME"] = spec.human_name
    env["HUMAN_GIT_EMAIL"] = spec.human_email

    # 5–6. Git setup belongs to this launch, never to inherited image defaults.
    env.update(
        {
            "GIT_BRANCH": spec.branch or "",
            "CODE_REPO": spec.code_repo or "",
            "CLONE_FROM": spec.clone_from or "",
            "TEROK_INITIAL_CLONE": "1" if spec.initial_clone else "0",
            "GATE_REMOTE_URL": "",
            "EXTERNAL_REMOTE_URL": "",
        }
    )

    # 7. Workspace volume — only the host-mounted cell needs one; the
    #    in-container workspace is just the writable layer at /workspace.
    if spec.workspace_host_path is not None:
        volumes.append(VolumeSpec(spec.workspace_host_path, "/workspace", sharing=Sharing.PRIVATE))

    # 8. Shared config mounts from roster
    mounts_base = spec.envs_dir or _mounts_dir()

    # 8b. Re-apply vault config patches (idempotent — ensures shared mount
    #     dirs contain correct vault addresses even after state wipe).
    #
    #     NOT gated by caller_manages_vault: that flag only skips
    #     phantom-token injection here because the caller (terok) injects
    #     richer tokens itself — the vault is still in use and
    #     agents still need their config files rewritten to route through
    #     it.  Providers whose credential is exposed directly (Claude OAuth
    #     tier 3) are safe because they have no shared_config_patch.
    from terok_executor.credentials.vault_config import apply_shared_config_patches

    for warning in roster.kit.get("warnings", []):
        _logger.warning("Experimental Kit: %s", warning)
    codex_kit = "codex" in roster.kit.get("provides", {})
    enabled = spec.enabled_vault_patch_providers
    disabled = spec.disabled_vault_patch_providers
    if codex_kit:
        # Keep the install tree visible. Only the vendor profile is shared,
        # and per-task route choices must not rewrite another task's config.
        env["CODEX_HOME"] = CODEX_KIT_HOME
        enabled = (frozenset(roster.auth_providers) if enabled is None else enabled) - {"codex"}
        disabled = (disabled or frozenset()) - {"codex"}
    apply_shared_config_patches(
        roster,
        mounts_base,
        providers=enabled,
        disabled_providers=disabled,
        credential_set=spec.credential_set,
    )

    # 9. Vault
    task_tokens: Mapping[str, str] = {}
    logins: Mapping[Path, bytes] = {}
    if not caller_manages_vault:
        vault_env, task_tokens, logins = _inject_vault_tokens(
            roster,
            spec.credential_scope,
            spec.task_id,
            vault_transport=spec.vault_transport,
            vault_required=spec.vault_required,
            credential_set=spec.credential_set,
            per_container=per_container,
            mounts_base=mounts_base,
            expose_credential_providers=spec.expose_credential_providers,
        )
        env.update(vault_env)

    # Snapshot this launch's login, not a later launch's account in the shared folder.
    volumes += _shared_config_mounts(
        roster,
        mounts_base,
        expose_credential_providers=spec.expose_credential_providers,
        inputs_dir=agent_input_dir(spec.agent_config_dir.parent),
        task_tokens=task_tokens,
        logins=logins,
    )

    if codex_kit:
        from terok_executor.credentials.vault_config import codex_kit_volumes

        volumes += codex_kit_volumes(
            roster,
            mounts_base,
            spec.agent_config_dir.parent,
            providers=spec.enabled_vault_patch_providers,
            disabled_providers=spec.disabled_vault_patch_providers or frozenset(),
            credential_set=spec.credential_set,
            broker_api_key=roster.auth_providers["codex"].credential_provider in task_tokens
            and "codex" not in spec.expose_credential_providers,
        )

    # 9b. Leaked credential scan (runs regardless of caller_manages_vault —
    #     the shared mounts exist either way)
    if spec.scan_leaked_creds:
        _warn_leaked_credentials(mounts_base, roster)

    # 9c. Exposed logins: name the agents that run on one, and materialize each
    #     login found into the same generic handle as vault-routed providers, so
    #     harnesses (pi) select them uniformly via --provider — no consumer
    #     special-cases the exposed set.  Runs regardless of caller_manages_vault
    #     (exposed creds bypass the vault either way).
    if spec.expose_credential_providers:
        env.update(
            _materialize_exposed_providers(roster, mounts_base, spec.expose_credential_providers)
        )

    # 10. Agent config mount
    volumes += _agent_config_mounts(spec.agent_config_dir, roster, mounts_base)

    # 11. Unrestricted mode
    if spec.unrestricted:
        env["TEROK_UNRESTRICTED"] = "1"
        env.update(roster.collect_all_auto_approve_env())

    # 12. Shared task directory
    if spec.shared_dir:
        spec.shared_dir.mkdir(parents=True, exist_ok=True)
        volumes.append(VolumeSpec(spec.shared_dir, spec.shared_mount))
        env["TEROK_SHARED_DIR"] = spec.shared_mount

    # 13. Extra volumes
    volumes.extend(spec.extra_volumes)
    volumes = list(spec.host_bindings.apply(volumes))
    if mounts := roster.kit.get("mounts"):
        from .kit_mounts import kit_volumes

        volumes += kit_volumes(
            mounts,
            mounts_base=mounts_base,
            task_dir=spec.agent_config_dir.parent,
            existing=volumes,
            guest=roster.guest,
        )

    # 14. Egress projection — the firewall half of credential containment.
    #     The vault contains the credential; shield's generated deny tier keeps
    #     the agent from bypassing it by reaching the provider host directly.
    #     Derived from the same (roster, exposed-providers) inputs as the vault
    #     work above; exposed providers hold the real credential in-container, so
    #     they are skipped (they need the direct route).
    egress = roster.compose_egress(exposed_credential_providers=spec.expose_credential_providers)

    return ContainerEnvResult(
        env=env,
        volumes=tuple(volumes),
        egress=egress,
        broker_context=broker_context,
    )


# ── Private helpers ──


def _warn_leaked_credentials(mounts_base: Path, roster: AgentRoster) -> None:
    """Log a warning for each real credential found in a shared mount."""
    from terok_executor.credentials.vault_commands import scan_leaked_credentials

    for provider, path in scan_leaked_credentials(mounts_base, roster=roster):
        _logger.warning("Real credential in shared mount: %s: %s", provider, path)


def _resolve_git_identity(spec: ContainerEnvSpec, roster: AgentRoster) -> dict[str, str]:
    """Resolve the four git identity env vars.

    Uses explicit spec fields when provided, otherwise falls back to the
    roster agent's configured identity (same name for both author and
    committer — standalone default).
    """
    agent = roster.agents.get(spec.agent_name)

    author_name = spec.git_author_name or (agent.git_author_name if agent else "AI Agent")
    author_email = spec.git_author_email or (agent.git_author_email if agent else "ai@localhost")
    committer_name = spec.git_committer_name or author_name
    committer_email = spec.git_committer_email or author_email

    return {
        "GIT_AUTHOR_NAME": author_name,
        "GIT_AUTHOR_EMAIL": author_email,
        "GIT_COMMITTER_NAME": committer_name,
        "GIT_COMMITTER_EMAIL": committer_email,
    }


def _shared_config_mounts(
    roster: AgentRoster,
    mounts_base: Path,
    *,
    inputs_dir: Path,
    expose_credential_providers: frozenset[str] = frozenset(),
    task_tokens: Mapping[str, str] | None = None,
    logins: Mapping[Path, bytes] | None = None,
) -> list[VolumeSpec]:
    """Derive shared volume specs from the agent roster.

    Uses ``roster.mounts`` — the already-deduplicated list that merges auth
    provider mounts and explicit ``mounts:`` YAML sections.  Creates host
    directories on demand.

    Credential shadows are bounded snapshots in the host-owned task inputs,
    mounted read-only over each vendor's credential path. A file in the writable
    vendor directory must never become a bind source: a task could replace it
    with a host-target symlink after validation but before Podman resolves it.
    The snapshot protects pathname resolution; vendor content remains untrusted.
    Missing credentials produce empty snapshots. A snapshot carries this
    task's own token from *task_tokens* where the file has a marker, through
    [`with_task_token`][terok_executor.credentials.auth.with_task_token].
    Existing vendor credentials are re-clamped owner-only because glab rejects
    loose permissions.

    The snapshot's mount target lies inside the shared directory.  When the
    vendor file is missing there, an empty owner-only placeholder is created
    host-side, so Podman does not create the target itself as the container's
    root (a subuid on the host) and leave a file behind that the next
    launch can no longer clamp.

    Providers in *expose_credential_providers* keep the writable mount —
    used by terok's experimental ``expose_oauth_token`` mode where the
    agent intentionally manages its own token.  Mounts flagged
    [`writable`][terok_executor.roster.types.MountDef.writable] skip the shadow
    too: their credential file doubles as a settings file the tool rewrites on
    startup (e.g. glab's ``config.yml``), so the read-only shadow would abort
    the tool — it rides the shared mount writable instead.
    """
    from terok_executor.credentials.auth import with_task_token

    specs: list[VolumeSpec] = []
    auth_providers = roster.auth_providers if task_tokens else {}

    for m in roster.mounts:
        host_dir = mounts_base / m.host_dir
        with open_untrusted_directory(host_dir, create=True):
            # Acquisition itself creates and validates the mount source; no mutation is needed.
            pass
        specs.append(VolumeSpec(host_dir, m.container_path))

        if not m.credential_file:
            continue

        host_file = host_dir / m.credential_file
        _clamp_credential_mode(host_file)

        if m.writable or m.provider in expose_credential_providers:
            continue

        credential = _read_credential(host_file, logins or {})
        snapshot = inputs_dir / "credential-shadows" / m.host_dir / m.credential_file
        if task_tokens:
            credential = with_task_token(credential, auth_providers[m.provider], task_tokens)
        write_untrusted_bytes(snapshot, credential)
        _ensure_mount_point(host_file)
        container_file = f"{m.container_path}/{m.credential_file}"
        specs.append(VolumeSpec(snapshot, container_file, sharing=Sharing.PRIVATE, read_only=True))

    return specs


def _agent_config_mounts(
    config_dir: Path, roster: AgentRoster, mounts_base: Path
) -> list[VolumeSpec]:
    """Expose task configuration and Vibe's task-local system instructions.

    Vibe reads its user-level ``AGENTS.md`` into system context. A private
    file mount keeps instructions separate from the shared settings and
    history, without replacing the selected agent profile.
    """
    volumes = list(agent_config_volumes(config_dir, guest=roster.guest))
    for mount in roster.mounts:
        if mount.provider != "vibe":
            continue
        native_instructions = mounts_base / mount.host_dir / _VIBE_INSTRUCTIONS_FILENAME
        if native_instructions.is_file() and native_instructions.stat().st_size:
            _logger.warning(
                "%s is masked by task instructions. Use terok's global/project instruction "
                "configuration or the TUI instead.",
                native_instructions,
            )
        volumes.append(
            VolumeSpec(
                agent_input_dir(config_dir.parent) / _INSTRUCTIONS_FILENAME,
                f"{mount.container_path}/{_VIBE_INSTRUCTIONS_FILENAME}",
                read_only=True,
                sharing=Sharing.PRIVATE,
            )
        )
    return volumes


def _read_credential(host_file: Path, logins: Mapping[Path, bytes]) -> bytes:
    """Return this launch's own copy of a login file, else the shared one, else nothing."""
    if host_file in logins:
        return logins[host_file]
    try:
        return read_untrusted_bytes(host_file, max_bytes=MAX_CREDENTIAL_BYTES)
    except FileNotFoundError:
        return b""


def _clamp_credential_mode(host_file: Path) -> None:
    """Clamp a regular shared credential without following task-controlled links.

    An empty file owned by another user is a mount target that Podman created
    as the container's root (releases 0.5.1 left those behind): it holds no
    credential, so it is removed and later recreated by
    [`_ensure_mount_point`][terok_executor.container.env._ensure_mount_point].
    A foreign file with content cannot be clamped and is refused by name.
    """
    try:
        with open_untrusted_directory(host_file.parent) as directory:
            fd = os.open(
                host_file.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory
            )
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise UnsafePathError(
                        f"Credential file is not a single regular file: {host_file}"
                    )
                if info.st_uid != os.getuid():
                    if info.st_size:
                        raise UnsafePathError(
                            f"Credential file {host_file} is owned by uid {info.st_uid},"
                            " so its permissions cannot be clamped"
                        )
                    os.unlink(host_file.name, dir_fd=directory)
                    return
                if stat.S_IMODE(info.st_mode) & 0o077:
                    os.fchmod(fd, stat.S_IMODE(info.st_mode) & ~0o077)
            finally:
                os.close(fd)
    except FileNotFoundError:
        return
    except UnsafePathError:
        raise
    except OSError as exc:
        raise UnsafePathError(f"Unsafe credential file {host_file}: {exc.strerror}") from exc


def _ensure_mount_point(host_file: Path) -> None:
    """Create a missing credential file as an empty, owner-only mount target.

    The file is only the target that the read-only snapshot is mounted over,
    never a bind source.  ``O_EXCL`` and ``O_NOFOLLOW`` keep an entry a task
    placed there in the meantime untouched.
    """
    with open_untrusted_directory(host_file.parent) as directory:
        try:
            fd = os.open(
                host_file.name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=directory,
            )
        except FileExistsError:
            return
        os.close(fd)


def _set_provider_handle(
    env: dict[str, str],
    provider: Provider,
    token: str,
    base_prefix: str,
) -> None:
    """Set the generic provider variables that OpenCode and Pi read.

    The variables contain a token, model data, and a base URL for each
    protocol. The ``--provider`` option selects *provider* at run time. For a
    routed provider, *base_prefix* is the vault loopback and *token* is a
    phantom token. For an exposed provider, these values are the upstream URL
    and the real token. The variable format is the same for both provider
    types.
    """
    handle = provider.name.upper()
    env[f"TEROK_PROVIDER_{handle}_TOKEN"] = token
    env[f"TEROK_PROVIDER_{handle}_LABEL"] = provider.label or provider.name
    env[f"TEROK_PROVIDER_{handle}_MODELS"] = json.dumps(
        {
            model_id: {
                key: value
                for key, value in {
                    "name": model.name,
                    "context_limit": model.context_limit,
                    "output_limit": model.output_limit,
                }.items()
                if value is not None
            }
            for model_id, model in sorted(provider.models.items())
        },
        separators=(",", ":"),
        sort_keys=True,
    )
    if provider.default_model:
        env[f"TEROK_PROVIDER_{handle}_DEFAULT_MODEL"] = provider.default_model
    for proto, path in provider.serves.items():
        proto_var = proto.upper().replace("-", "_")
        env[f"TEROK_PROVIDER_{handle}_BASE_{proto_var}"] = f"{base_prefix}{path}"


def _materialize_exposed_providers(
    roster: AgentRoster, mounts_base: Path, expose_credential_providers: frozenset[str]
) -> dict[str, str]:
    """Return the task environment for the logins that agents keep in their own folders.

    Exposed mode bypasses the vault: the login is a file in the agent's
    folder, and the task mounts that folder writable.  The agent renews the
    login there and asks for one itself, and every task that mounts the folder
    reads the same file.  A launch therefore names each such agent in
    [`EXPOSED_LOGINS_ENV`][terok_executor.provider.wrappers.EXPOSED_LOGINS_ENV],
    whether it finds a login or not, and the agent's wrapper starts the agent
    without a provider handle.

    A login that this launch does find also becomes the handle a vault-routed
    provider gets — real token, base pointing at the upstream directly — so a
    harness selects exposed and proxied providers uniformly.
    """
    from terok_executor.credentials.auth import login_bearer
    from terok_executor.provider.wrappers import EXPOSED_LOGINS_ENV

    exposed = sorted(expose_credential_providers & roster.auth_providers.keys())
    env = {EXPOSED_LOGINS_ENV: ",".join(exposed)} if exposed else {}
    for entry in exposed:
        provider = roster.providers.get(roster.auth_providers[entry].credential_provider or entry)
        if provider and provider.serves and (bearer := login_bearer(roster, mounts_base, entry)):
            _set_provider_handle(env, provider, bearer, provider.upstream)
    return env


def _inject_vault_tokens(
    roster: AgentRoster,
    scope: str,
    task_id: str,
    *,
    vault_transport: Literal["direct", "socket"] = "direct",
    vault_required: bool = False,
    credential_set: str = "default",
    per_container: PerContainerResources | None = None,
    mounts_base: Path,
    expose_credential_providers: frozenset[str] = frozenset(),
) -> tuple[dict[str, str], dict[str, str], dict[Path, bytes]]:
    """Return the vault environment, tokens by provider and this launch's marker files.

    Handles four orthogonal concerns:

    - **Auth**: picks the phantom-token env var from ``token_env`` keyed by
      the stored credential type (Phase 1).
    - **Transport**: resolves the shared vault address and writes it into
      every route's ``socket_env`` / ``base_url_env`` (Phase 2).
    - **SSH signer**: creates a phantom token for the SSH signer when the
      scope has registered SSH keys (Phase 3).
    - **Login state**: brings the login files in *mounts_base* up to date
      with the stored credentials, through
      [`write_login_state`][terok_executor.credentials.auth.write_login_state].

    *credential_set* selects which vault DB namespace to query — the auth
    flow stores credentials keyed by ``(credential_set, provider)``, and
    the runtime must use the same value to look them back up.

    The per-container supervisor (spawned by the terok-sandbox OCI hook
    on container start) embeds the vault proxy and binds to the
    socket/port written into the sidecar config.  Token creation only
    needs DB access; the broker port is config-derived.  *vault_required*
    gates DB-level failure handling: a hard failure (terok project mode)
    versus a soft-fail to empty results (standalone default).
    """
    from terok_executor.credentials.auth import write_login_state
    from terok_executor.credentials.extractors import CRED_TYPE_API_KEY, credential_type
    from terok_executor.credentials.vault_commands import scan_leaked_credentials
    from terok_executor.integrations.sandbox import SandboxConfig

    cfg = SandboxConfig()
    try:
        grants = _issue_vault_grants(roster, cfg, scope, task_id, credential_set)
    except _VaultUnavailable as exc:
        if vault_required:
            raise SystemExit(str(exc)) from None
        return {}, {}, {}
    if not grants.tokens and not grants.ssh_token:
        return {}, {}, {}

    real_logins = {agent for agent, _ in scan_leaked_credentials(mounts_base, roster=roster)}
    logins = write_login_state(
        roster, grants.credentials, mounts_base, keep=expose_credential_providers | real_logins
    )
    if "codex" in roster.kit.get("provides", {}) and "codex" not in expose_credential_providers:
        # app-server reads auth.json, not just OPENAI_API_KEY. Never inherit
        # another task's subscription login or persist a task token in the seed.
        auth = roster.auth_providers["codex"]
        service = auth.credential_provider or "codex"
        if (
            service in grants.tokens
            and credential_type(grants.credentials[service]) == CRED_TYPE_API_KEY
        ):
            login = mounts_base / auth.host_dir_name / CODEX_LOGIN_FILE
            logins[login] = json.dumps({"OPENAI_API_KEY": grants.tokens[service]}).encode()

    # Per-container ports if the caller allocated them (production path);
    # fallback to the host-singleton ``cfg`` fields for tests + ad-hoc
    # callers that don't pass them.  In production the runner always
    # provides ``per_container`` so concurrent containers get distinct ports.
    ports = per_container if per_container is not None else cfg
    use_socket = vault_transport == "socket"
    broker_port = None if use_socket else ports.token_broker_port

    env: dict[str, str] = {}
    for name in grants.tokens:
        env |= _routed_provider_env(roster, name, grants, broker_port)
    if grants.tokens:
        env |= _vault_bridge_env(roster, grants, broker_port, use_socket=use_socket)
    if grants.ssh_token:
        env["TEROK_SSH_SIGNER_TOKEN"] = grants.ssh_token
        if use_socket:
            env["TEROK_SSH_SIGNER_SOCKET"] = CONTAINER_SSH_SIGNER_SOCKET
        elif ports.ssh_signer_port is not None:
            env["TEROK_SSH_SIGNER_PORT"] = str(ports.ssh_signer_port)

    _logger.debug("Vault: injected %d env vars for %s", len(env), list(grants.tokens))
    return env, grants.tokens, logins


class _VaultUnavailable(Exception):
    """A vault step failed; the message tells the operator which one."""


@dataclass(frozen=True)
class _VaultGrants:
    """What the vault issued to one task."""

    credentials: dict[str, dict]
    """Stored credentials of the routed providers, in roster order."""

    tokens: dict[str, str]
    """The task's phantom token for each of these providers."""

    ssh_token: str | None
    """The task's SSH signer token, when its scope has keys."""


@contextmanager
def _vault_step(failure: str, message: str) -> Iterator[None]:
    """Log an error in the block as *failure* and raise ``_VaultUnavailable`` with *message*."""
    try:
        yield
    except Exception as exc:
        _logger.exception(failure)
        raise _VaultUnavailable(message) from exc


def _issue_vault_grants(
    roster: AgentRoster, cfg: SandboxConfig, scope: str, task_id: str, credential_set: str
) -> _VaultGrants:
    """Mint this task's tokens for every routed provider with a stored credential."""
    # Provider YAML is live host configuration, not image content. Update vault
    # routes before token assembly. Then, the next task can use a new provider
    # without a manual command or an image rebuild.
    with _vault_step(
        "Vault route generation failed",
        "Terok could not generate vault routes. Read the logs for details.",
    ):
        roster.ensure_vault_routes(cfg=cfg)

    with _vault_step("Vault DB unavailable", "Vault DB unavailable. Check logs for details."):
        db = cfg.open_credential_db()

    with (
        closing(db),
        _vault_step(
            "Vault token injection failed",
            "Vault token injection failed. Check logs for details.",
        ),
    ):
        stored = set(db.list_credentials(credential_set))
        routed = [name for name in roster.vault_routes if name in stored]
        # SSH signer token is independent of provider credentials — a project
        # with SSH keys but no API creds should still get TEROK_SSH_SIGNER_*.
        ssh_token = _load_ssh_signer_token(db, cfg, scope, task_id)
        credentials = {name: db.load_credential(credential_set, name) for name in routed}
        tokens = {name: db.create_token(scope, task_id, credential_set, name) for name in routed}
    return _VaultGrants(credentials, tokens, ssh_token)


def _routed_provider_env(
    roster: AgentRoster, name: str, grants: _VaultGrants, broker_port: int | None
) -> dict[str, str]:
    """Return the variables that send one provider's clients through the vault.

    Every socket/URL variable gets the same container-side address: the
    bridge that runs in both transports.  Agents don't decide per route —
    addressing is centralised in
    [`resolve_vault_location`][terok_executor.credentials.vault_config.resolve_vault_location].
    """
    from terok_executor.credentials.extractors import credential_type
    from terok_executor.credentials.vault_config import resolve_vault_location
    from terok_executor.vault_addr import LOOPBACK_VAULT_PORT, VAULT_TLS_CERT

    route = roster.vault_routes[name]
    provider = roster.providers.get(name)
    token = grants.tokens[name]
    location = resolve_vault_location(token_broker_port=broker_port)
    env: dict[str, str] = {}

    stored_type = credential_type(grants.credentials[name])
    token_var = route.token_env.get(stored_type) or route.token_env.get("_default")
    if token_var:
        env[token_var] = token
    env.update(dict.fromkeys(route.token_env_aliases, token))

    if route.socket_env:
        env[route.socket_env] = location.socket
    if route.ca_cert_env:
        env[route.ca_cert_env] = VAULT_TLS_CERT
    if route.base_url_env:
        env[route.base_url_env] = location.url

    # OpenCode base URL override for proxied providers — point the wrapper
    # at the vault loopback (with the provider's served path) instead of
    # its direct endpoint.  Using the served path is what gets OpenRouter's
    # mandatory ``/api`` segment right (``/api/v1``, not ``/v1``).
    if provider and provider.opencode_config:
        oc_path = provider.serves.get("openai-chat", "/v1")
        env[f"TEROK_OC_{name.upper()}_BASE_URL"] = f"{location.url}{oc_path}"

    # Materialize a generic per-provider handle so a harness (opencode, pi)
    # can select ANY authenticated, protocol-compatible provider at runtime
    # via --provider — not just its bound default.  Routed providers go
    # through the vault, so the base is the loopback plus the served path.
    if provider and provider.serves:
        _set_provider_handle(env, provider, token, location.url)

    # The gitlab provider (glab CLI) uses its own host+protocol split; in
    # socket mode it rides the same in-container loopback bridge as every
    # other HTTP-only client.
    if name == "gitlab":
        env["API_PROTOCOL"] = "http"
        env["GITLAB_API_HOST"] = (
            f"host.containers.internal:{broker_port}"
            if broker_port
            else f"localhost:{LOOPBACK_VAULT_PORT}"
        )
    return env


def _vault_bridge_env(
    roster: AgentRoster, grants: _VaultGrants, broker_port: int | None, *, use_socket: bool
) -> dict[str, str]:
    """Return the variables that start the in-container bridges to the vault."""
    from terok_executor.vault_addr import (
        LOOPBACK_VAULT_PORT,
        LOOPBACK_VAULT_TLS_PORT,
        VAULT_LOOPBACK_PORT_ENV,
        VAULT_TLS_PORT_ENV,
    )

    # The in-container loopback bridge runs in both transports
    # (socat unix→vault.sock or socat tcp→host:broker), so the URL
    # http://localhost:9419/v1 is uniform — agents and patched
    # config files never see per-container host details.
    env = {VAULT_LOOPBACK_PORT_ENV: str(LOOPBACK_VAULT_PORT)}
    if use_socket:
        env["TEROK_VAULT_SOCKET"] = CONTAINER_VAULT_SOCKET
    elif broker_port:
        env["TEROK_TOKEN_BROKER_PORT"] = str(broker_port)
    # The TLS bridge serves only agents that trust it; without one, the
    # container makes no certificate and needs no openssl.
    if any(roster.vault_routes[name].ca_cert_env for name in grants.tokens):
        env[VAULT_TLS_PORT_ENV] = str(LOOPBACK_VAULT_TLS_PORT)
    return env


def _load_ssh_signer_token(
    db: CredentialDB, cfg: SandboxConfig, scope: str, task_id: str
) -> str | None:
    """Mint an SSH signer phantom token when *scope* has at least one assigned key.

    SSH keys live as rows in the vault's ``credentials.db`` (see
    ``ssh_keys`` / ``ssh_key_assignments`` in terok-sandbox); no sidecar
    JSON to consult.  *cfg* is retained for API symmetry — callers pass
    it regardless, and future policy knobs may use it.
    """
    del cfg  # currently unused; part of a stable call-site signature
    if db.list_ssh_keys_for_scope(scope):
        return db.create_token(scope, task_id, scope, "ssh")
    return None
