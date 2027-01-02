# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Adapter for the ``terok_sandbox`` wheel.

Re-export catalog: every ``from terok_sandbox …`` import in
``terok_executor`` lives here.  The contract is enforced by
``.importlinter`` (``terok_sandbox`` is a protected module with
``terok_executor.integrations.sandbox`` as the sole allowed importer).

Cross-cutting helpers that originate in `terok_util` (the
[`CommandDef`][terok_util.cli_types.CommandDef] /
[`ArgDef`][terok_util.cli_types.ArgDef] /
[`CommandTree`][terok_util.cli_types.CommandTree] family,
[`namespace_state_dir`][terok_util.paths.namespace_state_dir] /
[`namespace_config_dir`][terok_util.paths.namespace_config_dir] /
[`namespace_runtime_dir`][terok_util.paths.namespace_runtime_dir],
[`ensure_dir`][terok_util.fs.ensure_dir] /
[`ensure_dir_writable`][terok_util.fs.ensure_dir_writable] /
[`write_sensitive_file`][terok_util.fs.write_sensitive_file],
[`ConfigStack`][terok_util.config_stack.ConfigStack] /
[`deep_merge`][terok_util.config_stack.deep_merge],
[`sanitize_tty`][terok_util.security.sanitize_tty],
[`podman_userns_args`][terok_util.podman.podman_userns_args]) are
imported directly from `terok_util` at every call site — they don't
flow through this adapter even when the same symbol also happens to
exist on ``terok_sandbox``.  This adapter owns the sandbox-specific
surface only.

When a sibling release renames, splits, or relocates a symbol, only
this file needs to change — the rest of terok-executor keeps reading
the same ``terok_executor.integrations.sandbox.X`` name.  Convention
shared with terok-sandbox (which adapts terok-shield and
terok-clearance the same way) and terok-main (where the same pattern
lives at ``terok.lib.integrations.*``).
"""

from terok_sandbox import (  # noqa: F401 - re-exported public API
    CODEX_SHARED_OAUTH_MARKER,
    CONTAINER_GATE_SOCKET,
    CONTAINER_RUNTIME_DIR,
    CONTAINER_SSH_SIGNER_SOCKET,
    CONTAINER_VAULT_SOCKET,
    PHANTOM_CREDENTIALS_MARKER,
    READY_MARKER,
    BrokerContext,
    ConfigScope,
    ContainerInspection,
    ContainerRuntime,
    CredentialDB,
    GitGate,
    GpuConfigError,
    GpuSelector,
    ImageInspection,
    KrunRuntime,
    LifecycleHooks,
    NoPassphraseError,
    PerContainerResources,
    PodmanRuntime,
    RunSpec,
    RuntimeInspectionError,
    Sandbox,
    SandboxConfig,
    SandboxConfigView,
    Sharing,
    SSHManager,
    TcpSSHTransport,
    VolumeSpec,
    WaylandMode,
    allocate_per_container_resources,
    check_environment,
    check_setup as check_sandbox_setup,
    ensure_infra_keypair,
    handle_setup_component,
    mint_gate_token,
    normalize_gpus,
    podman_port_resolver,
    remove_container_state,
    stage_line,
    systemd_creds_has_tpm2,
    validate_host_mount_target,
    write_sidecar,
    yaml_update_section,
)
from terok_sandbox.commands import (  # noqa: F401 - re-exported public API
    COMMANDS,
    _handle_sandbox_setup,
    _handle_sandbox_uninstall,
)
from terok_sandbox.doctor import CheckVerdict, DoctorCheck  # noqa: F401 - re-exported public API
from terok_sandbox.runtime import Container, Image  # noqa: F401 - re-exported public API

#: Public surface of the adapter.  Underscore-prefixed handler symbols
#: (``_handle_sandbox_setup`` / ``_handle_sandbox_uninstall``) stay
#: importable for the executor's CLI registry splice and the tests
#: that mock them, but their underscore-prefix keeps them out of
#: ``__all__`` — they're internal adapter wiring, not part of the
#: stable cross-package contract.
__all__ = [
    "CODEX_SHARED_OAUTH_MARKER",
    "COMMANDS",
    "CONTAINER_GATE_SOCKET",
    "CONTAINER_RUNTIME_DIR",
    "CONTAINER_SSH_SIGNER_SOCKET",
    "CONTAINER_VAULT_SOCKET",
    "PHANTOM_CREDENTIALS_MARKER",
    "READY_MARKER",
    "BrokerContext",
    "CheckVerdict",
    "ConfigScope",
    "Container",
    "ContainerInspection",
    "ContainerRuntime",
    "CredentialDB",
    "DoctorCheck",
    "GitGate",
    "GpuConfigError",
    "GpuSelector",
    "Image",
    "ImageInspection",
    "KrunRuntime",
    "LifecycleHooks",
    "NoPassphraseError",
    "PerContainerResources",
    "PodmanRuntime",
    "RunSpec",
    "RuntimeInspectionError",
    "SSHManager",
    "Sandbox",
    "SandboxConfig",
    "SandboxConfigView",
    "Sharing",
    "TcpSSHTransport",
    "VolumeSpec",
    "WaylandMode",
    "allocate_per_container_resources",
    "check_environment",
    "check_sandbox_setup",
    "ensure_infra_keypair",
    "handle_setup_component",
    "mint_gate_token",
    "normalize_gpus",
    "podman_port_resolver",
    "remove_container_state",
    "stage_line",
    "systemd_creds_has_tpm2",
    "validate_host_mount_target",
    "write_sidecar",
    "yaml_update_section",
]
