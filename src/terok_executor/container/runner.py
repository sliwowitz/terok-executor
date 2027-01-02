# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Launches AI agents in hardened Podman containers.

Builds the environment, prepares agent config, and launches a hardened
Podman container with the requested AI agent.  Three launch modes:

- **Headless**: fire-and-forget with a prompt (``run_headless``)
- **Interactive**: user logs in, agent is ready (``run_interactive``)
- **Web**: toad served over HTTP (``run_web``)

All user config is runtime (env vars + volumes) — no L2 image build needed.
Gate is on by default (safe-by-default egress control).
"""

from __future__ import annotations

import logging
import posixpath
import shlex
import sys
import uuid
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import IO, TYPE_CHECKING, Any, Literal, cast

from terok_util import (
    GuestIdentity,
    read_config_top_level,
    require_host_tool,
    require_setup,
    sanitize_log_text,
)

from terok_executor._util import detect_host_timezone
from terok_executor.bindings import HostBindings
from terok_executor.guest import DEFAULT_GUEST, KIT_LABEL, guest_path
from terok_executor.integrations.sandbox import (
    BrokerContext,
    SandboxConfig,
    Sharing,
    VolumeSpec,
    WaylandMode,
)
from terok_executor.paths import container_state_dir
from terok_executor.roster.types import EgressProjection
from terok_executor.sandbox import check_setup
from terok_executor.task_files import (
    CONTAINER_AGENT_INPUTS,
    CONTAINER_SHARED_DIR,
    agent_input_dir,
    require_image_input_protocol,
)

from .build import BuildError, ImageBuilder

if TYPE_CHECKING:
    import subprocess
    from collections.abc import Mapping, Sequence

    from terok_executor.integrations.sandbox import (
        ContainerRuntime,
        LifecycleHooks,
        PerContainerResources,
        Sandbox,
    )
    from terok_executor.roster.loader import AgentRoster

    from .env import ContainerEnvResult

_logger = logging.getLogger(__name__)

_NO_EGRESS = EgressProjection()
"""The empty projection: a launch with no roster-derived egress policy."""


@dataclass(frozen=True)
class WorkspaceProvision:
    """The two workspace axes of a run, resolved: location and content."""

    host_dir: Path | None
    """Host directory mounted at ``/workspace``; ``None`` keeps the
    workspace in the container's writable layer."""

    code_repo: str | None
    """Clone URL handed to the init script (``CODE_REPO``); ``None``
    provisions nothing."""

    gate_token: str | None
    """Per-container gate token when the clone URL routes through the gate."""

    source_dir: Path | None
    """Local directory the code came from, when the repo was a path —
    kept for repo-level instructions discovery."""


@dataclass(frozen=True, kw_only=True)
class _RunRequest:
    """What one ``run_*`` call asks for; each mode sets the options it knows."""

    mode: Literal["headless", "interactive", "web", "tool"]
    agent: str
    """The agent, or the tool in ``tool`` mode."""
    repo: str | None
    prompt: str | None = None
    branch: str | None = None
    model: str | None = None
    timeout: int = 1800
    gate: bool = True
    name: str | None = None
    follow: bool = False
    port: int | None = None
    public_url: str | None = None
    unrestricted: bool = True
    gpus: bool | str | Sequence[str] | None = None
    memory: str | None = None
    cpus: str | None = None
    caps: Sequence[str] | None = None
    workspace: Path | None = None
    volumes: Sequence[VolumeSpec] = ()
    ephemeral: bool = False
    hooks: LifecycleHooks | None = None
    tool_args: tuple[str, ...] = ()
    human_name: str | None = None
    human_email: str | None = None
    authorship: str | None = None
    shared_dir: Path | None = None
    shared_mount: str = CONTAINER_SHARED_DIR
    timezone: str | None = None
    project_id: str = ""
    supervisor_task_id: str = ""
    """The orchestrator's task id for the sidecar; the run's own id is generated."""
    dossier_path: Path | str | None = None
    allow_debugger: bool = False


class AgentRunner:
    """Composes sandbox + agent config into a single container launch.

    All three run methods follow the same flow:

    1. Ensure L0+L1 images exist (build if missing)
    2. Prepare agent-config directory (wrapper, instructions, prompt)
    3. Assemble environment variables and volume mounts
    4. Optionally set up gate (mirror repo, create token)
    5. Launch container via podman
    """

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def __init__(
        self,
        *,
        sandbox: Sandbox | None = None,
        runtime: ContainerRuntime | None = None,
        roster: AgentRoster | None = None,
        base_image: str = "fedora:44",
        family: str | None = None,
        cfg: SandboxConfig | None = None,
        experimental: bool | None = None,
    ) -> None:
        if sandbox is not None and runtime is not None and sandbox.runtime is not runtime:
            # Split backends would mean port reservations on one runtime
            # get used by containers launched via a different runtime —
            # a subtle class of bug (``run_web`` vs ``sandbox.run``) that
            # is easier to rule out at construction time.
            raise ValueError(
                "AgentRunner: sandbox.runtime and runtime must be the same backend "
                "instance; pass only one or ensure sandbox was constructed with runtime"
            )
        self._base_image = base_image
        self._family = family
        self._experimental = experimental
        self._sandbox: Sandbox | None = sandbox
        self._runtime: ContainerRuntime | None = runtime
        self._roster: AgentRoster | None = roster
        self._uses_default_roster = roster is None
        self._cfg: SandboxConfig | None = cfg

    # ------------------------------------------------------------------
    # Properties (lazy init)
    # ------------------------------------------------------------------

    @property
    def sandbox(self) -> Sandbox:
        """Lazy-init sandbox facade.

        When an explicit ``runtime`` was supplied but no ``sandbox``, the
        sandbox is constructed with that same runtime so the two share
        one backend instance.
        """
        if self._sandbox is None:
            from terok_executor.integrations.sandbox import Sandbox

            self._sandbox = Sandbox(config=self._cfg, runtime=self._runtime)
        return self._sandbox

    @property
    def runtime(self) -> ContainerRuntime:
        """Return the container runtime used for observation and lifecycle.

        Falls back to the sandbox's runtime when the caller did not
        supply one — keeps the two in sync by construction.
        """
        if self._runtime is None:
            self._runtime = self.sandbox.runtime
        return self._runtime

    @property
    def roster(self) -> AgentRoster:
        """Lazy-init agent roster."""
        if self._roster is None:
            from terok_executor.roster import AgentRoster as _Roster

            self._roster = _Roster.shared()
        return self._roster

    # ------------------------------------------------------------------
    # Public entry points
    # ------------------------------------------------------------------

    def run_headless(
        self,  # NOSONAR(S107) - public API; one keyword per launch option
        agent: str,
        repo: str | None,
        *,
        prompt: str,
        branch: str | None = None,
        model: str | None = None,
        timeout: int = 1800,
        gate: bool = True,
        name: str | None = None,
        follow: bool = False,
        unrestricted: bool = True,
        gpus: bool | str | Sequence[str] | None = None,
        memory: str | None = None,
        cpus: str | None = None,
        caps: Sequence[str] | None = None,
        workspace: Path | None = None,
        volumes: Sequence[VolumeSpec] = (),
        ephemeral: bool = False,
        hooks: LifecycleHooks | None = None,
        human_name: str | None = None,
        human_email: str | None = None,
        authorship: str | None = None,
        shared_dir: Path | None = None,
        shared_mount: str = CONTAINER_SHARED_DIR,
        timezone: str | None = None,
        project_id: str = "",
        task_id: str = "",
        dossier_path: Path | str | None = None,
        allow_debugger: bool = False,
    ) -> str:
        """Launch a headless agent run. Returns container name.

        The agent executes the *prompt* against *repo* (git URL or local
        directory, cloned into the workspace via the gate) and exits when
        done or when *timeout* is reached.  Set *follow=True* to block
        until the agent finishes (the CLI does this by default).

        The workspace lives in the container's writable layer unless
        *workspace* names a host directory to bind-mount; the container is
        retained after exit unless *ephemeral* asks podman to remove it
        (``--rm``) — the same two axes ``podman run`` users already know.

        *project_id*, *task_id*, *dossier_path* propagate the terok
        orchestrator's identity into the per-container supervisor sidecar.
        Defaults preserve the standalone-executor case (no terok above).

        *allow_debugger* relaxes the supervisor children's self-hardening
        (skips only the ``PR_SET_DUMPABLE`` clear, so a debugger can
        attach) — see
        [`launch_prepared`][terok_executor.container.runner.AgentRunner.launch_prepared].
        """
        return self._run(
            _RunRequest(
                agent=agent,
                repo=repo,
                prompt=prompt,
                branch=branch,
                model=model,
                timeout=timeout,
                gate=gate,
                name=name,
                follow=follow,
                mode="headless",
                unrestricted=unrestricted,
                gpus=gpus,
                memory=memory,
                cpus=cpus,
                caps=caps,
                workspace=workspace,
                volumes=volumes,
                ephemeral=ephemeral,
                hooks=hooks,
                human_name=human_name,
                human_email=human_email,
                authorship=authorship,
                shared_dir=shared_dir,
                shared_mount=shared_mount,
                timezone=timezone,
                project_id=project_id,
                supervisor_task_id=task_id,
                dossier_path=dossier_path,
                allow_debugger=allow_debugger,
            )
        )

    def run_interactive(
        self,  # NOSONAR(S107) - public API; one keyword per launch option
        agent: str,
        repo: str | None,
        *,
        branch: str | None = None,
        gate: bool = True,
        name: str | None = None,
        unrestricted: bool = True,
        gpus: bool | str | Sequence[str] | None = None,
        memory: str | None = None,
        cpus: str | None = None,
        caps: Sequence[str] | None = None,
        workspace: Path | None = None,
        volumes: Sequence[VolumeSpec] = (),
        ephemeral: bool = False,
        hooks: LifecycleHooks | None = None,
        human_name: str | None = None,
        human_email: str | None = None,
        authorship: str | None = None,
        shared_dir: Path | None = None,
        shared_mount: str = CONTAINER_SHARED_DIR,
        timezone: str | None = None,
        project_id: str = "",
        task_id: str = "",
        dossier_path: Path | str | None = None,
        allow_debugger: bool = False,
    ) -> str:
        """Launch an interactive container. Returns container name.

        The container stays up after init; user logs in via ``podman exec``.

        See [`run_headless`][terok_executor.container.runner.AgentRunner.run_headless]
        for the *project_id* / *task_id* / *dossier_path* semantics.
        """
        return self._run(
            _RunRequest(
                agent=agent,
                repo=repo,
                branch=branch,
                gate=gate,
                name=name,
                mode="interactive",
                unrestricted=unrestricted,
                gpus=gpus,
                memory=memory,
                cpus=cpus,
                caps=caps,
                workspace=workspace,
                volumes=volumes,
                ephemeral=ephemeral,
                hooks=hooks,
                human_name=human_name,
                human_email=human_email,
                authorship=authorship,
                shared_dir=shared_dir,
                shared_mount=shared_mount,
                timezone=timezone,
                project_id=project_id,
                supervisor_task_id=task_id,
                dossier_path=dossier_path,
                allow_debugger=allow_debugger,
            )
        )

    def run_web(
        self,  # NOSONAR(S107) - public API; one keyword per launch option
        repo: str | None,
        *,
        port: int | None = None,
        branch: str | None = None,
        gate: bool = True,
        name: str | None = None,
        public_url: str | None = None,
        unrestricted: bool = True,
        gpus: bool | str | Sequence[str] | None = None,
        memory: str | None = None,
        cpus: str | None = None,
        caps: Sequence[str] | None = None,
        workspace: Path | None = None,
        volumes: Sequence[VolumeSpec] = (),
        ephemeral: bool = False,
        hooks: LifecycleHooks | None = None,
        human_name: str | None = None,
        human_email: str | None = None,
        authorship: str | None = None,
        shared_dir: Path | None = None,
        shared_mount: str = CONTAINER_SHARED_DIR,
        timezone: str | None = None,
        project_id: str = "",
        task_id: str = "",
        dossier_path: Path | str | None = None,
        allow_debugger: bool = False,
    ) -> str:
        """Launch a toad web container. Returns container name.

        If *port* is None, an available port is auto-allocated.

        See [`run_headless`][terok_executor.container.runner.AgentRunner.run_headless]
        for the *project_id* / *task_id* / *dossier_path* semantics.
        """
        return self._run(
            _RunRequest(
                agent="claude",  # toad uses claude as default
                repo=repo,
                branch=branch,
                gate=gate,
                name=name,
                mode="web",
                port=port,
                public_url=public_url,
                unrestricted=unrestricted,
                gpus=gpus,
                memory=memory,
                cpus=cpus,
                caps=caps,
                workspace=workspace,
                volumes=volumes,
                ephemeral=ephemeral,
                hooks=hooks,
                human_name=human_name,
                human_email=human_email,
                authorship=authorship,
                shared_dir=shared_dir,
                shared_mount=shared_mount,
                timezone=timezone,
                project_id=project_id,
                supervisor_task_id=task_id,
                dossier_path=dossier_path,
                allow_debugger=allow_debugger,
            )
        )

    def run_tool(
        self,  # NOSONAR(S107) - public API; one keyword per launch option
        tool: str,
        repo: str | None,
        *,
        tool_args: tuple[str, ...] = (),
        branch: str | None = None,
        gate: bool = True,
        name: str | None = None,
        follow: bool = True,
        timeout: int = 600,
        workspace: Path | None = None,
        volumes: Sequence[VolumeSpec] = (),
        ephemeral: bool = False,
        timezone: str | None = None,
        project_id: str = "",
        task_id: str = "",
        dossier_path: Path | str | None = None,
        allow_debugger: bool = False,
    ) -> str:
        """Launch a sidecar tool container. Returns container name.

        Runs the named tool in a lightweight sidecar L1 image (no agent
        CLIs).  The tool receives the real API key from the credential
        store — not a phantom token.

        See [`run_headless`][terok_executor.container.runner.AgentRunner.run_headless]
        for the *project_id* / *task_id* / *dossier_path* / *allow_debugger*
        semantics.
        """
        return self._run(
            _RunRequest(
                agent=tool,
                repo=repo,
                mode="tool",
                gate=gate,
                name=name,
                follow=follow,
                timeout=timeout,
                tool_args=tool_args,
                branch=branch,
                workspace=workspace,
                volumes=volumes,
                ephemeral=ephemeral,
                timezone=timezone,
                project_id=project_id,
                supervisor_task_id=task_id,
                dossier_path=dossier_path,
                allow_debugger=allow_debugger,
            )
        )

    def launch_prepared(
        self,  # NOSONAR(S107) - public API; one keyword per launch option
        *,
        env: dict[str, str],
        volumes: list[VolumeSpec],
        image: str,
        command: list[str],
        name: str,
        task_dir: Path,
        broker_context: BrokerContext,
        gpus: bool | str | Sequence[str] | None = None,
        wayland: WaylandMode = WaylandMode.NONE,
        memory: str | None = None,
        shm_size: str | None = None,
        cpus: str | None = None,
        caps: Sequence[str] | None = None,
        ephemeral: bool = False,
        unrestricted: bool = True,
        sealed: bool = False,
        hooks: LifecycleHooks | None = None,
        extra_args: list[str] | None = None,
        hostname: str | None = None,
        annotations: Mapping[str, str] | None = None,
        runtime: str | None = None,
        project_id: str = "",
        task_id: str = "",
        dossier_path: Path | str | None = None,
        allow_debugger: bool = False,
        per_container: PerContainerResources | None = None,
        egress: EgressProjection = _NO_EGRESS,
        project_allow: tuple[str, ...] = (),
        override: tuple[str, ...] = (),
    ) -> str:
        """Launch a container from a caller-prepared env, volumes, image, and command.

        Use this when the caller has already assembled the environment and
        volume specs — e.g. the terok orchestrator, which computes
        project-specific env via ``build_task_env_and_volumes`` and owns
        the container naming policy.  For end-to-end runs from a repo and
        prompt (CLI-style), use [`run_headless`][terok_executor.container.runner.AgentRunner.run_headless], [`run_interactive`][terok_executor.container.runner.AgentRunner.run_interactive],
        or [`run_web`][terok_executor.container.runner.AgentRunner.run_web] instead.

        In sealed isolation mode (*sealed=True*), the sandbox splits the
        launch into ``create`` → ``copy_to`` → ``start`` instead of a
        single ``run``. Host-authored inputs and the narrow acknowledgement
        directory remain live; other task state and vendor configuration are copied.

        Args:
            env: Environment variables injected into the container.
            volumes: Host↔container directory specs (sandbox decides mount vs inject).
                Task inputs must use the reserved destination once, with a read-only,
                live source at ``task_dir / "agent-inputs"``. Child overlays are refused.
            image: Image tag to run.
            command: Command + args to execute as PID 1.
            name: Container name (must be unique on the host).
            task_dir: Per-task directory containing shield state and host-owned inputs.
            broker_context: Exact authorization namespace from environment assembly.
            wayland: Explicit desktop-access mode; sandbox owns session resolution and supervision.
            gpus: GPU vendors to pass through — ``"all"``/``True``
                (every vendor detected on the host), ``"nvidia"``,
                ``"amd"``, ``"intel"``, a comma-separated string, or a
                list of vendors; ``None``/``False`` disables.
            memory: Podman ``--memory`` value (``"4g"`` etc.); ``None`` = unlimited.
            shm_size: Size of ``/dev/shm`` (e.g. ``"512m"``); ``None`` keeps Podman's default.
            cpus: Podman ``--cpus`` value (``"2.0"`` etc.); ``None`` = unlimited.
            caps: Linux capabilities to grant (``--cap-add``); every
                entry must be on
                [`GRANTABLE_CAPS`][terok_sandbox.sandbox.GRANTABLE_CAPS]
                (sandbox rejects anything else at command-assembly
                time).  Typed channel for capability grants — never
                pass ``--cap-add`` via *extra_args*.
            ephemeral: When True, podman removes the container as soon as
                it exits (``--rm``); the default keeps it for
                ``start``/``rm``, matching ``podman run``.
            unrestricted: When False, adds ``--security-opt no-new-privileges``.
            sealed: Copy ordinary volumes; retain only explicit live channels.
            hooks: Optional lifecycle callbacks fired around the launch.
            extra_args: Additional raw ``podman run`` flags (e.g. port publishing).
                Advanced-user escape hatch; input-mount validation does not parse
                these flags or constrain their mount overrides.
            hostname: Override the in-container hostname (podman ``--hostname``).
                When ``None`` (default), podman assigns the short container ID.
            annotations: OCI annotations forwarded as ``--annotation k=v``;
                validated against
                [`SAFE_ANNOTATION_KEYS`][terok_sandbox.sandbox.SAFE_ANNOTATION_KEYS].
                Typed channel for orchestrator metadata the shield reads,
                distinct from the freeform *extra_args*.
            runtime: OCI runtime selector forwarded to
                [`RunSpec.runtime`][terok_sandbox.sandbox.RunSpec.runtime].
                ``None`` (default) leaves the choice to podman; ``"krun"``
                selects the libkrun microVM backend and also drives
                shield's dnsmasq bind selection.  Prefer this over
                passing ``--runtime`` via *extra_args* — sandbox emits
                the flag itself and shield reads the value to pick the
                right firewall topology.
            project_id: Identity written into the per-container
                supervisor sidecar so the supervisor can scope its
                state to the calling terok project.  Default ``""``
                preserves the standalone-executor case where no terok
                orchestrator sits above the runner.
            task_id: Per-task identity written into the supervisor
                sidecar alongside *project_id*.  Default ``""`` for
                the standalone case.
            dossier_path: Path to the per-task dossier file the
                shield reads at container start.  Default ``None``
                omits the field from the sidecar — only orchestrated
                runs carry a dossier.
            allow_debugger: Relax the supervisor children's
                self-hardening so a debugger can attach — written into
                the sidecar as ``allow_debugger`` and honoured by
                [`write_sidecar`][terok_sandbox.launch.write_sidecar].
                Only the ``PR_SET_DUMPABLE`` clear is skipped;
                ``RLIMIT_CORE`` and ``mlockall`` still apply.  Default
                ``False`` keeps the full production hardening.  The
                explicit flag is the sole authority (fail-closed): it
                is never derived from ``-O`` / ``__debug__``.
            per_container: Pre-allocated per-container socket dir / TCP
                ports.  When provided, the launch uses these instead of
                allocating its own — so a caller that already threaded
                the same instance through env assembly
                ([`assemble_container_env`][terok_executor.container.env.assemble_container_env])
                keeps the vault-routing env vars and the supervisor
                binding on identical ports.  Default ``None`` allocates
                internally (the standalone path, and external callers
                that assemble env without per-container routing).
            egress: Roster egress projection for shield's generated t20 /
                t30 tiers, from
                [`ContainerEnvResult.egress`][terok_executor.container.env.ContainerEnvResult.egress].
                ``None`` (default) writes empty tiers — shield still
                enforces its own profile-based allowlists.
            project_allow: Orchestrator-authored hosts for shield's t40
                project-allow tier (git remote + custom domains), passed
                straight through to the run spec.  Empty by default.
            override: Orchestrator-authored hosts for shield's t10 break-glass
                override tier (a host, IP, or CIDR each — shield logs a range
                as a warning), above the security-deny.  Empty by default.

        Returns:
            The container name (same as *name*).

        Raises:
            BuildError: When the input mount contract is invalid, the image
                lacks the input protocol, or requested GPU support is unavailable.
        """
        from terok_executor.integrations.sandbox import (
            CONTAINER_RUNTIME_DIR,
            GpuConfigError,
            RunSpec,
            VolumeSpec,
            allocate_per_container_resources,
            normalize_gpus,
            write_sidecar,
        )

        try:
            spec_gpus = normalize_gpus(gpus)
        except ValueError as exc:
            raise BuildError(str(exc)) from exc

        self._require_host_setup()
        selected_image = self.runtime.image(image)
        try:
            observed = selected_image.inspect()
            if observed is None:
                raise BuildError(f"Cannot launch image {image!r}: image is absent")
            if KIT_LABEL in observed.labels or observed.labels.get("ai.terok.kit-root") == "true":
                enabled = (
                    self._experimental
                    if self._experimental is not None
                    else read_config_top_level("experimental")
                )
                if enabled is not True:
                    raise BuildError("Launching a Kit image requires experimental: true")
            guest = GuestIdentity.from_labels(observed.labels)
        except (RuntimeError, ValueError) as exc:
            raise BuildError(str(exc)) from exc
        has_task_inputs = _validate_task_input_mounts(
            volumes, task_dir, required="TEROK_CONTAINER_PROTOCOL" in env, guest=guest
        )
        if has_task_inputs or env.get("CODE_REPO"):
            try:
                require_image_input_protocol(selected_image, inspection=observed)
            except RuntimeError as exc:
                raise BuildError(str(exc)) from exc
        bootstrap_root = runtime == "krun" or observed.labels.get("ai.terok.kit-root") == "true"
        if bootstrap_root:
            command = ["init-ssh-and-repo.sh", "--bootstrap-only", *(command or ["bash"])]
        cfg = self.sandbox.config

        # Per-container socket dir / TCP ports.  Allocated here so the
        # mount, the env vars the in-container bridge reads, and the
        # sidecar JSON the supervisor reads all see the same values —
        # the only path that keeps concurrent containers from colliding
        # on the singletons baked into ``cfg``.  When the caller already
        # allocated one (``_run`` threads it through env assembly too),
        # reuse that instance so the vault-routing env vars and this
        # binding land on identical ports — a second allocation here
        # would hand back different ports and re-introduce the TCP-mode
        # cross-container collision.
        if per_container is None:
            per_container = allocate_per_container_resources(cfg, name)

        volumes = list(volumes)
        if cfg.services_mode == "socket":
            # The read-only runtime-tree mount exposes later-bound service
            # sockets while preventing the agent from replacing socket inodes
            # or gate runtime files.  TCP mode needs no runtime-tree access.
            volumes.append(
                VolumeSpec(
                    per_container.container_runtime_dir,
                    CONTAINER_RUNTIME_DIR,
                    sharing=Sharing.SHARED,
                    read_only=True,
                    live=True,
                )
            )

        env = _service_env(env, cfg.services_mode, per_container)
        # The sidecar's gate fields follow the same predicate as the mutually
        # exclusive socket/port bridge variables: a token in the prepared env.
        gate_token = env.get("TEROK_GATE_TOKEN")
        gate_port = per_container.gate_port if gate_token is not None else None

        # Write the per-container supervisor sidecar before podman run.
        # The terok-sandbox OCI hook installed by ``terok-sandbox setup``
        # reads this file on container start and spawns one supervisor
        # per container; without it the supervisor refuses to start.
        # ``write_sidecar`` is sandbox's canonical writer — schema,
        # reader, and teardown live in one package, so nothing here can
        # drift from what the supervisor parses.
        sidecar_path = write_sidecar(
            name,
            cfg=cfg,
            per_container=per_container,
            project_id=project_id,
            task_id=task_id,
            dossier_path=dossier_path,
            broker_context=broker_context,
            gate_base_path=str(cfg.gate_base_path) if gate_token is not None else None,
            gate_token=gate_token,
            gate_port=gate_port,
            allow_debugger=allow_debugger,
        )
        # Fail closed: a missing sidecar means the supervisor OCI hook
        # never fires, so the container would launch with no vault,
        # clearance, or signer behind it. Refuse the launch rather than
        # run unsupervised.
        if sidecar_path is None:
            raise BuildError(
                f"supervisor sidecar write failed for {name}; refusing to launch "
                "an unsupervised container (no vault/clearance/signer)"
            )
        # The supervisor OCI hook fires only when this annotation is
        # present (matched by ``when.annotations`` in the hook
        # descriptor) and reads its value as the sidecar location —
        # no XDG guessing, one anchor.
        spec_annotations = dict(annotations or {})
        spec_annotations["terok.sandbox.sidecar"] = str(sidecar_path)

        loopback_ports = tuple(
            p
            for p in (gate_port, per_container.token_broker_port, per_container.ssh_signer_port)
            if p is not None
        )

        spec = RunSpec(
            container_name=name,
            image=observed.id,
            guest=guest,
            bootstrap_root=bootstrap_root,
            env=env,
            volumes=tuple(volumes),
            command=tuple(command),
            task_dir=task_dir,
            gpus=spec_gpus,
            wayland=wayland,
            memory=memory,
            shm_size=shm_size,
            cpus=cpus,
            caps=tuple(caps or ()),
            extra_args=tuple(extra_args or ()),
            unrestricted=unrestricted,
            sealed=sealed,
            ephemeral=ephemeral,
            hostname=hostname,
            annotations=spec_annotations,
            runtime=runtime,
            loopback_ports=loopback_ports,
            security_deny=egress.deny_to_vault,
            provider_allow=egress.provider_allow,
            project_allow=project_allow,
            override=override,
        )

        try:
            self.sandbox.run(spec, hooks=hooks)
        except GpuConfigError as exc:
            raise BuildError(str(exc)) from exc

        return name

    def wait_for_exit(
        self,
        container_name: str,
        timeout: float | None = None,
    ) -> int:
        """Block until *container_name* exits; return its exit code.

        Raises [`TimeoutError`][TimeoutError] when *timeout* elapses before the
        container exits — signalled out of band so a container that
        legitimately exits with code 124 (the ``timeout(1)`` convention)
        is returned unambiguously as its real exit code, not conflated
        with the wait timing out.

        Raises [`RuntimeError`][RuntimeError] when ``podman wait`` itself fails
        (non-zero returncode, e.g. unknown container) or returns output
        that is not a container exit code — the podman error is never
        impersonated as the container's exit code, which would let a
        "no such container" diagnostic leak out as exit code 125.

        Raises [`FileNotFoundError`][FileNotFoundError] when ``podman`` is not on PATH.
        Intentionally re-implements the wait loop instead of delegating
        to `Sandbox.wait_for_exit`, which swallows
        [`subprocess.TimeoutExpired`][subprocess.TimeoutExpired] and returns the 124 sentinel
        — fine for fire-and-forget generic waits, lossy for task-level
        callers that need to record the real exit code.
        """
        import subprocess

        try:
            proc = subprocess.run(
                [require_host_tool("podman"), "wait", container_name],
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(
                f"container {container_name!r} did not exit within {timeout}s"
            ) from exc

        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip() or "<no output>"
            raise RuntimeError(
                f"podman wait {container_name!r} failed (returncode={proc.returncode}): {detail}"
            )

        stdout = (proc.stdout or "").strip()
        try:
            return int(stdout)
        except ValueError as exc:
            raise RuntimeError(
                f"podman wait {container_name!r} returned unexpected output: "
                f"stdout={proc.stdout!r}, stderr={proc.stderr!r}"
            ) from exc

    def logs(
        self,
        container_name: str,
        *,
        tail: int | None = None,
        timestamps: bool = False,
        since: str | None = None,
    ) -> str:
        """Return the container's logged output as a single string.

        One-shot retrieval for the "just show me what ran" case.  For live
        streaming (human watching), use [`stream_logs_process`][terok_executor.container.runner.AgentRunner.stream_logs_process]; for
        archival, use [`capture_logs`][terok_executor.container.runner.AgentRunner.capture_logs].

        Raises [`RuntimeError`][RuntimeError] when ``podman logs`` returns a non-zero
        status (e.g. unknown container) — the diagnostic is surfaced rather
        than impersonated as empty output.  [`FileNotFoundError`][FileNotFoundError]
        propagates when ``podman`` is not on PATH.
        """
        import subprocess

        cmd = _build_logs_cmd(container_name, tail=tail, timestamps=timestamps, since=since)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip() or "<no output>"
            raise RuntimeError(
                f"podman logs {container_name!r} failed (returncode={proc.returncode}): {detail}"
            )
        return (proc.stdout or "") + (proc.stderr or "")

    def capture_logs(
        self,
        container_name: str,
        dest: Path,
        *,
        timestamps: bool = True,
        timeout: float = 60.0,
    ) -> bool:
        """Capture a container's logs to *dest*; return ``True`` on success.

        Streams stdout directly to *dest* (bytes) so large logs do not need
        to fit in memory.  Used at task-archive time to freeze the
        container's output onto the host filesystem before removal.

        On any failure — missing podman, podman error, timeout — *dest* is
        removed and ``False`` is returned so the caller sees one signal,
        not a partially-written file.
        """
        import subprocess

        try:
            cmd = _build_logs_cmd(container_name, timestamps=timestamps)
            with dest.open("wb") as f:
                proc = subprocess.run(
                    cmd,
                    stdout=f,
                    stderr=subprocess.PIPE,
                    timeout=timeout,
                    check=False,
                )
        except (OSError, subprocess.TimeoutExpired):
            dest.unlink(missing_ok=True)
            return False

        if proc.returncode != 0:
            dest.unlink(missing_ok=True)
            return False
        return True

    def stream_logs_process(
        self,
        container_name: str,
        *,
        follow: bool = False,
        tail: int | None = None,
        timestamps: bool = False,
        merge_stderr: bool = False,
    ) -> subprocess.Popen[bytes]:
        """Spawn a long-running ``podman logs`` process; return the ``Popen``.

        The raw subprocess handle is exposed deliberately: live-log
        consumers (TUI log viewer, interactive ``task logs -f``) need
        fd-level control — ``select()`` between reads, SIGINT handling,
        stop-event polling — that a higher-level iterator abstraction
        would hide badly.  Every current caller's event loop already looks
        like ``select([proc.stdout], …) → read1()`` so returning the
        ``Popen`` matches existing patterns instead of fighting them.

        Caller owns the subprocess.  Typical pattern::

            proc = runner.stream_logs_process(cname, follow=True)
            try:
                for chunk in iter(proc.stdout.read1, b""):
                    ...
            finally:
                proc.terminate()
                proc.wait()

        When *merge_stderr* is True, stderr is folded into stdout
        (matches ``subprocess.STDOUT``); otherwise stderr is a separate
        pipe the caller can drain.

        [`FileNotFoundError`][FileNotFoundError] propagates when ``podman`` is not on
        PATH — callers handle it (usually as a user-facing "podman not
        installed" error).
        """
        import subprocess

        cmd = _build_logs_cmd(container_name, follow=follow, tail=tail, timestamps=timestamps)
        return subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT if merge_stderr else subprocess.PIPE,
        )

    # ------------------------------------------------------------------
    # Internal orchestrator (all public entry points delegate here)
    # ------------------------------------------------------------------

    def _run(self, request: _RunRequest) -> str:
        """Unified launch flow for all modes (headless, interactive, web, tool)."""
        from terok_executor.integrations.sandbox import allocate_per_container_resources

        self._require_host_setup()
        if request.mode == "web" and request.port is None:
            with self.runtime.reserve_port() as reservation:
                request = replace(request, port=reservation.port)
        roster = self._roster_for_run()
        task_id = _generate_task_id()

        # Resolve the container name and allocate the per-container socket
        # dir / TCP ports ONCE, up front.  The same instance is threaded
        # into ``assemble_container_env`` (so vault routing — glab
        # ``GITLAB_API_HOST``, base-URL env, broker port — uses the
        # per-container port) and into ``launch_prepared`` (so the
        # supervisor binds those same ports).  Allocating twice would put
        # the routing env on the host-singleton ``cfg`` port while the
        # supervisor bound a different one, colliding across concurrent
        # containers in TCP mode (CWE-284).
        cname = request.name or f"terok-executor-{task_id}"
        per_container = allocate_per_container_resources(self.sandbox.config, cname)

        image, roster = self._select_image(request, roster)
        provision = self._provision_workspace(
            workspace=request.workspace, repo=request.repo, gate=request.gate
        )

        # Per-container host state (shield state, staged agent config) —
        # derived from the name so ``rm`` can find it without a registry.
        # Created only after provisioning has validated the run: a refused
        # launch must not leave an orphaned directory behind.
        task_dir = container_state_dir(cname)
        task_dir.mkdir(parents=True, exist_ok=True)

        if request.mode == "tool":
            prepared = self._tool_env(request, roster, provision, task_id)
        else:
            prepared = self._agent_env(
                request, roster, provision, task_id, task_dir=task_dir, per_container=per_container
            )
        env = dict(prepared.env)
        if provision.gate_token is not None:
            # The launch path wires this into the supervisor sidecar.
            env["TEROK_GATE_TOKEN"] = provision.gate_token

        # Launch — pass the SAME per_container allocated above so the
        # supervisor binds the exact ports the vault-routing env vars
        # point at (no second allocation).
        self.launch_prepared(
            env=env,
            volumes=list(prepared.volumes),
            image=image,
            command=_container_command(request, roster),
            name=cname,
            task_dir=task_dir,
            broker_context=prepared.broker_context,
            gpus=request.gpus,
            memory=request.memory,
            cpus=request.cpus,
            caps=request.caps,
            ephemeral=request.ephemeral,
            unrestricted=request.unrestricted,
            extra_args=(
                ["-p", f"127.0.0.1:{request.port}:8080"] if request.mode == "web" else None
            ),
            hooks=request.hooks,
            project_id=request.project_id,
            task_id=request.supervisor_task_id,
            dossier_path=request.dossier_path,
            allow_debugger=request.allow_debugger,
            per_container=per_container,
            egress=prepared.egress,
        )
        self._report_launch(request, cname)
        return cname

    # ------------------------------------------------------------------
    # Private helpers (in call order from _run)
    # ------------------------------------------------------------------

    def _require_host_setup(self) -> None:
        """Validate before constructing Sandbox, whose constructor may allocate ports."""
        cfg = self._sandbox.config if self._sandbox is not None else self._cfg
        require_setup(check_setup(cfg, live=True))

    def _roster_for_run(self) -> AgentRoster:
        """Return one roster snapshot for all calculations in a run."""
        if not self._uses_default_roster:
            return cast("AgentRoster", self._roster)

        from terok_executor.roster import AgentRoster as _Roster

        return _Roster.load()

    def _select_image(self, request: _RunRequest, roster: AgentRoster) -> tuple[str, AgentRoster]:
        """Ensure the run's image exists; return it with the roster that fits its storage.

        Tools run in their sidecar L1, everything else in the agent L1.
        """
        if request.mode == "tool":
            tool_name = roster.get_sidecar_spec(request.agent).tool_name
            return self._ensure_sidecar_image(tool_name), roster

        image = self.runtime.image(self._ensure_images())
        try:
            observed = require_image_input_protocol(image)
            roster = roster.for_image(observed.labels)
        except (RuntimeError, ValueError) as exc:
            raise BuildError(str(exc)) from exc
        # Refuse an unknown agent before the run leaves anything on the host.
        roster.get_agent(request.agent)
        # A concurrent rebuild must not switch binaries after we select storage.
        return observed.id, roster

    def _ensure_images(self) -> str:
        """Ensure L0+L1 images exist, return L1 tag."""
        builder = ImageBuilder.configured(self._base_image, self._family)
        if self._experimental is not None:
            builder = replace(builder, experimental=self._experimental)
        try:
            return builder.build_base(agents=builder.configured_agents()).l1
        except ValueError as exc:
            raise BuildError(str(exc)) from exc

    def _ensure_sidecar_image(self, tool_name: str) -> str:
        """Ensure sidecar L1 exists for *tool_name*, return its tag."""

        return ImageBuilder.configured(self._base_image, self._family).build_sidecar(
            tool_name=tool_name
        )

    def _provision_workspace(
        self,
        *,
        workspace: Path | None,
        repo: str | None,
        gate: bool,
    ) -> WorkspaceProvision:
        """Resolve the two workspace axes of a run: location and content.

        Location: *workspace* names a host directory to bind-mount at
        ``/workspace``; ``None`` (the default) keeps the workspace in the
        container's writable layer.  Content: *repo* — git URL or local
        directory — becomes the clone source the in-container init script
        pulls from; a local directory is mirrored through the gate exactly
        like a URL, so the agent works on an isolated clone and the source
        checkout stays untouched.  ``None`` provisions an empty workspace.

        A caller-supplied path may already be bind-mounted, even if it is
        empty. Never replace that directory with a cache copy. The init
        script publishes a fresh checkout into the existing mount.

        Raises:
            SystemExit: For a nonempty mount without a checkout when a
                repository is requested, or a *repo* with the gate disabled. Git initialization is a
                gate facility; use existing files through ``--workspace``
                instead, or drop ``--no-gate``.
        """
        host_dir: Path | None = None
        if workspace is not None:
            host_dir = HostBindings.resolve(workspace).workspace

        if repo is None:
            return WorkspaceProvision(host_dir, None, None, None)

        if host_dir is not None and not (host_dir / ".git").is_dir() and any(host_dir.iterdir()):
            raise SystemExit(
                f"Cannot clone into nonempty --workspace {host_dir}. "
                "Choose an empty directory or omit the repository to use these files as-is."
            )

        if not gate:
            raise SystemExit(
                "Repository initialization requires the gate; drop --no-gate, "
                "or omit the repository and bind existing files with --workspace."
            )
        code_repo, local_path = _resolve_repo(repo)
        effective_repo, gate_token = self._setup_gate(code_repo or str(local_path))

        return WorkspaceProvision(host_dir, effective_repo, gate_token, local_path)

    def _setup_gate(self, repo_url: str) -> tuple[str, str]:
        """Mirror a repo via the gate and return ``(gate_url, gate_token)``.

        Steps:
        1. Create a bare git mirror under the gate base path
        2. Mint a per-container gate access token
        3. Construct the HTTP gate URL embedding that token

        The gate runs inside the per-container supervisor; the token
        travels to the container via the sidecar (the caller surfaces it as
        ``TEROK_GATE_TOKEN`` so the launch path wires it into the sidecar).
        The container clones from the returned URL; shield blocks all other
        egress.
        """
        from terok_executor.integrations.sandbox import GitGate

        cfg = self.sandbox.config
        gate_base = cfg.gate_base_path
        gate_base.mkdir(parents=True, exist_ok=True)

        # Derive a collision-free repo key from the full URL
        import hashlib

        url_hash = hashlib.sha256(repo_url.encode()).hexdigest()[:12]
        basename = repo_url.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git")
        repo_key = f"{basename}-{url_hash}"
        gate_path = gate_base / repo_key

        # Sync (creates bare mirror if missing, fetches if exists)
        gate = GitGate(scope=repo_key, gate_path=gate_path, upstream_url=repo_url)
        gate.sync()

        # Mint the per-container token and build the URL that embeds it.
        token = self.sandbox.mint_gate_token()
        return self.sandbox.gate_url(gate_path, token), token

    def _tool_env(
        self,
        request: _RunRequest,
        roster: AgentRoster,
        provision: WorkspaceProvision,
        task_id: str,
    ) -> ContainerEnvResult:
        """Assemble a sidecar tool's launch: minimal env, no shared mounts, real API key."""
        from .env import ContainerEnvResult

        env = {
            "TASK_ID": task_id,
            "REPO_ROOT": "/workspace",
            "CODE_REPO": provision.code_repo or "",
            "CLONE_FROM": "",
            "GIT_BRANCH": request.branch if provision.code_repo and request.branch else "",
            "TEROK_INITIAL_CLONE": "1" if provision.code_repo else "0",
            "EXTERNAL_REMOTE_URL": "",
            "GATE_REMOTE_URL": "",
        }
        if tz := request.timezone or detect_host_timezone():
            env["TZ"] = tz
        env.update(self._direct_credential_env(request.agent, roster=roster))
        if provision.code_repo:
            env["CODE_REPO"] = provision.code_repo
            env["TEROK_INITIAL_CLONE"] = "1"

        volumes = HostBindings(provision.host_dir, tuple(request.volumes)).apply(())
        # Sidecar tools carry the real API key directly (no vault relay), so
        # their provider host must stay reachable — no generated deny tier.
        return ContainerEnvResult(
            env=env,
            volumes=volumes,
            broker_context=BrokerContext("standalone", task_id, "default"),
            egress=_NO_EGRESS,
        )

    def _direct_credential_env(
        self, tool_name: str, *, roster: AgentRoster | None = None
    ) -> dict[str, str]:
        """Load the real API key for a sidecar tool and return as env dict.

        Unlike vault phantom-token injection (which creates phantom tokens),
        this injects the actual credential.  Safe because sidecar containers
        have no agent code that could leak it.
        """
        active_roster = roster if roster is not None else self.roster
        spec = active_roster.get_sidecar_spec(tool_name)
        # A tool's credential is stored under its default provider when it has
        # one (``gh`` → ``github``), mirroring how an agent keys to its provider;
        # a tool without a provider binding keys under its own name.
        auth_info = active_roster.auth_providers.get(tool_name)
        provider_key = (auth_info.credential_provider if auth_info else "") or tool_name
        cfg = self.sandbox.config
        try:
            db = cfg.open_credential_db()
        except Exception as exc:
            print(
                f"Warning [runner]: credential DB unavailable: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return {}
        try:
            cred = db.load_credential("default", provider_key)
        finally:
            db.close()

        if cred is None:
            print(
                f"Warning [runner]: no credentials stored for {tool_name!r}. "
                f"Run: terok-executor auth {tool_name} --api-key <key>",
                file=sys.stderr,
            )
            return {}

        return {
            env_var: str(cred.get(cred_key, ""))
            for env_var, cred_key in spec.env_map.items()
            if cred.get(cred_key)
        }

    def _agent_env(
        self,
        request: _RunRequest,
        roster: AgentRoster,
        provision: WorkspaceProvision,
        task_id: str,
        *,
        task_dir: Path,
        per_container: PerContainerResources,
    ) -> ContainerEnvResult:
        """Assemble an agent's launch through the canonical environment builder."""
        from terok_executor.paths import mounts_dir

        from .env import ContainerEnvSpec, assemble_container_env

        mounts_base = mounts_dir()
        agent_config_dir = self._prepare_agent_config(
            task_dir,
            request.agent,
            roster=roster,
            prompt=request.prompt,
            mounts_base=mounts_base,
            project_root=provision.source_dir or provision.host_dir,
            has_shared_dir=request.shared_dir is not None,
        )
        # Options the caller left out keep the defaults of ``ContainerEnvSpec``.
        optional: dict[str, Any] = {
            "human_name": request.human_name,
            "human_email": request.human_email,
            "authorship": request.authorship,
        }
        if request.shared_dir:
            _validate_shared_mount(request.shared_dir, request.shared_mount)
            optional |= {"shared_dir": request.shared_dir, "shared_mount": request.shared_mount}
        return assemble_container_env(
            ContainerEnvSpec(
                task_id=task_id,
                agent_name=request.agent,
                host_bindings=HostBindings(provision.host_dir, tuple(request.volumes)),
                code_repo=provision.code_repo,
                initial_clone=bool(provision.code_repo),
                branch=request.branch if provision.code_repo else None,
                unrestricted=request.unrestricted,
                agent_config_dir=agent_config_dir,
                envs_dir=mounts_base,
                timezone=request.timezone,
                vault_transport=(
                    "socket" if self.sandbox.config.services_mode == "socket" else "direct"
                ),
                **{option: value for option, value in optional.items() if value},
            ),
            roster,
            per_container=per_container,
        )

    def _prepare_agent_config(
        self,
        task_dir: Path,
        agent: str,
        *,
        roster: AgentRoster,
        prompt: str | None = None,
        instructions: str | None = None,
        mounts_base: Path,
        project_root: Path | None = None,
        has_shared_dir: bool,
    ) -> Path:
        """Prepare the agent-config directory for a task.

        *project_root* is passed to [`resolve_instructions`][terok_executor.resolve_instructions] so that
        ``<repo>/instructions.md`` is appended when present.
        """
        from terok_executor.container.build import known_family
        from terok_executor.provider.agents import AgentConfigSpec, prepare_agent_config_dir
        from terok_executor.provider.instructions import resolve_instructions

        resolved_instructions = instructions or resolve_instructions(
            {},
            agent,
            project_root=project_root,
            family=known_family(self._base_image, self._family),
            has_shared_dir=has_shared_dir,
        )

        spec = AgentConfigSpec(
            tasks_root=task_dir.parent,
            task_id=task_dir.name,
            prompt=prompt,
            agent=agent,
            instructions=resolved_instructions,
            mounts_base=mounts_base,
            roster=roster,
        )
        return prepare_agent_config_dir(spec)

    def _report_launch(self, request: _RunRequest, cname: str) -> None:
        """Follow a run to its end, or tell the operator how to reach the container."""
        from terok_executor.integrations.sandbox import READY_MARKER

        if request.follow and request.mode in ("headless", "tool"):
            self._stream_headless(cname, timeout=float(request.timeout + 60))
        elif request.mode == "interactive":
            ready = self.sandbox.stream_logs(
                cname,
                timeout=120.0,
                ready_check=lambda line: "__CLI_READY__" in line or READY_MARKER in line,
            )
            if ready:
                # `login_command` is runtime-aware: PodmanContainer emits
                # `podman exec -it …`, KrunContainer emits `ssh -tt -i …
                # ProxyCommand=…`.  One code path serves both backends.
                argv = self.runtime.container(cname).login_command(command=("bash", "-l"))
                print(f"\nContainer ready. Login with:\n  {shlex.join(argv)}")
        elif request.mode == "web" and request.port:
            self.sandbox.stream_logs(cname, timeout=120.0)
            url = request.public_url or f"http://127.0.0.1:{request.port}"
            print(f"\nToad available at: {url}")

    @staticmethod
    def _stream_headless(cname: str, timeout: float) -> None:
        """Stream container logs to stdout and print exit code when done."""
        import subprocess
        import sys

        try:
            proc = subprocess.Popen(
                [require_host_tool("podman"), "logs", "-f", cname],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            # Bytes in, bytes out: the terminal's text encoding never decides
            # whether a task's line can be shown.
            color = sys.stdout.isatty()
            for raw in cast(IO[bytes], proc.stdout):
                safe = sanitize_log_text(raw.decode("utf-8", errors="replace"), color=color)
                sys.stdout.buffer.write(safe.encode("utf-8", errors="replace"))
                sys.stdout.buffer.flush()
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.terminate()
            print("Agent timed out", file=sys.stderr)
        except OSError as exc:
            print(
                f"Warning [runner]: failed to stream logs for {cname}: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )

        # Retrieve exit code from the container itself
        try:
            result = subprocess.run(
                [require_host_tool("podman"), "wait", cname], capture_output=True, timeout=10
            )
            exit_code = int(result.stdout.decode().strip()) if result.stdout else 1
        except (subprocess.TimeoutExpired, ValueError, FileNotFoundError) as exc:
            print(
                f"Warning [runner]: failed to retrieve exit code for {cname}: "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            exit_code = 1

        if exit_code != 0:
            print(f"Agent exited with code {exit_code}")


# ── Module-level helpers ────────────────────────────────────────────────


def _validate_shared_mount(shared_dir: Path, shared_mount: str) -> None:
    """Refuse a shared directory that podman could not mount as asked."""
    if not shared_mount.startswith("/") or ":" in shared_mount:
        raise SystemExit(
            f"--shared-mount must be an absolute path without ':', got: {shared_mount!r}"
        )
    if shared_dir.is_file():
        raise SystemExit(f"--shared-dir exists as a file: {shared_dir}")


def _container_command(request: _RunRequest, roster: AgentRoster) -> list[str]:
    """Return the command that runs as PID 1 in the request's mode."""
    match request.mode:
        case "tool":
            tool = shlex.join([request.agent, *request.tool_args])
            script = f"init-ssh-and-repo.sh && {tool}"
        case "headless":
            script = roster.get_agent(request.agent).build_headless_command(
                timeout=request.timeout, model=request.model
            )
        case "interactive":
            script = "init-ssh-and-repo.sh && echo __CLI_READY__ && tail -f /dev/null"
        case "web":
            script = "init-ssh-and-repo.sh && toad --serve -H 0.0.0.0 -p 8080"
            if request.public_url:
                script += f" --public-url {shlex.quote(request.public_url)}"
            script += " /workspace"
    return ["bash", "-lc", script]


def _service_env(
    env: Mapping[str, str], services_mode: str, per_container: PerContainerResources
) -> dict[str, str]:
    """Return *env* with the service addresses of this container's transport, and no others.

    TCP-mode variables carry the per-container port, not the host-singleton
    ``cfg.token_broker_port`` — the launch flow routes through the
    per-container ports only.  The gate is wired only when *env* carries a
    token (set by ``_setup_gate`` / the orchestrator).
    """
    from terok_executor.integrations.sandbox import CONTAINER_GATE_SOCKET

    gate_active = "TEROK_GATE_TOKEN" in env
    ports = {
        "TEROK_TOKEN_BROKER_PORT": per_container.token_broker_port,
        "TEROK_SSH_SIGNER_PORT": per_container.ssh_signer_port,
        "TEROK_GATE_PORT": per_container.gate_port if gate_active else None,
    }
    if services_mode == "tcp":
        stale = {*ports, "TEROK_VAULT_SOCKET", "TEROK_SSH_SIGNER_SOCKET", "TEROK_GATE_SOCKET"}
        addresses = {name: str(port) for name, port in ports.items() if port is not None}
    else:
        stale = {*ports, "TEROK_GATE_SOCKET"}
        addresses = {"TEROK_GATE_SOCKET": CONTAINER_GATE_SOCKET} if gate_active else {}
    return {name: value for name, value in env.items() if name not in stale} | addresses


def _validate_task_input_mounts(
    volumes: Sequence[VolumeSpec],
    task_dir: Path,
    *,
    required: bool,
    guest: GuestIdentity = DEFAULT_GUEST,
) -> bool:
    """Require the reserved input mount and reject aliases or child overlays.

    Return whether this launch has task inputs. Tools without the agent
    contract can omit them. Parent configuration mounts and sibling paths
    remain available; only the input subtree is reserved.
    """
    input_path = guest_path(CONTAINER_AGENT_INPUTS, guest)
    inputs = []
    for volume in volumes:
        destination = PurePosixPath(posixpath.normpath("/" + volume.container_path.lstrip("/")))
        if destination.is_relative_to(input_path):
            if volume.container_path != input_path:
                raise BuildError(f"Task input path is reserved: {volume.container_path!r}")
            inputs.append(volume)
    if not inputs and not required:
        return False
    if len(inputs) != 1:
        raise BuildError(f"Expected exactly one task input mount at {input_path}")
    [volume] = inputs
    expected = agent_input_dir(task_dir)
    if volume.host_path != expected or not volume.read_only or not volume.live:
        raise BuildError(f"Task input mount must use {expected} with read_only=True and live=True")
    return True


def _build_logs_cmd(
    container_name: str,
    *,
    follow: bool = False,
    tail: int | None = None,
    timestamps: bool = False,
    since: str | None = None,
) -> list[str]:
    """Assemble a ``podman logs`` command with the given flags.

    Shared builder so the three log entry points ([`AgentRunner.logs`][terok_executor.container.runner.AgentRunner.logs],
    [`AgentRunner.capture_logs`][terok_executor.container.runner.AgentRunner.capture_logs], [`AgentRunner.stream_logs_process`][terok_executor.container.runner.AgentRunner.stream_logs_process])
    agree on flag order and naming.
    """
    cmd = [require_host_tool("podman"), "logs"]
    if follow:
        cmd.append("-f")
    if timestamps:
        cmd.append("--timestamps")
    if tail is not None:
        cmd.extend(["--tail", str(tail)])
    if since:
        cmd.extend(["--since", since])
    cmd.append(container_name)
    return cmd


def _generate_task_id() -> str:
    """Generate a short unique task identifier."""
    return uuid.uuid4().hex[:12]


def _resolve_repo(repo: str) -> tuple[str | None, Path | None]:
    """Classify *repo* as a git URL or local path.

    Returns ``(code_repo, local_path)`` — exactly one is non-None.
    Raises ``SystemExit`` for ambiguous local paths (look like paths but
    don't exist).
    """
    # Heuristic: if it looks like a local path (starts with /, ./, ~, or has
    # no : before /), check existence
    p = Path(repo).expanduser()
    if p.is_dir():
        return None, p.resolve()
    # If it looks like a local path but doesn't exist, fail early
    if repo.startswith(("/", "./", "../", "~")) or (
        not repo.startswith("git@") and "://" not in repo and ":" not in repo
    ):
        raise SystemExit(f"Local path not found: {repo}")
    # Treat as git URL (SSH, HTTPS, or file://)
    return repo, None
