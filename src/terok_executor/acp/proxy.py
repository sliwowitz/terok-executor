# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""ACP proxy — one connection's worth of typed JSON-RPC mediation.

[`ACPProxy`][terok_executor.acp.proxy.ACPProxy] is the bridge behind
[`ACPRoster.attach`][terok_executor.acp.roster.ACPRoster.attach].  It
implements **both** sides of the ACP protocol on the same object:

- `acp.Agent` — facing the connected ACP client (Zed, Toad, …).
  An `acp.agent.connection.AgentSideConnection`
  reads the client's frames, deserialises them into typed pydantic
  models, and dispatches to ``self.initialize`` / ``self.new_session``
  / ``self.prompt`` / etc.
- `acp.Client` — facing the bound in-container backend wrapper.
  Once a model has been picked, a
  `acp.client.connection.ClientSideConnection`
  to ``terok-{agent}-acp`` reads the wrapper's frames and dispatches
  backend → client traffic (``session/update``, ``request_permission``,
  ``fs/*``, ``terminal/*``) onto the same proxy object so it can forward
  to the connected client.

Two phases drive the lifecycle:

- **Pre-bind**: ``initialize`` and ``session/new`` answer locally,
  advertising the aggregated ``agent:model`` list as a
  ``configOptions[category=model]`` selector.  No backend process exists
  yet.
- **Bound**: on the first model-picking client request —
  ``session/set_config_option(category=model)``, or lazily on the first
  backend-needing method like ``session/prompt`` — the proxy spawns the
  in-container wrapper through `acp.spawn_agent_process`, replays
  ``initialize`` + ``session/new`` + ``session/set_config_option``
  against it, and from then on forwards typed calls in both directions.
  Backend responses and notifications carrying model ids are re-namespaced
  on the way out so the client always sees ``agent:model`` ids.

ACP 1.16 (SDK 0.11) retired the dedicated model channel —
``session/set_model``, ``SessionModelState``, ``ModelInfo`` are all gone —
and model selection now rides the generic config-option mechanism that
older Zed already used.  That collapsed two code paths into one: the
proxy speaks config options to the client *and* to the backend.

SDK 1.x keeps the protocol's unstable methods in the same ``Agent`` and
``Client`` classes as the stable ones, and refuses them at dispatch unless a
connection is built with ``use_unstable_protocol``.  The proxy implements
every member, so it satisfies both protocols under the type checker, and it
builds its connections without that flag: an unstable method answers
``method_not_found`` to its caller, whatever its forwarder here would do.

V1 takes shortcuts where the design is still settling: one session per
connection (Zed reconnects on every chat — fix on the roadmap), one
bound agent per session (no cross-agent switches without reconnect),
no push notifications when the authed-agent set changes mid-connection.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import AsyncExitStack
from typing import TYPE_CHECKING, Any

from acp import PROTOCOL_VERSION, RequestError, spawn_agent_process
from acp.agent.connection import AgentSideConnection
from acp.client.connection import ClientSideConnection
from acp.schema import (
    AcpMcpServer,
    AgentMessageChunk,
    AgentPlanContentUpdate,
    AgentPlanRemovedUpdate,
    AgentPlanUpdate,
    AgentThoughtChunk,
    ArchiveSessionResponse,
    AuthAccount,
    AuthenticateResponse,
    AuthStatusResponse,
    AvailableCommandsUpdate,
    ClientCapabilities,
    ConfigOptionUpdate,
    CreateElicitationResponse,
    CreateTerminalResponse,
    CurrentModeUpdate,
    DeleteSessionResponse,
    DisableProviderResponse,
    ElicitationMode,
    ElicitationSessionScope,
    EnvVariable,
    ForkSessionResponse,
    HttpMcpServer,
    Implementation,
    InitializeResponse,
    InitialSessionConfigOption1,
    InitialSessionConfigOption2,
    KillTerminalResponse,
    ListProvidersResponse,
    ListSessionsResponse,
    LoadSessionResponse,
    LogoutResponse,
    McpServerStdio,
    MessageMcpResponse,
    NewSessionResponse,
    PermissionOption,
    PromptResponse,
    ReadTextFileResponse,
    ReleaseTerminalResponse,
    RequestPermissionResponse,
    ResumeSessionResponse,
    SessionInfoUpdate,
    SessionOptionsResponse,
    SessionStatusResponse,
    SessionUpdateCompactionSummaryChunk,
    SessionUpdateCompactionUpdate,
    SessionUpdateCursorUpdate,
    SessionUpdateNotice,
    SessionUpdatePromptSuggestionsUpdate,
    SessionUpdateSessionMessage,
    SessionUpdateSessionMessageChunk,
    SessionUpdateSubagentUpdate,
    SetProviderResponse,
    SetSessionConfigOptionResponse,
    SetSessionModeResponse,
    SetSessionTitleResponse,
    SseMcpServer,
    SystemPrompt,
    TerminalOutputResponse,
    ToolCallProgress,
    ToolCallStart,
    ToolCallUpdate,
    UnarchiveSessionResponse,
    UsageUpdate,
    UserMessageChunk,
    WaitForTerminalExitResponse,
    WriteTextFileResponse,
)

from .model_options import (
    MODEL_OPTION_CATEGORY,
    build_aggregated_session_new,
    build_model_option,
    find_model_option,
    namespace_model_options_in_place,
    split_namespaced,
)

if TYPE_CHECKING:
    # SDK 1.2 types, for annotations only: the proxy still runs on 1.1.
    from acp.schema import QuotaPool, QuotaStatusResponse, SessionUpdateTokenUsage

    from .roster import ACPRoster

_logger = logging.getLogger(__name__)

CLIENT_SESSION_ID = "proxy-1"
"""Synthetic session id the proxy advertises to the connected client.

Backend session ids never reach the client — every backend-originated
frame has its ``sessionId`` rewritten to this constant on the way out.
"""

CONTAINER_WORKSPACE = "/workspace"
"""Path the backend ``session/new`` runs in.

ACP clients send their host filesystem path in ``new_session.cwd``
(Zed: ``/var/home/user/prog/X``) which doesn't exist inside the
container.  ``claude-agent-acp`` chdirs into ``cwd`` before exec; an
ENOENT there surfaces as the famously misleading "Claude Code native
binary not found …".  Pinning to the container's workspace mount is a
stopgap until the host↔sandbox path strategy lands.
"""

PROXY_AGENT_NAME = "terok-acp"
PROXY_AGENT_TITLE = "Terok ACP host-proxy"
PROXY_AGENT_VERSION = "1"

type SessionUpdatePayload = (
    UserMessageChunk
    | AgentMessageChunk
    | AgentThoughtChunk
    | ToolCallStart
    | ToolCallProgress
    | AgentPlanUpdate
    | AgentPlanContentUpdate
    | AgentPlanRemovedUpdate
    | AvailableCommandsUpdate
    | CurrentModeUpdate
    | ConfigOptionUpdate
    | SessionInfoUpdate
    | UsageUpdate
    | SessionUpdateNotice
    | SessionUpdateCompactionUpdate
    | SessionUpdateCompactionSummaryChunk
    | SessionUpdatePromptSuggestionsUpdate
    | SessionUpdateCursorUpdate
    | SessionUpdateTokenUsage
    | SessionUpdateSubagentUpdate
    | SessionUpdateSessionMessage
    | SessionUpdateSessionMessageChunk
)

McpServerConfig = HttpMcpServer | SseMcpServer | AcpMcpServer | McpServerStdio
"""Every MCP server shape ``session/new`` and friends accept.

Spelled once because the proxy forwards the client's ``mcpServers`` list
verbatim through four session-opening methods, and the union must stay
identical to the SDK's — ``list`` is invariant, so a member missing here
(``AcpMcpServer`` was, before ACP 1.16 added it) makes every forward a
type error rather than silently dropping a server.
"""

InitialConfigOption = InitialSessionConfigOption1 | InitialSessionConfigOption2
"""An initial config-option value a session-opening request may carry.

Spelled once for the same reason as ``McpServerConfig``: four methods take
the list, and it must stay identical to the SDK's.
"""


class ACPProxy:
    """One client connection's worth of proxy state.

    Constructed by [`attach`][terok_executor.acp.roster.ACPRoster.attach];
    lives for the duration of a single client connection.  Not reusable
    — discard after [`run`][terok_executor.acp.proxy.ACPProxy.run] returns.
    """

    def __init__(self, *, roster: ACPRoster) -> None:
        self._roster = roster
        self._client: AgentSideConnection | None = None
        self._backend: ClientSideConnection | None = None
        self._backend_stack = AsyncExitStack()
        self._bind_lock = asyncio.Lock()
        self._bound_agent: str | None = None
        self._backend_session_id: str | None = None
        self._client_mcp_servers: list[McpServerConfig] | None = None
        self._client_additional_directories: list[str] | None = None
        self._client_capabilities: ClientCapabilities | None = None
        self._aggregated_models: list[str] = []
        # Id of the *backend's* own model selector, learned from its
        # ``session/new`` reply at bind time.  ACP 1.16 removed the
        # dedicated ``session/set_model`` call, so re-picks now go through
        # ``session/set_config_option`` and need the backend's option id —
        # which is its to choose, not ours to assume.  ``None`` means the
        # backend offers no model choice; a pick is then a no-op rather
        # than an error.
        self._backend_model_config_id: str | None = None
        # Namespaced ``agent:model`` advertised as ``currentModelId`` in
        # ``session/new``.  Lazy-bind target for clients that go straight
        # from ``session/new`` to ``session/prompt`` without an explicit
        # model selection — they trust that value and we follow through.
        self._default_namespaced: str | None = None
        self._session_announced = False

    async def run(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """Run the typed proxy loop until the client disconnects.

        Hands the client side to
        `acp.agent.connection.AgentSideConnection`
        which dispatches typed methods on this object.  Always tears the
        bound backend down on exit, even on cancellation.
        """
        self._client = AgentSideConnection(self, writer, reader, listening=False)
        try:
            await self._client.listen()
        finally:
            await self._teardown_backend()

    def on_connect(self, _conn: Any) -> None:
        """Required by the `acp.Agent` / `acp.Client` protocols."""

    # ── Agent protocol (connected client → proxy) ─────────────────────

    async def initialize(  # NOSONAR(S7503) - the acp.Agent protocol is async
        self,
        protocol_version: int,
        client_capabilities: ClientCapabilities | None = None,
        client_info: Implementation | None = None,
        **_kw: Any,
    ) -> InitializeResponse:
        """Answer ``initialize`` locally and capture the client's caps.

        ``client_capabilities`` is replayed on the backend's
        ``initialize`` during bind — whatever the client said it can do,
        the backend believes, except what the proxy cannot carry
        (``_carried_capabilities``).  ``client_info`` is accepted to satisfy
        the protocol but discarded (the proxy doesn't relay it).
        """
        del protocol_version, client_info
        self._client_capabilities = client_capabilities or ClientCapabilities()
        return InitializeResponse(
            protocol_version=PROTOCOL_VERSION,
            agent_info=Implementation(
                name=PROXY_AGENT_NAME, title=PROXY_AGENT_TITLE, version=PROXY_AGENT_VERSION
            ),
        )

    async def new_session(
        self,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: list[McpServerConfig] | None = None,
        system_prompt: SystemPrompt | None = None,
        config_options: list[InitialConfigOption] | None = None,
        **_kw: Any,
    ) -> NewSessionResponse:
        """Answer ``session/new`` with the aggregated model list.

        Synthesises [`CLIENT_SESSION_ID`][terok_executor.acp.proxy.CLIENT_SESSION_ID]
        so the client can proceed to model selection before any backend
        exists.  The real backend session id is captured on bind and
        translated on every forwarded frame.

        ``system_prompt`` and ``config_options`` are accepted to satisfy the
        protocol and discarded: a client may send either only to an agent
        that advertises the matching session capability, and the proxy
        advertises neither.
        """
        del cwd, system_prompt, config_options
        if self._session_announced:
            raise RequestError.invalid_request(
                {"details": "proxy supports one session per connection (v1)"}
            )
        self._session_announced = True
        self._client_mcp_servers = mcp_servers
        self._client_additional_directories = additional_directories
        self._aggregated_models = await self._roster.list_available_agents()
        self._default_namespaced = self._aggregated_models[0] if self._aggregated_models else None
        return build_aggregated_session_new(CLIENT_SESSION_ID, self._aggregated_models)

    async def set_config_option(
        self, config_id: str, session_id: str, value: str | bool, **_kw: Any
    ) -> SetSessionConfigOptionResponse | None:
        """Bind on ``category=model``; otherwise forward to the bound backend.

        This is now the *only* way a client picks a model: ACP 1.16
        retired the dedicated ``session/set_model`` request, folding model
        selection into the generic config-option channel that older Zed
        already used.  Non-model options pass through to the bound
        backend; a non-model option pre-bind is rejected.
        """
        self._require_client_session(session_id)
        if config_id == MODEL_OPTION_CATEGORY and isinstance(value, str):
            await self._select_model(value)
            opt = build_model_option(self._aggregated_models, current=value)
            return SetSessionConfigOptionResponse(config_options=[opt])
        backend, backend_session = self._require_bound()
        resp = await backend.set_config_option(
            config_id=config_id, session_id=backend_session, value=value
        )
        if resp is not None and self._bound_agent is not None:
            namespace_model_options_in_place(resp.config_options, self._bound_agent)
        return resp

    async def prompt(
        self,
        session_id: str,
        prompt: list,
        **_kw: Any,
    ) -> PromptResponse:
        """Lazy-bind to the default model if needed, then forward.

        ACP 1.16 dropped ``message_id`` from ``PromptRequest`` — message
        ids now ride on the streamed content chunks instead — so there is
        nothing left to relay but the prompt itself.
        """
        self._require_client_session(session_id)
        await self._ensure_bound_for_default()
        backend, backend_session = self._require_bound()
        return await backend.prompt(prompt=prompt, session_id=backend_session)

    async def cancel(self, session_id: str, **_kw: Any) -> None:
        """Fire-and-forget cancel to the backend (no-op if not bound)."""
        del session_id
        if self._backend is not None and self._backend_session_id is not None:
            await self._backend.cancel(session_id=self._backend_session_id)

    async def authenticate(self, method_id: str, **_kw: Any) -> AuthenticateResponse | None:
        """Forward to bound backend; pre-bind authenticate is rejected."""
        backend, _ = self._require_bound()
        return await backend.authenticate(method_id=method_id)

    async def set_session_mode(
        self, session_id: str, mode_id: str, **_kw: Any
    ) -> SetSessionModeResponse | None:
        """Forward to bound backend."""
        self._require_client_session(session_id)
        backend, backend_session = self._require_bound()
        return await backend.set_session_mode(mode_id=mode_id, session_id=backend_session)

    async def load_session(
        self,
        cwd: str,
        session_id: str,
        mcp_servers: list[McpServerConfig] | None = None,
        additional_directories: list[str] | None = None,
        system_prompt: SystemPrompt | None = None,
        config_options: list[InitialConfigOption] | None = None,
        **_kw: Any,
    ) -> LoadSessionResponse | None:
        """Forward to bound backend (v1 advertises no session-load capability)."""
        self._require_client_session(session_id)
        backend, backend_session = self._require_bound()
        return await backend.load_session(
            cwd=cwd,
            session_id=backend_session,
            additional_directories=additional_directories,
            mcp_servers=mcp_servers,
            system_prompt=system_prompt,
            config_options=config_options,
        )

    async def list_sessions(
        self,
        cwd: str | None = None,
        cursor: str | None = None,
        archived: str | None = None,
        **_kw: Any,
    ) -> ListSessionsResponse:
        """Forward to bound backend.

        ``ListSessionsRequest`` lost ``additionalDirectories`` in ACP
        1.16 — listing is scoped by ``cwd`` alone now.
        """
        backend, _ = self._require_bound()
        return await backend.list_sessions(cursor=cursor, cwd=cwd, archived=archived)

    async def fork_session(
        self,
        session_id: str,
        cwd: str,
        cursor_id: str | None = None,
        additional_directories: list[str] | None = None,
        mcp_servers: list[McpServerConfig] | None = None,
        system_prompt: SystemPrompt | None = None,
        config_options: list[InitialConfigOption] | None = None,
        **_kw: Any,
    ) -> ForkSessionResponse:
        """Forward to bound backend."""
        self._require_client_session(session_id)
        backend, backend_session = self._require_bound()
        return await backend.fork_session(
            cwd=cwd,
            session_id=backend_session,
            cursor_id=cursor_id,
            additional_directories=additional_directories,
            mcp_servers=mcp_servers,
            system_prompt=system_prompt,
            config_options=config_options,
        )

    async def resume_session(
        self,
        session_id: str,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: list[McpServerConfig] | None = None,
        system_prompt: SystemPrompt | None = None,
        config_options: list[InitialConfigOption] | None = None,
        **_kw: Any,
    ) -> ResumeSessionResponse:
        """Forward to bound backend."""
        self._require_client_session(session_id)
        backend, backend_session = self._require_bound()
        return await backend.resume_session(
            cwd=cwd,
            session_id=backend_session,
            additional_directories=additional_directories,
            mcp_servers=mcp_servers,
            system_prompt=system_prompt,
            config_options=config_options,
        )

    async def close_session(self, session_id: str, **_kw: Any) -> Any:
        """Forward to bound backend and tear down the wrapper.

        v1 keeps one backend per connection; after a successful close the
        wrapper has nothing more to do, so reap it eagerly instead of
        leaving it around to be killed by ``_teardown_backend`` on
        disconnect.  Returns ``None`` when no backend was ever bound.
        """
        self._require_client_session(session_id)
        if self._backend is None or self._backend_session_id is None:
            return None
        try:
            return await self._backend.close_session(session_id=self._backend_session_id)
        finally:
            await self._teardown_backend()

    async def delete_session(self, session_id: str, **_kw: Any) -> DeleteSessionResponse:
        """Forward to bound backend."""
        self._require_client_session(session_id)
        backend, backend_session = self._require_bound()
        return await backend.delete_session(session_id=backend_session)

    async def archive_session(self, session_id: str, **_kw: Any) -> ArchiveSessionResponse:
        """Forward to bound backend."""
        self._require_client_session(session_id)
        backend, backend_session = self._require_bound()
        return await backend.archive_session(session_id=backend_session)

    async def unarchive_session(self, session_id: str, **_kw: Any) -> UnarchiveSessionResponse:
        """Forward to bound backend."""
        self._require_client_session(session_id)
        backend, backend_session = self._require_bound()
        return await backend.unarchive_session(session_id=backend_session)

    async def session_status(self, session_id: str, **_kw: Any) -> SessionStatusResponse:
        """Forward to bound backend."""
        self._require_client_session(session_id)
        backend, backend_session = self._require_bound()
        return await backend.session_status(session_id=backend_session)

    async def set_session_title(
        self, session_id: str, title: str, **_kw: Any
    ) -> SetSessionTitleResponse:
        """Forward to bound backend."""
        self._require_client_session(session_id)
        backend, backend_session = self._require_bound()
        return await backend.set_session_title(session_id=backend_session, title=title)

    async def session_options(
        self,
        cwd: str,
        additional_directories: list[str] | None = None,
        session_id: str | None = None,
        **_kw: Any,
    ) -> SessionOptionsResponse:
        """Forward to bound backend; a session id is optional, and translated when given."""
        if session_id is not None:
            self._require_client_session(session_id)
        backend, backend_session = self._require_bound()
        return await backend.session_options(
            cwd=cwd,
            additional_directories=additional_directories,
            session_id=None if session_id is None else backend_session,
        )

    async def auth_status(self, **_kw: Any) -> AuthStatusResponse:
        """Forward to bound backend."""
        backend, _ = self._require_bound()
        return await backend.auth_status()

    async def quota_status(self, **_kw: Any) -> QuotaStatusResponse:
        """Forward to bound backend."""
        backend, _ = self._require_bound()
        return await backend.quota_status()

    async def logout(self, **_kw: Any) -> LogoutResponse:
        """Forward to bound backend."""
        backend, _ = self._require_bound()
        return await backend.logout()

    async def list_providers(self, **_kw: Any) -> ListProvidersResponse:
        """Forward to bound backend."""
        backend, _ = self._require_bound()
        return await backend.list_providers()

    async def set_provider(
        self,
        provider_id: str,
        api_type: str,
        base_url: str,
        headers: dict[str, str] | None = None,
        **_kw: Any,
    ) -> SetProviderResponse:
        """Forward to bound backend."""
        backend, _ = self._require_bound()
        return await backend.set_provider(
            provider_id=provider_id, api_type=api_type, base_url=base_url, headers=headers
        )

    async def disable_provider(self, provider_id: str, **_kw: Any) -> DisableProviderResponse:
        """Forward to bound backend."""
        backend, _ = self._require_bound()
        return await backend.disable_provider(provider_id=provider_id)

    async def notify_mcp(
        self,
        server_id: str,
        request_id: str,
        method: str,
        params: dict[str, Any] | None = None,
        **_kw: Any,
    ) -> None:
        """Forward an MCP-over-ACP notification to the bound backend (silent if not bound)."""
        if self._backend is not None:
            await self._backend.notify_mcp(
                server_id=server_id, request_id=request_id, method=method, params=params
            )

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """Forward extension methods to the bound backend."""
        backend, _ = self._require_bound()
        return await backend.ext_method(method, params)

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        """Forward extension notifications to the bound backend (silent if not bound)."""
        if self._backend is not None:
            await self._backend.ext_notification(method, params)

    # ── Client protocol (backend → proxy → connected client) ──────────

    async def session_update(
        self,
        session_id: str,
        update: SessionUpdatePayload,
        **_kw: Any,
    ) -> None:
        """Rewrite session id and any model ids, then forward to the client."""
        del session_id
        if isinstance(update, ConfigOptionUpdate) and self._bound_agent is not None:
            namespace_model_options_in_place(update.config_options, self._bound_agent)
        await self._require_client().session_update(session_id=CLIENT_SESSION_ID, update=update)

    async def request_permission(
        self,
        session_id: str,
        tool_call: ToolCallUpdate,
        options: list[PermissionOption],
        **_kw: Any,
    ) -> RequestPermissionResponse:
        """Forward permission request to the connected client."""
        del session_id
        return await self._require_client().request_permission(
            options=options, session_id=CLIENT_SESSION_ID, tool_call=tool_call
        )

    async def read_text_file(
        self,
        session_id: str,
        path: str,
        line: int | None = None,
        limit: int | None = None,
        **_kw: Any,
    ) -> ReadTextFileResponse:
        """Forward fs read to the connected client."""
        del session_id
        return await self._require_client().read_text_file(
            path=path, session_id=CLIENT_SESSION_ID, limit=limit, line=line
        )

    async def write_text_file(
        self, session_id: str, path: str, content: str, **_kw: Any
    ) -> WriteTextFileResponse | None:
        """Forward fs write to the connected client."""
        del session_id
        return await self._require_client().write_text_file(
            content=content, path=path, session_id=CLIENT_SESSION_ID
        )

    async def create_terminal(
        self,
        session_id: str,
        command: str,
        args: list[str] | None = None,
        env: list[EnvVariable] | None = None,
        cwd: str | None = None,
        output_byte_limit: int | None = None,
        **_kw: Any,
    ) -> CreateTerminalResponse:
        """Forward terminal create to the connected client."""
        del session_id
        return await self._require_client().create_terminal(
            command=command,
            session_id=CLIENT_SESSION_ID,
            args=args,
            cwd=cwd,
            env=env,
            output_byte_limit=output_byte_limit,
        )

    async def terminal_output(
        self, session_id: str, terminal_id: str, **_kw: Any
    ) -> TerminalOutputResponse:
        """Forward terminal output read to the connected client."""
        del session_id
        return await self._require_client().terminal_output(
            session_id=CLIENT_SESSION_ID, terminal_id=terminal_id
        )

    async def release_terminal(
        self, session_id: str, terminal_id: str, **_kw: Any
    ) -> ReleaseTerminalResponse | None:
        """Forward terminal release to the connected client."""
        del session_id
        return await self._require_client().release_terminal(
            session_id=CLIENT_SESSION_ID, terminal_id=terminal_id
        )

    async def wait_for_terminal_exit(
        self, session_id: str, terminal_id: str, **_kw: Any
    ) -> WaitForTerminalExitResponse:
        """Forward wait-for-exit to the connected client."""
        del session_id
        return await self._require_client().wait_for_terminal_exit(
            session_id=CLIENT_SESSION_ID, terminal_id=terminal_id
        )

    async def kill_terminal(
        self, session_id: str, terminal_id: str, **_kw: Any
    ) -> KillTerminalResponse | None:
        """Forward kill to the connected client."""
        del session_id
        return await self._require_client().kill_terminal(
            session_id=CLIENT_SESSION_ID, terminal_id=terminal_id
        )

    async def create_elicitation(
        self, message: str, mode: ElicitationMode, **_kw: Any
    ) -> CreateElicitationResponse:
        """Forward an elicitation request to the connected client.

        The backend addresses the elicitation to *its* session; the client
        only knows [`CLIENT_SESSION_ID`][terok_executor.acp.proxy.CLIENT_SESSION_ID],
        so session-scoped modes get the same id rewrite every other
        backend → client frame gets.  Request-scoped modes carry no
        session and pass through untouched.
        """
        if isinstance(mode, ElicitationSessionScope):
            mode = mode.model_copy(update={"session_id": CLIENT_SESSION_ID})
        return await self._require_client().create_elicitation(message=message, mode=mode)

    async def complete_elicitation(self, elicitation_id: str, **_kw: Any) -> None:
        """Forward the completion of an out-of-band elicitation to the client."""
        await self._require_client().complete_elicitation(elicitation_id=elicitation_id)

    async def mcp_message(
        self,
        server_id: str,
        request_id: str,
        method: str,
        params: dict[str, Any] | None = None,
        session_id: str | None = None,
        tool_call_id: str | None = None,
        **_kw: Any,
    ) -> MessageMcpResponse:
        """Forward an MCP-over-ACP request to the connected client.

        The backend names *its* session when it names one, so the id gets the
        rewrite every other backend → client frame gets.
        """
        return await self._require_client().mcp_message(
            server_id=server_id,
            request_id=request_id,
            method=method,
            params=params,
            session_id=None if session_id is None else CLIENT_SESSION_ID,
            tool_call_id=tool_call_id,
        )

    async def auth_status_update(
        self, state: str, accounts: list[AuthAccount] | None = None, **_kw: Any
    ) -> None:
        """Forward a change of the backend's sign-in state to the connected client."""
        await self._require_client().auth_status_update(state=state, accounts=accounts)

    async def quota_status_update(self, pools: list[QuotaPool], **_kw: Any) -> None:
        """Forward a change of the backend's quota to the connected client."""
        await self._require_client().quota_status_update(pools=pools)

    # ── Bind ──────────────────────────────────────────────────────────

    async def _select_model(self, namespaced: str) -> None:
        """Drive the bind/re-pick decision for a namespaced ``agent:model`` id.

        - First call binds the backend.
        - Subsequent calls against the same agent forward to it.
        - Cross-agent switches are rejected at the protocol level — v1
          doesn't carry the multi-backend session bookkeeping that would
          allow them.
        """
        agent_id, model_id = split_namespaced(namespaced)
        if not agent_id or not model_id:
            raise RequestError.invalid_params(
                {"details": f"model id must be 'agent:model', got {namespaced!r}"}
            )
        async with self._bind_lock:
            if self._bound_agent is None:
                await self._bind(agent_id, model_id)
                return
            if agent_id != self._bound_agent:
                raise RequestError.invalid_params(
                    {
                        "details": (
                            f"session is already bound to agent {self._bound_agent!r}; "
                            f"v1 does not support cross-agent switches"
                        )
                    }
                )
        await self._set_backend_model(model_id)

    async def _set_backend_model(self, model_id: str) -> None:
        """Tell the bound backend to switch to *model_id*.

        ACP 1.16 removed ``session/set_model``; a model is now just one
        more config option, addressed by the id the backend gave its own
        selector.  A backend that advertises no model selector has nothing
        to switch — one model, always in use — so the pick is a no-op
        rather than an error.
        """
        if self._backend_model_config_id is None:
            return
        backend, backend_session = self._require_bound()
        await backend.set_config_option(
            config_id=self._backend_model_config_id,
            session_id=backend_session,
            value=model_id,
        )

    async def _ensure_bound_for_default(self) -> None:
        """Bind to the advertised default model if no backend is bound yet."""
        async with self._bind_lock:
            if self._backend is not None:
                return
            if self._default_namespaced is None:
                raise RequestError.invalid_request(
                    {
                        "details": "no agent available — none of the configured wrappers probed successfully"
                    }
                )
            agent_id, model_id = split_namespaced(self._default_namespaced)
            await self._bind(agent_id, model_id)

    async def _bind(self, agent_id: str, model_id: str) -> None:
        """Spawn the backend wrapper and replay the handshake.

        Callers hold [`_bind_lock`][terok_executor.acp.proxy.ACPProxy._bind_lock]
        — concurrent bind attempts from a racing ``prompt`` and
        ``set_config_option`` collapse to one.

        The backend's ``session/new`` reply is where we learn the id of its
        model selector: the proxy namespaces model ids for the client, but
        the option they live in belongs to the backend and is only named in
        that reply.
        """
        try:
            command, *args = self._roster.wrapper_argv(agent_id)
            backend, _proc = await self._backend_stack.enter_async_context(
                spawn_agent_process(self, command, *args)
            )
            self._backend = backend
            await backend.initialize(
                protocol_version=PROTOCOL_VERSION,
                client_capabilities=self._carried_capabilities(),
            )
            new_resp = await backend.new_session(
                cwd=CONTAINER_WORKSPACE,
                mcp_servers=self._client_mcp_servers or [],
                additional_directories=self._client_additional_directories,
            )
            self._backend_session_id = new_resp.session_id
            model_option = find_model_option(new_resp.config_options)
            self._backend_model_config_id = None if model_option is None else model_option.id
            await self._set_backend_model(model_id)
        except Exception as exc:
            await self._teardown_backend()
            raise AgentBindError(f"bind {agent_id!r}: {exc}") from exc
        self._bound_agent = agent_id
        _logger.debug("ACP proxy: bound agent=%r model=%r", agent_id, model_id)

    def _carried_capabilities(self) -> ClientCapabilities:
        """What the backend is told the client can do: the client's word, less subagent sessions.

        A backend that hears ``subagents`` exposes each subagent as a child
        session with an id of its own.  The proxy holds one session and
        rewrites every backend session id to it
        ([`CLIENT_SESSION_ID`][terok_executor.acp.proxy.CLIENT_SESSION_ID]),
        so the client would get a child's output as the parent's.
        """
        capabilities = self._client_capabilities or ClientCapabilities()
        return capabilities.model_copy(update={"subagents": None})

    async def _teardown_backend(self) -> None:
        """Close the backend exit stack and reset state for a possible rebind."""
        try:
            await self._backend_stack.aclose()
        except Exception:  # noqa: BLE001
            _logger.debug("ACP proxy: backend teardown error", exc_info=True)
        self._backend_stack = AsyncExitStack()
        self._backend = None
        self._backend_session_id = None
        self._backend_model_config_id = None
        # Keep _bound_agent set if we've already declared one — clearing
        # it would let a misbehaving client switch agents mid-session
        # past the v1 guard.  On clean disconnect the proxy is discarded
        # so the state doesn't outlive the connection.

    def _require_bound(self) -> tuple[ClientSideConnection, str]:
        """Return ``(backend, backend_session_id)`` or raise ``invalid_request``.

        Single helper for the forward-only handlers: callers get a
        statically-narrowed ``ClientSideConnection`` plus the session id
        the backend gave us at bind time, so mypy never has to second-
        guess the optional fields.
        """
        if self._backend is None or self._backend_session_id is None:
            raise RequestError.invalid_request({"details": "no agent bound — pick a model first"})
        return self._backend, self._backend_session_id

    def _require_client(self) -> AgentSideConnection:
        """Return the connected-client wrapper or raise (unreachable in practice).

        [`run`][terok_executor.acp.proxy.ACPProxy.run] sets ``self._client``
        before `acp.agent.connection.AgentSideConnection.listen`
        starts dispatching frames, so Client-side forwarders only run after
        ``_client`` is set — but mypy doesn't know that.  The runtime check
        costs a comparison; the alternative is one ``assert`` per forwarder.
        """
        if self._client is None:
            raise RuntimeError("proxy used before run() — client side not wired")
        return self._client

    def _require_client_session(self, session_id: str) -> None:
        """Reject session-scoped calls that target an unknown session id.

        The proxy advertises exactly one session per connection
        (`CLIENT_SESSION_ID`) and only after ``session/new`` has been
        called.  Anything else is either a client bug (stale id) or a
        protocol-violating request that would otherwise mutate backend
        state from an invalid client view.
        """
        if not self._session_announced or session_id != CLIENT_SESSION_ID:
            raise RequestError.invalid_request({"details": f"unknown session id: {session_id!r}"})


class AgentBindError(RuntimeError):
    """Surface error raised when the proxy fails to bind a backend agent.

    Always converted to a JSON-RPC error response on the wire — never
    bubbles to the caller of [`run`][terok_executor.acp.proxy.ACPProxy.run].
    """
