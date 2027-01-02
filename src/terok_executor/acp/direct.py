# SPDX-FileCopyrightText: 2027 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Attach one stdio ACP client to one declared command in an existing guest.

There is no model probe, generated agent wrapper, daemon, or task lifecycle
ownership here. The runtime supplies the transport; the connection only
translates declared paths and prevents host filesystem/terminal delegation.
"""

from __future__ import annotations

import io
import json
import os
import select
from collections.abc import Buffer, Iterator
from pathlib import PurePosixPath
from queue import Queue
from threading import Lock, Thread
from typing import TYPE_CHECKING, Any, BinaryIO, cast

from .frames import AcpFrameAdapter

if TYPE_CHECKING:
    from ..integrations.sandbox import Sandbox
    from .endpoint import AcpEndpoint
    from .paths import AcpPathMap

_SUPPORTED_PROTOCOL_VERSION = 1
_MAX_FRAME_BYTES = 16 * 1024 * 1024
_CWD_COMMAND = 'cd "$1" && shift && exec "$@"'
_INPUT_POLL_SECONDS = 0.1


def connect_acp(
    sandbox: Sandbox,
    container_name: str,
    endpoint: AcpEndpoint,
    *,
    cwd: str,
    paths: AcpPathMap,
    stdin: BinaryIO,
    stdout: BinaryIO,
    stderr: BinaryIO,
) -> int:
    """Run the selected adapter with inherited guest context and isolated stdio.

    The caller owns task lookup, runtime selection, and signal handling. Only
    the exec process is owned by this connection: disconnect never stops or
    removes the existing task. ``cwd`` is the guest launch directory; session
    roots are independently translated by the frame adapter.
    """
    if endpoint.protocol_version != _SUPPORTED_PROTOCOL_VERSION:
        raise ValueError(f"Unsupported ACP protocol major: {endpoint.protocol_version}")
    if not endpoint.command:
        raise ValueError("ACP endpoint has no command")
    if not PurePosixPath(cwd).is_absolute() or ".." in PurePosixPath(cwd).parts:
        raise ValueError("ACP launch cwd must be an absolute guest path without traversal")
    if not paths.guest_only and not any(binding.expose_to_editor for binding in paths.bindings):
        raise ValueError(
            "No shared workspace for this task; use a guest-aware client (--guest-only)"
        )
    container = sandbox.runtime.container(container_name)
    if not container.running:
        raise ValueError(f"Task container is not running: {container_name}")
    bridge = _StdioBridge(stdin, stdout, stderr, AcpFrameAdapter(paths))
    bridge.start()
    try:
        status = sandbox.runtime.exec_stdio(
            container,
            ["sh", "-c", _CWD_COMMAND, "terok-acp", cwd, *endpoint.command],
            stdin=cast(BinaryIO, bridge.guest_input),
            stdout=cast(BinaryIO, bridge.guest_output),
            stderr=stderr,
            env=endpoint.env,
        )
        if bridge.error is not None:
            raise bridge.error
        return status
    finally:
        bridge.close()


class _StdioBridge:
    """Keep protocol framing separate from the runtime's byte-stream pumps."""

    def __init__(
        self, stdin: BinaryIO, stdout: BinaryIO, stderr: BinaryIO, adapter: AcpFrameAdapter
    ) -> None:
        """Create bounded frames with independently serialized client/guest output."""
        self.stdin, self.stdout, self.stderr = stdin, stdout, stderr
        self.adapter = adapter
        self.guest_input = _QueuedInput()
        self.guest_output = _FramedOutput(self)
        self._output_lock = Lock()
        self._closed = False
        self.error: ValueError | None = None
        self._reader: Thread | None = None

    def start(self) -> None:
        """Read client messages independently so denied callbacks can be answered."""
        self._reader = Thread(target=self._read_client, daemon=True)
        self._reader.start()

    def close(self) -> None:
        """End owned input without closing the caller's streams or touching its task."""
        self._closed = True
        self.guest_input.send(b"")
        if self._reader is not None:
            self._reader.join(timeout=1)

    def agent_frame(self, raw: bytes) -> None:
        """Forward guest messages, rejecting host execution callbacks locally."""
        frame = _decode(raw)
        method = frame.get("method", "")
        if method.startswith(("fs/", "terminal/")):
            if "id" in frame:
                self.guest_input.send(_encode(_error(frame, -32601, "Host callbacks are disabled")))
            return
        self._client_frame(self.adapter.from_agent(frame))

    def _read_client(self) -> None:
        """Feed complete client frames and return path errors on their original IDs."""
        try:
            for raw in self._client_lines():
                frame = _decode(raw)
                try:
                    translated = self.adapter.from_client(frame)
                except ValueError as exc:
                    if "id" in frame:
                        self._client_frame(_error(frame, -32602, str(exc)))
                    continue
                self.guest_input.send(_encode(translated))
        except (OSError, ValueError, TypeError) as exc:
            self.error = ValueError(f"Invalid client ACP stream: {exc}")
            self.stderr.write(f"terok acp: {exc}\n".encode())
            self.stderr.flush()
        finally:
            self.guest_input.send(b"")

    def _client_lines(self) -> Iterator[bytes]:
        """Poll real stdin without leaving a blocked buffered reader at process exit."""
        try:
            fd = self.stdin.fileno()
        except (AttributeError, io.UnsupportedOperation):
            # In-memory/test streams cannot block on an editor process.
            while not self._closed and (line := self.stdin.readline(_MAX_FRAME_BYTES + 1)):
                yield line
            return
        pending = b""
        while not self._closed:
            if not select.select([fd], [], [], _INPUT_POLL_SECONDS)[0]:
                continue
            chunk = os.read(fd, 64 * 1024)
            if not chunk:
                if pending:
                    yield pending
                return
            pending += chunk
            while b"\n" in pending:
                line, pending = pending.split(b"\n", 1)
                yield line
            if len(pending) > _MAX_FRAME_BYTES:
                raise ValueError("ACP frame exceeds the connection byte limit")

    def _client_frame(self, frame: dict[str, Any]) -> None:
        """Serialize concurrent agent output and local request errors on stdout."""
        with self._output_lock:
            self.stdout.write(_encode(frame))
            self.stdout.flush()


class _QueuedInput(io.RawIOBase):
    """Guest input accepting both client traffic and local callback rejections."""

    def __init__(self) -> None:
        """Initialize a queue consumed by the runtime's existing stdin pump."""
        super().__init__()
        self._queue: Queue[bytes] = Queue()
        self._pending = b""

    def send(self, frame: bytes) -> None:
        """Enqueue one serialized frame, or an empty frame for EOF."""
        self._queue.put(frame)

    def read(self, size: int = -1) -> bytes:
        """Return available frame bytes without waiting for a full pump-sized read."""
        data = self._pending or self._queue.get()
        if size < 0:
            self._pending = b""
            return data
        result, self._pending = data[:size], data[size:]
        return result


class _FramedOutput(io.RawIOBase):
    """Reassemble newline-delimited guest JSON across arbitrary runtime chunks."""

    def __init__(self, bridge: _StdioBridge) -> None:
        """Retain only the unfinished frame between writes."""
        super().__init__()
        self.bridge = bridge
        self._pending = b""

    def write(self, data: Buffer) -> int:
        """Translate complete frames and reject oversized or invalid protocol output."""
        payload = bytes(data)
        try:
            self._pending += payload
            while b"\n" in self._pending:
                raw, self._pending = self._pending.split(b"\n", 1)
                self.bridge.agent_frame(raw)
            if len(self._pending) > _MAX_FRAME_BYTES:
                raise ValueError("ACP frame exceeds the connection byte limit")
        except (ValueError, TypeError, AttributeError, KeyError) as exc:
            self.bridge.error = ValueError(f"Invalid agent ACP stream: {exc}")
            self.bridge.close()
            raise self.bridge.error from exc
        return len(payload)


def _decode(raw: bytes) -> dict[str, Any]:
    """Accept only a bounded JSON-RPC object, not batches or arbitrary stdout."""
    if len(raw) > _MAX_FRAME_BYTES:
        raise ValueError("ACP frame exceeds the connection byte limit")
    frame = json.loads(raw)
    if not isinstance(frame, dict):
        raise ValueError("ACP frame must be a JSON object")
    return frame


def _encode(frame: dict[str, Any]) -> bytes:
    """Serialize one compact JSON-RPC frame, preserving its identifiers."""
    return (json.dumps(frame, separators=(",", ":")) + "\n").encode()


def _error(frame: dict[str, Any], code: int, message: str) -> dict[str, Any]:
    """Answer only a known request, never invent a null-ID protocol error."""
    return {"jsonrpc": "2.0", "id": frame["id"], "error": {"code": code, "message": message}}
