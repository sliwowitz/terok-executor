# SPDX-FileCopyrightText: 2027 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Adapt declared ACP path fields without rewriting conversational content.

Session IDs, model choices, cancellation, protocol negotiation, opaque metadata,
and unknown extensions pass through. Host execution capabilities are explicitly
disabled: translating a terminal's cwd would not sandbox its executable.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from .paths import AcpPathMap

_SESSION_ROOT_METHODS = {"session/new", "session/load", "session/resume", "session/list"}


class AcpFrameAdapter:
    """Keep a single direct connection's path mapping and list-request context."""

    def __init__(self, paths: AcpPathMap) -> None:
        """Bind the connection to verified launch-time workspace mappings."""
        self.paths = paths
        self._list_requests: set[str | int] = set()

    def from_client(self, frame: dict[str, Any]) -> dict[str, Any]:
        """Translate session roots and disable host filesystem/terminal callbacks."""
        frame = deepcopy(frame)
        method = frame.get("method")
        params = frame.get("params", {})
        if not isinstance(params, dict):
            return frame  # The adapter, not this namespace bridge, validates ACP.
        if method == "initialize":
            capabilities = params.setdefault("clientCapabilities", {})
            if isinstance(capabilities, dict):
                capabilities["fs"] = {"readTextFile": False, "writeTextFile": False}
                capabilities["terminal"] = False
        if method in _SESSION_ROOT_METHODS:
            if isinstance(params.get("cwd"), str):
                params["cwd"] = self.paths.to_guest(params["cwd"])
            if isinstance(params.get("additionalDirectories"), list):
                params["additionalDirectories"] = [
                    self.paths.to_guest(path) for path in params["additionalDirectories"]
                ]
        if method == "session/list" and "id" in frame:
            self._list_requests.add(frame["id"])
        return frame

    def from_agent(self, frame: dict[str, Any]) -> dict[str, Any]:
        """Translate structured locations while leaving opaque text and IDs alone."""
        frame = deepcopy(frame)
        if frame.get("id") in self._list_requests and "method" not in frame:
            self._list_requests.discard(frame["id"])
            result = frame.get("result", {})
            if isinstance(result, dict) and isinstance(result.get("sessions"), list):
                result["sessions"] = self._sessions(result["sessions"])
        params = frame.get("params", {})
        if not isinstance(params, dict):
            return frame
        if frame.get("method") == "session/update":
            update = params.get("update", {})
            if update.get("sessionUpdate") in {"tool_call", "tool_call_update"}:
                self._tool_call(update)
        elif frame.get("method") == "session/request_permission":
            self._tool_call(params.get("toolCall", {}))
        return frame

    def _sessions(self, sessions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Hide list entries whose required cwd has no editor-side counterpart."""
        visible = []
        for session in sessions:
            mapped = self.paths.to_host(session["cwd"])
            if mapped is not None:
                session["cwd"] = mapped
                if isinstance(session.get("additionalDirectories"), list):
                    session["additionalDirectories"] = [
                        mapped
                        for path in session["additionalDirectories"]
                        if (mapped := self.paths.to_host(path)) is not None
                    ]
                visible.append(session)
        return visible

    def _tool_call(self, call: dict[str, Any]) -> None:
        """Map locations/diffs; present unmapped diffs as explicit guest-only text."""
        if isinstance(call.get("locations"), list):
            call["locations"] = [
                {**location, "path": mapped}
                for location in call["locations"]
                if (mapped := self.paths.to_host(location["path"])) is not None
            ]
        for index, content in enumerate(call.get("content") or []):
            if content.get("type") != "diff":
                continue
            mapped = self.paths.to_host(content["path"])
            if mapped is not None:
                content["path"] = mapped
            else:
                call["content"][index] = {
                    "type": "content",
                    "content": {
                        "type": "text",
                        "text": (
                            f"Guest-only diff: {content['path']}\n"
                            f"Before:\n{content.get('oldText') or ''}\n"
                            f"After:\n{content.get('newText') or ''}"
                        ),
                    },
                }
