# SPDX-FileCopyrightText: 2027 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Direct ACP keeps tasks, model/session identity, and host execution independent."""

from __future__ import annotations

import io
import json
import os
from pathlib import PurePosixPath
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from terok_executor.acp.direct import _StdioBridge, connect_acp
from terok_executor.acp.endpoint import AcpEndpoint
from terok_executor.acp.frames import AcpFrameAdapter
from terok_executor.acp.kit import KIT_LABEL, acp_from_labels
from terok_executor.acp.paths import AcpPathBinding, AcpPathMap

GUEST_ROOT = PurePosixPath("/workspace")
GUEST_PRIVATE = "/home/agent/private"


@pytest.fixture
def paths(tmp_path):
    """One visible workspace and a private nested cache mount."""
    return AcpPathMap(
        (
            AcpPathBinding(tmp_path / "checkout", GUEST_ROOT, True),
            AcpPathBinding(tmp_path / "cache", GUEST_ROOT / "build"),
        )
    )


def test_mapping_preserves_subdirectories_and_mount_shadowing(paths, tmp_path):
    """Host/guest roots differ; component boundaries and deepest mounts win."""
    assert paths.to_guest(str(tmp_path / "checkout/src")) == str(GUEST_ROOT / "src")
    assert paths.to_host(str(GUEST_ROOT / "src/a.py")) == str(tmp_path / "checkout/src/a.py")
    assert paths.to_host(str(GUEST_ROOT / "build/output")) is None
    assert paths.to_host(GUEST_PRIVATE) is None
    for unknown in ("checkout2", "checkout/build", "cache", "unrelated"):
        with pytest.raises(ValueError, match="shared workspace"):
            paths.to_guest(str(tmp_path / unknown))


def test_paths_refuse_traversal_and_host_symlink_escape(paths, tmp_path):
    """Lexical traversal and host symlinks never grant an unrelated tree."""
    (tmp_path / "checkout").mkdir()
    (tmp_path / "checkout/link").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ValueError):
        paths.to_guest(str(tmp_path / "checkout/link"))
    assert paths.to_host(str(GUEST_ROOT / "link")) is None
    with pytest.raises(ValueError):
        paths.to_guest(str(GUEST_ROOT / "../elsewhere"))


@pytest.mark.parametrize(
    "method", ["session/new", "session/load", "session/resume", "session/list"]
)
def test_session_roots_are_mapped_not_ids_or_opaque_content(paths, tmp_path, method):
    """Known cwd/additional roots map; IDs, MCP argv, and metadata do not."""
    frame = {
        "id": "request-1",
        "method": method,
        "params": {
            "cwd": str(tmp_path / "checkout/src"),
            "additionalDirectories": [str(tmp_path / "checkout/tests")],
            "sessionId": "unchanged-session",
            "mcpServers": [{"command": str(tmp_path / "checkout/tool")}],
            "_meta": {"cwd": str(tmp_path / "checkout/opaque")},
        },
    }
    changed = AcpFrameAdapter(paths).from_client(frame)
    assert changed["params"]["cwd"] == str(GUEST_ROOT / "src")
    assert changed["params"]["additionalDirectories"] == [str(GUEST_ROOT / "tests")]
    for key in ("sessionId", "mcpServers", "_meta"):
        assert changed["params"][key] == frame["params"][key]
    assert changed["id"] == frame["id"]


def test_negotiation_disables_host_callbacks_without_choosing_models(paths):
    """Adapter retains negotiation and arbitrary capabilities except host execution."""
    frame = {
        "method": "initialize",
        "params": {
            "protocolVersion": 1,
            "clientCapabilities": {"fs": {"readTextFile": True}, "terminal": True, "other": {}},
        },
    }
    result = AcpFrameAdapter(paths).from_client(frame)
    caps = result["params"]["clientCapabilities"]
    assert caps == {
        "fs": {"readTextFile": False, "writeTextFile": False},
        "terminal": False,
        "other": {},
    }
    assert result["params"]["protocolVersion"] == 1
    assert frame["params"]["clientCapabilities"]["terminal"] is True


@pytest.mark.parametrize("method", ["session/cancel", "session/set_model", "session/prompt"])
def test_model_cancel_and_prompt_frames_are_opaque(paths, method):
    """No agent:model namespace, cancellation ownership, or prompt substitutions."""
    frame = {
        "id": 7,
        "method": method,
        "params": {
            "sessionId": "x",
            "modelId": "native-model",
            "prompt": [{"type": "text", "text": GUEST_PRIVATE}],
        },
    }
    adapter = AcpFrameAdapter(paths)
    assert adapter.from_client(frame) == frame
    assert adapter.from_agent(frame) == frame


def test_session_list_maps_only_known_response_ids(paths, tmp_path):
    """Host-visible entries retain native session IDs; other sessions stay hidden."""
    adapter = AcpFrameAdapter(paths)
    adapter.from_client({"id": "list-id", "method": "session/list", "params": {}})
    response = {
        "id": "list-id",
        "result": {
            "sessions": [
                {"sessionId": "visible", "cwd": str(GUEST_ROOT / "src")},
                {"sessionId": "hidden", "cwd": GUEST_PRIVATE},
            ],
            "nextCursor": "opaque",
        },
    }
    result = adapter.from_agent(response)
    assert result["result"] == {
        "sessions": [{"sessionId": "visible", "cwd": str(tmp_path / "checkout/src")}],
        "nextCursor": "opaque",
    }
    assert adapter.from_agent(response) == response


def test_tool_paths_map_but_arbitrary_payload_and_guest_only_files_do_not(paths, tmp_path):
    """Only location and diff schema fields receive host-visible paths."""
    update = {
        "sessionUpdate": "tool_call",
        "rawInput": {"path": str(GUEST_ROOT / "opaque")},
        "locations": [{"path": str(GUEST_ROOT / "a.py")}, {"path": GUEST_PRIVATE}],
        "content": [
            {"type": "diff", "path": str(GUEST_ROOT / "a.py"), "newText": GUEST_PRIVATE},
            {"type": "diff", "path": GUEST_PRIVATE, "newText": "private edit"},
        ],
    }
    frame = {"method": "session/update", "params": {"sessionId": "x", "update": update}}
    result = AcpFrameAdapter(paths).from_agent(frame)["params"]["update"]
    assert result["locations"] == [{"path": str(tmp_path / "checkout/a.py")}]
    assert result["content"][0]["path"] == str(tmp_path / "checkout/a.py")
    assert result["content"][0]["newText"] == GUEST_PRIVATE
    assert result["content"][1]["type"] == "content"
    assert "Guest-only diff" in result["content"][1]["content"]["text"]
    assert result["rawInput"] == update["rawInput"]


@pytest.mark.parametrize(
    "method", ["fs/read_text_file", "fs/write_text_file", "terminal/create", "terminal/kill"]
)
def test_host_callbacks_never_reach_client_even_if_agent_ignores_capabilities(method):
    """Reject unsolicited delegation locally instead of executing on the host."""
    output = io.BytesIO()
    bridge = _StdioBridge(
        io.BytesIO(), output, io.BytesIO(), AcpFrameAdapter(AcpPathMap(guest_only=True))
    )
    bridge.agent_frame(
        json.dumps({"id": "callback", "method": method, "params": {"cwd": GUEST_PRIVATE}}).encode()
    )
    response = json.loads(bridge.guest_input.read())
    assert response["id"] == "callback"
    assert response["error"]["code"] == -32601
    assert output.getvalue() == b""


def test_unmapped_client_request_gets_error_and_valid_followup_still_flows(paths, tmp_path):
    """A path error is per-request, not a dead connection or unsolicited error."""
    messages = [
        {"id": 1, "method": "session/new", "params": {"cwd": str(tmp_path / "other")}},
        {"id": 2, "method": "session/new", "params": {"cwd": str(tmp_path / "checkout")}},
    ]
    output = io.BytesIO()
    bridge = _StdioBridge(
        io.BytesIO(b"".join(json.dumps(m).encode() + b"\n" for m in messages)),
        output,
        io.BytesIO(),
        AcpFrameAdapter(paths),
    )
    bridge._read_client()
    assert json.loads(output.getvalue())["id"] == 1
    assert json.loads(bridge.guest_input.read())["id"] == 2
    assert bridge.guest_input.read() == b""


def test_direct_transport_inherits_guest_context_and_preserves_exit_code():
    """A complete command/env overlay uses exec stdio, never daemon/model probing."""
    source = io.BytesIO(b'{"id":1,"method":"session/new","params":{"cwd":"/workspace"}}\n')
    output, errors = io.BytesIO(), io.BytesIO()
    container = SimpleNamespace(running=True)

    def execute(actual, command, *, stdin, stdout, stderr, env):
        assert actual is container
        assert command == [
            "sh",
            "-c",
            'cd "$1" && shift && exec "$@"',
            "terok-acp",
            str(GUEST_ROOT),
            "adapter",
            "--stdio",
        ]
        assert env == {"INITIAL_AGENT_MODE": "agent-full-access"}
        assert json.loads(stdin.read())["params"]["cwd"] == str(GUEST_ROOT)
        assert stdin.read() == b""
        stdout.write(b'{"id":1,"result":{"sessionId":')
        stdout.write(b'"native-id"}}\n')
        stderr.write(b"diagnostic\n")
        return 17

    runtime = SimpleNamespace(container=Mock(return_value=container), exec_stdio=execute)
    status = connect_acp(
        SimpleNamespace(runtime=runtime),
        "task",
        AcpEndpoint(("adapter", "--stdio"), {"INITIAL_AGENT_MODE": "agent-full-access"}),
        cwd=str(GUEST_ROOT),
        paths=AcpPathMap(guest_only=True),
        stdin=source,
        stdout=output,
        stderr=errors,
    )
    assert status == 17
    assert json.loads(output.getvalue())["result"]["sessionId"] == "native-id"
    assert errors.getvalue() == b"diagnostic\n"


@pytest.mark.parametrize(
    "endpoint, paths, running, message",
    [
        (
            AcpEndpoint(("adapter",), protocol_version=2),
            AcpPathMap(guest_only=True),
            True,
            "protocol",
        ),
        (AcpEndpoint(()), AcpPathMap(guest_only=True), True, "command"),
        (AcpEndpoint(("adapter",)), AcpPathMap(), True, "guest-aware"),
        (AcpEndpoint(("adapter",)), AcpPathMap(guest_only=True), False, "not running"),
    ],
)
def test_direct_preflight_refuses_unsupported_connections(endpoint, paths, running, message):
    """Sealed/independent storage requires explicit guest-aware mode."""
    runtime = Mock()
    runtime.container.return_value.running = running
    with pytest.raises(ValueError, match=message):
        connect_acp(
            SimpleNamespace(runtime=runtime),
            "task",
            endpoint,
            cwd=str(GUEST_ROOT),
            paths=paths,
            stdin=io.BytesIO(),
            stdout=io.BytesIO(),
            stderr=io.BytesIO(),
        )
    runtime.exec_stdio.assert_not_called()


def test_pipe_reader_stops_without_editor_eof():
    """An adapter exiting first must not leave a buffered stdin thread locked."""
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "rb") as source, os.fdopen(write_fd, "wb") as writer:
        bridge = _StdioBridge(
            source, io.BytesIO(), io.BytesIO(), AcpFrameAdapter(AcpPathMap(guest_only=True))
        )
        bridge.start()
        writer.write(b'{"method":"session/cancel","params":{"sessionId":"x"}}\n')
        writer.flush()
        assert json.loads(bridge.guest_input.read())["method"] == "session/cancel"
        bridge.close()
        assert not bridge._reader.is_alive()


def test_invalid_guest_output_closes_connection_without_forwarding():
    """Guest diagnostics cannot masquerade as protocol stdout."""
    output = io.BytesIO()
    bridge = _StdioBridge(
        io.BytesIO(), output, io.BytesIO(), AcpFrameAdapter(AcpPathMap(guest_only=True))
    )
    with pytest.raises(ValueError, match="Invalid agent ACP"):
        bridge.guest_output.write(b"this is not JSON\n")
    assert bridge.error is not None
    assert bridge.guest_input.read() == b""
    assert output.getvalue() == b""


@pytest.mark.parametrize(
    "command, expected",
    [
        (["adapter", "--stdio"], ("adapter", "--stdio")),
        ("exec adapter --stdio", ("sh", "-c", "exec adapter --stdio")),
    ],
)
def test_trusted_image_metadata_preserves_complete_command(command, expected):
    """The author selects shell versus exec form; discovery does not probe models."""
    labels = {
        KIT_LABEL: json.dumps(
            {"acp": {"agent": {"command": command, "env": {"MODE": "full"}, "protocolVersion": 1}}}
        )
    }
    endpoint = acp_from_labels(labels)["agent"]
    assert endpoint.command == expected
    assert endpoint.env == {"MODE": "full"}
    assert endpoint.protocol_version == 1


@pytest.mark.parametrize(
    "raw",
    [
        "[]",
        "bad-json",
        '{"acp": {"agent": {"command": []}}}',
        '{"acp": {"agent": {"command": ["adapter"], "env": {"bad": 5}}}}',
    ],
)
def test_invalid_kit_metadata_is_not_a_supported_endpoint(raw):
    """Malformed labels fail discovery instead of inventing an executable adapter."""
    with pytest.raises(ValueError, match="Invalid Kit ACP"):
        acp_from_labels({KIT_LABEL: raw})
