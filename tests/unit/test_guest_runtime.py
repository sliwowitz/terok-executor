# SPDX-FileCopyrightText: 2027 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""The selected immutable image owns launch, authentication and task-input identity."""

import json
from dataclasses import replace
from unittest.mock import MagicMock, patch

import pytest
from terok_util import GuestIdentity

from terok_executor.container.build import BuildError
from terok_executor.container.inject import inject_prompt
from terok_executor.container.runner import AgentRunner
from terok_executor.credentials.auth import AuthProvider, prepare_login_session
from terok_executor.guest import CODEX_KIT_HOME, guest_path
from terok_executor.integrations.sandbox import (
    BrokerContext,
    ContainerInspection,
    ImageInspection,
    SandboxConfig,
    VolumeSpec,
)
from terok_executor.task_files import (
    CONTAINER_AGENT_CONFIG,
    CONTAINER_AGENT_EVENTS,
    CONTAINER_AGENT_INPUTS,
    INPUTS_PROTOCOL,
    INPUTS_PROTOCOL_LABEL,
    TASK_INPUT_PROTOCOL,
    agent_config_volumes,
    require_image_input_protocol,
)

GUEST = GuestIdentity("builder", "/srv/build", 2301, 3402)
IMAGE_ID = "sha256:chosen-image"


@pytest.mark.parametrize("agent", [False, True])
@pytest.mark.parametrize(("runtime", "root_hook"), [(None, False), ("krun", False), (None, True)])
def test_prepared_launch_resolves_identity_for_agents_and_tools(
    tmp_path, agent, runtime, root_hook
):
    """The inspected labels and launched image cannot diverge through tag replacement."""
    sandbox = MagicMock(config=SandboxConfig())
    labels = GUEST.labels() | ({INPUTS_PROTOCOL_LABEL: INPUTS_PROTOCOL} if agent else {})
    if root_hook:
        labels["ai.terok.kit-root"] = "true"
    sandbox.runtime.image.return_value.inspect.return_value = ImageInspection(IMAGE_ID, labels)
    runner = AgentRunner(sandbox=sandbox, experimental=root_hook)
    command = ["bash", "-lc", "init-ssh-and-repo.sh && workload"]
    with patch.object(runner, "_require_host_setup"):
        runner.launch_prepared(
            name="guest-test",
            image="mutable-tag",
            command=command,
            task_dir=tmp_path,
            broker_context=BrokerContext("project", "task", "default"),
            runtime=runtime,
            env={"TEROK_CONTAINER_PROTOCOL": TASK_INPUT_PROTOCOL} if agent else {},
            volumes=list(agent_config_volumes(tmp_path / "agent-config", guest=GUEST))
            if agent
            else [],
        )
    spec = sandbox.run.call_args.args[0]
    assert spec.image == IMAGE_ID
    assert spec.guest == GUEST
    assert spec.bootstrap_root is bool(runtime == "krun" or root_hook)
    assert spec.command == tuple(
        ["init-ssh-and-repo.sh", "--bootstrap-only", *command] if spec.bootstrap_root else command
    )
    sandbox.runtime.image.return_value.inspect.assert_called_once_with()


@pytest.mark.parametrize("child", [False, True])
def test_reserved_input_checks_follow_guest_home(tmp_path, child):
    """An alternate home does not make the host-authored channel optional or writable."""
    from terok_executor.container.runner import _validate_task_input_mounts

    volumes = list(agent_config_volumes(tmp_path / "agent-config", guest=GUEST))
    if child:
        volumes.append(VolumeSpec(tmp_path, guest_path(CONTAINER_AGENT_INPUTS, GUEST) + "/child"))
    else:
        volumes[1] = replace(volumes[1], read_only=False)
    with pytest.raises(BuildError, match="reserved|input mount"):
        _validate_task_input_mounts(volumes, tmp_path, required=True, guest=GUEST)


def test_agent_volumes_keep_host_sources_and_change_only_guest_destinations(tmp_path):
    """State, input and acknowledgement channels use the same selected account."""
    default = agent_config_volumes(tmp_path / "agent-config")
    actual = agent_config_volumes(tmp_path / "agent-config", guest=GUEST)
    assert [v.host_path for v in actual] == [v.host_path for v in default]
    assert [v.container_path for v in actual] == [
        guest_path(path, GUEST)
        for path in (CONTAINER_AGENT_CONFIG, CONTAINER_AGENT_INPUTS, CONTAINER_AGENT_EVENTS)
    ]
    assert actual[1].live and actual[1].read_only and actual[2].live


def test_protocol_reuses_supplied_image_observation():
    """Protocol validation does not resolve a mutable tag for a second time."""
    image = MagicMock()
    observed = ImageInspection(IMAGE_ID, {INPUTS_PROTOCOL_LABEL: INPUTS_PROTOCOL})
    assert require_image_input_protocol(image, inspection=observed) is observed
    image.inspect.assert_not_called()


def test_prompt_injection_uses_retained_image_guest_and_mount_snapshot(tmp_path):
    """Follow-ups still reach the live host channel for a non-default workload user."""
    sandbox = MagicMock()
    container = sandbox.runtime.container.return_value
    container.image.inspect.return_value = ImageInspection(
        IMAGE_ID, GUEST.labels() | {INPUTS_PROTOCOL_LABEL: INPUTS_PROTOCOL}
    )
    container.inspect.return_value = ContainerInspection(
        "container-id",
        "running",
        container.image,
        {"TEROK_CONTAINER_PROTOCOL": TASK_INPUT_PROTOCOL},
        ((str(tmp_path), guest_path(CONTAINER_AGENT_INPUTS, GUEST)),),
    )
    with patch("terok_executor.container.inject.Sandbox", return_value=sandbox):
        inject_prompt("task", "follow up")
    assert (tmp_path / "prompt.txt").read_text() == "follow up"
    container.inspect.assert_called_once_with()
    container.image.inspect.assert_called_once_with()


@pytest.mark.parametrize("provided", [None, "codex", "other-agent"])
def test_authentication_maps_guest_ids_home_and_codex_kit_capture(tmp_path, fake_podman, provided):
    """Real login output lands in the capture mount, not an inaccessible image home."""
    provider = AuthProvider(
        "codex",
        "Codex",
        "_codex-config",
        "/home/dev/.codex",
        ["codex", "login"],
        "",
        modes=("login",),
    )
    kit = provided == "codex"
    labels = GUEST.labels() | (
        {"ai.terok.kit": json.dumps({"provides": {provided: "1"}})} if provided else {}
    )
    runtime = MagicMock()
    runtime.image.return_value.inspect.return_value = ImageInspection(IMAGE_ID, labels)
    with (
        patch("terok_executor.credentials.auth.PodmanRuntime", return_value=runtime),
        patch("terok_executor.credentials.auth._cleanup_existing_container"),
        patch("terok_executor.credentials.auth.podman_userns_args", return_value=[]) as userns,
        patch("terok_executor.credentials.auth._load_auth_context", return_value=({}, None)),
        prepare_login_session(provider, None, mounts_dir=tmp_path, image="mutable-tag") as session,
    ):
        userns.assert_called_once_with(guest=GUEST)
        assert session.argv[session.argv.index("--user") + 1] == "2301:3402"
        assert f"HOME={GUEST.home}" in session.argv
        target = CODEX_KIT_HOME if kit else guest_path(provider.container_mount, GUEST)
        assert f"{session.auth_dir}:{target}:Z" in session.argv
        assert (f"CODEX_HOME={CODEX_KIT_HOME}" in session.argv) is kit
        assert session.argv[-3:] == [IMAGE_ID, "codex", "login"]
