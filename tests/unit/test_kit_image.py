# SPDX-FileCopyrightText: 2027 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Trace a pinned Kit from a host selection to a usable launch without running Podman."""

import json
from unittest.mock import MagicMock, patch

import pytest

from terok_executor import acp_from_labels
from terok_executor.container import build
from terok_executor.container.build import BuildError, ImageBuilder
from terok_executor.container.env import ContainerEnvSpec, assemble_container_env
from terok_executor.container.runner import AgentRunner
from terok_executor.guest import (
    CODEX_KIT_HOME,
    CODEX_KIT_TASK_CONFIG,
    KIT_GUEST,
    KIT_LABEL,
    kit_metadata,
)
from terok_executor.integrations.sandbox import BrokerContext, ImageInspection, SandboxConfig
from terok_executor.kits import _resolve
from terok_executor.roster import AgentRoster
from terok_executor.roster.storage import AGENTS_LABEL, STORAGE_GENERATIONS_LABEL

ANNOTATION = "vnd.docker.sandbox.kit.descriptor"
REMOTE = "docker.io/sbx/"
PREFIX = "com.docker.sandbox/"
GUEST_BIN = "/usr/local/bin/codex"
TEST_HOST = "files.example.org:443"
API_HOST = "api.openai.com"
KIT_DATA = "/opt/test-state"


@pytest.fixture
def builds(monkeypatch):
    """Stop at the Podman boundary; stage real Dockerfiles, labels and guest scripts."""
    invoke = MagicMock()
    monkeypatch.setattr(build, "_check_podman", lambda: None)
    monkeypatch.setattr(build, "_image_exists", lambda tag: False)
    monkeypatch.setattr(build, "build_project_image", invoke)
    return invoke


def _metadata(ref, digest, arch):
    """Supply synthetic content under the bundled set's real pinned selectors."""
    assert ref.startswith(REMOTE)
    assert digest.startswith("sha256:") and len(digest) == 71
    name = ref.split("/")[-1].partition(":")[0]
    content = {"schemaVersion": "3", "kind": "mixin"}
    env = []
    if name == "codex-mixin":
        env = ["CODEX_HOME=" + KIT_GUEST.home + "/.codex"]
        content.update(
            provides=["codex@0.180.0"],
            capabilities=[
                {
                    "type": PREFIX + "network-policy@1",
                    "config": {"runtime": {"allow": [TEST_HOST, API_HOST + ":443"]}},
                },
                {
                    "type": PREFIX + "lifecycle@1",
                    "config": {"install": [{"command": ["true"], "user": "agent"}]},
                },
            ],
        )
    else:
        assert name == "codex-acp"
        content.update(
            provides=["codex-acp@2.18.0"],
            requires=["codex"],
            capabilities=[
                {
                    "type": PREFIX + "acp@1",
                    "config": {
                        "agent": "codex",
                        "command": ["codex-acp"],
                        "protocolVersion": 1,
                        "env": {"INITIAL_AGENT_MODE": "agent-full-access"},
                    },
                },
            ],
        )
    return (
        f"{REMOTE}{name}@{digest}",
        {"annotations": {ANNOTATION: json.dumps(content)}},
        {"config": {"Env": env}},
    )


def test_codex_from_registry_to_task(tmp_path, builds, monkeypatch, caplog):
    """Use one plan for binary selection, ACP, launch storage and requested egress."""
    monkeypatch.setattr(_resolve, "read_image", _metadata)
    builder = ImageBuilder(kit="codex", experimental=True)
    context = tmp_path / "context"
    result = builder.build_base(agents=("codex",), build_dir=context)
    assert result.l0 == builder.l0_tag
    assert result.l1 == builder.l1_tag(("codex",))
    assert result.l1 != ImageBuilder().l1_tag(("codex",))
    assert builds.call_count == 2
    recipe = (context / "L1.cli.Dockerfile").read_text()
    assert "npm install -g @openai/codex" not in recipe
    assert "setup-codex-auth.sh" in recipe
    assert "codex-system-config.toml" in recipe
    assert "COPY --from=kit1 / /" in recipe
    assert "COPY --from=kit2 / /" in recipe
    assert recipe.index("codex-mixin@sha256:") < recipe.index("codex-acp@sha256:")
    assert "install -m 0755 /tmp/terok-scripts/kit-codex" in recipe
    assert 'ENV CODEX_PATH="' + GUEST_BIN + '"' in recipe
    assert "/home/dev/" not in recipe
    assert "USER agent" in recipe
    for script in ("kit-start", "kit-codex"):
        assert (context / "scripts" / script).is_file()
    stage = json.loads((context / "kit.json").read_text())
    assert stage["lifecycle"]["install"][0]["command"] == ["true"]
    assert "CODEX_HOME" not in stage["env"]
    labels = (
        builder.guest.labels()
        | builds.call_args.kwargs["labels"]
        | {AGENTS_LABEL: "codex", STORAGE_GENERATIONS_LABEL: '{"codex":0}'}
    )
    assert labels["ai.terok.kit-root"] == "false"
    assert kit_metadata(labels)["provides"]["codex"] == "0.180.0"
    acp = acp_from_labels(labels)["codex"]
    assert acp.command == ("terok-codex-acp", "--kit", "codex-acp")
    assert "INITIAL_AGENT_MODE" not in acp.env
    roster = AgentRoster.shared().for_image(labels)
    spec = ContainerEnvSpec(
        task_id="kit",
        agent_config_dir=tmp_path / "task" / "agent-config",
        agent_name="codex",
        envs_dir=tmp_path / "shared",
        enabled_vault_patch_providers=frozenset({"codex"}),
    )
    caplog.clear()
    with patch(
        "terok_executor.credentials.vault_config._stored_credential_type", return_value="api_key"
    ):
        launch = assemble_container_env(spec, roster, caller_manages_vault=True)
    assert "Experimental Kit" in caplog.text
    mounts = {m.container_path: m for m in launch.volumes}
    assert mounts[CODEX_KIT_HOME].host_path == tmp_path / "shared" / "_codex-config"
    assert not (mounts[CODEX_KIT_HOME].host_path / "config.toml").exists()
    assert KIT_GUEST.home + "/.codex" not in mounts
    assert mounts[CODEX_KIT_HOME + "/auth.json"].read_only
    assert mounts[CODEX_KIT_TASK_CONFIG].read_only
    assert "openai_base_url" in json.loads(mounts[CODEX_KIT_TASK_CONFIG].host_path.read_text())
    assert KIT_GUEST.home + "/.terok/input" in mounts
    assert TEST_HOST in launch.egress.provider_allow
    assert API_HOST in launch.egress.deny_to_vault
    assert API_HOST + ":443" not in launch.egress.provider_allow


def test_local_kit_works_without_a_new_roster_entry(tmp_path, builds):
    """A trusted local declaration can add content-independent behavior to a native image."""
    path = tmp_path / "overlay.yaml"
    path.write_text(f"""schemaVersion: "3"
kind: mixin
requires: [jq, "glibc >= 2.17"]
provides: [custom@1.2]
args:
  flavor: {{default: test, env: TOOL_FLAVOR}}
capabilities:
  - type: {PREFIX}lifecycle@1
    config: {{install: [{{command: [true-tool], env: [TOOL_FLAVOR]}}]}}
  - type: {PREFIX}volume@1
    config: {{path: {KIT_DATA}}}
  - type: {PREFIX}acp@1
    config: {{agent: custom, command: [tool, acp], protocolVersion: 1}}
""")
    builder = ImageBuilder(kit=str(path), experimental=True, user="sam")
    stage = tmp_path / "stage"
    image = builder.build_base(agents=("codex",), build_dir=stage)
    assert "npm install -g @openai/codex" in (stage / "L1.cli.Dockerfile").read_text()
    labels = builder.guest.labels() | builds.call_args.kwargs["labels"]
    assert labels["ai.terok.kit-root"] == "true"
    assert acp_from_labels(labels)["custom"].command == ("tool", "acp")
    assert json.loads((stage / "kit.json").read_text())["env"]["TOOL_FLAVOR"] == "test"
    roster = AgentRoster.shared().for_image(labels)
    spec = ContainerEnvSpec(
        task_id="local",
        agent_config_dir=tmp_path / "task" / "agent-config",
        agent_name="codex",
        envs_dir=tmp_path / "shared",
        enabled_vault_patch_providers=frozenset(),
    )
    with pytest.warns(RuntimeWarning, match="sealed"):
        launch = assemble_container_env(spec, roster, caller_manages_vault=True)
    assert {KIT_DATA, builder.guest.home + "/.codex"} <= {v.container_path for v in launch.volumes}
    path.write_text(path.read_text().replace("test, env", "changed, env"))
    assert builder.l1_tag(("codex",)) != image.l1


def test_preview_is_offline_and_build_requires_opt_in(tmp_path, monkeypatch):
    """Neither previews nor a refused build may reach the registry."""
    monkeypatch.setattr(
        _resolve, "read_image", lambda *_: pytest.fail("unexpected registry request")
    )
    builder = ImageBuilder(kit="codex")
    assert "Experimental Kit" in builder.render_cli(agents="codex")
    with pytest.raises(ValueError, match="experimental"):
        builder.build_base(build_dir=tmp_path / "build")
    assert not (tmp_path / "build").exists()


def test_prepared_kit_is_gated_even_if_already_built(tmp_path):
    """Turning experimental mode off blocks the cached image and its hooks."""
    sandbox = MagicMock(config=SandboxConfig())
    sandbox.runtime.image.return_value.inspect.return_value = ImageInspection(
        "selected", {KIT_LABEL: '{"provides":{}}'}
    )
    runner = AgentRunner(sandbox=sandbox, experimental=False)
    with (
        patch.object(runner, "_require_host_setup"),
        pytest.raises(BuildError, match="experimental"),
    ):
        runner.launch_prepared(
            name="test",
            image="test",
            env={},
            command=["bash"],
            volumes=[],
            task_dir=tmp_path,
            broker_context=BrokerContext("scope", "task", "default"),
        )
    sandbox.run.assert_not_called()


def test_standalone_configuration_and_guest_contract(monkeypatch, builds, tmp_path):
    """Standalone builds honor the same image block and reject incompatible absolute homes."""
    monkeypatch.setattr(
        "terok_util.read_config_section", lambda section: {"user": "other", "kit": "codex"}
    )
    monkeypatch.setattr("terok_util.read_config_top_level", lambda name: True)
    monkeypatch.setattr(_resolve, "read_image", _metadata)
    builder = ImageBuilder.configured(build.DEFAULT_BASE_IMAGE)
    assert builder.experimental and builder.kit == "codex" and builder.guest.name == "other"
    with pytest.raises(ValueError, match="requires the agent"):
        builder.build_base(build_dir=tmp_path / "build")
    builds.assert_not_called()
