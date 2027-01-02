# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Tests for the AgentRunner facade."""

from __future__ import annotations

import io
import subprocess
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from terok_executor.container.runner import AgentRunner, _generate_task_id, _resolve_repo
from terok_executor.integrations.sandbox import (
    CONTAINER_GATE_SOCKET,
    CONTAINER_RUNTIME_DIR,
    BrokerContext,
    ImageInspection,
    VolumeSpec,
    WaylandMode,
)
from terok_executor.task_files import (
    CONTAINER_AGENT_CONFIG,
    CONTAINER_AGENT_INPUTS,
    INPUTS_PROTOCOL,
    INPUTS_PROTOCOL_LABEL,
    TASK_INPUT_PROTOCOL,
    agent_config_volumes,
    agent_input_dir,
)

pytestmark = pytest.mark.usefixtures("fake_podman")


class TestResolveRepo:
    """Verify repo argument classification."""

    def test_local_dir(self, tmp_path: Path) -> None:
        code_repo, local_path = _resolve_repo(str(tmp_path))
        assert code_repo is None
        assert local_path == tmp_path

    def test_git_url_ssh(self) -> None:
        code_repo, local_path = _resolve_repo("git@github.com:user/repo.git")
        assert code_repo == "git@github.com:user/repo.git"
        assert local_path is None

    def test_git_url_https(self) -> None:
        code_repo, local_path = _resolve_repo("https://github.com/user/repo.git")
        assert code_repo == "https://github.com/user/repo.git"
        assert local_path is None

    def test_nonexistent_local_path_exits(self) -> None:
        with pytest.raises(SystemExit, match="not found"):
            _resolve_repo("./nonexistent-dir-xyz")


class TestProvisionWorkspace:
    """Verify the two-axis workspace resolution on the runner."""

    def test_no_repo_no_workspace_provisions_nothing(self) -> None:
        """Bare provision: in-container workspace, nothing to clone."""
        provision = AgentRunner(sandbox=_mock_sandbox())._provision_workspace(
            workspace=None, repo=None, gate=True
        )
        assert provision.host_dir is None
        assert provision.code_repo is None
        assert provision.gate_token is None

    def test_workspace_dir_is_created_and_mounted(self, tmp_path: Path) -> None:
        """A --workspace dir is created on demand and returned as the mount."""
        target = tmp_path / "made-on-demand"
        provision = AgentRunner(sandbox=_mock_sandbox())._provision_workspace(
            workspace=target, repo=None, gate=True
        )
        assert provision.host_dir == target
        assert target.is_dir()

    def test_local_repo_without_gate_exits(self, tmp_path: Path) -> None:
        """A local repo needs the gate — refusing beats a dead CODE_REPO path."""
        runner = AgentRunner(sandbox=_mock_sandbox())
        with pytest.raises(SystemExit, match="--workspace"):
            runner._provision_workspace(workspace=None, repo=str(tmp_path), gate=False)

    def test_ungated_url_passes_through(self) -> None:
        """--no-gate with a URL hands the upstream straight to the init script."""
        provision = AgentRunner(sandbox=_mock_sandbox())._provision_workspace(
            workspace=None, repo="https://github.com/user/repo.git", gate=False
        )
        assert provision.code_repo == "https://github.com/user/repo.git"
        assert provision.gate_token is None

    @pytest.mark.parametrize("existing_checkout", [False, True])
    def test_standalone_mount_is_not_a_private_cache_destination(
        self, tmp_path: Path, existing_checkout: bool
    ) -> None:
        """A caller-supplied directory could already be mounted by another container."""
        runner = AgentRunner(sandbox=_mock_sandbox())
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        if existing_checkout:
            (workspace / ".git").mkdir()
        with patch("terok_executor.container.cache.seed_workspace_from_clone_cache") as seed:
            provision = runner._provision_workspace(
                workspace=workspace, repo=tmp_path.as_uri(), gate=False
            )
        seed.assert_not_called()
        assert provision.host_dir == workspace
        assert provision.code_repo == tmp_path.as_uri()

    def test_nonempty_mount_without_checkout_requires_omitting_repo(self, tmp_path: Path) -> None:
        """Do not silently run an agent on unrelated files instead of the requested repo."""
        runner = AgentRunner(sandbox=_mock_sandbox())
        notes = tmp_path / "notes"
        notes.write_text("keep")
        repo = tmp_path.as_uri()
        with pytest.raises(SystemExit, match="nonempty"):
            runner._provision_workspace(workspace=tmp_path, repo=repo, gate=False)
        provision = runner._provision_workspace(workspace=tmp_path, repo=None, gate=False)
        assert provision.host_dir == tmp_path
        assert notes.read_text() == "keep"


class TestTaskId:
    """Verify task ID generation."""

    def test_length(self) -> None:
        assert len(_generate_task_id()) == 12

    def test_unique(self) -> None:
        ids = {_generate_task_id() for _ in range(100)}
        assert len(ids) == 100


class TestAgentRunner:
    """Verify AgentRunner construction and delegation."""

    def test_default_construction(self) -> None:
        runner = AgentRunner()
        assert runner._base_image == "fedora:44"

    def test_custom_base_image(self) -> None:
        runner = AgentRunner(base_image="nvidia/cuda:12.4")
        assert runner._base_image == "nvidia/cuda:12.4"

    def test_lazy_roster(self) -> None:
        runner = AgentRunner()
        reg = runner.roster
        assert "claude" in reg.agent_names

    def test_default_run_loads_one_fresh_roster(self, tmp_path: Path) -> None:
        """A default runner uses one current roster snapshot for a complete run."""
        import terok_executor.container.env as env_mod
        from terok_executor.roster import AgentRoster

        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)
        fresh = AgentRoster.shared()
        seen: list[AgentRoster] = []
        real_assemble = env_mod.assemble_container_env

        def _spy_assemble(spec, roster, **kwargs):  # type: ignore[no-untyped-def]
            seen.append(roster)
            return real_assemble(spec, roster, **kwargs)

        with (
            patch.object(AgentRoster, "load", return_value=fresh) as load,
            patch.object(env_mod, "assemble_container_env", _spy_assemble),
            patch.object(runner, "_ensure_images", return_value="terok-l1-cli:test"),
        ):
            runner.run_headless("claude", None, workspace=tmp_path, prompt="test")

        load.assert_called_once_with()
        assert seen == [fresh.for_image({})]

    def test_run_keeps_injected_roster(self, tmp_path: Path) -> None:
        """A runner with an injected roster does not load another snapshot."""
        from terok_executor.roster import AgentRoster

        sandbox = _mock_sandbox()
        injected = AgentRoster.shared()
        runner = AgentRunner(sandbox=sandbox, roster=injected)

        with (
            patch.object(AgentRoster, "load") as load,
            patch.object(runner, "_ensure_images", return_value="terok-l1-cli:test"),
        ):
            runner.run_headless("claude", None, workspace=tmp_path, prompt="test")

        load.assert_not_called()

    @pytest.mark.parametrize("name", [None, "custom-task"])
    def test_standalone_input_source_belongs_to_container_state(self, tmp_path, name):
        """Default and named runs publish inputs under the state removed with that container."""
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)
        with patch.object(runner, "_ensure_images", return_value="terok-l1-cli:test"):
            runner.run_headless(
                "claude", None, workspace=tmp_path, prompt="test", name=name, follow=False
            )
        spec = sandbox.run.call_args.args[0]
        inputs = next(v for v in spec.volumes if v.container_path == CONTAINER_AGENT_INPUTS)
        assert inputs.host_path == agent_input_dir(spec.task_dir)
        assert (inputs.host_path / "prompt.txt").read_text() == "test"
        assert not (spec.task_dir.parent / spec.env["TASK_ID"]).exists()

    def test_mismatched_sandbox_and_runtime_rejected(self) -> None:
        """Passing a sandbox and a runtime from different backend types raises."""
        from terok_sandbox import NullRuntime, PodmanRuntime, Sandbox

        rt_a = PodmanRuntime()
        rt_b = NullRuntime()
        with pytest.raises(ValueError, match="same backend instance"):
            AgentRunner(sandbox=Sandbox(runtime=rt_a), runtime=rt_b)

    def test_mismatched_same_type_different_instance_rejected(self) -> None:
        """The check is identity-based — two NullRuntimes are still different backends."""
        from terok_sandbox import NullRuntime, Sandbox

        rt_a = NullRuntime()
        rt_b = NullRuntime()
        with pytest.raises(ValueError, match="same backend instance"):
            AgentRunner(sandbox=Sandbox(runtime=rt_a), runtime=rt_b)

    def test_matching_sandbox_and_runtime_accepted(self) -> None:
        """Passing a sandbox and a runtime pointing at the same backend is fine."""
        from terok_sandbox import NullRuntime, Sandbox

        rt = NullRuntime()
        runner = AgentRunner(sandbox=Sandbox(runtime=rt), runtime=rt)
        assert runner.runtime is rt
        assert runner.sandbox.runtime is rt

    # test_shared_mounts_from_roster, test_base_env_has_essentials,
    # test_base_env_opencode_vars moved to test_env_builder.py

    def test_run_headless_delegates_to_sandbox_run(self, tmp_path: Path) -> None:
        """Verify headless run delegates to sandbox.run() with correct RunSpec."""
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        with patch.object(runner, "_ensure_images", return_value="terok-l1-cli:test"):
            cname = runner.run_headless(
                "claude",
                None,
                workspace=tmp_path,
                prompt="Fix the bug",
                follow=False,
            )

        assert cname.startswith("terok-executor-")
        sandbox.run.assert_called_once()
        spec = sandbox.run.call_args[0][0]
        assert spec.image == "image-id"
        assert any("/home/dev/.terok" in v.container_path for v in spec.volumes)

    @pytest.mark.parametrize("generation", [None, 1])
    def test_image_controls_shared_writes_and_mounts(
        self, tmp_path: Path, generation: int | None
    ) -> None:
        """A rebuild changes storage for new images, never for a retained legacy image."""
        from terok_executor.roster.storage import STORAGE_GENERATIONS_LABEL

        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)
        labels = {INPUTS_PROTOCOL_LABEL: INPUTS_PROTOCOL}
        if generation:
            labels[STORAGE_GENERATIONS_LABEL] = '{"opencode":1}'
        sandbox.runtime.image.return_value.inspect.return_value = ImageInspection("chosen", labels)
        mounts = tmp_path / "mounts"
        with (
            patch.object(runner, "_ensure_images", return_value="terok-l1-cli:test"),
            patch("terok_executor.paths.mounts_dir", return_value=mounts),
        ):
            runner.run_headless("opencode", None, workspace=tmp_path, prompt="test", follow=False)

        spec = sandbox.run.call_args.args[0]
        assert spec.image == "chosen"
        sources = {v.host_path for v in spec.volumes}
        for name in ("_opencode-data", "_opencode-config", "_opencode-state"):
            assert mounts / (f"{name}.g1" if generation else name) in sources
            assert not (mounts / (name if generation else f"{name}.g1")).exists()
        config = mounts / ("_opencode-config.g1" if generation else "_opencode-config")
        assert "instructions.md" in (config / "opencode.json").read_text()
        assert (config / "service.json").exists() is bool(generation)
        legacy = mounts / "_blablador-config" / "opencode" / "opencode.json"
        assert legacy.exists() is (generation is None)

    def test_restricted_mode_sets_unrestricted_false(self, tmp_path: Path) -> None:
        """Restricted mode passes unrestricted=False in RunSpec."""
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        with patch.object(runner, "_ensure_images", return_value="terok-l1-cli:test"):
            runner.run_headless(
                "claude", None, workspace=tmp_path, prompt="test", follow=False, unrestricted=False
            )

        spec = sandbox.run.call_args[0][0]
        assert spec.unrestricted is False
        # TEROK_UNRESTRICTED should NOT be in env
        assert "TEROK_UNRESTRICTED" not in spec.env

    def test_unrestricted_mode_sets_env(self, tmp_path: Path) -> None:
        """Unrestricted spec includes TEROK_UNRESTRICTED=1."""
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        with patch.object(runner, "_ensure_images", return_value="terok-l1-cli:test"):
            runner.run_headless(
                "claude", None, workspace=tmp_path, prompt="test", follow=False, unrestricted=True
            )

        spec = sandbox.run.call_args[0][0]
        assert spec.unrestricted is True
        assert spec.env.get("TEROK_UNRESTRICTED") == "1"

    def test_gpu_selector_reaches_runspec(self, tmp_path: Path) -> None:
        """The gpus selector normalizes and propagates to RunSpec.gpus."""
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        with patch.object(runner, "_ensure_images", return_value="terok-l1-cli:test"):
            runner.run_headless(
                "claude", None, workspace=tmp_path, prompt="test", follow=False, gpus=True
            )

        spec = sandbox.run.call_args[0][0]
        assert spec.gpus == "all"

    def test_egress_projection_reaches_runspec(self, tmp_path: Path) -> None:
        """The roster egress projection flows through assembly into RunSpec tiers."""
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        with patch.object(runner, "_ensure_images", return_value="terok-l1-cli:test"):
            runner.run_headless("claude", None, workspace=tmp_path, prompt="test", follow=False)

        spec = sandbox.run.call_args[0][0]
        # Dedicated provider API hosts are denied direct (the vault relays them);
        # shared-domain apexes are not.
        assert "api.anthropic.com" in spec.relay_only
        assert "gitlab.com" not in spec.relay_only
        assert not spec.security_deny

    def test_gpu_vendor_string_reaches_runspec(self, tmp_path: Path) -> None:
        """A comma-separated vendor string normalizes to a vendor tuple."""
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        with patch.object(runner, "_ensure_images", return_value="terok-l1-cli:test"):
            runner.run_headless(
                "claude", None, workspace=tmp_path, prompt="test", follow=False, gpus="amd,intel"
            )

        spec = sandbox.run.call_args[0][0]
        assert spec.gpus == (("amd", None), ("intel", None))

    def test_unknown_gpu_vendor_becomes_build_error(self, tmp_path: Path) -> None:
        """A typo'd vendor fails as BuildError before any podman call."""
        from terok_executor.container.build import BuildError

        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        with (
            patch.object(runner, "_ensure_images", return_value="terok-l1-cli:test"),
            pytest.raises(BuildError, match="matrox"),
        ):
            runner.run_headless(
                "claude", None, workspace=tmp_path, prompt="test", follow=False, gpus="matrox"
            )
        sandbox.run.assert_not_called()

    def test_memory_propagates(self, tmp_path: Path) -> None:
        """Memory limit flows through to RunSpec.memory."""
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        with patch.object(runner, "_ensure_images", return_value="terok-l1-cli:test"):
            runner.run_headless(
                "claude", None, workspace=tmp_path, prompt="test", follow=False, memory="4g"
            )

        spec = sandbox.run.call_args[0][0]
        assert spec.memory == "4g"

    def test_cpus_propagates(self, tmp_path: Path) -> None:
        """CPU limit flows through to RunSpec.cpus."""
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        with patch.object(runner, "_ensure_images", return_value="terok-l1-cli:test"):
            runner.run_headless(
                "claude", None, workspace=tmp_path, prompt="test", follow=False, cpus="2.0"
            )

        spec = sandbox.run.call_args[0][0]
        assert spec.cpus == "2.0"

    def test_caps_propagate(self, tmp_path: Path) -> None:
        """Capability grants flow through to RunSpec.caps as a tuple."""
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        with patch.object(runner, "_ensure_images", return_value="terok-l1-cli:test"):
            runner.run_headless(
                "claude", None, workspace=tmp_path, prompt="test", follow=False, caps=["perfmon"]
            )

        spec = sandbox.run.call_args[0][0]
        assert spec.caps == ("perfmon",)

    def test_resource_limits_default_none(self, tmp_path: Path) -> None:
        """Resource limits default to None when not specified."""
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        with patch.object(runner, "_ensure_images", return_value="terok-l1-cli:test"):
            runner.run_headless("claude", None, workspace=tmp_path, prompt="test", follow=False)

        spec = sandbox.run.call_args[0][0]
        assert spec.memory is None
        assert spec.cpus is None
        assert spec.caps == ()

    def test_run_interactive_command(self, tmp_path: Path) -> None:
        """Interactive mode includes init-ssh-and-repo.sh in command."""
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        with patch.object(runner, "_ensure_images", return_value="terok-l1-cli:test"):
            runner.run_interactive("claude", None, workspace=tmp_path)

        spec = sandbox.run.call_args[0][0]
        cmd_str = " ".join(spec.command)
        assert "init-ssh-and-repo.sh" in cmd_str
        assert "init-ssh-and-repo.sh && echo __CLI_READY__ && tail" in cmd_str

    def test_direct_credential_keys_by_default_provider(self) -> None:
        """A tool with a default provider loads its credential by the provider key."""
        db = Mock()
        db.load_credential.side_effect = lambda cs, key: (
            {"key": "ghp_x"} if key == "github" else None
        )
        sandbox = Mock()
        sandbox.config.open_credential_db.return_value = db
        roster = Mock()
        roster.get_sidecar_spec.return_value = Mock(env_map={"GITHUB_TOKEN": "key"})
        roster.auth_providers = {"gh": Mock(credential_provider="github")}
        runner = AgentRunner(sandbox=sandbox, roster=roster)

        assert runner._direct_credential_env("gh") == {"GITHUB_TOKEN": "ghp_x"}
        db.load_credential.assert_called_once_with("default", "github")

    def test_direct_credential_falls_back_to_tool_name(self) -> None:
        """A tool with no provider binding keys its credential under its own name."""
        db = Mock()
        db.load_credential.side_effect = lambda cs, key: (
            {"key": "tok"} if key == "coderabbit" else None
        )
        sandbox = Mock()
        sandbox.config.open_credential_db.return_value = db
        roster = Mock()
        roster.get_sidecar_spec.return_value = Mock(env_map={"CODERABBIT_API_KEY": "key"})
        roster.auth_providers = {}  # no provider binding for this tool
        runner = AgentRunner(sandbox=sandbox, roster=roster)

        assert runner._direct_credential_env("coderabbit") == {"CODERABBIT_API_KEY": "tok"}
        db.load_credential.assert_called_once_with("default", "coderabbit")

    def test_run_web_publishes_port(self, tmp_path: Path) -> None:
        """Web mode includes port publishing in extra_args."""
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        with patch.object(runner, "_ensure_images", return_value="terok-l1-cli:test"):
            runner.run_web(None, workspace=tmp_path, port=9999)

        spec = sandbox.run.call_args[0][0]
        assert "-p" in spec.extra_args
        idx = list(spec.extra_args).index("-p")
        assert "9999:8080" in spec.extra_args[idx + 1]

    def test_run_web_announces_the_public_url(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """toad and the operator get the same address, quoted for the shell."""
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        with patch.object(runner, "_ensure_images", return_value="terok-l1-cli:test"):
            runner.run_web(
                None, workspace=tmp_path, port=9999, public_url="https://toad.example/a?b&c"
            )

        script = sandbox.run.call_args[0][0].command[-1]
        assert script.endswith("--public-url 'https://toad.example/a?b&c' /workspace")
        assert "Toad available at: https://toad.example/a?b&c" in capsys.readouterr().out

    def test_run_tool_in_a_mounted_workspace(self, tmp_path: Path) -> None:
        """A tool gets the branch and the mount, quoted arguments, and is followed to its end."""
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        with (
            patch.object(runner, "_ensure_sidecar_image", return_value="terok-l1-sidecar:test"),
            patch.object(runner, "_direct_credential_env", return_value={}),
            patch.object(runner, "_stream_headless") as follow,
        ):
            cname = runner.run_tool(
                "coderabbit",
                None,
                tool_args=("--base", "my branch"),
                branch="feat/x",
                workspace=tmp_path,
                timeout=30,
            )

        spec = sandbox.run.call_args[0][0]
        assert spec.env["GIT_BRANCH"] == "feat/x"
        assert (tmp_path, "/workspace") in [(v.host_path, v.container_path) for v in spec.volumes]
        assert spec.command[-1].endswith("coderabbit --base 'my branch'")
        follow.assert_called_once_with(cname, timeout=90.0)

    def test_run_refuses_an_image_without_the_input_protocol(self, tmp_path: Path) -> None:
        """An agent image of an old build is refused before anything is prepared."""
        from terok_executor.container.build import BuildError

        sandbox = _mock_sandbox()
        sandbox.runtime.image.return_value.inspect.return_value = ImageInspection("old", {})
        runner = AgentRunner(sandbox=sandbox)

        with (
            patch.object(runner, "_ensure_images", return_value="terok-l1-cli:old"),
            patch.object(runner, "_provision_workspace") as provision,
            pytest.raises(BuildError),
        ):
            runner.run_interactive("claude", None, workspace=tmp_path)
        provision.assert_not_called()

    def test_run_web_auto_allocates_port(self, tmp_path: Path) -> None:
        """Web mode reserves a port via ``runtime.reserve_port`` when none is given."""
        from unittest.mock import MagicMock as _Mock

        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        reservation = _Mock()
        reservation.port = 12345
        reservation.__enter__.return_value = reservation
        reservation.__exit__.return_value = None
        runtime_mock = _Mock()
        runtime_mock.reserve_port.return_value = reservation
        runtime_mock.image.return_value.inspect.return_value = ImageInspection(
            id="image-id", labels={INPUTS_PROTOCOL_LABEL: INPUTS_PROTOCOL}
        )

        with (
            patch.object(runner, "_ensure_images", return_value="terok-l1-cli:test"),
            patch.object(AgentRunner, "runtime", runtime_mock),
        ):
            runner.run_web(None, workspace=tmp_path)  # no port= arg

        runtime_mock.reserve_port.assert_called_once()
        spec = sandbox.run.call_args[0][0]
        assert "-p" in spec.extra_args
        idx = list(spec.extra_args).index("-p")
        assert "12345:8080" in spec.extra_args[idx + 1]

    def test_hooks_passed_to_sandbox_run(self, tmp_path: Path) -> None:
        """Lifecycle hooks are forwarded to sandbox.run()."""
        from terok_sandbox import LifecycleHooks

        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)
        hooks = LifecycleHooks(pre_start=lambda: None)

        with patch.object(runner, "_ensure_images", return_value="terok-l1-cli:test"):
            runner.run_headless(
                "claude", None, workspace=tmp_path, prompt="test", follow=False, hooks=hooks
            )

        assert sandbox.run.call_args.kwargs["hooks"] is hooks

    def test_lazy_sandbox_init(self) -> None:
        runner = AgentRunner()
        # Access sandbox property — should create a default Sandbox
        with patch("terok_executor.integrations.sandbox.Sandbox") as mock_cls:
            mock_cls.return_value = _mock_sandbox()
            s = runner.sandbox
            assert s is not None

    def test_gpu_config_error_becomes_build_error(self, tmp_path: Path) -> None:
        """GpuConfigError from sandbox.run() is wrapped as BuildError."""
        from terok_sandbox import GpuConfigError

        from terok_executor.container.build import BuildError

        sandbox = _mock_sandbox()
        sandbox.run.side_effect = GpuConfigError("CDI broken")
        runner = AgentRunner(sandbox=sandbox)

        with (
            patch.object(runner, "_ensure_images", return_value="terok-l1-cli:test"),
            pytest.raises(BuildError, match="CDI broken"),
        ):
            runner.run_headless("claude", None, workspace=tmp_path, prompt="test", follow=False)

    def test_shared_mount_must_be_absolute(self, tmp_path: Path) -> None:
        """Relative shared_mount is rejected with SystemExit."""
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)
        with (
            patch.object(runner, "_ensure_images", return_value="terok-l1-cli:test"),
            pytest.raises(SystemExit, match="absolute path"),
        ):
            runner.run_headless(
                "claude",
                None,
                workspace=tmp_path,
                prompt="test",
                follow=False,
                shared_dir=tmp_path / "ipc",
                shared_mount="relative/path",
            )

    def test_shared_mount_rejects_colon(self, tmp_path: Path) -> None:
        """shared_mount containing ':' is rejected (volume spec injection)."""
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)
        with (
            patch.object(runner, "_ensure_images", return_value="terok-l1-cli:test"),
            pytest.raises(SystemExit, match="':'"),
        ):
            runner.run_headless(
                "claude",
                None,
                workspace=tmp_path,
                prompt="test",
                follow=False,
                shared_dir=tmp_path / "ipc",
                shared_mount="/data:ro",
            )

    def test_shared_dir_file_rejected(self, tmp_path: Path) -> None:
        """shared_dir that exists as a file is rejected."""
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)
        existing_file = tmp_path / "not-a-dir"
        existing_file.touch()
        with (
            patch.object(runner, "_ensure_images", return_value="terok-l1-cli:test"),
            pytest.raises(SystemExit, match="exists as a file"),
        ):
            runner.run_headless(
                "claude",
                None,
                workspace=tmp_path,
                prompt="test",
                follow=False,
                shared_dir=existing_file,
            )

    def test_shared_dir_in_container_env(self, tmp_path: Path) -> None:
        """shared_dir kwarg produces TEROK_SHARED_DIR and a volume mount."""
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        shared = tmp_path / "ipc"
        with patch.object(runner, "_ensure_images", return_value="terok-l1-cli:test"):
            runner.run_headless(
                "claude",
                None,
                workspace=tmp_path,
                prompt="test",
                follow=False,
                shared_dir=shared,
                shared_mount="/data",
            )

        spec = sandbox.run.call_args[0][0]
        assert spec.env["TEROK_SHARED_DIR"] == "/data"
        assert any(v.host_path == shared and v.container_path == "/data" for v in spec.volumes)
        instructions = agent_input_dir(spec.task_dir) / "instructions.md"
        assert "$TEROK_SHARED_DIR/$TASK_ID/" in instructions.read_text()


@pytest.fixture
def prepared_input_launch(tmp_path):
    """Prepare a valid input contract without starting any runtime resources."""
    sandbox = _mock_sandbox()
    runner = AgentRunner(sandbox=sandbox)
    kwargs = {
        "broker_context": BrokerContext("project", "task", "default"),
        "env": {"TEROK_CONTAINER_PROTOCOL": TASK_INPUT_PROTOCOL},
        "volumes": list(agent_config_volumes(tmp_path / "agent-config")),
        "image": "terok-l1-cli:test",
        "command": [],
        "name": "task",
        "task_dir": tmp_path,
    }
    with patch.object(runner, "_require_host_setup") as setup:
        yield sandbox, runner, setup, kwargs


class TestPreparedInputMounts:
    """Prepared launches must preserve the reserved host-owned input channel."""

    @pytest.mark.parametrize(("transport", "scope"), [("socket", "providers"), ("tcp", "all")])
    def test_interception_wires_one_policy_to_shield_and_supervisor(
        self, prepared_input_launch, transport, scope
    ):
        """Only the proxy, not the workload, gets access to the broker over TCP."""
        from terok_executor.roster import AgentRoster

        sandbox, runner, _, kwargs = prepared_input_launch
        sandbox.config = replace(
            sandbox.config,
            services_mode=transport,
            vault_proxy="mitm",
            mitm_scope=scope,
            experimental=True,
        )
        egress = AgentRoster.shared().compose_egress()
        with (
            patch.object(type(sandbox.config), "validate_interception") as validate,
            patch("terok_executor.integrations.sandbox.write_sidecar") as sidecar,
        ):
            runner.launch_prepared(**kwargs, egress=egress)
        validate.assert_called_once_with("crun")
        spec = sandbox.run.call_args.args[0]
        wiring = sidecar.call_args.kwargs
        assert spec.interception == wiring["interception"] == scope
        assert spec.task_dir == wiring["task_dir"]
        assert spec.relay_hosts == egress.relay_hosts
        assert spec.relay_only == egress.deny_to_vault
        assert "TEROK_TOKEN_BROKER_PORT" not in spec.env
        assert wiring["per_container"].token_broker_port not in spec.loopback_ports

    def test_interception_refused_without_experimental(self, prepared_input_launch):
        """A missing opt-in must not silently launch an unmediated task."""
        from terok_executor.container.build import BuildError

        sandbox, runner, _, kwargs = prepared_input_launch
        sandbox.config = replace(sandbox.config, vault_proxy="mitm", experimental=False)
        with pytest.raises(BuildError, match="experimental"):
            runner.launch_prepared(**kwargs)
        sandbox.run.assert_not_called()

    def test_tool_without_task_inputs_never_intercepts(self, prepared_input_launch):
        """Direct tool credentials stay outside the task's observation path."""
        sandbox, runner, _, kwargs = prepared_input_launch
        sandbox.config = replace(sandbox.config, vault_proxy="mitm", experimental=True)
        kwargs.update(env={}, volumes=[])
        with patch("terok_executor.integrations.sandbox.write_sidecar") as sidecar:
            runner.launch_prepared(**kwargs)
        assert sandbox.run.call_args.args[0].interception == "off"
        assert sidecar.call_args.kwargs["interception"] == "off"

    @pytest.mark.parametrize("field", ["host_path", "read_only", "live"])
    def test_invalid_input_contract_fails_before_setup(
        self, prepared_input_launch, tmp_path, field
    ):
        from terok_executor.container.build import BuildError

        sandbox, runner, setup, kwargs = prepared_input_launch
        value = tmp_path / "unrelated" if field == "host_path" else False
        kwargs["volumes"][1] = replace(kwargs["volumes"][1], **{field: value})
        with pytest.raises(BuildError, match="input mount"):
            runner.launch_prepared(**kwargs)
        setup.assert_not_called()
        sandbox.run.assert_not_called()

    @pytest.mark.parametrize("protocol", ["", "obsolete", TASK_INPUT_PROTOCOL])
    def test_declared_agent_contract_requires_input_mount(self, prepared_input_launch, protocol):
        from terok_executor.container.build import BuildError

        sandbox, runner, setup, kwargs = prepared_input_launch
        kwargs["env"]["TEROK_CONTAINER_PROTOCOL"] = protocol
        kwargs["volumes"].pop(1)
        with pytest.raises(BuildError, match="exactly one"):
            runner.launch_prepared(**kwargs)
        setup.assert_not_called()
        sandbox.run.assert_not_called()

    def test_duplicate_input_mount_is_rejected(self, prepared_input_launch):
        from terok_executor.container.build import BuildError

        sandbox, runner, setup, kwargs = prepared_input_launch
        kwargs["volumes"].append(kwargs["volumes"][1])
        with pytest.raises(BuildError, match="exactly one"):
            runner.launch_prepared(**kwargs)
        setup.assert_not_called()
        sandbox.run.assert_not_called()

    @pytest.mark.parametrize(
        "destination",
        [
            CONTAINER_AGENT_INPUTS + "/",
            CONTAINER_AGENT_INPUTS + "/.",
            CONTAINER_AGENT_INPUTS + "/nested/..",
            CONTAINER_AGENT_CONFIG + "/other/../input",
            CONTAINER_AGENT_INPUTS.replace("/.terok/", "//.terok//"),
            "/" + CONTAINER_AGENT_INPUTS,
            CONTAINER_AGENT_INPUTS + "/prompt.txt",
            CONTAINER_AGENT_INPUTS + "/nested/instructions.md",
            CONTAINER_AGENT_CONFIG + "/other/../input/prompt.txt",
        ],
    )
    def test_input_aliases_and_child_overlays_are_rejected(
        self, prepared_input_launch, tmp_path, destination
    ):
        from terok_executor.container.build import BuildError

        sandbox, runner, setup, kwargs = prepared_input_launch
        kwargs["volumes"].append(VolumeSpec(tmp_path / "override", destination))
        with pytest.raises(BuildError, match="reserved"):
            runner.launch_prepared(**kwargs)
        setup.assert_not_called()
        sandbox.run.assert_not_called()

    @pytest.mark.parametrize("sealed", [False, True])
    def test_valid_input_preserves_parent_and_unrelated_overrides(
        self, prepared_input_launch, tmp_path, sealed
    ):
        sandbox, runner, _, kwargs = prepared_input_launch
        siblings = [
            VolumeSpec(tmp_path / "custom", CONTAINER_AGENT_CONFIG + "/custom"),
            VolumeSpec(tmp_path / "inputs-extra", CONTAINER_AGENT_INPUTS + "-extra"),
        ]
        kwargs["volumes"].extend(siblings)
        kwargs["sealed"] = sealed
        runner.launch_prepared(**kwargs)
        spec = sandbox.run.call_args.args[0]
        assert all(volume in spec.volumes for volume in kwargs["volumes"])
        sandbox.runtime.image.return_value.inspect.assert_called_once_with()

    def test_supplied_input_is_checked_without_agent_marker(self, prepared_input_launch, tmp_path):
        from terok_executor.container.build import BuildError

        sandbox, runner, setup, kwargs = prepared_input_launch
        kwargs["env"] = {}
        kwargs["volumes"][1] = VolumeSpec(agent_input_dir(tmp_path), CONTAINER_AGENT_INPUTS)
        with pytest.raises(BuildError, match="input mount"):
            runner.launch_prepared(**kwargs)
        setup.assert_not_called()
        sandbox.run.assert_not_called()

    @pytest.mark.parametrize(
        "destination", [CONTAINER_AGENT_INPUTS, CONTAINER_AGENT_CONFIG + "/custom"]
    )
    def test_raw_mount_arguments_remain_an_operator_escape_hatch(
        self, prepared_input_launch, tmp_path, destination
    ):
        """Structured input checks do not reinterpret advanced-user Podman arguments."""
        sandbox, runner, _, kwargs = prepared_input_launch
        raw_args = ["-v", f"{tmp_path / 'override'}:{destination}/settings.json:rw"]
        runner.launch_prepared(**kwargs, extra_args=raw_args)
        assert sandbox.run.call_args.args[0].extra_args == tuple(raw_args)

    def test_tool_without_input_skips_agent_image_protocol(self, prepared_input_launch, tmp_path):
        sandbox, runner, _, kwargs = prepared_input_launch
        kwargs["env"] = {"TASK_ID": "tool-task"}
        kwargs["volumes"] = [VolumeSpec(tmp_path / "custom", CONTAINER_AGENT_CONFIG + "/custom")]
        runner.launch_prepared(**kwargs)
        sandbox.run.assert_called_once()
        sandbox.runtime.image.assert_not_called()


class TestLaunchPrepared:
    """Verify the library-level ``launch_prepared`` task primitive.

    ``launch_prepared`` is the public entry point terok uses to hand a
    caller-assembled env and volumes to the sandbox without reimplementing
    ``RunSpec`` construction.  Exercises the mapping from method args to
    [`RunSpec`][terok_sandbox.RunSpec] fields.
    """

    @pytest.mark.parametrize("wayland", ["none", "wl-mitm", "wl-direct"])
    def test_returns_container_name(self, tmp_path: Path, wayland: str) -> None:
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        cname = runner.launch_prepared(
            broker_context=BrokerContext("project", "task", "default"),
            env={"TEROK_TASK": "demo"},
            volumes=[],
            image="terok-l1-cli:test",
            command=["bash", "-lc", "echo hi"],
            name="terok-demo",
            task_dir=tmp_path,
            wayland=WaylandMode(wayland),
        )

        assert cname == "terok-demo"
        sandbox.run.assert_called_once()
        assert sandbox.run.call_args.args[0].wayland == wayland

    def test_rejects_unsafe_repo_image_even_without_task_inputs(self, tmp_path: Path) -> None:
        """A sidecar with a repo must never run the old destructive init script."""
        from terok_executor.container.build import BuildError

        sandbox = _mock_sandbox()
        sandbox.runtime.image.return_value.inspect.return_value = ImageInspection(
            id="old-image", labels={INPUTS_PROTOCOL_LABEL: "1"}
        )
        runner = AgentRunner(sandbox=sandbox)
        context = BrokerContext("project", "task", "default")
        env = {"CODE_REPO": tmp_path.as_uri()}
        with pytest.raises(BuildError, match="safe workspace initialization"):
            runner.launch_prepared(
                broker_context=context,
                env=env,
                volumes=[],
                image="sidecar:old",
                command=["bash"],
                name="sidecar",
                task_dir=tmp_path,
            )
        sandbox.run.assert_not_called()

    def test_builds_runspec_from_args(self, tmp_path: Path) -> None:
        """Each kwarg maps to the matching RunSpec field."""
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        runner.launch_prepared(
            broker_context=BrokerContext("project", "task", "default"),
            env={"FOO": "bar"},
            volumes=[],
            image="terok-l1-cli:test",
            command=["bash"],
            name="terok-x",
            task_dir=tmp_path,
            gpus="nvidia,amd",
            memory="4g",
            shm_size="512m",
            cpus="2.0",
            caps=["perfmon"],
            unrestricted=False,
            sealed=True,
            extra_args=["-p", "127.0.0.1:8080:8080"],
        )

        spec = sandbox.run.call_args[0][0]
        assert spec.container_name == "terok-x"
        assert spec.image == "terok-l1-cli:test"
        assert spec.env == {"FOO": "bar"}
        assert spec.command == ("bash",)
        assert spec.task_dir == tmp_path
        assert spec.gpus == (("nvidia", None), ("amd", None))
        assert spec.memory == "4g"
        assert spec.shm_size == "512m"
        assert spec.cpus == "2.0"
        assert spec.caps == ("perfmon",)
        assert spec.unrestricted is False
        assert spec.sealed is True
        assert spec.extra_args == ("-p", "127.0.0.1:8080:8080")

    def test_authored_tiers_reach_runspec(self, tmp_path: Path) -> None:
        """project_allow / override map to the RunSpec t40 / t10 fields."""
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        runner.launch_prepared(
            broker_context=BrokerContext("project", "task", "default"),
            env={},
            volumes=[],
            image="terok-l1-cli:test",
            command=["bash"],
            name="terok-x",
            task_dir=tmp_path,
            project_allow=("github.com",),
            override=("api.foo.com",),
        )

        spec = sandbox.run.call_args[0][0]
        assert spec.project_allow == ("github.com",)
        assert spec.override == ("api.foo.com",)

    def test_annotations_propagate_to_runspec(self, tmp_path: Path) -> None:
        """``annotations`` kwarg lands on RunSpec.annotations (typed channel
        the sandbox validates) — distinct from the freeform *extra_args*."""
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        runner.launch_prepared(
            broker_context=BrokerContext("project", "task", "default"),
            env={},
            volumes=[],
            image="img",
            command=[],
            name="c",
            task_dir=tmp_path,
            annotations={"dossier.meta_path": "/var/lib/terok/tasks/t1.json"},
        )

        spec = sandbox.run.call_args[0][0]
        assert spec.annotations["dossier.meta_path"] == "/var/lib/terok/tasks/t1.json"

    def test_annotations_default_only_sidecar(self, tmp_path: Path) -> None:
        """Omitting *annotations* leaves only the supervisor sidecar pointer.

        Every terok-managed container now carries
        ``terok.sandbox.sidecar=<abspath>`` so the OCI hook can find
        the sidecar JSON; that's the trigger annotation, not caller
        metadata, so it must be present even when the caller passed
        no other annotations.
        """
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        runner.launch_prepared(
            broker_context=BrokerContext("project", "task", "default"),
            env={},
            volumes=[],
            image="img",
            command=[],
            name="c",
            task_dir=tmp_path,
        )

        spec = sandbox.run.call_args[0][0]
        assert set(spec.annotations) == {"terok.sandbox.sidecar"}
        assert spec.annotations["terok.sandbox.sidecar"].endswith("/sidecar/c.json")

    def test_runtime_propagates_to_runspec(self, tmp_path: Path) -> None:
        """``runtime="krun"`` lands on ``RunSpec.runtime`` — the typed channel
        sandbox turns into both podman's ``--runtime`` flag and shield's
        dnsmasq-bind selection.  Without this the orchestrator would still
        have to smuggle ``--runtime krun`` through ``extra_args`` and shield
        would silently fall back to the default-runtime dnsmasq bind."""
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        runner.launch_prepared(
            broker_context=BrokerContext("project", "task", "default"),
            env={},
            volumes=[],
            image="img",
            command=[],
            name="c",
            task_dir=tmp_path,
            runtime="krun",
        )

        spec = sandbox.run.call_args[0][0]
        assert spec.runtime == "krun"

    def test_runtime_defaults_to_none(self, tmp_path: Path) -> None:
        """Omitting ``runtime`` leaves ``RunSpec.runtime`` ``None`` so podman
        falls through to its built-in default."""
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        runner.launch_prepared(
            broker_context=BrokerContext("project", "task", "default"),
            env={},
            volumes=[],
            image="img",
            command=[],
            name="c",
            task_dir=tmp_path,
        )

        spec = sandbox.run.call_args[0][0]
        assert spec.runtime is None

    def test_sealed_defaults_false(self, tmp_path: Path) -> None:
        """Sealed isolation is opt-in — the default must be shared-mode."""
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        runner.launch_prepared(
            broker_context=BrokerContext("project", "task", "default"),
            env={},
            volumes=[],
            image="img",
            command=[],
            name="c",
            task_dir=tmp_path,
        )

        spec = sandbox.run.call_args[0][0]
        assert spec.sealed is False

    def test_hooks_forwarded(self, tmp_path: Path) -> None:
        """Lifecycle hooks are passed through to sandbox.run()."""
        from terok_sandbox import LifecycleHooks

        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)
        hooks = LifecycleHooks(pre_start=lambda: None)

        runner.launch_prepared(
            broker_context=BrokerContext("project", "task", "default"),
            env={},
            volumes=[],
            image="img",
            command=[],
            name="c",
            task_dir=tmp_path,
            hooks=hooks,
        )

        assert sandbox.run.call_args.kwargs["hooks"] is hooks

    def test_gpu_config_error_becomes_build_error(self, tmp_path: Path) -> None:
        """GpuConfigError from sandbox.run() surfaces as BuildError — same
        translation as the run_* entry points, so terok sees one failure type."""
        from terok_sandbox import GpuConfigError

        from terok_executor.container.build import BuildError

        sandbox = _mock_sandbox()
        sandbox.run.side_effect = GpuConfigError("no CDI")
        runner = AgentRunner(sandbox=sandbox)
        broker_context = BrokerContext("project", "task", "default")

        with pytest.raises(BuildError, match="no CDI"):
            runner.launch_prepared(
                broker_context=broker_context,
                env={},
                volumes=[],
                image="img",
                command=[],
                name="c",
                task_dir=tmp_path,
                gpus=True,
            )

    def test_sidecar_identity_propagates(self, tmp_path: Path) -> None:
        """``project_id`` / ``task_id`` / ``dossier_path`` reach the sidecar JSON.

        The OCI prestart hook fires between ``podman create`` and
        ``podman start``, so the supervisor must see the enriched
        identity *before* the container is created — i.e. written
        synchronously from inside ``launch_prepared`` rather than
        rewritten after ``sandbox.run`` returns.
        """
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)
        dossier = tmp_path / "dossier.toml"
        dossier.write_text("")

        with patch("terok_executor.integrations.sandbox.write_sidecar") as write_sidecar:
            runner.launch_prepared(
                broker_context=BrokerContext("project", "task", "default"),
                env={},
                volumes=[],
                image="img",
                command=[],
                name="c",
                task_dir=tmp_path,
                project_id="proj-abc",
                task_id="task-42",
                dossier_path=dossier,
            )

        write_sidecar.assert_called_once()
        kwargs = write_sidecar.call_args.kwargs
        assert kwargs["project_id"] == "proj-abc"
        assert kwargs["task_id"] == "task-42"
        assert kwargs["dossier_path"] == dossier

    def test_sidecar_identity_defaults_to_empty(self, tmp_path: Path) -> None:
        """Standalone runs (no terok above) leave identity blank."""
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        with patch("terok_executor.integrations.sandbox.write_sidecar") as write_sidecar:
            runner.launch_prepared(
                broker_context=BrokerContext("project", "task", "default"),
                env={},
                volumes=[],
                image="img",
                command=[],
                name="c",
                task_dir=tmp_path,
            )

        kwargs = write_sidecar.call_args.kwargs
        assert kwargs["project_id"] == ""
        assert kwargs["task_id"] == ""
        assert kwargs["dossier_path"] is None

    def test_allow_debugger_propagates_to_sidecar(self, tmp_path: Path) -> None:
        """``allow_debugger=True`` reaches ``write_sidecar`` so the supervisor
        children leave themselves ptrace-able."""
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        with patch("terok_executor.integrations.sandbox.write_sidecar") as write_sidecar:
            runner.launch_prepared(
                broker_context=BrokerContext("project", "task", "default"),
                env={},
                volumes=[],
                image="img",
                command=[],
                name="c",
                task_dir=tmp_path,
                allow_debugger=True,
            )

        assert write_sidecar.call_args.kwargs["allow_debugger"] is True

    def test_allow_debugger_defaults_to_hardened(self, tmp_path: Path) -> None:
        """Absent the flag, the sidecar records full hardening (fail-closed)."""
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        with patch("terok_executor.integrations.sandbox.write_sidecar") as write_sidecar:
            runner.launch_prepared(
                broker_context=BrokerContext("project", "task", "default"),
                env={},
                volumes=[],
                image="img",
                command=[],
                name="c",
                task_dir=tmp_path,
            )

        assert write_sidecar.call_args.kwargs["allow_debugger"] is False

    def test_gate_fields_written_when_token_in_env(self, tmp_path: Path) -> None:
        """A ``TEROK_GATE_TOKEN`` in the env wires the gate into the sidecar.

        The supervisor serves the gate in-process, so the launch path
        must carry the mirror base, the token, and the gate port into
        the sidecar whenever the prepared env signals an active gate.
        """
        sandbox = _mock_sandbox()
        cfg = sandbox.config
        runner = AgentRunner(sandbox=sandbox)

        with patch("terok_executor.integrations.sandbox.write_sidecar") as write_sidecar:
            runner.launch_prepared(
                broker_context=BrokerContext("project", "task", "default"),
                env={"TEROK_GATE_TOKEN": "terok-g-cafef00d"},
                volumes=[],
                image="img",
                command=[],
                name="c",
                task_dir=tmp_path,
            )

        kwargs = write_sidecar.call_args.kwargs
        assert kwargs["gate_token"] == "terok-g-cafef00d"
        assert kwargs["gate_base_path"] == str(cfg.gate_base_path)
        # gate_port mirrors the per-container allocation (None in socket mode).
        assert "gate_port" in kwargs
        assert sandbox.run.call_args[0][0].env["TEROK_GATE_SOCKET"] == CONTAINER_GATE_SOCKET

    def test_gate_fields_absent_without_token(self, tmp_path: Path) -> None:
        """No gate token in the env → no gate config in the sidecar."""
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        with patch("terok_executor.integrations.sandbox.write_sidecar") as write_sidecar:
            runner.launch_prepared(
                broker_context=BrokerContext("project", "task", "default"),
                env={},
                volumes=[],
                image="img",
                command=[],
                name="c",
                task_dir=tmp_path,
            )

        kwargs = write_sidecar.call_args.kwargs
        assert kwargs["gate_token"] is None
        assert kwargs["gate_base_path"] is None
        assert kwargs["gate_port"] is None
        assert "TEROK_GATE_SOCKET" not in sandbox.run.call_args[0][0].env


class TestLaunchPreparedSupervisorWiring:
    """Per-container supervisor wiring in ``launch_prepared``.

    Covers the launch-side glue the supervisor refactor added: the
    fail-closed refusal when the sidecar can't be written, the
    per-container TCP-mode env vars, and the ``loopback_ports`` tuple
    shield uses to allow-list the supervisor's listeners.
    """

    def test_sidecar_write_failure_fails_closed(self, tmp_path: Path) -> None:
        """A ``None`` from the sidecar writer refuses the launch.

        A missing sidecar means the supervisor OCI hook never fires, so
        the container would run with no vault / clearance / signer.  The
        launch must raise ``BuildError`` rather than start unsupervised —
        and never reach ``sandbox.run``.
        """
        from terok_executor.container.build import BuildError

        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)
        broker_context = BrokerContext("project", "task", "default")

        with patch(
            "terok_executor.integrations.sandbox.write_sidecar",
            return_value=None,
        ):
            with pytest.raises(BuildError, match="refusing to launch an unsupervised container"):
                runner.launch_prepared(
                    broker_context=broker_context,
                    env={},
                    volumes=[],
                    image="img",
                    command=[],
                    name="c",
                    task_dir=tmp_path,
                )

        sandbox.run.assert_not_called()

    def test_socket_mode_omits_per_container_port_env(self, tmp_path: Path) -> None:
        """Socket mode allocates no TCP ports, so no broker/signer port env vars."""
        sandbox = _mock_sandbox()  # default SandboxConfig() is socket mode
        runner = AgentRunner(sandbox=sandbox)

        runner.launch_prepared(
            broker_context=BrokerContext("project", "task", "default"),
            env={
                "TEROK_TOKEN_BROKER_PORT": "1",
                "TEROK_SSH_SIGNER_PORT": "2",
                "TEROK_GATE_PORT": "3",
            },
            volumes=[],
            image="img",
            command=[],
            name="c",
            task_dir=tmp_path,
        )

        spec = sandbox.run.call_args[0][0]
        assert "TEROK_TOKEN_BROKER_PORT" not in spec.env
        assert "TEROK_SSH_SIGNER_PORT" not in spec.env
        assert "TEROK_GATE_PORT" not in spec.env
        # No TCP listeners → empty loopback allow-list.
        assert spec.loopback_ports == ()

    def test_tcp_mode_injects_per_container_ports(self, tmp_path: Path) -> None:
        """TCP mode carries the per-container broker/signer ports into the env
        and the ``loopback_ports`` tuple — never cfg's host-singleton field.

        Port allocation picks fresh free OS ports each call, so we pin the
        allocator to a fixed [`PerContainerResources`][terok_sandbox.PerContainerResources]
        and assert the launch path threads exactly those values through.
        """
        from terok_sandbox import PerContainerResources, SandboxConfig

        sandbox = _mock_sandbox()
        sandbox.config = SandboxConfig(
            state_dir=tmp_path / "state",
            vault_dir=tmp_path / "credentials",
            services_mode="tcp",
        )
        runner = AgentRunner(sandbox=sandbox)
        fixed = PerContainerResources(
            container_runtime_dir=Path("/run/terok/sandbox/run/c"),
            token_broker_port=51001,
            ssh_signer_port=51002,
            gate_port=51003,
        )

        with patch(
            "terok_executor.integrations.sandbox.allocate_per_container_resources",
            return_value=fixed,
        ):
            runner.launch_prepared(
                broker_context=BrokerContext("project", "task", "default"),
                env={
                    "TEROK_GATE_TOKEN": "terok-g-fixed",
                    "TEROK_GATE_SOCKET": CONTAINER_GATE_SOCKET,
                },
                volumes=[],
                image="img",
                command=[],
                name="c",
                task_dir=tmp_path,
            )

        spec = sandbox.run.call_args[0][0]
        assert spec.env["TEROK_TOKEN_BROKER_PORT"] == "51001"
        assert spec.env["TEROK_SSH_SIGNER_PORT"] == "51002"
        assert spec.env["TEROK_GATE_PORT"] == "51003"
        assert "TEROK_GATE_SOCKET" not in spec.env
        assert all(v.container_path != CONTAINER_RUNTIME_DIR for v in spec.volumes)
        # loopback_ports is the (gate, broker, ssh) listeners, all present in TCP mode.
        assert set(spec.loopback_ports) == {51001, 51002, 51003}
        assert len(spec.loopback_ports) == 3

    def test_tcp_mode_omits_inactive_gate_transport(self, tmp_path: Path) -> None:
        """TCP mode exposes neither gate transport without a gate token."""
        from terok_sandbox import PerContainerResources, SandboxConfig

        sandbox = _mock_sandbox()
        sandbox.config = SandboxConfig(
            state_dir=tmp_path / "state",
            vault_dir=tmp_path / "credentials",
            services_mode="tcp",
        )
        runner = AgentRunner(sandbox=sandbox)
        fixed = PerContainerResources(
            container_runtime_dir=Path("/run/terok/sandbox/run/c"),
            token_broker_port=51101,
            ssh_signer_port=51102,
            gate_port=51103,
        )

        with patch(
            "terok_executor.integrations.sandbox.allocate_per_container_resources",
            return_value=fixed,
        ):
            runner.launch_prepared(
                broker_context=BrokerContext("project", "task", "default"),
                env={
                    "TEROK_GATE_PORT": "3",
                    "TEROK_GATE_SOCKET": CONTAINER_GATE_SOCKET,
                },
                volumes=[],
                image="img",
                command=[],
                name="c",
                task_dir=tmp_path,
            )

        spec = sandbox.run.call_args[0][0]
        assert "TEROK_GATE_PORT" not in spec.env
        assert "TEROK_GATE_SOCKET" not in spec.env
        assert set(spec.loopback_ports) == {51101, 51102}
        assert all(v.container_path != CONTAINER_RUNTIME_DIR for v in spec.volumes)

    def test_run_threads_one_per_container_through_env_and_launch(self, tmp_path: Path) -> None:
        """``_run`` allocates per-container resources ONCE and threads the same
        instance into both env assembly and the launch.

        Regression for CWE-284: previously ``_run`` let ``assemble_container_env``
        compute vault routing (glab ``GITLAB_API_HOST``, base-URL env, broker
        port) off the host-singleton ``cfg.token_broker_port`` while
        ``launch_prepared`` allocated its OWN per-container ports for the
        supervisor binding — so the routing env and the bound ports diverged and
        collided across concurrent containers in TCP mode.  The allocator must
        fire exactly once, and the ``per_container`` env assembly sees must be
        the very instance whose ports the supervisor binds (``loopback_ports``).
        """
        from terok_sandbox import PerContainerResources, SandboxConfig

        import terok_executor.container.env as env_mod

        sandbox = _mock_sandbox()
        sandbox.config = SandboxConfig(
            state_dir=tmp_path / "state",
            vault_dir=tmp_path / "credentials",
            services_mode="tcp",
        )
        runner = AgentRunner(sandbox=sandbox)
        fixed = PerContainerResources(
            container_runtime_dir=Path("/run/terok/sandbox/run/c"),
            token_broker_port=52001,
            ssh_signer_port=52002,
            gate_port=52003,
        )

        seen: dict[str, object] = {}
        real_assemble = env_mod.assemble_container_env

        def _spy_assemble(spec, roster, **kwargs):  # type: ignore[no-untyped-def]
            seen["per_container"] = kwargs.get("per_container")
            seen["vault_transport"] = spec.vault_transport
            return real_assemble(spec, roster, **kwargs)

        with (
            patch(
                "terok_executor.integrations.sandbox.allocate_per_container_resources",
                return_value=fixed,
            ) as alloc,
            patch.object(env_mod, "assemble_container_env", _spy_assemble),
            patch.object(runner, "_ensure_images", return_value="terok-l1-cli:test"),
        ):
            runner.run_headless("claude", None, workspace=tmp_path, prompt="x", follow=False)

        # Allocated exactly once for the whole launch — no second allocation in
        # ``launch_prepared`` that would hand back colliding ports.
        alloc.assert_called_once()
        # Env assembly saw the SAME instance the supervisor binds.
        assert seen["per_container"] is fixed
        assert seen["vault_transport"] == "direct"
        spec = sandbox.run.call_args[0][0]
        # No repository means no gate mirror, so only the broker and signer
        # listeners belong in the allow-list.
        assert set(spec.loopback_ports) == {52001, 52002}

    def test_run_derives_socket_vault_transport_from_sandbox(self, tmp_path: Path) -> None:
        """Standalone socket mode selects socket transport for env assembly."""
        import terok_executor.container.env as env_mod

        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)
        seen: dict[str, str] = {}
        real_assemble = env_mod.assemble_container_env

        def _spy_assemble(spec, roster, **kwargs):  # type: ignore[no-untyped-def]
            seen["vault_transport"] = spec.vault_transport
            return real_assemble(spec, roster, **kwargs)

        with (
            patch.object(env_mod, "assemble_container_env", _spy_assemble),
            patch.object(runner, "_ensure_images", return_value="terok-l1-cli:test"),
        ):
            runner.run_headless("claude", None, workspace=tmp_path, prompt="x", follow=False)

        assert seen["vault_transport"] == "socket"

    def test_socket_mode_adds_read_only_runtime_dir_mount(self, tmp_path: Path) -> None:
        """Socket mode exposes the supervisor runtime tree read-only."""
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        runner.launch_prepared(
            broker_context=BrokerContext("project", "task", "default"),
            env={},
            volumes=[],
            image="img",
            command=[],
            name="c",
            task_dir=tmp_path,
        )

        spec = sandbox.run.call_args[0][0]
        mount = next(v for v in spec.volumes if v.container_path == CONTAINER_RUNTIME_DIR)
        assert mount is not None
        assert mount.read_only is True


class TestWaitForExit:
    """Verify task-level wait facade."""

    def test_returns_container_exit_code(self, fake_podman: Path) -> None:
        """Happy path: ``podman wait`` reports the container's exit code."""
        runner = AgentRunner(sandbox=_mock_sandbox())
        completed = subprocess.CompletedProcess(args=[], returncode=0, stdout="0\n", stderr="")
        with patch("subprocess.run", return_value=completed) as run_mock:
            assert runner.wait_for_exit("terok-x") == 0
        run_mock.assert_called_once()
        args, kwargs = run_mock.call_args
        assert args[0] == [str(fake_podman), "wait", "terok-x"]
        assert kwargs["timeout"] is None

    def test_returns_exit_code_124_distinctly(self) -> None:
        """A container that legitimately exits 124 is returned as 124 —
        not conflated with the wait-timeout signal."""
        runner = AgentRunner(sandbox=_mock_sandbox())
        completed = subprocess.CompletedProcess(args=[], returncode=0, stdout="124\n", stderr="")
        with patch("subprocess.run", return_value=completed):
            assert runner.wait_for_exit("terok-x") == 124

    def test_timeout_raises(self) -> None:
        """``subprocess.TimeoutExpired`` surfaces as [`TimeoutError`][TimeoutError]
        so callers can signal the real exit code separately."""
        runner = AgentRunner(sandbox=_mock_sandbox())
        with patch(
            "subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd=["podman", "wait"], timeout=30.0),
        ):
            with pytest.raises(TimeoutError, match="did not exit within 30"):
                runner.wait_for_exit("terok-x", timeout=30.0)

    def test_podman_wait_failure_raises(self) -> None:
        """Non-zero returncode from ``podman wait`` (e.g. unknown container)
        raises ``RuntimeError`` — never impersonated as a container exit code."""
        runner = AgentRunner(sandbox=_mock_sandbox())
        completed = subprocess.CompletedProcess(
            args=[],
            returncode=125,
            stdout="",
            stderr="Error: no such container terok-x\n",
        )
        with patch("subprocess.run", return_value=completed):
            with pytest.raises(
                RuntimeError, match=r"podman wait .* failed .*returncode=125.*no such container"
            ):
                runner.wait_for_exit("terok-x")

    def test_unexpected_output_raises(self) -> None:
        """Non-numeric stdout raises ``RuntimeError`` with diagnostic context
        instead of leaking an obscure ``ValueError`` from ``int(...)``."""
        runner = AgentRunner(sandbox=_mock_sandbox())
        completed = subprocess.CompletedProcess(
            args=[], returncode=0, stdout="not-a-number\n", stderr=""
        )
        with patch("subprocess.run", return_value=completed):
            with pytest.raises(RuntimeError, match=r"returned unexpected output.*not-a-number"):
                runner.wait_for_exit("terok-x")


class TestLogs:
    """Task-level log retrieval for the 'just show me what ran' case."""

    def test_one_shot_returns_combined_output(self, fake_podman: Path) -> None:
        runner = AgentRunner(sandbox=_mock_sandbox())
        completed = subprocess.CompletedProcess(args=[], returncode=0, stdout="hello\n", stderr="")
        with patch("subprocess.run", return_value=completed) as run_mock:
            out = runner.logs("terok-x", tail=50, timestamps=True, since="1h")
        assert "hello" in out
        args, _ = run_mock.call_args
        assert args[0] == [
            str(fake_podman),
            "logs",
            "--timestamps",
            "--tail",
            "50",
            "--since",
            "1h",
            "terok-x",
        ]

    def test_podman_failure_raises(self) -> None:
        runner = AgentRunner(sandbox=_mock_sandbox())
        completed = subprocess.CompletedProcess(
            args=[], returncode=125, stdout="", stderr="Error: no such container\n"
        )
        with patch("subprocess.run", return_value=completed):
            with pytest.raises(RuntimeError, match=r"returncode=125.*no such container"):
                runner.logs("terok-x")


class TestCaptureLogs:
    """Archival path: stream stdout to a file, succeed-or-clean-up."""

    def test_writes_to_file_on_success(self, tmp_path: Path) -> None:
        runner = AgentRunner(sandbox=_mock_sandbox())
        dest = tmp_path / "container.log"
        completed = subprocess.CompletedProcess(args=[], returncode=0, stderr=b"")
        with patch("subprocess.run", return_value=completed):
            assert runner.capture_logs("terok-x", dest) is True

    def test_failure_removes_dest(self, tmp_path: Path) -> None:
        runner = AgentRunner(sandbox=_mock_sandbox())
        dest = tmp_path / "container.log"
        completed = subprocess.CompletedProcess(
            args=[], returncode=125, stderr=b"Error: no such container\n"
        )
        with patch("subprocess.run", return_value=completed):
            assert runner.capture_logs("terok-x", dest) is False
        assert not dest.exists()

    def test_timeout_returns_false(self, tmp_path: Path) -> None:
        runner = AgentRunner(sandbox=_mock_sandbox())
        dest = tmp_path / "container.log"
        with patch(
            "subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd=["podman"], timeout=60.0),
        ):
            assert runner.capture_logs("terok-x", dest) is False
        assert not dest.exists()

    def test_missing_podman_returns_false(self, tmp_path: Path) -> None:
        runner = AgentRunner(sandbox=_mock_sandbox())
        dest = tmp_path / "container.log"
        with patch("subprocess.run", side_effect=FileNotFoundError):
            assert runner.capture_logs("terok-x", dest) is False
        assert not dest.exists()


class TestStreamLogsProcess:
    """Streaming path: hand the caller a ``Popen`` they can select() on."""

    def test_returns_popen_with_stdout_pipe(self, fake_podman: Path) -> None:
        runner = AgentRunner(sandbox=_mock_sandbox())
        fake_proc = Mock(spec=subprocess.Popen)
        with patch("subprocess.Popen", return_value=fake_proc) as popen_mock:
            proc = runner.stream_logs_process("terok-x", follow=True, tail=100)
        assert proc is fake_proc
        args, kwargs = popen_mock.call_args
        assert args[0] == [str(fake_podman), "logs", "-f", "--tail", "100", "terok-x"]
        assert kwargs["stdout"] is subprocess.PIPE
        assert kwargs["stderr"] is subprocess.PIPE

    def test_merge_stderr_folds_streams(self) -> None:
        runner = AgentRunner(sandbox=_mock_sandbox())
        with patch("subprocess.Popen") as popen_mock:
            runner.stream_logs_process("terok-x", merge_stderr=True)
        assert popen_mock.call_args.kwargs["stderr"] is subprocess.STDOUT

    def test_propagates_file_not_found(self) -> None:
        """Missing podman surfaces as FileNotFoundError so callers can
        render a clear 'podman not installed' message in the TUI."""
        runner = AgentRunner(sandbox=_mock_sandbox())
        with patch("subprocess.Popen", side_effect=FileNotFoundError):
            with pytest.raises(FileNotFoundError):
                runner.stream_logs_process("terok-x", follow=True)


class TestBuildLogsCmd:
    """Flag assembly helper — shared between all three log entry points."""

    def test_all_flags(self, fake_podman: Path) -> None:
        from terok_executor.container.runner import _build_logs_cmd

        cmd = _build_logs_cmd("terok-x", follow=True, tail=10, timestamps=True, since="30m")
        assert cmd == [
            str(fake_podman),
            "logs",
            "-f",
            "--timestamps",
            "--tail",
            "10",
            "--since",
            "30m",
            "terok-x",
        ]

    def test_defaults_produce_minimal_cmd(self, fake_podman: Path) -> None:
        from terok_executor.container.runner import _build_logs_cmd

        assert _build_logs_cmd("terok-x") == [str(fake_podman), "logs", "terok-x"]


class TestGateIntegration:
    """Verify gate wiring in AgentRunner."""

    def test_setup_gate_calls_sandbox(self) -> None:
        sandbox = _mock_sandbox()
        sandbox.mint_gate_token.return_value = "terok-g-tok123"
        sandbox.gate_url.return_value = "http://terok-g-tok123@host:9418/repo"
        runner = AgentRunner(sandbox=sandbox)

        with patch("terok_executor.integrations.sandbox.GitGate") as mock_gate_cls:
            mock_gate = Mock()
            mock_gate_cls.return_value = mock_gate
            url, token = runner._setup_gate("git@github.com:user/repo.git")

        mock_gate.sync.assert_called_once()
        sandbox.mint_gate_token.assert_called_once()
        assert url == "http://terok-g-tok123@host:9418/repo"
        assert token == "terok-g-tok123"

    def test_gate_true_with_git_url_uses_gate(self) -> None:
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        with (
            patch.object(runner, "_ensure_images", return_value="terok-l1-cli:test"),
            patch.object(
                runner,
                "_setup_gate",
                return_value=("http://terok-g-tok@host:9418/repo", "terok-g-tok"),
            ) as mock_gate,
        ):
            runner.run_headless(
                "claude",
                "git@github.com:user/repo.git",
                prompt="test",
                gate=True,
                follow=False,
            )

        # Verify _setup_gate was called with the repo URL
        mock_gate.assert_called_once()
        assert mock_gate.call_args[0][0] == "git@github.com:user/repo.git"

        # Verify the gate URL ended up in the RunSpec env as CODE_REPO and
        # the minted token surfaced as TEROK_GATE_TOKEN for the supervisor.
        spec = sandbox.run.call_args[0][0]
        assert spec.env.get("CODE_REPO") == "http://terok-g-tok@host:9418/repo"
        assert spec.env.get("TEROK_GATE_TOKEN") == "terok-g-tok"

    def test_gate_false_skips_gate(self) -> None:
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        with (
            patch.object(runner, "_ensure_images", return_value="terok-l1-cli:test"),
            patch.object(runner, "_setup_gate") as mock_gate,
        ):
            runner.run_headless(
                "claude",
                "git@github.com:user/repo.git",
                prompt="test",
                gate=False,
                follow=False,
            )

        mock_gate.assert_not_called()
        # CODE_REPO should be the raw URL
        spec = sandbox.run.call_args[0][0]
        assert spec.env.get("CODE_REPO") == "git@github.com:user/repo.git"

    def test_tool_mode_gate_token_reaches_supervisor(self) -> None:
        """Tool-mode (sidecar) runs also wire the minted gate token into the
        supervisor sidecar via ``TEROK_GATE_TOKEN``.

        The tool path assembles its own minimal env (no ``assemble_container_env``),
        so the gate-token wiring is a separate branch from the agent path and
        needs its own coverage.
        """
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        with (
            patch.object(runner, "_ensure_sidecar_image", return_value="terok-l1-sidecar:test"),
            patch.object(runner, "_direct_credential_env", return_value={"GITHUB_TOKEN": "ghp"}),
            patch.object(
                runner,
                "_setup_gate",
                return_value=("http://terok-g-tooltok@host:9418/repo", "terok-g-tooltok"),
            ) as mock_gate,
        ):
            runner.run_tool(
                "coderabbit",
                "git@github.com:user/repo.git",
                gate=True,
                follow=False,
            )

        mock_gate.assert_called_once()
        spec = sandbox.run.call_args[0][0]
        assert spec.env.get("CODE_REPO") == "http://terok-g-tooltok@host:9418/repo"
        assert spec.env.get("TEROK_GATE_TOKEN") == "terok-g-tooltok"


class TestVaultEnv:
    """Verify vault integration (now via env_builder).

    Detailed token injection tests are in test_env_builder.py.
    These tests verify the runner delegates correctly.
    """

    def test_no_credentials_no_tokens_in_run(self, tmp_path: Path) -> None:
        """No stored credentials → no TEROK_TOKEN_BROKER_PORT in the spec.

        Post-supervisor-refactor there's no global vault daemon to
        probe, so token injection is gated only on "is there a routed
        credential in the DB" — an empty per-test DB satisfies that
        without any vault mocks.
        """
        sandbox = _mock_sandbox()
        runner = AgentRunner(sandbox=sandbox)

        with patch.object(runner, "_ensure_images", return_value="terok-l1-cli:test"):
            runner.run_headless("claude", None, workspace=tmp_path, prompt="test", follow=False)

        spec = sandbox.run.call_args[0][0]
        assert "TEROK_TOKEN_BROKER_PORT" not in spec.env


class TestCommandRegistry:
    """Verify the command registry is well-formed."""

    def test_all_commands_have_handlers(self) -> None:
        """Every *leaf* CommandDef must have a handler; groups (children) need none."""
        from terok_executor.commands import COMMANDS

        def _walk_leaves(cmd: object, path: str = "") -> None:
            qualified = f"{path}{cmd.name}"  # type: ignore[attr-defined]
            if cmd.is_group:  # type: ignore[attr-defined]
                for child in cmd.children:  # type: ignore[attr-defined]
                    _walk_leaves(child, f"{qualified} ")
            else:
                assert cmd.handler is not None, (  # type: ignore[attr-defined]
                    f"Leaf command '{qualified}' has no handler"
                )

        for cmd in COMMANDS:
            _walk_leaves(cmd)

    def test_run_command_has_agent_arg(self) -> None:
        from terok_executor.commands import RUN_COMMAND

        arg_names = [a.name for a in RUN_COMMAND.args]
        assert "agent" in arg_names

    def test_commands_exported_from_package(self) -> None:
        from terok_executor import AGENT_COMMANDS

        assert len(AGENT_COMMANDS) >= 5  # run, auth, agents, build, ls, stop


# ---------------------------------------------------------------------------
# Mock helpers
# ---------------------------------------------------------------------------


def _mock_sandbox() -> Mock:
    """Create a mock Sandbox with the right interface."""
    from terok_sandbox import SandboxConfig

    sandbox = Mock()
    sandbox.config = SandboxConfig()
    sandbox.runtime.image.return_value.inspect.return_value = ImageInspection(
        id="image-id", labels={INPUTS_PROTOCOL_LABEL: INPUTS_PROTOCOL}
    )
    sandbox.pre_start_args.return_value = []
    sandbox.stream_logs.return_value = True
    sandbox.wait_for_exit.return_value = 0
    # The interactive-ready hint prints whatever `runtime.container(...).login_command()`
    # returns; give it a list[str] shape so the path through `shlex.join` is exercised
    # without requiring a real podman container handle.
    sandbox.runtime.container.return_value.login_command.return_value = [
        "podman",
        "exec",
        "-it",
        "terok-x",
        "bash",
        "-l",
    ]
    return sandbox


class TestStreamHeadless:
    """``run -p`` relays container output without handing the terminal to the task."""

    def test_streamed_lines_are_terminal_safe(self, capsys: pytest.CaptureFixture[str]) -> None:
        """Controls are escaped, colour is dropped off a terminal, bad bytes are replaced."""
        proc = Mock(
            stdout=[
                b"before\x1b]52;c;cG9pc29u\x07\xc2\x9b2Jafter\r\n",
                b"\x1b[32mok\x1b[0m done\n",
                b"\xff\n",
            ]
        )
        exited = subprocess.CompletedProcess(["podman", "wait", "ctr"], 0, b"0\n", b"")
        with (
            patch("subprocess.Popen", return_value=proc),
            patch("subprocess.run", return_value=exited),
        ):
            AgentRunner._stream_headless("ctr", 1)

        assert capsys.readouterr().out == (
            "before\\x1b]52;c;cG9pc29u\\x07\\x9b2Jafter\nok done\n�\n"
        )
        proc.wait.assert_called_once_with(timeout=1)

    def test_stream_ignores_the_terminal_text_encoding(self) -> None:
        """An ASCII-only stdout still shows non-ASCII task output, as UTF-8 bytes."""
        sink = io.TextIOWrapper(io.BytesIO(), encoding="ascii", errors="strict")
        proc = Mock(stdout=[b"caf\xc3\xa9\n"])
        exited = subprocess.CompletedProcess(["podman", "wait", "ctr"], 0, b"0\n", b"")
        with (
            patch("subprocess.Popen", return_value=proc),
            patch("subprocess.run", return_value=exited),
            patch("sys.stdout", sink),
        ):
            AgentRunner._stream_headless("ctr", 1)

        assert sink.buffer.getvalue() == b"caf\xc3\xa9\n"
