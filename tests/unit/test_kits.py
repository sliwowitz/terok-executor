# SPDX-FileCopyrightText: 2027 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Kit resolution is declarative, closed-set, and independent of agent-specific code."""

from __future__ import annotations

import json

import pytest
from ruamel.yaml import YAML

from terok_executor.kits import _resolve as resolver, resolve_kit

PREFIX = "com.docker.sandbox/"
ANNOTATION = "vnd.docker.sandbox.kit.descriptor"
GUEST_HOME = "/home/agent"
GUEST_DATA = f"{GUEST_HOME}/.tool"
REGISTRY = "registry.example.test"


def cap(kind, config=None, **extra):
    """Construct an ordinary synthetic capability, not copied upstream hooks."""
    return {"type": PREFIX + kind, **({"config": config} if config is not None else {}), **extra}


@pytest.fixture
def kit(tmp_path, monkeypatch):
    """Resolve in-memory registry metadata through real set/arg/capability composition."""
    images = {}
    path = tmp_path / "set.yaml"
    monkeypatch.setattr(resolver.platform, "machine", lambda: "x86_64")

    def fetch(ref, digest, architecture):
        assert architecture == "amd64"
        descriptor, environment, options = images[ref]
        name = ref.split(":")[0]
        pinned = name + "@sha256:" + f"{list(images).index(ref) + 1:064x}"
        return (
            pinned,
            {"annotations": {ANNOTATION: json.dumps(descriptor)}},
            {"config": {"Env": environment, **options}},
        )

    monkeypatch.setattr(resolver, "read_image", fetch)

    def create(descriptor=None, remote=(), **kwargs):
        images.clear()
        refs = []
        for index, item in enumerate(remote):
            name = item.get("ref", f"{REGISTRY}/tool-{index}:1.0")
            images[name] = (
                {"schemaVersion": "3", "kind": "mixin", **item.get("descriptor", {})},
                item.get("env", []),
                item.get("config", {}),
            )
            refs.append({"ref": name, **({"args": item["args"]} if "args" in item else {})})
        document = {
            "schemaVersion": "3",
            "kind": "set" if refs else "mixin",
            **({"kits": refs} if refs else {}),
            **(descriptor or {}),
        }
        with path.open("w") as stream:
            YAML().dump(document, stream)
        return resolve_kit(path, **kwargs)

    return create


def test_dependency_order_and_complete_acp_command_are_not_agent_specific(kit):
    """An adapter listed first still composes after the program it requires."""
    plan = kit(
        remote=[
            {
                "descriptor": {
                    "provides": ["adapter@1"],
                    "requires": ["tool >= 2.0"],
                    "capabilities": [
                        cap(
                            "acp@1",
                            {
                                "agent": "com.docker.kit/tool",
                                "command": ["tool-acp", "--stdio"],
                                "env": {"MODE": "full"},
                            },
                        ),
                        cap("lifecycle@1", {"startup": [{"command": "echo adapter"}]}),
                    ],
                }
            },
            {
                "descriptor": {
                    "provides": ["tool@2.10"],
                    "capabilities": [
                        cap("lifecycle@1", {"startup": [{"command": ["echo", "tool"]}]})
                    ],
                }
            },
        ]
    )
    assert "/tool-1@" in plan.sources[0]
    assert plan.acp == {
        "tool": {"command": ["tool-acp", "--stdio"], "env": {"MODE": "full"}, "protocolVersion": 1}
    }
    assert [hook["command"] for hook in plan.lifecycle["startup"]] == [
        ["echo", "tool"],
        ["sh", "-c", "echo adapter"],
    ]
    assert plan.lifecycle["startup"][0]["source"] == plan.sources[0]


def test_published_build_args_are_not_requested_again_and_create_args_expand(kit):
    """Build metadata is immutable; local create defaults re-export into child inputs."""
    plan = kit(
        {"args": {"model": {"default": "small"}}},
        remote=[
            {
                "args": {"choice": "${{ kit.args.model }}"},
                "descriptor": {
                    "args": {
                        "version": {"required": True, "buildArg": "VERSION"},
                        "choice": {"required": True, "enum": ["small", "large"], "env": "MODEL"},
                    },
                    "provides": ["tool@2.1"],
                    "capabilities": [
                        cap(
                            "lifecycle@1",
                            {
                                "install": [
                                    {
                                        "command": "echo '${{ kit.args.choice }}' \"$HOME\"",
                                        "user": "agent",
                                        "env": ["MODEL"],
                                    }
                                ]
                            },
                        )
                    ],
                },
            }
        ],
    )
    assert plan.env["MODEL"] == "small"
    assert plan.lifecycle["install"][0]["command"] == ["sh", "-c", "echo 'small' \"$HOME\""]


@pytest.mark.parametrize(
    "declarations,supplied,match",
    [
        ({"x": {"required": True}}, {}, "Missing required"),
        ({"x": {"enum": ["a"]}}, {"x": "b"}, "enum"),
        ({"x": {"pattern": "[a-z]+"}}, {"x": "123"}, "pattern"),
        ({"x": {"pattern": "["}}, {"x": "a"}, "pattern"),
        ({"x": {"enum": "a"}}, {"x": "a"}, "enum"),
        ({"x": {"required": "yes"}}, {}, "required"),
        ({1: {}}, {}, "Kit argument"),
        ({}, {"typo": "value"}, "Undeclared"),
        ({"x": {"buildArg": "X"}}, {"x": "1"}, "published build"),
        ({"x": {}}, {"x": "${{ kit.env.HOME }}"}, "literal"),
    ],
)
def test_invalid_create_args_fail_before_hooks(kit, declarations, supplied, match):
    """Inputs are validated rather than creating scripts with unresolved holes."""
    with pytest.raises(ValueError, match=match):
        kit(remote=[{"args": supplied, "descriptor": {"args": declarations}}])


def test_only_guest_environment_expands_and_shell_vars_remain_literal(kit, monkeypatch):
    """Host HOME is never a fallback for kit.env.HOME."""
    monkeypatch.setenv("HOME", "/host-must-not-leak")
    descriptor = {
        "capabilities": [
            cap(
                "lifecycle@1",
                {"files": [{"path": "${{ kit.env.HOME }}/config", "content": "$HOME"}]},
            )
        ]
    }
    with pytest.raises(ValueError, match="Unresolved kit.env.HOME"):
        kit(descriptor)
    plan = kit(descriptor, base_env={"HOME": GUEST_HOME})
    assert plan.lifecycle["files"][0]["path"] == GUEST_HOME + "/config"
    assert plan.lifecycle["files"][0]["content"] == "$HOME"
    assert plan.lifecycle["files"][0]["overwrite"] is True


def test_whole_argument_can_supply_typed_config(kit):
    """A false argument reaches a boolean capability field, not the string 'false'."""
    plan = kit(
        {
            "args": {"replace": {"default": "false"}},
            "capabilities": [
                cap(
                    "lifecycle@1",
                    {
                        "files": [
                            {
                                "path": GUEST_DATA + "/config",
                                "content": "initial",
                                "overwrite": "${{ kit.args.replace }}",
                            }
                        ]
                    },
                )
            ],
        }
    )
    assert plan.lifecycle["files"][0]["overwrite"] is False


def test_tmpfs_is_not_claimed_as_implemented_storage(kit):
    """Optional tmpfs is declined atomically; required tmpfs is a functional gap."""
    request = cap("volume@1", {"path": GUEST_DATA, "tmpfs": True})
    with pytest.raises(ValueError, match="tmpfs"):
        kit({"capabilities": [request]})
    plan = kit({"capabilities": [{**request, "optional": True}]})
    assert not plan.mounts
    assert plan.selections[0]["selected"] is False


def test_image_environment_conflicts_and_path_append_are_explicit(kit):
    """PATH is additive; other image variables never silently pick a winner."""
    remote = [
        {
            "env": ["PATH=/opt/tool/bin:/usr/bin", "TOOL_HOME=" + GUEST_DATA],
            "config": {"Entrypoint": ["standalone"], "User": "1000", "WorkingDir": GUEST_HOME},
        }
    ]
    plan = kit(remote=remote, base_env={"PATH": "/usr/bin:/bin"})
    assert plan.env["PATH"] == "/usr/bin:/bin:/opt/tool/bin"
    with pytest.raises(ValueError, match="base_env PATH"):
        kit(remote=remote)
    with pytest.raises(ValueError, match="Conflicting Kit environment"):
        kit(remote=[{"env": ["X=a"]}, {"env": ["X=b"]}])


def test_create_exports_override_defaults_but_not_one_another(kit):
    """All create exports agree even when they legitimately overlay an image default."""
    image = {
        "env": ["MODE=image"],
        "descriptor": {"args": {"mode": {"default": "create", "env": "MODE"}}},
    }
    assert kit(remote=[image]).env["MODE"] == "create"
    with pytest.raises(ValueError, match="Conflicting Kit environment"):
        kit(remote=[image, {"descriptor": {"args": {"mode": {"default": "other", "env": "MODE"}}}}])


def test_base_capabilities_are_caller_facts_not_guessed_tools(kit):
    """A second agent can state tool/library requirements without agent-specific code."""
    remote = [
        {"descriptor": {"provides": ["other-agent@1"], "requires": ["jq", "glibc>=2.17, <3"]}}
    ]
    with pytest.raises(ValueError, match="unsatisfied requirement"):
        kit(remote=remote)
    assert kit(remote=remote, base_provides={"jq": "", "glibc": "2.39"}).provides == {
        "other-agent": "1"
    }
    with pytest.raises(ValueError, match="not satisfied"):
        kit(remote=remote, base_provides={"jq": "", "glibc": "2.9"})


@pytest.mark.parametrize(
    "remote,match",
    [
        (
            [
                {"descriptor": {"provides": ["tool@1"]}},
                {"descriptor": {"provides": ["com.docker.kit/tool@1"]}},
            ],
            "duplicate provider",
        ),
        ([{"descriptor": {"provides": ["tool@1"], "conflicts": ["tool"]}}], "conflicts"),
        (
            [
                {"descriptor": {"provides": ["a"], "requires": ["b"]}},
                {"descriptor": {"provides": ["b"], "requires": ["a"]}},
            ],
            "cycle",
        ),
        (
            [
                {"descriptor": {"provides": ["tool@1"]}},
                {"descriptor": {"integrates": ["tool >= 2"]}},
            ],
            "not satisfied",
        ),
    ],
)
def test_dependency_incoherence_is_not_a_partial_success(kit, remote, match):
    """Required functionality and contradictory content are never security warnings."""
    with pytest.raises(ValueError, match=match):
        kit(remote=remote)


def test_integrates_absence_is_allowed_and_consumed_tag_wins_version_fallback(kit):
    """Reference version takes precedence over a stale descriptor fallback."""
    plan = kit(
        remote=[
            {
                "ref": f"{REGISTRY}/tool:3.2",
                "descriptor": {"provides": ["tool"], "version": "1", "integrates": ["absent>=5"]},
            }
        ]
    )
    assert plan.provides["tool"] == "3.2"


def test_optional_credentials_are_candidates_not_grants_or_sentinels(kit):
    """Installing multiple clients does not select multiple host accounts."""
    plan = kit(
        {
            "capabilities": [
                cap(
                    "credential@1",
                    {"service": "provider", "phase": "runtime", "apiKey": {"name": "REAL_SECRET"}},
                    optional=True,
                )
            ]
        }
    )
    assert plan.credential_services == ("provider",)
    assert not plan.env and not plan.grants
    assert plan.selections[0]["selected"] is False
    assert "native broker" in plan.warnings[0]
    with pytest.raises(ValueError, match="required capability unavailable"):
        kit({"capabilities": [cap("credential@1", {"service": "provider", "phase": "runtime"})]})


def test_optional_group_is_atomic_and_retains_source(kit):
    """Declining one group member cannot accidentally retain its setup or mounts."""
    group = {
        "group": {
            "optional": True,
            "capabilities": [
                cap("lifecycle@1", {"install": [{"command": "must-not-run"}]}),
                cap("unknown@1"),
            ],
        },
        "source": {"kit": "publisher-claim", "path": "capabilities[0]"},
    }
    plan = kit({"capabilities": [group]})
    assert not plan.lifecycle["install"]
    assert not plan.selections[0]["selected"]
    assert plan.selections[0]["publisher_source"]["kit"] == "publisher-claim"
    group["group"]["optional"] = False
    with pytest.raises(ValueError, match="required capability unavailable"):
        kit({"capabilities": [group]})


def test_http_security_adaptation_is_visible_and_not_reported_as_enforcement(kit):
    """HTTP paths, deny and phase restrictions do not block the runnable prototype."""
    plan = kit(
        {
            "capabilities": [
                cap(
                    "network-policy@2",
                    {
                        "install": {"allow": ["install.example:443"]},
                        "runtime": {
                            "allow": [
                                {
                                    "hosts": ["api.example:443"],
                                    "methods": ["GET"],
                                    "paths": ["/v1/**"],
                                }
                            ],
                            "deny": ["api.example:443"],
                        },
                    },
                )
            ]
        }
    )
    assert plan.grants == ("api.example:443", "install.example:443")
    assert "not enforced" in plan.warnings[0]


@pytest.mark.parametrize(
    "host",
    [
        "api.example:0",
        "api.example:65536",
        "api.example:abc",
        "api.example:",
        "api.example:443:80",
        "api.example:４４３",
        "api..example",
        "-api.example",
        "api.example-",
        "api.example:443\n+other.example",
        "api.example %marker=x",
    ],
)
def test_malformed_network_requests_cannot_reach_native_policy(kit, host):
    """Reject invalid ports, labels and native policy syntax before a grant is returned."""
    with pytest.raises(ValueError, match="Kit network"):
        kit({"capabilities": [cap("network-policy@1", {"runtime": {"allow": [host]}})]})


def test_localhost_and_global_wildcards_are_recorded_but_not_granted(kit):
    """Kit loopback is not shield's special permission to reach a host localhost service."""
    plan = kit(
        {
            "capabilities": [
                cap(
                    "network-policy@1",
                    {
                        "runtime": {
                            "allow": [
                                "LOCALHOST:443",
                                "localhost.:8000",
                                "*.localhost",
                                "*",
                                "**:443",
                                "API.EXAMPLE:00443",
                                "*.example.org",
                            ]
                        }
                    },
                )
            ]
        }
    )
    assert plan.grants == ("*.example.org", "api.example:443")
    assert any("does not grant Kit localhost or global wildcard" in item for item in plan.warnings)


def test_storage_types_and_provenance_are_not_collapsed(kit):
    """Stable consumed repository, not publisher's source claim, identifies shared backing."""
    plan = kit(
        remote=[
            {
                "descriptor": {
                    "capabilities": [
                        cap(
                            "host-mount@1",
                            {"path": GUEST_DATA, "mode": "0700"},
                            source={"kit": "not-the-owner", "path": "x"},
                        ),
                        cap("volume@1", {"path": GUEST_DATA + "-private", "size": "1g"}),
                    ]
                }
            }
        ]
    )
    assert [mount["type"] for mount in plan.mounts] == ["host-mount@1", "volume@1"]
    assert plan.mounts[0]["identity"] == f"{REGISTRY}/tool-0"
    with pytest.raises(ValueError, match="duplicate storage"):
        kit(
            {
                "capabilities": [
                    cap("volume@1", {"path": GUEST_DATA}),
                    cap("host-mount@1", {"path": GUEST_DATA}),
                ]
            }
        )
    with pytest.raises(ValueError, match="Unknown Kit"):
        kit({"capabilities": [cap("host-mount@1", {"path": GUEST_DATA, "hostPath": "/host"})]})


def test_lifecycle_files_preserve_mode_overwrite_and_reject_duplicate_paths(kit):
    """The runner receives all file semantics, not just embedded text."""
    file = {"path": GUEST_DATA + "/config", "content": "body", "mode": "0600", "overwrite": False}
    plan = kit({"capabilities": [cap("lifecycle@1", {"files": [file]})]})
    assert all(plan.lifecycle["files"][0][key] == value for key, value in file.items())
    with pytest.raises(ValueError, match="Duplicate lifecycle file"):
        kit({"capabilities": [cap("lifecycle@1", {"files": [file, file]})]})


def test_background_lifecycle_is_explicitly_deferred(kit):
    """Do not claim runnable daemon semantics without process supervision."""
    lifecycle = cap("lifecycle@1", {"startup": [{"command": "daemon", "background": True}]})
    with pytest.raises(ValueError, match="background lifecycle"):
        kit({"capabilities": [lifecycle]})
    lifecycle["optional"] = True
    assert not kit({"capabilities": [lifecycle]}).lifecycle["startup"]


def test_identical_acp_restatements_merge_but_different_commands_conflict(kit):
    """String shell form and its explicit argv equivalent have identical semantics."""
    descriptor = {
        "provides": ["tool@1"],
        "capabilities": [cap("acp@1", {"agent": "tool", "command": "exec tool-acp"})],
    }
    remote = [
        {"descriptor": descriptor},
        {
            "descriptor": {
                "capabilities": [
                    cap("acp@1", {"agent": "tool", "command": ["sh", "-c", "exec tool-acp"]})
                ]
            }
        },
    ]
    assert len(kit(remote=remote).acp) == 1
    remote[1]["descriptor"]["capabilities"][0]["config"]["command"] = ["different"]
    with pytest.raises(ValueError, match="conflicting ACP"):
        kit(remote=remote)


@pytest.mark.parametrize(
    "descriptor,match",
    [
        ({"kind": "workload"}, "executor owns"),
        ({"build": "FROM scratch"}, "content recipes"),
        ({"dockerfile": "custom.Dockerfile"}, "content recipes"),
        ({"typo": True}, "unknown Kit fields"),
        ({"version": 2}, "version must be a string"),
        ({"capabilities": [cap("unknown@1")]}, "required capability"),
        ({"capabilities": [cap("volume@1", {"path": "/a/../b"})]}, "canonical"),
    ],
)
def test_unsupported_content_and_required_behavior_fail_honestly(kit, descriptor, match):
    """No parser-only success for behavior the build or runtime does not implement."""
    with pytest.raises(ValueError, match=match):
        kit(descriptor)


def test_published_set_recipe_is_provenance_not_a_second_dependency_pull(kit):
    """A published mixin already contains its recorded build/set content."""
    plan = kit(
        remote=[
            {
                "descriptor": {
                    "kits": [{"ref": "must-not-fetch"}],
                    "build": "retained authoring history",
                    "provides": ["tool@1"],
                }
            }
        ]
    )
    assert len(plan.sources) == 1


def test_local_set_can_declare_native_base_capability_without_fake_content(kit):
    """A trusted local declaration can document a custom base's explicit tool contract."""
    plan = kit(
        {"provides": ["local-tool@3"]},
        remote=[{"descriptor": {"requires": ["local-tool>=2"], "provides": ["agent@1"]}}],
    )
    assert plan.provides == {"agent": "1", "local-tool": "3"}
