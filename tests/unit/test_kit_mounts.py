# SPDX-FileCopyrightText: 2027 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Kit storage stays scoped, owner-created and subject to sealed copy policy."""

from __future__ import annotations

import stat
import warnings

import pytest
from terok_util import GuestIdentity

from terok_executor.container.kit_mounts import kit_volumes
from terok_executor.integrations.sandbox import Sharing, VolumeSpec

REPOSITORY = "docker.io/example/tool"
SOURCE = REPOSITORY + "@sha256:" + "a" * 64
DESTINATION = "/home/agent/.data"
GUEST = GuestIdentity("agent", "/home/agent")


def request(kind="host-mount@1", path=DESTINATION, **extra):
    """Produce resolver-shaped input with consumed identity, not self-asserted ownership."""
    return {"type": kind, "path": path, "source": SOURCE, "identity": REPOSITORY, **extra}


def materialize(tmp_path, mounts, *, task="task-one", existing=()):
    """Create only isolated test backing and silence expected compatibility warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return kit_volumes(
            mounts,
            mounts_base=tmp_path / "scope",
            task_dir=tmp_path / task,
            existing=list(existing),
            guest=GUEST,
        )


def test_host_storage_reuses_repository_path_across_tasks_and_versions(tmp_path):
    """A new tag/digest retains the same host-sharing identity within its owner scope."""
    (first,) = materialize(tmp_path, [request()])
    changed = request(source=REPOSITORY + "@sha256:" + "b" * 64)
    (second,) = materialize(tmp_path, [changed], task="task-two")
    assert first.host_path == second.host_path
    assert first.host_path.is_dir()
    assert first.sharing == Sharing.SHARED
    assert not first.live


def test_private_storage_is_scoped_to_task_and_reused_on_container_recreation(tmp_path):
    """No cross-task volume sharing, and no new host backing for stop/start or recreate."""
    mount = request("volume@1")
    (first,) = materialize(tmp_path, [mount])
    (again,) = materialize(tmp_path, [mount])
    (other,) = materialize(tmp_path, [mount], task="task-two")
    assert first.host_path == again.host_path != other.host_path
    assert first.sharing == Sharing.PRIVATE
    assert not first.live


def test_creation_mode_applies_once_and_preserves_existing_content(tmp_path):
    """A Kit upgrade cannot chmod or empty an existing backing directory."""
    (first,) = materialize(tmp_path, [request(mode="0750")])
    assert stat.S_IMODE(first.host_path.stat().st_mode) == 0o750
    marker = first.host_path / "state"
    marker.write_text("retained")
    materialize(tmp_path, [request(mode="0700")])
    assert stat.S_IMODE(first.host_path.stat().st_mode) == 0o750
    assert marker.read_text() == "retained"


def test_nested_requested_mounts_are_parent_first_and_remain_sealable(tmp_path):
    """Intentional nested storage preserves ordinary sandbox overlay/copy semantics."""
    mounts = materialize(tmp_path, [request("volume@1", DESTINATION + "/child"), request()])
    assert [mount.container_path for mount in mounts] == [DESTINATION, DESTINATION + "/child"]
    assert not any(mount.live for mount in mounts)


@pytest.mark.parametrize(
    "destination", ["/workspace", "/workspace/nested", "/run", "/run/terok/sockets"]
)
def test_kit_cannot_obscure_managed_workspace_or_runtime_channels(tmp_path, destination):
    """Only a trusted operator override, not a third-party Kit, can replace managed state."""
    existing = [
        VolumeSpec(tmp_path / "workspace", "/workspace"),
        VolumeSpec(tmp_path / "runtime", "/run/terok"),
    ]
    with pytest.raises(ValueError, match="managed"):
        materialize(tmp_path, [request(path=destination)], existing=existing)
    assert not (tmp_path / "scope").exists()


@pytest.mark.parametrize(
    "update",
    [
        {"tmpfs": True},
        {"mode": "not-octal"},
        {"path": "/a/../b"},
        {"path": "/"},
        {"path": "/data:ro"},
        {"path": "/data\nother"},
        {"path": "/data\rother"},
        {"identity": "forged-owner"},
        {"source": REPOSITORY + ":moving-tag"},
        {"size": "-1g"},
    ],
)
def test_unsupported_or_malformed_storage_fails_before_allocating(tmp_path, update):
    """No fake tmpfs or unsanitized path/identity reaches filesystem operations."""
    with pytest.raises(ValueError):
        materialize(tmp_path, [request(**update)])
    assert not (tmp_path / "scope").exists()


@pytest.mark.parametrize(
    "destination",
    [
        "/workspace",
        "/run",
        "/run/terok",
        "/run/terok/vault",
        "/run/terok-user",
        "/run/terok-wayland",
        "/usr/local/share",
        "/usr/local/share/terok-sandbox/bridges/extra",
    ],
)
def test_reserved_destinations_are_protected_without_preexisting_mounts(tmp_path, destination):
    """Late-added runtime sockets and the operator workspace cannot be hidden by a Kit."""
    with pytest.raises(ValueError, match="managed"):
        materialize(tmp_path, [request(path=destination)])
    assert not (tmp_path / "scope").exists()


def test_workspace_descendant_is_allowed_only_without_managed_workspace_mount(tmp_path):
    """A cache inside the native writable workspace is not an implicit host binding."""
    destination = "/workspace/cache"
    (volume,) = materialize(tmp_path, [request(path=destination)])
    assert volume.container_path == destination
    with pytest.raises(ValueError, match="overlaps managed"):
        materialize(
            tmp_path,
            [request(path=destination)],
            existing=[VolumeSpec(tmp_path / "workspace", "/workspace")],
        )


def test_backing_symlink_is_not_followed(tmp_path):
    """Do not chmod or mount a different directory substituted at the backing leaf."""
    (mount,) = materialize(tmp_path, [request()])
    mount.host_path.rmdir()
    other = tmp_path / "unrelated"
    other.mkdir(mode=0o755)
    mount.host_path.symlink_to(other, target_is_directory=True)
    with pytest.raises(ValueError, match="backing directory"):
        materialize(tmp_path, [request(mode="0700")])
    assert stat.S_IMODE(other.stat().st_mode) == 0o755


def test_size_and_sealed_semantics_are_explicit_warnings(tmp_path):
    """Acceptance of directory backing is not a quota or upstream persistence claim."""
    with pytest.warns(RuntimeWarning) as recorded:
        kit_volumes(
            [request("volume@1", size="1g")],
            mounts_base=tmp_path / "scope",
            task_dir=tmp_path / "task",
            existing=[],
            guest=GUEST,
        )
    messages = [str(warning.message) for warning in recorded]
    assert any("no quota or capacity guarantee" in message for message in messages)
    assert any("sealed mode uses private copies" in message for message in messages)
