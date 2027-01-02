# SPDX-FileCopyrightText: 2027 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Materialize selected Kit storage within native ownership and isolation scopes.

Kit requests choose guest destinations, never host paths. Host-shared backing
is keyed by consumed repository and destination; private volumes by the task
and destination. Neither opts out of sealed copying. Consequently sealed mode
does not promise Kit host-sharing or write-back/persistence across recreation.
"""

from __future__ import annotations

import hashlib
import os
import re
import warnings
from pathlib import Path, PurePosixPath
from typing import Any

from terok_util import GuestIdentity

from ..bindings import WORKSPACE_MOUNT
from ..integrations.sandbox import Sharing, VolumeSpec, validate_host_mount_target

_HOST_STORAGE = "kit-host"
_TASK_STORAGE = "kit-volumes"
_MODE = re.compile(r"0?[0-7]{3,4}")
_REPOSITORY = re.compile(
    r"[a-z0-9.-]+(?::[0-9]+)?/[a-z0-9]+(?:[._-]+[a-z0-9]+)*(?:/[a-z0-9]+(?:[._-]+[a-z0-9]+)*)*"
)
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")


def kit_volumes(
    mounts: list[dict[str, Any]],
    *,
    mounts_base: Path,
    task_dir: Path,
    existing: list[VolumeSpec],
    guest: GuestIdentity,
) -> list[VolumeSpec]:
    """Return only new Kit volumes after validating all requests and managed overlaps.

    Backing is owned by the operator's process, never host-chowned to a guest
    UID. The runtime's user mapping makes it available to ``guest``. Initial
    mode applies only to newly created directories; reopening preserves data
    and permissions. Unsupported tmpfs fails before creating any directories.
    """
    if guest.uid <= 0 or guest.gid <= 0:
        raise ValueError("Kit storage requires a non-root workload identity")
    selected = [_request(mount, mounts_base, task_dir) for mount in mounts]
    destinations = [target for _, target, _, _, _ in selected]
    if len(set(destinations)) != len(destinations):
        raise ValueError("Duplicate Kit storage destinations")
    for destination in destinations:
        if PurePosixPath(WORKSPACE_MOUNT).is_relative_to(destination):
            raise ValueError(f"Kit storage overlaps managed workspace: {destination}")
        validate_host_mount_target(str(destination))
        for volume in existing:
            protected = PurePosixPath(volume.container_path)
            if destination.is_relative_to(protected) or protected.is_relative_to(destination):
                raise ValueError(
                    f"Kit storage {destination} overlaps managed destination {protected}"
                )
    volumes = []
    for host_path, destination, sharing, mode, size in sorted(
        selected, key=lambda item: len(item[1].parts)
    ):
        if size:
            warnings.warn(
                f"Kit volume {destination} requests size {size}; native directory backing enforces no quota or capacity guarantee",
                RuntimeWarning,
                stacklevel=2,
            )
        _directory(host_path, mode)
        volumes.append(VolumeSpec(host_path, str(destination), sharing=sharing))
    if volumes:
        warnings.warn(
            "Kit storage follows terok isolation: sealed mode uses private copies without write-back; Kit sharing and persistence across recreation are not guaranteed there",
            RuntimeWarning,
            stacklevel=2,
        )
    return volumes


def _request(
    mount: dict[str, Any], mounts_base: Path, task_dir: Path
) -> tuple[Path, PurePosixPath, str, int, str | None]:
    """Validate the resolved identity and guest path before allocating host state."""
    kind = mount.get("type")
    if kind not in {"volume@1", "host-mount@1"}:
        raise ValueError(f"Unsupported Kit storage type: {kind!r}")
    if mount.get("tmpfs"):
        raise ValueError("Kit tmpfs storage is not implemented")
    raw_path = mount.get("path")
    if not isinstance(raw_path, str):
        raise ValueError("Kit storage requires a guest path")
    destination = PurePosixPath(raw_path)
    if (
        not destination.is_absolute()
        or raw_path == "/"
        or str(destination) != raw_path
        or ".." in destination.parts
        or any(char in raw_path for char in ":\0\n\r")
    ):
        raise ValueError(f"Kit storage requires a canonical non-root guest path: {raw_path!r}")
    identity, source = mount.get("identity"), mount.get("source")
    if not isinstance(identity, str) or not isinstance(source, str):
        raise ValueError("Kit storage identity and source must be strings")
    expected = source if source.startswith("/") else source.split("@", 1)[0]
    if identity != expected:
        raise ValueError("Kit storage identity must match its consumed source")
    if source.startswith("/"):
        if (
            source != identity
            or str(Path(identity)) != identity
            or ".." in Path(identity).parts
            or "\0" in identity
        ):
            raise ValueError("Invalid local Kit storage identity")
    elif not _REPOSITORY.fullmatch(identity) or not _DIGEST.fullmatch(source.partition("@")[2]):
        raise ValueError(
            "Kit storage requires a pinned registry source or local descriptor identity"
        )
    raw_mode = mount.get("mode", "0700")
    if not isinstance(raw_mode, str) or not _MODE.fullmatch(raw_mode):
        raise ValueError("Kit storage mode must be an octal string")
    size = mount.get("size")
    if size is not None and (
        not isinstance(size, str) or not re.fullmatch(r"[1-9][0-9]*[kKmMgGtT]?", size)
    ):
        raise ValueError("Kit storage size must be a positive size")
    key = hashlib.sha256(f"{identity}\0{raw_path}".encode()).hexdigest()
    shared = kind == "host-mount@1"
    root = mounts_base if shared else task_dir
    host_path = root.resolve() / (_HOST_STORAGE if shared else _TASK_STORAGE) / key
    return (
        host_path,
        destination,
        Sharing.SHARED if shared else Sharing.PRIVATE,
        int(raw_mode, 8),
        size,
    )


def _directory(path: Path, mode: int) -> None:
    """Set initial permissions without following a forged backing-directory symlink."""
    path.parent.parent.mkdir(parents=True, exist_ok=True)
    if path.parent.is_symlink():
        raise ValueError(f"Kit backing root must not be a symlink: {path.parent}")
    path.parent.mkdir(mode=0o700, exist_ok=True)
    try:
        path.mkdir(mode=0o700)
        created = True
    except FileExistsError:
        created = False
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            if created:
                os.fchmod(descriptor, mode)
        finally:
            os.close(descriptor)
    except OSError as exc:
        raise ValueError(f"Kit backing directory is unavailable: {path}") from exc
