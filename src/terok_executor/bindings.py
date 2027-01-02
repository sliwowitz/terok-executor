# SPDX-FileCopyrightText: 2027 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Operator-selected host bindings, independent of image and agent configuration.

Sources belong to the operator, never to the task's cleanup lifecycle. Resolve
them before launch and retain the resolved selection when recreating a task.
Explicit bindings remain live even when other task state is copied in sealed mode.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any

from terok_executor.integrations.sandbox import Sharing, VolumeSpec, validate_host_mount_target

WORKSPACE_MOUNT = "/workspace"
"""Guest destination of the designated task workspace."""


@dataclass(frozen=True)
class HostBindings:
    """Live host workspace and additional files or directories chosen by the operator."""

    workspace: Path | None = None
    volumes: tuple[VolumeSpec, ...] = ()

    @classmethod
    def resolve(
        cls,
        workspace: Path | str | None = None,
        volumes: Sequence[str] = (),
        *,
        base_dir: Path | None = None,
    ) -> HostBindings:
        """Resolve existing sources and validate ``HOST:CONTAINER[:ro,rw,z,Z]`` binds.

        Relative sources resolve from *base_dir* when supplied, otherwise the
        current directory. Relabeling is opt-in because it changes host metadata even on read-only
        binds. Missing sources fail rather than creating a different checkout.
        """
        result = cls(
            _source_path(workspace, directory=True, base_dir=base_dir)
            if workspace is not None
            else None,
            tuple(_parse_volume(value, base_dir=base_dir) for value in volumes),
        )
        result.validate()
        return result

    @classmethod
    def restore(cls, saved: Mapping[str, Any]) -> HostBindings:
        """Reload a resolved selection, refusing sources removed since task creation."""
        return cls.resolve(saved.get("workspace"), saved.get("volumes", ()))

    def metadata(self) -> dict[str, Any]:
        """Return the resolved selection for host-owned task metadata."""
        return {
            "workspace": str(self.workspace) if self.workspace is not None else None,
            "workspace_container_path": WORKSPACE_MOUNT,
            "volumes": [volume.to_mount_arg() for volume in self.volumes],
        }

    def validate(self) -> None:
        """Reject missing sources and ambiguous destinations before creating a container."""
        destinations = {WORKSPACE_MOUNT}
        if self.workspace is not None:
            _source_path(self.workspace, directory=True)
        for volume in self.volumes:
            _source_path(volume.host_path)
            target = _destination(volume.container_path)
            validate_host_mount_target(target)
            if target in destinations:
                raise ValueError(f"Duplicate host binding destination: {target}")
            destinations.add(target)

    def apply(self, managed: Sequence[VolumeSpec]) -> tuple[VolumeSpec, ...]:
        """Add live operator binds without obscuring managed runtime or agent channels."""
        self.validate()
        for volume in self.volumes:
            target = PurePosixPath(_destination(volume.container_path))
            for existing in managed:
                protected = PurePosixPath(existing.container_path)
                if str(protected) == WORKSPACE_MOUNT:
                    continue
                if target.is_relative_to(protected) or protected.is_relative_to(target):
                    raise ValueError(
                        f"Host binding {target} overlaps managed destination {protected}"
                    )
        volumes = list(managed)
        if self.workspace is not None:
            volumes = [v for v in volumes if v.container_path != WORKSPACE_MOUNT]
            volumes.append(
                VolumeSpec(
                    _source_path(self.workspace, directory=True),
                    WORKSPACE_MOUNT,
                    sharing=Sharing.NONE,
                    live=True,
                )
            )
        volumes.extend(
            replace(
                volume,
                host_path=_source_path(volume.host_path),
                container_path=_destination(volume.container_path),
                live=True,
            )
            for volume in self.volumes
        )
        return tuple(sorted(volumes, key=lambda v: len(PurePosixPath(v.container_path).parts)))


def _source_path(
    value: str | Path, *, directory: bool = False, base_dir: Path | None = None
) -> Path:
    """Resolve a host source without creating or changing it."""
    path = Path(value).expanduser()
    if base_dir is not None and not path.is_absolute():
        path = base_dir / path
    path = path.resolve(strict=True)
    if not (path.is_dir() if directory else path.is_dir() or path.is_file()):
        raise ValueError(
            f"Host binding source must be a {'directory' if directory else 'file or directory'}: {path}"
        )
    if any(char in str(path) for char in ":\n\r\0"):
        raise ValueError(f"Host binding source cannot contain volume delimiters: {path}")
    return path


def _destination(value: str) -> str:
    """Require an unambiguous absolute guest path."""
    path = PurePosixPath(value)
    if not path.is_absolute() or not path.name or ".." in path.parts:
        raise ValueError(f"Host binding destination must be an absolute non-root path: {value}")
    if any(char in value for char in ":\n\r\0"):
        raise ValueError(f"Invalid host binding destination: {value!r}")
    return "/" + str(path).lstrip("/")


def _parse_volume(value: str, *, base_dir: Path | None = None) -> VolumeSpec:
    """Parse the deliberately small operator bind syntax."""
    parts = value.split(":")
    if len(parts) not in (2, 3) or not all(parts):
        raise ValueError(f"Expected HOST:CONTAINER[:ro,rw,z,Z], got {value!r}")
    options = parts[2].split(",") if len(parts) == 3 else []
    if (
        set(options) - {"ro", "rw", "z", "Z"}
        or len(options) != len(set(options))
        or {"ro", "rw"} <= set(options)
        or {"z", "Z"} <= set(options)
    ):
        raise ValueError(f"Unsupported or conflicting host binding options: {value!r}")
    return VolumeSpec(
        _source_path(parts[0], base_dir=base_dir),
        _destination(parts[1]),
        read_only="ro" in options,
        sharing=Sharing.SHARED
        if "z" in options
        else Sharing.PRIVATE
        if "Z" in options
        else Sharing.NONE,
        live=True,
    )


__all__ = ["HostBindings", "WORKSPACE_MOUNT"]
