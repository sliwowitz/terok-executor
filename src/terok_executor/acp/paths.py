# SPDX-FileCopyrightText: 2027 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Translate explicitly shared ACP roots, respecting guest mount shadowing.

This is a namespace adapter, not authorization for host filesystem callbacks.
Only the designated workspace is editor-visible; other live mounts still
participate as shadow boundaries so a nested cache cannot inherit its parent's
host mapping. Independent checkouts require a guest-aware client instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath


@dataclass(frozen=True)
class AcpPathBinding:
    """One effective live mount, optionally exposed as an editor workspace."""

    host_path: Path
    container_path: PurePosixPath
    expose_to_editor: bool = False


@dataclass(frozen=True)
class AcpPathMap:
    """Map only verified shared roots, or accept explicit guest-native paths."""

    bindings: tuple[AcpPathBinding, ...] = ()
    guest_only: bool = False

    def to_guest(self, value: str) -> str:
        """Translate an incoming absolute root, refusing unknown or hidden paths."""
        guest_path = _absolute(value)
        if self.guest_only:
            return str(guest_path)
        host_path = Path(value).resolve()
        candidates = sorted(
            (
                binding
                for binding in self.bindings
                if binding.expose_to_editor
                and host_path.is_relative_to(binding.host_path.resolve())
            ),
            key=lambda binding: len(binding.host_path.parts),
            reverse=True,
        )
        for binding in candidates:
            mapped = binding.container_path / host_path.relative_to(binding.host_path.resolve())
            if self._guest_binding(mapped) == binding:
                return str(mapped)
        raise ValueError(f"ACP path is not in the task's shared workspace: {value}")

    def to_host(self, value: str) -> str | None:
        """Translate a guest location, returning ``None`` for guest-only files."""
        guest_path = _absolute(value)
        if self.guest_only:
            return str(guest_path)
        binding = self._guest_binding(guest_path)
        if binding is None or not binding.expose_to_editor:
            return None
        root = binding.host_path.resolve()
        host_path = (root / guest_path.relative_to(binding.container_path)).resolve()
        return str(host_path) if host_path.is_relative_to(root) else None

    def _guest_binding(self, path: PurePosixPath) -> AcpPathBinding | None:
        """Choose the deepest guest mount before considering editor visibility."""
        return max(
            (binding for binding in self.bindings if path.is_relative_to(binding.container_path)),
            key=lambda binding: len(binding.container_path.parts),
            default=None,
        )


def _absolute(value: str) -> PurePosixPath:
    """Reject non-absolute roots and traversal rather than guessing a namespace."""
    path = PurePosixPath(value)
    if not path.is_absolute() or ".." in path.parts or "\0" in value:
        raise ValueError(f"ACP paths must be absolute and contain no traversal: {value}")
    return path
