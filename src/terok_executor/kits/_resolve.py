# SPDX-FileCopyrightText: 2027 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Read a local Kit set and resolve its published overlays without executing code."""

from __future__ import annotations

import platform
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from ._arguments import arguments, expand, merge_env
from ._capabilities import compose
from ._dependencies import order
from ._registry import read_image
from ._types import KitPlan, Unit

_DESCRIPTOR_ANNOTATION = "vnd.docker.sandbox.kit.descriptor"
_MAX_DESCRIPTOR_BYTES = 1024 * 1024
_DESCRIPTOR_FIELDS = {
    "schemaVersion",
    "displayName",
    "author",
    "description",
    "sourceUrl",
    "iconUrl",
    "version",
    "licenses",
    "kind",
    "provides",
    "requires",
    "integrates",
    "conflicts",
    "capabilities",
    "args",
    "build",
    "dockerfile",
    "kits",
}
_ARCHITECTURES = {"x86_64": "amd64", "amd64": "amd64", "aarch64": "arm64", "arm64": "arm64"}


def resolve_kit(
    path: Path,
    *,
    base_provides: Mapping[str, str] | None = None,
    base_env: Mapping[str, str] | None = None,
) -> KitPlan:
    """Resolve public v3 mixins onto a caller-owned native workload.

    Local sets and declaration-only mixins are accepted. Content recipes and
    workload images are intentionally not interpreted. ``base_provides`` and
    ``base_env`` are facts supplied by the selected native base, never inferred
    from host tools, environment, an agent name, or a requested dependency.
    """
    path = path.resolve()
    descriptor = _decode(path.read_bytes(), str(path))
    if (
        descriptor.get("build")
        or descriptor.get("dockerfile")
        or path.with_suffix(".dockerfile").exists()
    ):
        raise ValueError(
            f"{path}: local content recipes are unsupported; publish a mixin or use a set"
        )
    architecture = _ARCHITECTURES.get(platform.machine().lower())
    if architecture is None:
        raise ValueError(f"Unsupported Kit platform: linux/{platform.machine()}")
    local_values, local_exports = arguments(descriptor.get("args", {}), {})
    local = _expanded_unit(str(path), descriptor, local_values, local_exports)
    units = []
    seen = set()
    for item in descriptor.get("kits", []):
        if (
            not isinstance(item, dict)
            or set(item) - {"ref", "digest", "args"}
            or not isinstance(item.get("ref"), str)
        ):
            raise ValueError(f"{path}: kits entries require ref and optional digest/args")
        supplied = _set_arguments(item.get("args", {}), local_values)
        image, manifest, config = read_image(item["ref"], item.get("digest"), architecture)
        if image in seen:
            raise ValueError(f"{path}: duplicate Kit content reference {image}")
        seen.add(image)
        annotations = manifest.get("annotations", {})
        raw = annotations.get(_DESCRIPTOR_ANNOTATION) if isinstance(annotations, dict) else None
        if not isinstance(raw, str):
            raise ValueError(f"{image}: missing published Kit descriptor annotation")
        child = _decode(raw.encode(), image, published=True)
        values, child_exports = arguments(child.get("args", {}), supplied)
        unit = _expanded_unit(image, child, values, child_exports, image=image)
        unit.reference = item["ref"]
        unit.env = _image_env(config, image)
        units.append(unit)
    units.append(local)
    ordered, provides = order(units, base_provides or {})
    image_env: dict[str, str] = dict(base_env or {})
    exports: dict[str, str] = {}
    for unit in ordered:
        contribution = dict(unit.env)
        if "PATH" in contribution:
            if "PATH" not in image_env:
                raise ValueError(
                    f"{unit.source}: native base_env PATH is required for additive mixin PATH"
                )
            paths = [*image_env["PATH"].split(":"), *contribution.pop("PATH").split(":")]
            image_env["PATH"] = ":".join(dict.fromkeys(paths))
        merge_env(image_env, contribution)
        merge_env(exports, unit.exports)
    # Create-time exports overlay image defaults; contradictory exports fail above.
    environment = {**(base_env or {}), **image_env, **exports}
    for unit in ordered:
        unit.descriptor["capabilities"] = expand(
            unit.descriptor.get("capabilities", []), "env", environment
        )
    return compose(ordered, provides, {**image_env, **exports})


def _decode(raw: bytes, source: str, *, published: bool = False) -> dict[str, Any]:
    """Validate the supported descriptor envelope before any registry or build action."""
    if len(raw) > _MAX_DESCRIPTOR_BYTES:
        raise ValueError(f"{source}: Kit descriptor exceeds the size limit")
    try:
        descriptor = YAML(typ="safe").load(raw)
    except YAMLError as exc:
        raise ValueError(f"{source}: invalid Kit YAML: {exc}") from exc
    if not isinstance(descriptor, dict) or descriptor.get("schemaVersion") != "3":
        raise ValueError(f"{source}: expected a schemaVersion: '3' Kit descriptor")
    if not all(isinstance(key, str) for key in descriptor):
        raise ValueError(f"{source}: Kit fields must have string names")
    if unknown := set(descriptor) - _DESCRIPTOR_FIELDS:
        raise ValueError(f"{source}: unknown Kit fields {sorted(unknown)}")
    if descriptor.get("kind") not in ({"mixin"} if published else {"mixin", "set"}):
        raise ValueError(
            f"{source}: only mixin overlays are supported; the executor owns the workload"
        )
    if descriptor["kind"] == "set" and not descriptor.get("kits"):
        raise ValueError(f"{source}: a Kit set must name its kits")
    for field in ("provides", "requires", "integrates", "conflicts", "licenses"):
        if not isinstance(descriptor.get(field, []), list) or not all(
            isinstance(item, str) for item in descriptor.get(field, [])
        ):
            raise ValueError(f"{source}: {field} must be a list of strings")
    for field in ("kits", "capabilities"):
        if not isinstance(descriptor.get(field, []), list):
            raise ValueError(f"{source}: {field} must be a list")
    if not isinstance(descriptor.get("args", {}), dict):
        raise ValueError(f"{source}: args must be a map")
    if "version" in descriptor and not isinstance(descriptor["version"], str):
        raise ValueError(f"{source}: version must be a string")
    return descriptor


def _expanded_unit(
    source: str,
    descriptor: dict[str, Any],
    values: dict[str, str],
    exports: dict[str, str],
    *,
    image: str | None = None,
) -> Unit:
    """Expand execution declarations, not the retained source recipe of a published set."""
    descriptor = dict(descriptor)
    for field in ("provides", "requires", "integrates", "conflicts", "capabilities"):
        descriptor[field] = expand(descriptor.get(field, []), "args", values)
    return Unit(source, descriptor, image=image, exports=exports)


def _set_arguments(supplied: dict[str, str], values: dict[str, str]) -> dict[str, str]:
    """Re-export local arguments as strings before the child applies its own constraints."""
    if not isinstance(supplied, dict) or not all(
        isinstance(value, str) for value in supplied.values()
    ):
        raise ValueError("kits[].args must map names to strings")
    return {name: expand(value, "args", values, typed=False) for name, value in supplied.items()}


def _image_env(config: dict[str, Any], source: str) -> dict[str, str]:
    """Read additive image environment; standalone mixin launch settings do not compose."""
    image = config.get("config") or {}
    if not isinstance(image, dict):
        raise ValueError(f"{source}: OCI config must be an object")
    if image.get("Volumes"):
        raise ValueError(
            f"{source}: OCI VOLUME metadata is not implemented; use Kit storage capabilities"
        )
    env: dict[str, str] = {}
    for entry in image.get("Env") or []:
        if not isinstance(entry, str) or "=" not in entry or "\0" in entry:
            raise ValueError(f"{source}: invalid OCI environment entry")
        name, value = entry.split("=", 1)
        if not name:
            raise ValueError(f"{source}: empty OCI environment name")
        merge_env(env, {name: value})
    return env
