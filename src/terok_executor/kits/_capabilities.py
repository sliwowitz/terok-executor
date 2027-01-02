# SPDX-FileCopyrightText: 2027 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Select atomic Kit requests and lower only behavior the native runner implements."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import PurePosixPath
from typing import Any

from ._dependencies import normalize
from ._types import KitPlan, Unit

_PREFIX = "com.docker.sandbox/"
_SUPPORTED = {
    "lifecycle@1",
    "network-policy@1",
    "network-policy@2",
    "volume@1",
    "host-mount@1",
    "acp@1",
}
_CAP_FIELDS = {"type", "name", "description", "optional", "config", "source"}
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_MODE = re.compile(r"0?[0-7]{3,4}")
_HOST_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_HOST = re.compile(rf"(?:\*\.)?{_HOST_LABEL}(?:\.{_HOST_LABEL})*")
_MAX_PORT = 65535


def compose(units: list[Unit], provides: dict[str, str], env: dict[str, str]) -> KitPlan:
    """Produce runnable contributions, keeping skipped groups and their reasons visible."""
    lifecycle: dict[str, list[dict[str, Any]]] = {"install": [], "startup": [], "files": []}
    acp: dict[str, dict[str, Any]] = {}
    mounts: dict[str, dict[str, Any]] = {}
    files: set[str] = set()
    grants: set[str] = set()
    services: set[str] = set()
    warnings: list[str] = []
    selections: list[dict[str, Any]] = []
    for unit in units:
        for path, entry in _selected(unit, warnings, selections, services):
            kind = entry["type"].removeprefix(_PREFIX)
            config = entry.get("config", {})
            at = f"{unit.source} {path}"
            if kind == "lifecycle@1":
                _lifecycle(config, lifecycle, files, unit.source, path)
            elif kind in {"volume@1", "host-mount@1"}:
                mount = _mount(kind, config, unit.source)
                if mount["path"] in mounts:
                    raise ValueError(f"{at}: duplicate storage destination {mount['path']}")
                mounts[mount["path"]] = mount
            elif kind.startswith("network-policy@"):
                allowed, declined = _network(config, kind)
                grants.update(allowed)
                warnings.append(
                    f"{at}: experimental network adaptation unions install/runtime allow hosts; deny, HTTP constraints and phase isolation are not enforced"
                )
                if declined:
                    warnings.append(
                        f"{at}: native policy does not grant Kit localhost or global wildcard requests: {', '.join(sorted(declined))}"
                    )
            elif kind == "acp@1":
                agent, endpoint = _acp(config)
                if agent not in provides:
                    warnings.append(f"{at}: ACP ignored because agent {agent} is not provided")
                    selections[-1].setdefault("ignored", []).append(
                        {"path": path, "reason": "agent is absent from composed provides"}
                    )
                    continue
                if agent in acp and acp[agent] != endpoint:
                    raise ValueError(f"{at}: conflicting ACP endpoint for {agent}")
                acp[agent] = endpoint
    return KitPlan(
        sources=tuple(unit.image for unit in units if unit.image),
        env=env,
        provides=provides,
        acp=acp,
        lifecycle=lifecycle,
        grants=tuple(sorted(grants)),
        mounts=tuple(mounts.values()),
        warnings=tuple(warnings),
        credential_services=tuple(sorted(services)),
        selections=tuple(selections),
    )


def _selected(
    unit: Unit, warnings: list[str], records: list[dict], services: set[str]
) -> Iterator[tuple[str, dict]]:
    """Evaluate every member first; an optional group contributes all or nothing."""
    items = unit.descriptor.get("capabilities", [])
    _validate_items(items)
    for index, item in enumerate(items):
        path = f"capabilities[{index}]"
        group = item.get("group")
        entries = group["capabilities"] if group else [item]
        optional = (group or item).get("optional", False)
        decisions = [_decision(entry) for entry in entries]
        for entry in entries:
            if entry["type"] == _PREFIX + "credential@1":
                service = entry.get("config", {}).get("service")
                if isinstance(service, str):
                    services.add(service)
        selected = all(accepted for accepted, _ in decisions)
        reason = "; ".join(reason for accepted, reason in decisions if not accepted)
        record = {
            "source": unit.source,
            "path": path,
            "selected": selected,
            "reason": reason or "implemented native behavior",
            "types": [entry["type"] for entry in entries],
        }
        if "source" in item:
            record["publisher_source"] = item["source"]
        records.append(record)
        if not selected:
            if not optional:
                raise ValueError(f"{unit.source} {path}: required capability unavailable: {reason}")
            warnings.append(f"{unit.source} {path}: optional request skipped: {reason}")
            continue
        for member, entry in enumerate(entries):
            yield (f"{path}.group.capabilities[{member}]" if group else path), entry


def _decision(entry: dict) -> tuple[bool, str]:
    """Separate semantic support from an experimental network-security adaptation."""
    kind = entry["type"].removeprefix(_PREFIX)
    if not entry["type"].startswith(_PREFIX) or kind not in _SUPPORTED:
        return (
            False,
            "native broker does not select stock credential delivery"
            if kind == "credential@1"
            else f"unsupported {entry['type']}",
        )
    config = entry.get("config", {})
    if kind == "volume@1" and config.get("tmpfs"):
        return False, "tmpfs storage is not implemented"
    if kind == "lifecycle@1":
        if "interactive" in config:
            return False, "mixin interactive launch tails are not implemented"
        startup = config.get("startup", [])
        if not isinstance(startup, list) or not all(isinstance(hook, dict) for hook in startup):
            raise ValueError("lifecycle startup must be a list of hooks")
        if any(type(hook.get("background", False)) is not bool for hook in startup):
            raise ValueError("lifecycle background must be boolean")
        if any(hook.get("background") for hook in startup):
            return False, "background lifecycle supervision is not implemented"
    if kind == "acp@1" and config.get("protocolVersion", 1) != 1:
        return False, "only ACP protocol major 1 is implemented"
    return True, ""


def _validate_items(items: list[dict], *, grouped: bool = False) -> None:
    """Enforce ordinary/group grammar and singleton arity in each declaration block."""
    singletons = set()
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Kit capabilities must be objects")
        if "group" in item:
            if grouped or set(item) - {"group", "source"}:
                raise ValueError("Kit groups cannot nest or carry ordinary capability fields")
            group = item["group"]
            _keys(group, {"name", "description", "optional", "capabilities"}, "group")
            if type(group.get("optional", False)) is not bool:
                raise ValueError("Kit group optional must be boolean")
            if not isinstance(group.get("capabilities"), list) or not group["capabilities"]:
                raise ValueError("Kit group requires nonempty capabilities")
            _validate_items(group["capabilities"], grouped=True)
            continue
        _keys(item, _CAP_FIELDS - ({"optional"} if grouped else set()), "capability")
        kind = item.get("type", "")
        if not isinstance(kind, str) or not re.fullmatch(
            r"[a-z0-9.-]+/[a-z0-9-]+@[1-9][0-9]*", kind
        ):
            raise ValueError(f"Invalid Kit capability type: {kind!r}")
        if type(item.get("optional", False)) is not bool:
            raise ValueError("Kit capability optional must be boolean")
        if not isinstance(item.get("config", {}), dict):
            raise ValueError("Kit capability config must be an object")
        singleton = (
            "network-policy"
            if kind in {_PREFIX + "network-policy@1", _PREFIX + "network-policy@2"}
            else kind
        )
        if singleton == "network-policy" or kind == _PREFIX + "lifecycle@1":
            if singleton in singletons:
                raise ValueError(f"Duplicate singleton Kit capability: {kind}")
            singletons.add(singleton)


def _lifecycle(config: dict, result: dict, files: set[str], source: str, path: str) -> None:
    """Retain hook boundaries, environment allowlists and file-write semantics."""
    _keys(config, {"install", "startup", "files"}, "lifecycle")
    if not any(config.values()):
        raise ValueError("Empty lifecycle capability")
    for phase in ("install", "startup", "files"):
        if not isinstance(config.get(phase, []), list):
            raise ValueError(f"lifecycle.{phase} must be a list")
        for index, entry in enumerate(config.get(phase, [])):
            if phase == "files":
                _keys(
                    entry, {"path", "content", "mode", "overwrite", "description"}, "lifecycle file"
                )
                destination = _path(entry.get("path"))
                if destination in files:
                    raise ValueError(f"Duplicate lifecycle file: {destination}")
                files.add(destination)
                if (
                    not isinstance(entry.get("content"), str)
                    or type(entry.get("overwrite", True)) is not bool
                ):
                    raise ValueError("lifecycle files require string content and boolean overwrite")
                _mode(entry)
                resolved = {**entry, "overwrite": entry.get("overwrite", True)}
            else:
                _keys(
                    entry,
                    {"command", "user", "env", "description"}
                    | ({"background"} if phase == "startup" else set()),
                    "lifecycle hook",
                )
                environment = entry.get("env", [])
                if not isinstance(environment, list) or not all(
                    isinstance(name, str) and _ENV_NAME.fullmatch(name) for name in environment
                ):
                    raise ValueError("lifecycle hook env must list variable names")
                if "user" in entry and not isinstance(entry["user"], str):
                    raise ValueError("lifecycle hook user must be a string")
                resolved = {**entry, "command": _command(entry.get("command")), "env": environment}
            result[phase].append(
                {**resolved, "source": source, "location": f"{path}.config.{phase}[{index}]"}
            )


def _mount(kind: str, config: dict, source: str) -> dict:
    """Keep private volumes distinct from host-shared directories and host choices."""
    _keys(config, {"path", "mode"} | ({"size", "tmpfs"} if kind == "volume@1" else set()), kind)
    _path(config.get("path"))
    _mode(config)
    if "tmpfs" in config and type(config["tmpfs"]) is not bool:
        raise ValueError("Kit volume tmpfs must be boolean")
    if "size" in config and (
        not isinstance(config["size"], str)
        or not re.fullmatch(r"[1-9][0-9]*[kKmMgGtT]?", config["size"])
    ):
        raise ValueError("Kit volume size must be a positive size")
    repository = source if source.startswith("/") else source.split("@", 1)[0]
    return {**config, "type": kind, "source": source, "identity": repository}


def _network(config: dict, kind: str) -> tuple[set[str], set[str]]:
    """Project requested allow hosts while explicitly disclaiming restrictive parity."""
    _keys(config, {"install", "runtime"}, kind)
    grants: set[str] = set()
    declined: set[str] = set()
    for phase in config.values():
        _keys(phase, {"allow", "deny"}, "network phase")
        for action, entries in phase.items():
            if not isinstance(entries, list):
                raise ValueError("Network allow/deny must be lists")
            for entry in entries:
                if isinstance(entry, str):
                    hosts = [entry]
                else:
                    if kind != "network-policy@2":
                        raise ValueError("Structured HTTP restrictions require network-policy@2")
                    _keys(entry, {"hosts", "methods", "paths"}, "HTTP rule")
                    hosts = entry.get("hosts", [])
                    if not isinstance(hosts, list) or not hosts:
                        raise ValueError("HTTP rule requires hosts")
                for value in hosts:
                    host, blocked = _network_host(value)
                    if action == "allow":
                        (declined if blocked else grants).add(host)
    return grants, declined


def _network_host(value: Any) -> tuple[str, bool]:
    """Normalize the supported host grammar without creating native host-service grants."""
    if not isinstance(value, str):
        raise ValueError(f"Invalid Kit network host: {value!r}")
    host, separator, port = value.partition(":")
    if separator and (not port.isascii() or not port.isdigit() or not 1 <= int(port) <= _MAX_PORT):
        raise ValueError(f"Invalid Kit network port: {value!r}")
    host = host.lower().removesuffix(".")
    if host not in {"*", "**"} and (len(host) > 253 or not _HOST.fullmatch(host)):
        raise ValueError(f"Unsupported or invalid Kit network host: {value!r}")
    blocked = host in {"*", "**", "localhost"} or host.endswith(".localhost")
    return host + (f":{int(port)}" if separator else ""), blocked


def _acp(config: dict) -> tuple[str, dict]:
    """Canonicalize complete commands so identical restatements reconcile."""
    _keys(config, {"agent", "command", "env", "protocolVersion"}, "ACP")
    agent = normalize(config.get("agent", ""))
    env = config.get("env", {})
    if not isinstance(env, dict) or not all(
        isinstance(name, str)
        and _ENV_NAME.fullmatch(name)
        and isinstance(value, str)
        and "\0" not in value
        for name, value in env.items()
    ):
        raise ValueError("ACP env must map environment names to strings")
    return agent, {
        "command": _command(config.get("command")),
        "env": env,
        "protocolVersion": config.get("protocolVersion", 1),
    }


def _command(command: Any) -> list[str]:
    """A string explicitly requests a guest shell; list argv never does."""
    argv = ["sh", "-c", command] if isinstance(command, str) and command.strip() else command
    if (
        not isinstance(argv, list)
        or not argv
        or not all(isinstance(arg, str) and "\0" not in arg for arg in argv)
        or not argv[0].strip()
    ):
        raise ValueError("Kit hook/ACP command must be nonempty string or argv")
    return argv


def _keys(value: dict, allowed: set[str], kind: str) -> None:
    """Refuse unknown fields rather than silently dropping requested behavior."""
    if not isinstance(value, dict):
        raise ValueError(f"Kit {kind} must be an object")
    if unknown := set(value) - allowed:
        raise ValueError(f"Unknown Kit {kind} fields: {sorted(unknown)}")


def _path(value: Any) -> str:
    """Require a canonical guest destination; no host source can enter this contract."""
    if not isinstance(value, str) or not value.startswith("/") or value == "/" or "\0" in value:
        raise ValueError(f"Kit destination must be an absolute non-root path: {value!r}")
    if str(PurePosixPath(value)) != value or ".." in PurePosixPath(value).parts:
        raise ValueError(f"Kit destination must be canonical: {value!r}")
    return value


def _mode(config: dict) -> None:
    """Validate requested initial guest permissions without applying host chmod."""
    if "mode" in config and (
        not isinstance(config["mode"], str) or not _MODE.fullmatch(config["mode"])
    ):
        raise ValueError("Kit mode must be an octal string")
