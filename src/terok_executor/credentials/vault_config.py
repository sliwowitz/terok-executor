# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Patches provider config files to route API traffic through the vault.

Applies ``shared_config_patch`` from the YAML roster after authentication
and — crucially — on every task start.  Writes vault URLs / socket paths
(not secrets) to provider config files so agents route traffic through the
vault instead of hitting upstream directly with phantom tokens.

Patch values are Jinja templates over three variables:

- ``{{ vault_url }}``     — HTTP URL the container should reach the vault on.
- ``{{ vault_tls_url }}`` — the same vault over TLS, for clients that refuse plain HTTP.
- ``{{ vault_socket }}``  — filesystem path of a Unix socket the container can
  connect to for the vault.

Any other name fails the patch rather than landing in the config verbatim.

The concrete values are mode-dependent (socket vs TCP transport) and
resolved centrally — agent YAMLs only need to reference the tokens.
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from terok_util import (
    UnsafePathError,
    open_untrusted_directory,
    read_untrusted_bytes,
    remove_untrusted_file,
    write_untrusted_bytes,
)

if TYPE_CHECKING:
    from jinja2 import Environment

    from terok_executor.integrations.sandbox import VolumeSpec
    from terok_executor.roster.loader import AgentRoster

_logger = logging.getLogger(__name__)

_MANAGED_CONFIG_FILENAME = ".terok-managed-config.json"
"""Sidecar file that records config values last written by terok."""

_MAX_SHARED_CONFIG_BYTES = 4 * 1024 * 1024

_MANAGED_CONFIG_VERSION = 1
"""Schema version for :data:`_MANAGED_CONFIG_FILENAME`."""


class ConfigPatchError(RuntimeError):
    """Raised when a shared config patch fails and the task must not start."""


@dataclass(frozen=True, slots=True)
class VaultLocation:
    """Vault addresses that the resolver returns for container clients.

    The resolver returns every field for every transport. The ``url`` field is the
    loopback URL, and ``tls_url`` the TLS bridge in front of it. The ``socket``
    field is ``LOOPBACK_BRIDGE_SOCKET``.
    """

    url: str
    """Base URL an in-container HTTP client should use (always non-empty)."""

    socket: str
    """Filesystem path for a Unix-socket-speaking HTTP client."""

    tls_url: str
    """Base URL for a client that insists on https — the TLS bridge in front of ``url``."""


def _credential_type_overlay(patch: dict, credential_type: str | None) -> dict:
    """Fold ``by_credential_type[credential_type]`` over the base ``toml_set``.

    A provider whose vault endpoint depends on *how* it was authenticated — codex
    routes OAuth/ChatGPT-subscription traffic to the ChatGPT backend but an API
    key to the ``/v1`` API — declares the mode-specific keys under
    ``by_credential_type``.  This merges the entry for the actually stored
    credential type into ``toml_set``.  Returns *patch* unchanged when it carries
    no overlay or the type has no entry (the base ``toml_set`` then applies).
    """
    overlays = patch.get("by_credential_type")
    if not overlays or credential_type not in overlays:
        return patch
    return {**patch, "toml_set": {**patch.get("toml_set", {}), **overlays[credential_type]}}


def _stored_credential_type(credential_set: str, cred_key: str) -> str | None:
    """Return the ``type`` of the credential stored for *cred_key*, or ``None``.

    Reads the vault credential DB the way token injection does; soft-fails to
    ``None`` so the caller can fall back to the route's declared default.
    """
    from terok_executor.integrations.sandbox import SandboxConfig

    try:
        db = SandboxConfig().open_credential_db()
    except Exception:
        _logger.warning("Vault DB unavailable for credential-type config overlay")
        return None
    try:
        record = db.load_credential(credential_set, cred_key)
    finally:
        db.close()
    return record.get("type") if record else None


def _resolve_patch(patch: dict, route: Any, cred_key: str, credential_set: str) -> dict:
    """Resolve *patch* against the stored credential type when it has an overlay.

    *cred_key* is the credential's DB key (the route's ``credential_provider``).
    Falls back to the route's declared ``credential_type`` if the stored type
    can't be read, so the endpoint is never left unset.
    """
    if "by_credential_type" not in patch:
        return patch
    ctype = _stored_credential_type(credential_set, cred_key) or route.credential_type
    return _credential_type_overlay(patch, ctype)


def write_vault_config(name: str, credential_set: str = "default") -> None:
    """Apply an entry's ``provider.config_patch`` from the YAML roster after auth.

    Patches a TOML or YAML config file in the entry's shared config dir to
    redirect API traffic through the vault.  *name* is the auth-provider name
    (agent OR tool — e.g. ``gh``); the patch rides on the entry's vault route
    (sourced from its ``provider:`` binding).  No provider-specific code needed.
    *credential_set* selects which stored credential's type drives a
    ``by_credential_type`` overlay (codex's ChatGPT-backend vs ``/v1`` routing).
    """
    from terok_executor.roster import AgentRoster

    roster = AgentRoster.shared()
    auth_info = roster.auth_providers.get(name)
    if not auth_info:
        return
    cred_key = auth_info.credential_provider or name
    route = roster.vault_routes.get(cred_key)
    patch = route.shared_config_patch if route else None
    if not patch:
        return
    patch = _resolve_patch(patch, route, cred_key, credential_set)

    from terok_executor.integrations.sandbox import SandboxConfig
    from terok_executor.paths import mounts_dir

    # Shared-mount patches are host-singletons (one file per agent, mounted
    # into every container).  Use the cfg's singleton broker port —
    # per-container ports would need per-container config files, which is a
    # deeper refactor.
    location = resolve_vault_location(SandboxConfig().token_broker_port)

    config_path, _records = _write_patch(mounts_dir() / auth_info.host_dir_name, patch, location)
    print(f"Vault config written to {config_path}")


def apply_shared_config_patches(
    roster: AgentRoster,
    mounts_base: Path,
    *,
    providers: frozenset[str] | None = None,
    disabled_providers: frozenset[str] | None = None,
    credential_set: str = "default",
) -> None:
    """Reconcile ``shared_config_patch`` for enabled and disabled providers.

    Called during task start so shared mount directories (which may have
    been recreated empty) always contain the correct vault addresses.
    Idempotent: safe to call on every launch.  Disabled providers have
    previously managed values removed only when the live config still
    matches the sidecar value terok wrote last time; user-edited values
    are preserved and ownership is dropped.

    Args:
        roster: Loaded agent roster.
        mounts_base: Shared config mount root.
        providers:
            ``None`` means "all providers with a patch".  An empty set
            disables patching entirely.  A non-empty set restricts
            patching to that provider subset.
        disabled_providers:
            Provider subset whose previously managed patch values should
            be reconciled away.  ``None`` removes nothing; callers pass an
            explicit set when a feature mode disables provider routing.

    Raises [`ConfigPatchError`][terok_executor.credentials.vault_config.ConfigPatchError] on failure — callers must not start
    the container if vault routing cannot be established.
    """
    # Config patches are a delivery concern keyed by the *auth-provider* name —
    # agent OR tool (tools like ``gh`` aren't in ``roster.agents``, so iterating
    # agents would silently skip their patches).  The patch rides on the entry's
    # vault route (sourced from its provider binding); apply it to the entry's
    # own shared config dir.  ``providers`` / ``disabled_providers`` filter by
    # that name.
    all_patches: dict[str, tuple[str, dict]] = {}
    for name, auth_info in roster.auth_providers.items():
        route = roster.vault_routes.get(auth_info.credential_provider or name)
        patch = route.shared_config_patch if route else None
        if patch:
            all_patches[name] = (auth_info.host_dir_name, patch)

    disabled = disabled_providers or frozenset()
    patched = {
        name: spec
        for name, spec in all_patches.items()
        if (providers is None or name in providers) and name not in disabled
    }

    for name, (host_dir, _patch) in all_patches.items():
        if name not in disabled:
            continue
        with _failure_as_patch_error(f"Failed to remove vault config patch for {name}"):
            _remove_managed_patch_values(mounts_base / host_dir, name)
            _logger.debug("Removed managed config patch for disabled agent %s", name)

    if not patched:
        return

    from terok_executor.integrations.sandbox import SandboxConfig

    # See note in ``write_vault_config`` — shared mounts force a
    # singleton port here regardless of per-container allocation.
    location = resolve_vault_location(SandboxConfig().token_broker_port)

    for name, (host_dir, patch) in patched.items():
        with _failure_as_patch_error(
            f"Failed to apply vault config patch for {name} (file={patch.get('file')!r})"
        ):
            cred_key = roster.auth_providers[name].credential_provider or name
            route = roster.vault_routes[cred_key]
            patch = _resolve_patch(patch, route, cred_key, credential_set)
            shared_dir = mounts_base / host_dir
            config_path, records = _write_patch(shared_dir, patch, location)
            _record_managed_patch_values(shared_dir, name, patch["file"], records)
            _logger.debug("Applied config patch for %s → %s", name, config_path)


def codex_kit_volumes(
    roster: AgentRoster,
    mounts_base: Path,
    task_dir: Path,
    *,
    providers: frozenset[str] | None = None,
    disabled_providers: frozenset[str] = frozenset(),
    credential_set: str = "default",
    broker_api_key: bool = False,
) -> list[VolumeSpec]:
    """Keep Codex preferences shared, but endpoints and daemon state task-private.

    The image shim passes routing values to the real CLI at every invocation,
    including ACP's app-server. No enabled task rewrites the shared profile.
    Explicitly disabling routing retains the existing exact-match removal of
    previously managed values; user edits are never removed as managed state.
    """
    from terok_executor.guest import CODEX_KIT_HOME, CODEX_KIT_TASK_CONFIG
    from terok_executor.integrations.sandbox import Sharing, VolumeSpec

    auth = roster.auth_providers["codex"]
    shared = mounts_base / auth.host_dir_name
    private = task_dir / "codex-private"
    values: dict[str, object] = {}
    with _failure_as_patch_error("Failed to prepare task-private Codex Kit configuration"):
        with open_untrusted_directory(shared, create=True):
            pass
        # Terok gates the subscription route separately. An issued API-key
        # grant still needs the native broker when OAuth was not opted in.
        credential = auth.credential_provider or "codex"
        api_key = (
            broker_api_key
            and "codex" in disabled_providers
            and _stored_credential_type(credential_set, credential) == "api_key"
        )
        if "codex" in disabled_providers and not api_key:
            _remove_managed_patch_values(shared, "codex")
        elif api_key or providers is None or "codex" in providers:
            route = roster.vault_routes.get(credential)
            if route and route.shared_config_patch:
                patch = _resolve_patch(route.shared_config_patch, route, credential, credential_set)
                if patch.get("file") != "config.toml" or "toml_table" in patch:
                    raise ConfigPatchError(
                        "Codex Kit requires top-level config.toml route settings"
                    )
                values = {
                    key: _substitute(value, resolve_vault_location())
                    for key, value in patch.get("toml_set", {}).items()
                }
                if any(
                    key not in {"chatgpt_base_url", "openai_base_url"} or not isinstance(value, str)
                    for key, value in values.items()
                ):
                    raise ConfigPatchError(
                        "Codex Kit routing supports only the two base URL settings"
                    )
        with open_untrusted_directory(private, create=True):
            pass
        settings = private / "settings.json"
        _write_nofollow(settings, json.dumps(values, sort_keys=True).encode("utf-8"))
        volumes = [
            VolumeSpec(settings, CODEX_KIT_TASK_CONFIG, sharing=Sharing.PRIVATE, read_only=True)
        ]
        for name in ("app-server-control", "app-server-daemon", "packages"):
            directory = private / name
            with open_untrusted_directory(directory, create=True):
                pass
            volumes.append(
                VolumeSpec(directory, f"{CODEX_KIT_HOME}/{name}", sharing=Sharing.PRIVATE)
            )
    return volumes


def resolve_vault_location(token_broker_port: int | None = None) -> VaultLocation:
    """Return the in-container vault address.

    URL is always the loopback bridge on
    [`LOOPBACK_VAULT_PORT`][terok_executor.vault_addr.LOOPBACK_VAULT_PORT]
    — the bridge runs in both transports and forwards to the
    transport-specific target (host unix socket or per-container host
    TCP port).  The socket is always the bridge-owned
    ``/tmp/terok-vault.sock``: a real socat socket in TCP mode, a link
    to this generation's mounted host socket in socket mode.  One
    generation-independent path, so the shared singleton agent configs
    stay valid when the mount layout changes between container
    generations.  *token_broker_port* is accepted for the callers that
    already resolved the transport; both shapes now share the address.
    """
    from terok_executor.vault_addr import (
        LOOPBACK_BRIDGE_SOCKET,
        LOOPBACK_VAULT_PORT,
        LOOPBACK_VAULT_TLS_PORT,
    )

    del token_broker_port  # both transports share the bridge-owned address
    return VaultLocation(
        url=f"http://localhost:{LOOPBACK_VAULT_PORT}",
        tls_url=f"https://localhost:{LOOPBACK_VAULT_TLS_PORT}",
        socket=LOOPBACK_BRIDGE_SOCKET,
    )


# ── Private helpers ──────────────────────────────────────────────────────


@contextmanager
def _failure_as_patch_error(message: str) -> Iterator[None]:
    """Turn any failure of the block into a ``ConfigPatchError`` with *message*."""
    try:
        yield
    except ConfigPatchError:
        raise
    except Exception as exc:
        raise ConfigPatchError(message) from exc


def _write_patch(shared_dir: Path, patch: dict, location: VaultLocation) -> tuple[Path, list[dict]]:
    """Write *patch* into its file under *shared_dir*.

    Returns the file's path and the records of the values written.
    """
    with open_untrusted_directory(shared_dir, create=True):
        # Acquisition creates and validates the shared root before selecting a config file.
        pass
    config_path = _safe_config_path(shared_dir, patch["file"])
    if "yaml_set" in patch:
        return config_path, _apply_yaml_patch(config_path, patch, location)
    if "toml_set" in patch:
        return config_path, _apply_toml_patch(config_path, patch, location)
    return config_path, []


def _safe_config_path(shared_dir: Path, filename: str) -> Path:
    """Keep patch names relative; secure I/O rejects filesystem indirection."""
    rel = Path(filename)
    if rel.is_absolute() or ".." in rel.parts:
        raise ConfigPatchError(f"invalid patch file path: {filename!r}")
    return shared_dir / rel


def _read_nofollow(path: Path) -> bytes | None:
    """Read bounded regular shared configuration, returning None when absent."""
    try:
        return read_untrusted_bytes(path, max_bytes=_MAX_SHARED_CONFIG_BYTES)
    except FileNotFoundError:
        return None
    except UnsafePathError as exc:
        raise ConfigPatchError(str(exc)) from exc


def _write_nofollow(path: Path, data: bytes) -> None:
    """Replace shared configuration without modifying existing destination inodes."""
    try:
        write_untrusted_bytes(path, data)
    except UnsafePathError as exc:
        raise ConfigPatchError(str(exc)) from exc


def _delete_nofollow(path: Path) -> None:
    """Remove a regular managed entry relative to its verified parent."""
    try:
        remove_untrusted_file(path)
    except UnsafePathError as exc:
        raise ConfigPatchError(str(exc)) from exc


@lru_cache(maxsize=1)
def _patch_env() -> Environment:
    """Jinja environment for patch values; an unknown name is an error, never empty text."""
    from jinja2 import Environment, StrictUndefined

    return Environment(undefined=StrictUndefined, autoescape=False)  # nosec B701 - config values, not HTML


def _substitute(value: object, location: VaultLocation) -> object:
    """Render a string patch value against the vault's container-side addresses."""
    if not isinstance(value, str):
        return value
    return (
        _patch_env()
        .from_string(value)
        .render(
            vault_url=location.url, vault_tls_url=location.tls_url, vault_socket=location.socket
        )
    )


def _empty_metadata() -> dict:
    """Return an empty managed-config sidecar payload."""
    return {"version": _MANAGED_CONFIG_VERSION, "files": {}}


def _managed_config_path(shared_dir: Path) -> Path:
    """Return the safe sidecar path inside *shared_dir*."""
    return _safe_config_path(shared_dir, _MANAGED_CONFIG_FILENAME)


def _load_metadata(shared_dir: Path) -> dict:
    """Load the managed-config sidecar, falling back to an empty payload."""
    path = _managed_config_path(shared_dir)
    raw = _read_nofollow(path)
    if raw is None:
        return _empty_metadata()
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        print(
            f"Warning [vault-config]: failed to parse managed sidecar {path}: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return _empty_metadata()
    if not isinstance(data, dict) or not isinstance(data.get("files"), dict):
        return _empty_metadata()
    data["version"] = _MANAGED_CONFIG_VERSION
    return data


def _write_metadata(shared_dir: Path, metadata: dict) -> None:
    """Persist the managed-config sidecar, removing it when empty."""
    files = metadata.get("files")
    path = _managed_config_path(shared_dir)
    if not files:
        _delete_nofollow(path)
        return
    payload = {"version": _MANAGED_CONFIG_VERSION, "files": files}
    encoded = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    _write_nofollow(path, encoded)


def _record_managed_patch_values(
    shared_dir: Path, provider: str, filename: str, records: list[dict]
) -> None:
    """Remember which values *provider* owns in *filename*."""
    metadata = _load_metadata(shared_dir)
    files = metadata.setdefault("files", {})
    file_info = files.get(filename)
    if not isinstance(file_info, dict):
        file_info = {"providers": {}}
        files[filename] = file_info
    providers = file_info.get("providers")
    if not isinstance(providers, dict):
        providers = {}
        file_info["providers"] = providers
    if records:
        providers[provider] = records
    else:
        providers.pop(provider, None)
    if not providers:
        files.pop(filename, None)
    _write_metadata(shared_dir, metadata)


def _remove_managed_patch_values(shared_dir: Path, provider: str) -> None:
    """Remove sidecar-owned config values for *provider* when still unchanged."""
    metadata = _load_metadata(shared_dir)
    files = metadata.setdefault("files", {})

    for filename, file_info in list(files.items()):  # NOSONAR(S7504) - the loop removes entries
        if not isinstance(file_info, dict):
            files.pop(filename, None)
            continue
        providers = file_info.get("providers")
        if not isinstance(providers, dict) or provider not in providers:
            continue
        records = providers[provider]
        if isinstance(records, list):
            config_path = _safe_config_path(shared_dir, filename)
            if not _remove_records_from_config(config_path, records):
                continue
        providers.pop(provider, None)
        if not providers:
            files.pop(filename, None)

    _write_metadata(shared_dir, metadata)


def _read_toml_mapping(config_path: Path, *, warn_on_error: bool) -> dict | None:
    """Read TOML as a dict; return ``None`` on parse failure when requested."""
    import tomllib

    raw = _read_nofollow(config_path)
    if raw is None:
        return {}
    try:
        parsed = tomllib.loads(raw.decode("utf-8"))
    except Exception as exc:
        if warn_on_error:
            print(
                f"Warning [vault-config]: failed to parse {config_path}: "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return {}
        print(
            f"Warning [vault-config]: cannot remove managed values from {config_path}: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return None
    return parsed if isinstance(parsed, dict) else {}


def _read_yaml_mapping(config_path: Path, *, warn_on_error: bool) -> dict | None:
    """Read YAML as a dict; return ``None`` on parse failure when requested."""
    from ruamel.yaml import YAML

    yaml = YAML()
    yaml.preserve_quotes = True
    raw = _read_nofollow(config_path)
    if raw is None:
        return {}
    try:
        parsed = yaml.load(raw)
    except Exception as exc:
        if warn_on_error:
            print(
                f"Warning [vault-config]: failed to parse {config_path}: "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return {}
        print(
            f"Warning [vault-config]: cannot remove managed values from {config_path}: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return None
    return parsed if isinstance(parsed, dict) else {}


def _apply_toml_patch(config_path: Path, patch: dict, location: VaultLocation) -> list[dict]:
    """Patch top-level TOML keys or an array-of-tables entry."""
    existing = _read_toml_mapping(config_path, warn_on_error=True) or {}

    values = {k: _substitute(v, location) for k, v in patch["toml_set"].items()}
    records: list[dict[str, Any]]
    if "toml_table" not in patch:
        existing.update(values)
        records = [{"kind": "toml_top", "values": values}]
    else:
        table_key = patch["toml_table"]
        match_criteria = patch["toml_match"]

        entries = existing.get(table_key, [])
        if not isinstance(entries, list):
            entries = []
        target = next(
            (
                e
                for e in entries
                if isinstance(e, dict) and all(e.get(k) == v for k, v in match_criteria.items())
            ),
            None,
        )
        created = target is None
        if target:
            target.update(values)
        else:
            entries.append({**match_criteria, **values})
            existing[table_key] = entries
        records = [
            {
                "kind": "toml_table",
                "table": table_key,
                "match": match_criteria,
                "values": values,
                "created": created,
            }
        ]

    import tomli_w

    _write_nofollow(config_path, tomli_w.dumps(existing).encode("utf-8"))
    return records


def _apply_yaml_patch(config_path: Path, patch: dict, location: VaultLocation) -> list[dict]:
    """Set top-level keys in a YAML config file."""
    import io

    from ruamel.yaml import YAML

    yaml = YAML()
    yaml.preserve_quotes = True
    existing = _read_yaml_mapping(config_path, warn_on_error=True) or {}

    values = {k: _substitute(v, location) for k, v in patch["yaml_set"].items()}
    for k in patch["yaml_set"]:
        existing[k] = values[k]

    buf = io.BytesIO()
    yaml.dump(existing, buf)
    _write_nofollow(config_path, buf.getvalue())
    return [{"kind": "yaml_top", "values": values}]


def _remove_records_from_config(config_path: Path, records: list[dict]) -> bool:
    """Remove managed records from *config_path* when live values still match."""
    toml_records = [record for record in records if str(record.get("kind", "")).startswith("toml")]
    yaml_records = [record for record in records if str(record.get("kind", "")).startswith("yaml")]
    ok = True
    if toml_records:
        ok = _remove_toml_records(config_path, toml_records) and ok
    if yaml_records:
        ok = _remove_yaml_records(config_path, yaml_records) and ok
    return ok


def _remove_toml_records(config_path: Path, records: list[dict]) -> bool:
    """Remove TOML sidecar-owned values if the current values still match."""
    existing = _read_toml_mapping(config_path, warn_on_error=False)
    if existing is None:
        return False
    changed = False

    for record in records:
        kind = record.get("kind")
        if kind == "toml_top":
            changed |= _drop_unchanged(existing, record)
        elif kind == "toml_table":
            changed |= _remove_toml_table_record(existing, record)

    if changed:
        import tomli_w

        _write_nofollow(config_path, tomli_w.dumps(existing).encode("utf-8"))
    return True


def _remove_toml_table_record(existing: dict, record: dict) -> bool:
    """Remove one record's values from its table entry; return whether *existing* changed.

    An entry that terok created goes too once only its match keys are left,
    and so does the table that held it as the last entry.
    """
    table_key = record.get("table")
    match = dict(record.get("match", {}))
    entries = existing.get(table_key)
    if not isinstance(table_key, str) or not isinstance(entries, list):
        return False
    target = next(
        (
            entry
            for entry in entries
            if isinstance(entry, dict)
            and all(entry.get(key) == value for key, value in match.items())
        ),
        None,
    )
    if target is None:
        return False
    changed = _drop_unchanged(target, record)
    if record.get("created") and target == match:
        entries.remove(target)
        changed = True
    if not entries:
        existing.pop(table_key, None)
    return changed


def _drop_unchanged(table: dict, record: dict) -> bool:
    """Drop the record's values that *table* still holds; return whether it held any."""
    owned = [
        key for key, value in dict(record.get("values", {})).items() if table.get(key) == value
    ]
    for key in owned:
        table.pop(key, None)
    return bool(owned)


def _remove_yaml_records(config_path: Path, records: list[dict]) -> bool:
    """Remove YAML sidecar-owned top-level values when unchanged."""
    import io

    from ruamel.yaml import YAML

    existing = _read_yaml_mapping(config_path, warn_on_error=False)
    if existing is None:
        return False
    changed = False

    for record in records:
        if record.get("kind") == "yaml_top":
            changed |= _drop_unchanged(existing, record)

    if changed:
        yaml = YAML()
        yaml.preserve_quotes = True
        buf = io.BytesIO()
        yaml.dump(existing, buf)
        _write_nofollow(config_path, buf.getvalue())
    return True
