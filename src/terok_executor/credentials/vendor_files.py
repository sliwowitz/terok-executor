# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-FileCopyrightText: 2026 Tim Hanel
# SPDX-License-Identifier: Apache-2.0

"""Pydantic models describing the credential files we read from third-party CLIs.

These files are owned by Anthropic, OpenAI, GitHub, GitLab, and a handful of
OpenAI-compatible providers — **not by us**.  Every model in this module
therefore uses ``extra="ignore"`` (Pydantic's default), and only the fields
we actually consume have any guarantees.  Vendor adds a new key, prunes a
side-field, renames an internal-only block?  Best-effort: we keep working
as long as the **fields we read** still hold their shape.

A single failure mode is loud: if a vendor renames or retypes a field we
*depend on* (e.g. ``claudeAiOauth.accessToken`` or ``tokens.access_token``),
the model raises [`ValidationError`][pydantic_core.ValidationError] — pointing at
the exact field, in the exact file.  Callers translate that into a clear
"vendor file format may have changed" surface.

For fields where we tolerate absence (most of them), the field is declared
optional with a default; the extractor checks truthiness rather than
``is not None``.

The file-loading helpers in this module ([`load_vendor_json`][terok_executor.credentials.vendor_files.load_vendor_json],
[`load_vendor_yaml`][terok_executor.credentials.vendor_files.load_vendor_yaml])
distinguish between "file is absent or empty" (silent fallback), "file is
there but cannot be read or parsed" (fallback, with a breadcrumb that names
the reason) and "file present but structure broke our contract" (loud).  See
those docstrings for the exact rules.
"""

from __future__ import annotations

import functools
import json
import sys
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, RootModel, ValidationError
from terok_util import UnsafePathError, read_untrusted_text

MAX_CREDENTIAL_BYTES = 1024 * 1024
"""Maximum bytes accepted from a container-produced credential file."""

CLAUDE_LOGIN_FILE = ".credentials.json"
"""Name of the file that holds Claude's login in its config directory."""

CODEX_LOGIN_FILE = "auth.json"
"""Name of the file that holds Codex's login in its config directory."""

API_KEY_FILE = "config.json"
"""Name of the file that holds an API key as ``{"api_key": "..."}``."""

# ── Reusable building blocks ──────────────────────────────────────────────


def _normalize_js_timestamp(v: object) -> float | None:
    """Coerce a JavaScript-style millisecond timestamp to POSIX seconds.

    Claude Code is a JS app; ``expiresAt`` is ``Date.now()`` (milliseconds
    since epoch).  Values at or above ``1e12`` are unambiguously ms — the
    same number in seconds would land in year 33658 — so split there
    inclusive of the boundary, not strictly above it.  Any non-numeric or
    boolean input collapses to ``None``: best-effort, since the field is
    purely informational on our side (the vault re-checks expiry against
    the actual upstream).
    """
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return v / 1000 if v >= 1e12 else float(v)


JsTimestamp = Annotated[float | None, BeforeValidator(_normalize_js_timestamp)]
"""POSIX-seconds timestamp coerced from a JS ``Date.now()`` ms value."""


class _VendorFile(BaseModel):
    """Base for vendor file models — lax (``extra="ignore"``) by design.

    Vendors own these formats; we never want a brand-new field they add to
    one of their files to break our login flow.
    """

    model_config = ConfigDict(extra="ignore")


# ── Anthropic (Claude) ────────────────────────────────────────────────────


class RawClaudeOauthBlock(_VendorFile):
    """``.credentials.json`` → ``claudeAiOauth`` — Claude OAuth state block.

    Typed fields are the ones we actually inspect: ``accessToken`` /
    ``refreshToken`` go into HTTP headers, ``expiresAt`` drives the refresh
    timer.  Everything else is pass-through metadata stored in the output
    credential dict — declared as :data:`typing.Any` to avoid coupling to
    a vendor-side shape we never look at.
    """

    accessToken: str = ""  # noqa: N815 - vendor uses camelCase
    refreshToken: str = ""  # noqa: N815
    expiresAt: JsTimestamp = None  # noqa: N815
    scopes: Any = ""
    subscriptionType: Any = None  # noqa: N815
    rateLimitTier: Any = None  # noqa: N815


class RawClaudeCredentialsFile(_VendorFile):
    """Top-level shape of Claude Code's ``.credentials.json``.

    The OAuth block is optional — the file may exist without it (e.g. when
    the user authenticated via API key only).
    """

    claudeAiOauth: RawClaudeOauthBlock | None = None  # noqa: N815


# ── OpenAI (Codex) ────────────────────────────────────────────────────────


class RawCodexTokensBlock(_VendorFile):
    """``auth.json`` → ``tokens`` — Codex OAuth token block.

    ``access_token`` and ``refresh_token`` go into HTTP headers; ``id_token``
    is parsed as a JWT in the synthetic-auth-file writer.  ``account_id`` is
    pass-through metadata, declared as :data:`typing.Any`.
    """

    access_token: str = ""
    refresh_token: str = ""
    id_token: str | None = None
    account_id: Any = None


class RawCodexAuthFile(_VendorFile):
    """Top-level shape of Codex's ``auth.json``.

    Both ``tokens`` (OAuth) and ``OPENAI_API_KEY`` (legacy) are optional;
    the extractor accepts whichever is present.
    """

    tokens: RawCodexTokensBlock | None = None
    OPENAI_API_KEY: str | None = None  # noqa: N815 - vendor's literal key name


# ── Google (Antigravity) ──────────────────────────────────────────────────

ANTIGRAVITY_TOKEN_FILE = "antigravity-cli/antigravity-oauth-token-unified"
"""Where ``agy`` keeps its login below ``~/.gemini`` when no keyring is available."""

ANTIGRAVITY_SESSION_FILE = f"{ANTIGRAVITY_TOKEN_FILE}-session"
"""Marker beside the token file; without it ``agy`` reports "not signed in"."""


class RawAntigravityTokenBlock(_VendorFile):
    """``antigravity-oauth-token-unified`` → ``token`` — the login's token set."""

    access_token: str = ""
    refresh_token: str = ""


class RawAntigravityTokenFile(_VendorFile):
    """Top-level shape of Antigravity CLI's token file."""

    token: RawAntigravityTokenBlock | None = None


# ── Generic API-key JSON ──────────────────────────────────────────────────


class RawApiKeyJsonFile(_VendorFile):
    """``{"api_key": "..."}``-shaped JSON config.

    Used by Claude's ``config.json`` (API-key fallback path) and by the
    OpenAI-compatible providers (blablador, kisski).
    """

    api_key: str = ""


# ── GitHub (gh CLI) ───────────────────────────────────────────────────────


class RawGhHostBlock(_VendorFile):
    """``hosts.yml`` → ``<host>`` — one entry in gh's per-host config."""

    oauth_token: str = ""


class RawGhHostsFile(RootModel[dict[str, RawGhHostBlock]]):
    """Top-level shape of gh's ``hosts.yml``.

    The YAML is a bare dict keyed by host name (``github.com``,
    ``ghe.example.com``, …) — no wrapper section.  ``RootModel`` lets us
    validate it without inventing a synthetic outer key.
    """


# ── GitLab (glab CLI) ─────────────────────────────────────────────────────


class RawGlabHostBlock(_VendorFile):
    """``config.yml`` → ``hosts.<host>`` — one entry in glab's per-host config."""

    token: str = ""


class RawGlabConfigFile(_VendorFile):
    """Top-level shape of glab's ``config.yml`` — has a ``hosts:`` map."""

    hosts: dict[str, RawGlabHostBlock] = Field(default_factory=dict)


# ── Loaders ───────────────────────────────────────────────────────────────


def load_vendor_json[T: BaseModel](model: type[T], path: Path) -> T | None:
    """Read a JSON vendor file from *path* and validate against *model*.

    Returns ``None`` when the file gives no data — it is missing, empty,
    unreadable, or unparseable as JSON.  A missing file is the ordinary
    case and stays silent.  So does an empty one: a launch leaves an empty
    file in an agent's folder as the place to mount a login over.  Any
    other file leaves a stderr breadcrumb with the reason, so that the
    caller's "no credentials found" never hides a refused read or a damaged
    file.  When the JSON parses but the
    structure doesn't match *model* (wrong root type, missing nested
    field, wrong field type), raises [`ValidationError`][pydantic_core.ValidationError]
    — a ``ValueError`` subclass — so the caller surfaces "your credential
    file is in a shape we don't recognize" rather than silently falling
    through to a generic "not found" path.  Callers that want a
    fall-through anyway (e.g. Claude tries OAuth then API key) catch
    [`ValidationError`][pydantic_core.ValidationError] explicitly.
    """
    try:
        text = read_untrusted_text(path, max_bytes=MAX_CREDENTIAL_BYTES)
        if not text.strip():
            return None
        data = json.loads(text)
    except UnsafePathError:
        raise
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        _warn_unreadable(path, exc)
        return None
    return model.model_validate(data)


def load_vendor_yaml[T: BaseModel](model: type[T], path: Path) -> T | None:
    """Read a YAML vendor file from *path* and validate against *model*.

    Same fallback / loud-fail rules as [`load_vendor_json`][terok_executor.credentials.vendor_files.load_vendor_json].
    Uses ruamel.yaml's safe loader; ``RootModel`` subclasses (like
    [`RawGhHostsFile`][terok_executor.credentials.vendor_files.RawGhHostsFile])
    accept the parsed dict as their root value.
    """
    from ruamel.yaml import YAML
    from ruamel.yaml.error import YAMLError

    yaml = YAML(typ="safe")
    try:
        data = yaml.load(read_untrusted_text(path, max_bytes=MAX_CREDENTIAL_BYTES))
    except UnsafePathError:
        raise
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError, YAMLError) as exc:
        _warn_unreadable(path, exc)
        return None
    return model.model_validate(data)


def warn_drift(path: Path, exc: ValidationError) -> None:
    """Print a stderr breadcrumb when a vendor file fails validation.

    Extractors with their own fallback path (e.g. Claude tries OAuth then
    API key) catch [`ValidationError`][pydantic_core.ValidationError] silently.
    Without this breadcrumb, a vendor renaming a field we depend on would
    surface only as a generic "no creds found" with no diagnostic trail.

    Pydantic's default ``str(exc)`` includes the offending ``input_value``
    — which can be a credential — so the breadcrumb deliberately renders
    only the field path(s) from ``exc.errors()``, never the input value.
    """
    fields = ", ".join(".".join(str(p) for p in err["loc"]) for err in exc.errors())
    detail = f" at: {fields}" if fields else ""
    print(
        f"Warning [credentials]: {path} has unexpected shape — "
        f"vendor format may have changed.{detail}",
        file=sys.stderr,
    )


def _warn_unreadable(path: Path, exc: Exception) -> None:
    """Print a stderr breadcrumb when a vendor file is there but gives no data.

    A caller that falls back on ``None`` reports such a file as "no
    credentials found" — the words it uses for a file that does not exist.
    The breadcrumb tells the two apart.

    A refused read is named by the operating system's reason.  A parser's
    message can quote the text it rejects, which can be a credential, so a
    file that does not parse is named without that message.

    One launch reads a login file several times, so a process reports each
    finding once.
    """
    refusal = exc.strerror if isinstance(exc, OSError) else None
    reason = refusal or "the content does not parse"
    _warn_once(f"Warning [credentials]: cannot read {path}: {reason}")


@functools.cache
def _warn_once(message: str) -> None:
    """Print *message* on stderr the first time this process meets it."""
    print(message, file=sys.stderr)


__all__ = [
    "ANTIGRAVITY_SESSION_FILE",
    "ANTIGRAVITY_TOKEN_FILE",
    "JsTimestamp",
    "RawAntigravityTokenBlock",
    "RawAntigravityTokenFile",
    "RawApiKeyJsonFile",
    "RawClaudeCredentialsFile",
    "RawClaudeOauthBlock",
    "RawCodexAuthFile",
    "RawCodexTokensBlock",
    "RawGhHostBlock",
    "RawGhHostsFile",
    "RawGlabConfigFile",
    "RawGlabHostBlock",
    "load_vendor_json",
    "load_vendor_yaml",
    "warn_drift",
]
