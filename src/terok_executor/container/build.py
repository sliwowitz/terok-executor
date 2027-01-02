# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Builds L0 (base dev) and L1 (agent CLI) container images via podman.

Owns the L0 (base dev) and L1 (agent CLI) Dockerfile templates, resource
staging, image naming, and ``podman build`` invocation.

**Image layer architecture**::

    L0  (base)   — Distro + dev tools + init script + dev user
    L1  (agent)  — All AI agent CLIs, shell environment, ACP wrappers
                   L1 is self-sufficient for standalone use — all user
                   config (repo URL, SSH, branch, gate) is runtime.
    ─── boundary: above owned by terok-executor, below by terok ───
    L2  (project)— Optional: user Dockerfile snippet (custom packages)
                   Only built when project has docker snippet config.

``terok-executor run claude .`` launches directly on the L1 image — no L2
build needed.  terok adds L2 only for project-specific image customisation.

Usage as a library::

    from terok_executor import build_base_images

    images = build_base_images("fedora:44")
    # images.l0 = "terok-l0:fedora-44"
    # images.l1 = "terok-l1-cli:fedora-44"

The L0/L1 templates select between Debian/Ubuntu (``apt``) and Fedora-like
(``dnf``) package managers via a ``family`` Jinja2 variable resolved by
[`detect_family`][terok_executor.container.build.detect_family] from the base image name (or an explicit override).

L1 is roster-driven: each agent's install steps live in its YAML file
(``install.run_as_root`` / ``install.run_as_dev``), and the L1 template
loops over the resolved selection.  Build emits an OCI label
``ai.terok.agents=<csv>``, an in-container manifest
``/etc/terok/installed.env``, pre-rendered ``hilfe`` dev-tool help
fragments, and a baked per-agent facts map (``agent-protocols.json`` —
wire protocol and banner label) that the in-container readiness check and
the ``hilfe`` agent banner consume — all derived from the same selection.
"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any

from jinja2 import BaseLoader, Environment
from terok_util import GuestIdentity, find_host_tool, podman_pull_always_args, require_host_tool

from terok_executor.guest import DEFAULT_GUEST, KIT_GUEST, image_guest
from terok_executor.kits import KitPlan
from terok_executor.roster.storage import AGENTS_LABEL as AGENTS_LABEL, STORAGE_GENERATIONS_LABEL
from terok_executor.task_files import INPUTS_PROTOCOL, INPUTS_PROTOCOL_LABEL

from .kit_build import kit_environment, kit_key, plan_image, stage_kit

# ── Vocabulary ──

DEFAULT_BASE_IMAGE = "fedora:44"
"""Default base OS image when none is specified."""

_NO_PODMAN = "podman not found; please install podman"

INSTALLED_ENV_PATH = "/etc/terok/installed.env"
"""In-container env file that scripts source to learn what's installed."""

AGENT_PROTOCOLS_PATH = "/usr/local/share/terok/agent-protocols.json"
"""In-container map of each installed agent to the roster facts the readiness
check and the ``hilfe`` banner need.

Each entry carries the agent's wire ``protocol`` (which authenticated
providers it can talk to — ``null`` for entries with no fixed protocol) and its
banner ``label``.  These are the pieces of roster knowledge the container
environment does not already carry.  Usability turns on the protocol alone —
any authenticated provider serving it works — so no provider name is recorded.
Baked at L1 build time and read back by the in-container manifest generator
(``terok-agents``).

The filename is historical (it once held only protocols); the contents are now
a small per-agent record.  Producer ([`stage_agent_facts`][terok_executor.container.build.stage_agent_facts])
and consumer ship in the same wheel, baked into and read from the same image,
so the shape is free to evolve in lockstep."""

PROVIDER_PROTOCOLS_PATH = "/usr/local/share/terok/provider-protocols.json"
"""In-container map of each wire protocol to the providers that serve it.

The complement of [`AGENT_PROTOCOLS_PATH`][terok_executor.container.build.AGENT_PROTOCOLS_PATH]: agents say which protocol
they speak, this says which providers speak it.  Lets ``hilfe`` list, under the
providers section, the candidate providers a user could authenticate to enable
a dimmed agent — including providers not yet authenticated, which the container
environment does not carry.  Baked at L1 build time by
[`stage_provider_protocols`][terok_executor.container.build.stage_provider_protocols]."""

_HELP_SECTION_FILES: dict[str, str] = {"dev_tool": "dev-tools.txt"}
"""Maps a [`HelpSection`][terok_executor.roster.loader.HelpSection] to its baked fragment filename.

Only ``dev_tool`` is pre-rendered: dev tools aren't auth-gated, so a static
``cat`` is enough.  The ``agent`` section is *not* baked here — the ``hilfe``
banner renders it at runtime from the readiness manifest (so unusable agents
can be dimmed), driven by the per-agent facts in ``agent-protocols.json``.
"""

_ESCAPE_RE = re.compile(r"\\(?:[0-7]{1,3}|x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|[nrtbfav\\'\"])")
"""Backslash escapes recognised in roster ``help.label`` strings.

Matches octal (``\\033``), hex (``\\x1b``), 4-digit Unicode (``\\u1234``),
and the standard one-letter forms — nothing wider, so the surrounding
text (which may contain non-ASCII characters) is preserved verbatim.
"""


def _decode_label_escapes(text: str) -> str:
    """Expand backslash escapes in *text* without disturbing non-ASCII content.

    The straight ``bytes(text, "utf-8").decode("unicode_escape")`` round-trip
    re-interprets every UTF-8 byte as Latin-1 and mojibakes anything outside
    ASCII (e.g. ``"ä"`` becomes ``"Ã¤"``).  We only want to expand explicit
    backslash escapes, so we substitute one match at a time — each match
    is pure ASCII, making the per-match round-trip safe.
    """
    return _ESCAPE_RE.sub(lambda m: m.group().encode("ascii").decode("unicode_escape"), text)


_DEFAULT_TAG = "fedora-44"
"""Pre-sanitized tag fragment for the default base image.

Must stay in sync with the slug of
[`DEFAULT_BASE_IMAGE`][terok_executor.container.build.DEFAULT_BASE_IMAGE]
— i.e. the result of feeding ``DEFAULT_BASE_IMAGE`` through the same
sanitiser ``_base_tag`` applies.  This fallback is reached only when
the input collapses to an empty string after sanitisation (pathological
inputs such as ``_base_tag("???")``); normal empty/whitespace input
short-circuits earlier via ``_normalize_base_image``.
"""

_MAX_TAG_LEN = 120
"""Cap on the tag portion of an OCI image reference.

OCI spec allows 128; the extra headroom absorbs future suffix changes
without rebuilding history.  Both `_base_tag` (for the L0 tag)
and [`l1_image_tag`][terok_executor.container.build.l1_image_tag] (for the L1 base+agents tag) respect this.
"""

_AGENT_DIGEST_LEN = 12
"""SHA1-prefix length for the fallback agent-suffix digest."""

# Map of known base-image prefixes to their package family.  Each entry
# is either a literal ``"deb"``/``"rpm"`` or a tag-aware resolver — used
# for NVIDIA, where the same repo path ships both Ubuntu (apt) and UBI
# (dnf) variants and only the tag distinguishes them.
# "Officially tested" (per AGENTS.md): fedora:44, ubuntu:24.04,
# quay.io/podman/stable, nvcr.io/nvidia/nvhpc.  Other images in the
# same family path will match but are unsupported.
_NVIDIA_UBI_TAG_RE: re.Pattern[str] = re.compile(r"ubi\d+", re.IGNORECASE)
_RPM_MARKER_RE: re.Pattern[str] = re.compile(r"almalinux|centos|rhel|rocky|ubi", re.IGNORECASE)


def _nvidia_family(name: str, tag: str) -> str:
    """Pick the family for a matched NVIDIA image from its *tag*.

    NVIDIA tags carry an explicit ``ubuntu`` or ``ubi[N]`` marker; absence
    of either is treated as the historical default of Ubuntu (``deb``).
    """
    return "rpm" if _NVIDIA_UBI_TAG_RE.search(tag) else "deb"


def _distro_marker_family(name: str, tag: str) -> str:
    """Family from an RPM-distro marker anywhere in the name or tag.

    ROCm encodes the distro in the image *name* (``rocm/dev-ubuntu-24.04``
    vs ``rocm/dev-almalinux-8``); Intel's oneAPI images in the *tag*.
    Ubuntu is both vendors' default, so no marker means ``deb``.
    """
    return "rpm" if _RPM_MARKER_RE.search(f"{name}:{tag}") else "deb"


_KNOWN_FAMILIES: tuple[tuple[str, str | Callable[[str, str], str]], ...] = (
    ("registry.fedoraproject.org/fedora", "rpm"),
    ("quay.io/podman", "rpm"),
    ("nvcr.io/nvidia", _nvidia_family),
    ("nvidia", _nvidia_family),
    ("rocm", _distro_marker_family),
    ("intel", _distro_marker_family),
    ("ubuntu", "deb"),
    ("debian", "deb"),
    ("fedora", "rpm"),
)


class BuildError(RuntimeError):
    """Raised when base-image construction cannot complete.

    The CLI maps this to a user-facing error message; library callers
    can catch it without being terminated by ``SystemExit``.
    """


@dataclass(frozen=True)
class ImageSet:
    """L0 + L1 image tags produced by a build."""

    l0: str
    """L0 base dev image tag (e.g. ``terok-l0:fedora-44``)."""

    l1: str
    """L1 agent CLI image tag (e.g. ``terok-l1-cli:fedora-44``)."""

    l1_sidecar: str | None = None
    """L1 sidecar image tag, if built (e.g. ``terok-l1-sidecar:fedora-44``)."""


# ── Public entry point ──


@dataclass(frozen=True)
class ImageBuilder:
    """Build pipeline for terok agent container images.

    Holds the ``(base_image, family)`` the L0/L1/L2 build stack is
    anchored on.  Build operations are instance-bound; pure
    family detection, image introspection, and resource staging stay
    as static methods — they don't depend on the builder's state.

    Two scopes of operations:

    * **Instance methods** — apply ``self.base_image`` and ``self.family``
      to a podman build (``build_base``, ``build_sidecar``,
      ``ensure_default_l1``), tag computations (``l0_tag``,
      ``l1_tag``, ``l1_sidecar_tag``), and Dockerfile rendering
      (``render_l0``, ``render_l1``, ``render_l1_sidecar``).
    * **Static methods** — pure helpers that operate on arbitrary
      inputs: ``detect_family``, ``image_agents``, ``stage_scripts``,
      ``stage_tmux_config``, ``stage_toad_agents``.
    """

    base_image: str = DEFAULT_BASE_IMAGE
    """Base OS image the L0 layer FROMs (e.g. ``fedora:44``)."""

    family: str | None = None
    """Package family override (``"deb"`` / ``"rpm"``) — auto-detected when ``None``."""

    user: str | dict[str, Any] | None = None
    """Explicit image account; otherwise use the base's supported default."""

    kit: str | None = None
    """A trusted local Kit set/mixin or the bundled codex selection."""

    experimental: bool = False
    """Explicit opt-in required before resolving or launching Kit content."""

    @classmethod
    def configured(cls, base_image: str, family: str | None = None) -> ImageBuilder:
        """Use host image defaults in the standalone executor."""
        from terok_util import read_config_top_level

        from terok_executor.config_schema import ExecutorConfigView

        return cls(
            base_image,
            family,
            ExecutorConfigView.image_user(),
            ExecutorConfigView.image_kit(),
            read_config_top_level("experimental") is True,
        )

    @staticmethod
    def configured_agents() -> str | tuple[str, ...]:
        """Resolve standalone build and preflight selection from a single host setting."""
        from terok_executor.config_schema import ExecutorConfigView
        from terok_executor.roster import AgentRoster

        return AgentRoster.parse_selection(ExecutorConfigView.image_agents() or "all")

    def configured_l1_tag(self) -> str:
        """Check the selected build's tag, not a stale or absent auth alias."""
        from terok_executor.roster import AgentRoster

        return self.l1_tag(AgentRoster.shared().resolve_selection(self.configured_agents()))

    @property
    def guest(self) -> GuestIdentity:
        """Resolve the same account for build, cache selection and upper layers."""
        if self.kit and self.user is None:
            return KIT_GUEST
        return image_guest(self.base_image, self.user)

    def _variant(self, tag: str, *, kit: str | None = None) -> str:
        """Never reuse an image built for a different account."""
        if self.guest == DEFAULT_GUEST and not kit:
            return tag
        inputs = [tag, self.guest.labels(), kit_key(kit) if kit else None]
        digest = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()[:12]
        repo, version = tag.rsplit(":", 1)
        return f"{repo}:{version[:115]}-{digest}"

    # ── Build operations ───────────────────────────────

    def build_base(
        self,
        *,
        agents: str | tuple[str, ...] = "all",
        rebuild: bool = False,
        full_rebuild: bool = False,
        build_dir: Path | None = None,
        tag_as_default: bool = False,
    ) -> ImageSet:
        """Build L0 + L1 images for *agents*; returns the resulting tag pair.

        See module-level ``build_base_images`` for the parameter contract.
        """
        return build_base_images(
            self.base_image,
            family=self.family,
            user=self.user,
            kit=self.kit,
            experimental=self.experimental,
            agents=agents,
            rebuild=rebuild,
            full_rebuild=full_rebuild,
            build_dir=build_dir,
            tag_as_default=tag_as_default,
        )

    def build_sidecar(
        self,
        *,
        tool_name: str = "coderabbit",
        rebuild: bool = False,
        full_rebuild: bool = False,
        build_dir: Path | None = None,
    ) -> str:
        """Build the L1 sidecar image variant for *tool_name*; returns the tag."""
        return build_sidecar_image(
            self.base_image,
            family=self.family,
            user=vars(self.guest) if self.kit else self.user,
            tool_name=tool_name,
            rebuild=rebuild,
            full_rebuild=full_rebuild,
            build_dir=build_dir,
        )

    def ensure_default_l1(self, agents: str | tuple[str, ...] = "all") -> str:
        """Return the default-alias L1 tag, building the default L1 if absent."""
        if self.kit:
            return self.build_base(agents=agents, tag_as_default=True).l1
        return ensure_default_l1(self.base_image, family=self.family, user=self.user, agents=agents)

    # ── Tag computation (instance — anchored on self.base_image) ────

    @property
    def l0_tag(self) -> str:
        """L0 image tag for ``self.base_image``."""
        return self._variant(l0_image_tag(self.base_image))

    @property
    def l1_sidecar_tag(self) -> str:
        """L1 sidecar image tag for ``self.base_image``."""
        return self._variant(l1_sidecar_image_tag(self.base_image))

    def l1_tag(self, agents: tuple[str, ...] | None = None) -> str:
        """L1 image tag for *agents* under ``self.base_image`` (alias when ``None``)."""
        return self._variant(l1_image_tag(self.base_image, agents), kit=self.kit)

    # ── Templates ────────────────────────────────────────

    def render_l0(self) -> str:
        """Render the L0 Dockerfile for this base.

        Instance-bound because L0 is anchored on ``self.base_image``.
        """
        return render_l0(self.base_image, family=self._family, guest=self.guest)

    def render_cli(self, agents: str | tuple[str, ...] = "all") -> str:
        """Preview L1 without fetching an untrusted remote descriptor for a status check."""
        from terok_executor.roster import AgentRoster

        if isinstance(agents, str):
            agents = AgentRoster.parse_selection(agents)
        if self.kit:
            selection = AgentRoster.shared().resolve_selection(agents)
            return (
                f"# Experimental Kit L1, resolved only at build: {kit_key(self.kit)}\n"
                f"# Native contributions: {','.join(selection)}\n"
                f"FROM {self.l0_tag}\n"
            )
        return render_l1(self.l0_tag, family=self._family, guest=self.guest, agents=agents)

    @staticmethod
    def render_l1(
        l0_tag: str,
        *,
        guest: GuestIdentity = DEFAULT_GUEST,
        family: str,
        agents: tuple[str, ...] | str = "all",
        cache_bust: str = "0",
    ) -> str:
        """Render the L1 CLI Dockerfile for *agents* on top of *l0_tag*.

        Static because the L1 stage depends only on the L0 tag and the
        package family — it never touches ``self.base_image``.  Callers
        that already have an [`ImageBuilder`][terok_executor.container.build.ImageBuilder]
        can pass ``builder._family`` to thread the resolved family through.
        """
        return render_l1(l0_tag, guest=guest, family=family, agents=agents, cache_bust=cache_bust)

    @staticmethod
    def render_l1_sidecar(
        l0_tag: str,
        *,
        guest: GuestIdentity = DEFAULT_GUEST,
        family: str,
        tool_name: str = "coderabbit",
        cache_bust: str = "0",
    ) -> str:
        """Render the L1 sidecar Dockerfile for *tool_name* on top of *l0_tag*.

        Static for the same reason as [`render_l1`][terok_executor.container.build.ImageBuilder.render_l1].
        """
        return render_l1_sidecar(
            l0_tag, guest=guest, family=family, tool_name=tool_name, cache_bust=cache_bust
        )

    @property
    def _family(self) -> str:
        """Resolved family — override when set, else detected from ``base_image``."""
        return self.family or detect_family(self.base_image)

    # ── Static utilities (no instance state) ────────────

    @staticmethod
    def detect_family(base_image: str, override: str | None = None) -> str:
        """Resolve the package family (``"deb"`` / ``"rpm"``) for *base_image*."""
        return detect_family(base_image, override)

    @staticmethod
    def image_agents(image: str) -> set[str]:
        """Return roster agent names from an L1 image's ``ai.terok.agents`` label."""
        return image_agents(image)

    @staticmethod
    def stage_scripts(dest: Path) -> None:
        """Stage shell helper scripts (``hilfe``, ``terok-*``) into *dest*."""
        stage_scripts(dest)

    @staticmethod
    def stage_tmux_config(dest: Path) -> None:
        """Stage the tmux config into *dest*."""
        stage_tmux_config(dest)

    @staticmethod
    def stage_toad_agents(dest: Path) -> None:
        """Stage toad agent metadata into *dest*."""
        stage_toad_agents(dest)


# ── Underlying free functions (now private — call via ImageBuilder) ──


def known_family(base_image: str, override: str | None = None) -> str | None:
    """The package family (``deb``/``rpm``) for *base_image*, or ``None`` if unrecognized.

    *override* — when set, must be ``"deb"`` or ``"rpm"`` and wins over
    detection (used to support unknown bases via project config).

    Detection matches a small allowlist of known image prefixes
    (Ubuntu/Debian, Fedora, the official Podman container, NVIDIA
    CUDA/HPC SDK, AMD ROCm, Intel oneAPI); an explicit ``docker.io/``
    (or ``docker.io/library/``) qualifier is ignored for matching.
    NVIDIA images are inspected at the tag level so UBI variants
    (e.g. ``…:13.0.0-devel-ubi9``) resolve to ``rpm`` while Ubuntu
    variants resolve to ``deb``; ROCm and oneAPI images resolve from an
    RPM-distro marker in the name or tag, defaulting to ``deb``.
    """
    if override is not None:
        if override not in {"deb", "rpm"}:
            raise BuildError(f"family must be 'deb' or 'rpm', got {override!r}")
        return override
    name, tag = _split_image_ref(_normalize_base_image(base_image))
    name_lc = name.lower().removeprefix("docker.io/library/").removeprefix("docker.io/")
    for prefix, fam in _KNOWN_FAMILIES:
        if name_lc == prefix or name_lc.startswith(prefix + "/"):
            return fam(name_lc, tag) if callable(fam) else fam
    return None


#: Package-repository hosts per package family — the egress a task needs so
#: in-container ``dnf``/``apt`` installs keep working under a shield-up
#: posture.  Anchored on the officially tested bases (fedora, ubuntu,
#: quay.io/podman, NVIDIA HPC) plus the common ``family:``-override distros
#: (Rocky/Alma).  Hostname allowlists cannot cover community mirror pools;
#: the fedoraproject/rockylinux/almalinux entries include the metalink and
#: primary-download hosts, and on the dnsmasq DNS tier any *.fedoraproject.org
#: subdomain is admitted by suffix match.
_PACKAGE_REPO_HOSTS: dict[str, tuple[str, ...]] = {
    "rpm": (
        "mirrors.fedoraproject.org",
        "dl.fedoraproject.org",
        "download.fedoraproject.org",
        "registry.fedoraproject.org",
        "mirrors.rockylinux.org",
        "dl.rockylinux.org",
        "mirrors.almalinux.org",
        "repo.almalinux.org",
        "cdn-ubi.redhat.com",
        "developer.download.nvidia.com",
    ),
    "deb": (
        "archive.ubuntu.com",
        "security.ubuntu.com",
        "ports.ubuntu.com",
        "deb.debian.org",
        "security.debian.org",
        "developer.download.nvidia.com",
    ),
}


def package_repo_hosts(family: str | None) -> tuple[str, ...]:
    """OS package-repository hosts for a package *family* (``deb``/``rpm``).

    The image layer's contribution to a task's egress allowlist: the distro
    repo endpoints in-container ``dnf``/``apt`` need at runtime.  ``None``
    (unrecognized base image) returns the union of every family — generous
    by design, since the caller cannot know which repos the image uses.
    """
    if family is None:
        return tuple(dict.fromkeys(h for hosts in _PACKAGE_REPO_HOSTS.values() for h in hosts))
    return _PACKAGE_REPO_HOSTS.get(family, ())


def detect_family(base_image: str, override: str | None = None) -> str:
    """Resolve the package family for *base_image*, raising for unknown images.

    Same detection as [`known_family`][terok_executor.container.build.known_family], except that an
    unrecognized image raises [`BuildError`][terok_executor.container.build.BuildError] with a hint to set
    ``family:`` explicitly — an image build cannot proceed without one.
    """
    family = known_family(base_image, override)
    if family is None:
        raise BuildError(
            f"Cannot infer package family for base image {base_image!r}. "
            "Set `family: deb` or `family: rpm` under image: in project.yml."
        )
    return family


def build_project_image(
    *,
    dockerfile: Path,
    context_dir: Path,
    target_tag: str,
    extra_tags: tuple[str, ...] = (),
    build_args: dict[str, str] | None = None,
    labels: dict[str, str] | None = None,
    no_cache: bool = False,
    pull_always: bool = False,
) -> None:
    """Build an OCI image from a pre-rendered Dockerfile.

    The thin ``podman build`` invoker that the three opinionated factories
    in this module ([`build_base_images`][terok_executor.container.build.build_base_images], [`build_sidecar_image`][terok_executor.container.build.build_sidecar_image],
    and terok's project/L2 build) share.  Callers own Dockerfile
    rendering, tag naming, label computation, and build-context staging —
    this function only assembles flags and shells out.

    Args:
        dockerfile: Path to the pre-rendered Dockerfile (``-f``).
        context_dir: Build context directory (final positional argument).
        target_tag: Primary image tag (``-t``).
        extra_tags: Additional tags applied to the same build (each becomes
            another ``-t`` on the command line — podman builds once and
            tags the result multiple times).
        build_args: ``--build-arg KEY=VALUE`` pairs.
        labels: ``--label KEY=VALUE`` pairs recorded in the OCI config.
        no_cache: Force full rebuild.
        pull_always: Pull the base image even if a local copy exists.

    Raises:
        BuildError: When podman is not on PATH or the build exits non-zero.
    """
    cmd = ["podman", "build", "-f", str(dockerfile)]
    for key, value in (build_args or {}).items():
        cmd += ["--build-arg", f"{key}={value}"]
    for key, value in (labels or {}).items():
        cmd += ["--label", f"{key}={value}"]
    cmd += ["-t", target_tag]
    for tag in extra_tags:
        cmd += ["-t", tag]
    if no_cache:
        cmd.append("--no-cache")
    if pull_always:
        cmd += podman_pull_always_args()
    cmd.append(str(context_dir))

    try:
        cmd[0] = require_host_tool("podman")
        print("$", shlex.join(cmd))
        subprocess.run(cmd, check=True)
    except FileNotFoundError as exc:
        raise BuildError(_NO_PODMAN) from exc
    except subprocess.CalledProcessError as exc:
        raise BuildError(f"Image build failed: {exc}") from exc


def _tag_image(source: str, alias: str) -> None:
    """Point *alias* at the *source* image via ``podman tag``.

    Idempotent: re-tagging an alias that already resolves to *source* is a
    no-op.  Used by [`build_base_images`][terok_executor.container.build.build_base_images]
    to apply the default-alias tag on a cache hit, where no ``podman build``
    (and therefore no ``-t`` tagging) runs.
    """
    cmd = ["podman", "tag", source, alias]
    try:
        cmd[0] = require_host_tool("podman")
        print("$", shlex.join(cmd))
        subprocess.run(cmd, check=True)
    except FileNotFoundError as exc:
        raise BuildError(_NO_PODMAN) from exc
    except subprocess.CalledProcessError as exc:
        raise BuildError(f"Image tag failed ({alias!r} -> {source!r}): {exc}") from exc


def build_base_images(
    base_image: str = DEFAULT_BASE_IMAGE,
    *,
    user: str | dict[str, Any] | None = None,
    kit: str | None = None,
    experimental: bool = False,
    family: str | None = None,
    agents: str | tuple[str, ...] = "all",
    rebuild: bool = False,
    full_rebuild: bool = False,
    build_dir: Path | None = None,
    tag_as_default: bool = False,
) -> ImageSet:
    """Build L0 + L1 container images and return their tags.

    Skips building if images already exist locally (unless *rebuild* or
    *full_rebuild* is set).  Uses a temporary directory for the build
    context by default; pass *build_dir* to use a specific (empty or
    non-existent) directory instead.

    Args:
        base_image: Base OS image (e.g. ``fedora:44``, ``nvidia/cuda:...``).
        family: Override for the package family (``"deb"`` or ``"rpm"``).
            ``None`` means detect from *base_image* via [`detect_family`][terok_executor.container.build.detect_family].
        agents: Roster entries to install, as the literal string ``"all"``
            (every entry) or a tuple of names (transitively expanded by
            ``depends_on``).  Same selection drives the OCI label, the L1
            tag suffix, the in-container manifest, and the help fragments.
        rebuild: Force rebuild with cache bust (refreshes agent installs).
        full_rebuild: Force rebuild with ``--no-cache`` and a forced base-image re-pull.
        build_dir: Build context directory (must be empty or absent).
        tag_as_default: When ``True``, additionally tag the L1 with the
            unsuffixed default-alias [`l1_image_tag(base_image)`][terok_executor.container.build.l1_image_tag].
            Set by [`ensure_default_l1`][terok_executor.container.build.ensure_default_l1]
            when this build represents the user's *configured* default
            agent selection.  Project / per-agent / partial builds leave
            it ``False`` so the alias keeps pointing at the user's
            default L1, not at whatever was last built.

    Returns:
        [`ImageSet`][terok_executor.container.build.ImageSet] with the L0 and L1 image tags.

    Raises:
        BuildError: If podman is missing, the family cannot be resolved,
            or a build step fails.
        ValueError: If *build_dir* is a file or a non-empty directory,
            or if *agents* contains unknown roster entries.
    """
    from terok_executor.roster import AgentRoster

    if kit and not experimental:
        raise ValueError("image.kit requires experimental: true")
    _validate_build_dir(build_dir)
    _check_podman()

    base_image = _normalize_base_image(base_image)
    roster = AgentRoster.shared()
    selected = roster.resolve_selection(agents)

    builder = ImageBuilder(base_image, family, user, kit, experimental)
    l0_tag = builder.l0_tag
    l1_tag = builder.l1_tag(selected)
    l1_alias = builder.l1_tag()
    extra_tags: tuple[str, ...] = (l1_alias,) if tag_as_default else ()

    # Skip if both images exist and no forced rebuild — done before
    # detect_family() so cached images for unknown bases (built earlier
    # with explicit family) can still be reused without supplying it again.
    if not rebuild and not full_rebuild:
        if _image_exists(l0_tag) and _image_exists(l1_tag):
            # The default alias is applied only as an extra ``-t`` target at
            # build time, so a cache hit would otherwise skip it entirely.
            # A prior non-default build (a project or per-agent L1) leaves the
            # suffixed L1 present while the alias is absent; without this the
            # ``tag_as_default`` request is silently dropped and
            # ``ensure_default_l1`` hands back an alias tag that was never
            # created — ``podman run`` then fails to resolve it.  ``podman
            # tag`` is idempotent, so re-pointing an already-correct alias is
            # a no-op.
            for alias in extra_tags:
                _tag_image(l1_tag, alias)
            return ImageSet(l0=l0_tag, l1=l1_tag)

    fam = detect_family(base_image, override=family)

    plan = plan_image(kit, builder.guest) if kit else None
    if plan:
        # Supply native integration snippets even when the Kit brings the
        # executable and image.agents only names additional tools.
        selected = tuple(sorted(set(selected) | (plan.provides.keys() & roster.installs.keys())))
    # Prepare build context in a safe directory
    import tempfile

    own_tmp = build_dir is None
    context = build_dir or Path(tempfile.mkdtemp(prefix="terok-executor-build-"))

    try:
        try:
            prepare_build_context(context, guest=builder.guest)
            labels = stage_kit(context, plan) if plan else None
            stage_help_fragments(context / "help.d", selected)
            stage_agent_facts(context / "agent-protocols.json", selected)
            stage_provider_protocols(context / "provider-protocols.json", selected)

            # Single timestamp for both render and build-arg consistency
            cache_bust = str(int(time.time()))

            # Render and write Dockerfiles into the build context
            (context / "L0.Dockerfile").write_text(builder.render_l0())
            (context / "L1.cli.Dockerfile").write_text(
                render_l1(
                    l0_tag,
                    family=fam,
                    guest=builder.guest,
                    agents=selected,
                    cache_bust=cache_bust,
                    plan=plan,
                )
            )
        except OSError as exc:
            raise BuildError(
                f"Image build failed preparing base build context for "
                f"{l1_tag!r} at {context}: {exc}"
            ) from exc

        # Build L0 — base dev image (Ubuntu + git + SSH + init script)
        build_project_image(
            dockerfile=context / "L0.Dockerfile",
            context_dir=context,
            target_tag=l0_tag,
            build_args={"BASE_IMAGE": base_image},
            no_cache=full_rebuild,
            pull_always=full_rebuild,
        )

        # The unsuffixed alias is reserved for the user's default L1
        # (whatever they have configured as ``image.agents``).  It must
        # not be retagged on partial / project / per-agent builds —
        # otherwise `terok auth <X>` would silently end up running
        # against an L1 missing X.  Callers that ARE building the
        # user's default selection pass ``tag_as_default=True``.
        build_project_image(
            dockerfile=context / "L1.cli.Dockerfile",
            context_dir=context,
            target_tag=l1_tag,
            labels=labels,
            extra_tags=extra_tags,
            build_args={"BASE_IMAGE": l0_tag, "AGENT_CACHE_BUST": cache_bust},
            no_cache=full_rebuild,
        )

    finally:
        if own_tmp:
            shutil.rmtree(context, ignore_errors=True)

    generations = roster.storage_generations
    versioned = [f"{name} (.g{generations[name]})" for name in selected if generations[name]]
    if versioned:
        print(
            f"Versioned shared mounts: {', '.join(versioned)}. "
            "Files from earlier generations are neither moved nor copied."
        )
    return ImageSet(l0=l0_tag, l1=l1_tag)


def build_sidecar_image(
    base_image: str = DEFAULT_BASE_IMAGE,
    *,
    user: str | dict[str, Any] | None = None,
    family: str | None = None,
    tool_name: str = "coderabbit",
    rebuild: bool = False,
    full_rebuild: bool = False,
    build_dir: Path | None = None,
) -> str:
    """Build the L1 sidecar image for a specific tool. Returns the image tag.

    Ensures L0 exists first (builds it if missing), then builds the
    sidecar image FROM L0.  The sidecar contains only the named tool —
    no agent CLIs, no LLMs.

    Args:
        base_image: Base OS image (passed through to L0 build).
        family: Override for the package family (``"deb"`` or ``"rpm"``).
            ``None`` means detect from *base_image* via [`detect_family`][terok_executor.container.build.detect_family].
        tool_name: Tool to install (selects Jinja2 conditional in template).
        rebuild: Force rebuild with cache bust.
        full_rebuild: Force rebuild with ``--no-cache``.
        build_dir: Build context directory (must be empty or absent).

    Returns:
        The sidecar image tag (e.g. ``terok-l1-sidecar:fedora-44``).

    Raises:
        BuildError: If podman is missing, the family cannot be resolved,
            or a build step fails.
        ValueError: If *build_dir* is a file or a non-empty directory.
    """
    _validate_build_dir(build_dir)
    _check_podman()

    base_image = _normalize_base_image(base_image)
    builder = ImageBuilder(base_image, family, user)
    l0_tag = builder.l0_tag
    sidecar_tag = builder.l1_sidecar_tag

    # Same fast-path as build_base_images: defer detect_family until we
    # know we actually need to render Dockerfiles, so cached sidecars
    # for unknown bases can be reused without re-supplying ``family``.
    if not rebuild and not full_rebuild and _image_exists(sidecar_tag) and _image_exists(l0_tag):
        return sidecar_tag

    fam = detect_family(base_image, override=family)

    # Ensure L0 exists (build if needed)
    if not _image_exists(l0_tag) or full_rebuild:
        build_base_images(
            base_image, family=fam, user=user, rebuild=rebuild, full_rebuild=full_rebuild
        )

    import tempfile

    own_tmp = build_dir is None
    context = build_dir or Path(tempfile.mkdtemp(prefix="terok-executor-sidecar-"))

    try:
        try:
            prepare_build_context(context, guest=builder.guest)
            cache_bust = str(int(time.time()))

            (context / "L1.sidecar.Dockerfile").write_text(
                render_l1_sidecar(
                    l0_tag,
                    family=fam,
                    guest=builder.guest,
                    tool_name=tool_name,
                    cache_bust=cache_bust,
                )
            )
        except OSError as exc:
            raise BuildError(
                f"Image build failed preparing sidecar build context for "
                f"{sidecar_tag!r} at {context}: {exc}"
            ) from exc

        build_project_image(
            dockerfile=context / "L1.sidecar.Dockerfile",
            context_dir=context,
            target_tag=sidecar_tag,
            build_args={"BASE_IMAGE": l0_tag, "TOOL_CACHE_BUST": cache_bust},
            no_cache=full_rebuild,
        )
    finally:
        if own_tmp:
            shutil.rmtree(context, ignore_errors=True)

    return sidecar_tag


# ── Build context ──


def prepare_build_context(dest: Path, *, guest: GuestIdentity = DEFAULT_GUEST) -> None:
    """Stage auxiliary resources into a build context directory.

    After calling this, *dest* contains the resources that Dockerfile
    ``COPY`` directives reference:

    - ``scripts/``     — container helper scripts (init, env, ACP wrappers)
    - ``toad-agents/`` — ACP agent TOML definitions
    - ``tmux/``        — container tmux config

    Dockerfiles themselves are **not** written here — they are rendered
    and placed by [`build_base_images`][terok_executor.container.build.build_base_images] (which calls this function
    internally).
    """
    dest.mkdir(parents=True, exist_ok=True)
    scripts = dest / "scripts"
    stage_scripts(scripts)
    # Only bundled guest programs are templates. Never rewrite a project
    # snippet, an operator mount, or arbitrary contents of the build context.
    if guest != DEFAULT_GUEST:
        for script in scripts.iterdir():
            if script.is_file():
                original = script.read_text()
                rendered = re.sub(r"/home/dev(?=/|\\\\033)", guest.home, original)
                if rendered != original:
                    script.write_text(rendered)
    stage_toad_agents(dest / "toad-agents")
    stage_tmux_config(dest / "tmux")


# ── Dockerfile rendering ──

_BRIDGE_INSTALL = """\
# Socat bridges: SSH signer, vault, gate.  They ship with terok-sandbox, so an
# L1 rebuild is the cadence at which a sandbox upgrade reaches running tasks.
# L0 would pin them to whenever the base image was last rebuilt.
COPY scripts/ssh-agent-bridge.sh /usr/local/bin/ssh-agent-bridge.sh
COPY scripts/ensure-bridges.sh /usr/local/bin/ensure-bridges.sh
RUN chmod +x /usr/local/bin/ssh-agent-bridge.sh /usr/local/bin/ensure-bridges.sh"""
"""Dockerfile lines that install the sandbox bridge scripts.

Both L1 templates render it.  One definition, so a change cannot reach the
agent image and miss the sidecar.
"""


def render_l0(
    base_image: str = DEFAULT_BASE_IMAGE,
    *,
    family: str | None = None,
    guest: GuestIdentity | None = None,
) -> str:
    """Render the L0 (base dev) Dockerfile.

    The *base_image* is normalised before rendering so that blank or
    whitespace-only values produce a valid Dockerfile.  *family*
    (``"deb"`` or ``"rpm"``) selects the package-manager branch of the
    template; ``None`` resolves it via [`detect_family`][terok_executor.container.build.detect_family].

    The rendered template ships a single vendor unit
    (``sshd-terok.service``) gated on a stock ``ConditionFileNotEmpty=``
    over ``/etc/ssh/authorized_keys.d/terok``.  The trust file ships
    empty, so the unit is skipped at boot under crun (no keys ⇒ no
    listener); under krun terok bind-mounts the live host pubkey over
    it at launch, the condition flips to true, sshd starts on TCP 22,
    and the host reaches the guest via the per-task host port that
    podman's passt has forwarded into the guest namespace.  One image,
    one build, two runtimes — and "off" is structural, not just inert.
    """
    base_image = _normalize_base_image(base_image)
    fam = detect_family(base_image, override=family)
    previous = image_guest(base_image)
    return _render_template(
        "l0.dev.Dockerfile.template",
        {
            "BASE_IMAGE": base_image,
            "family": fam,
            "guest": guest or previous,
            "previous": previous if previous != DEFAULT_GUEST else None,
        },
    )


def render_l1(
    l0_image: str,
    *,
    plan: KitPlan | None = None,
    guest: GuestIdentity = DEFAULT_GUEST,
    family: str,
    agents: tuple[str, ...] | str = "all",
    cache_bust: str = "0",
) -> str:
    """Render the L1 (agent CLI) Dockerfile for the given agent selection.

    *l0_image* is the tag of the L0 image to build on top of.  *family*
    (``"deb"`` or ``"rpm"``) selects the package-manager branch and is
    required — there is no L0 reference to detect from at this point, so
    callers must supply the value resolved at the L0 level (typically via
    [`detect_family`][terok_executor.container.build.detect_family]).  Each roster install snippet is itself rendered
    as a Jinja template with ``family`` in scope, so snippets can carry
    ``{% if family == "deb" %}…{% else %}…{% endif %}`` branches for
    package-manager-specific commands.  *agents* is a tuple of
    already-resolved roster names (or the literal string ``"all"``); the
    template loops over them and emits each one's install snippets.
    *cache_bust* invalidates the per-agent install layers when changed
    (typically set to a Unix timestamp).
    """
    from terok_executor.roster import AgentRoster

    roster = AgentRoster.shared()
    selected = roster.resolve_selection(agents)
    installs = roster.installs
    generations = roster.storage_generations

    supplied = plan.provides if plan else {}
    root_snippets = [
        _render_snippet(snippet, family, guest)
        for n in selected
        for snippet in (installs[n].integration, "" if n in supplied else installs[n].run_as_root)
        if snippet
    ]
    dev_snippets = [
        _render_snippet(installs[n].run_as_dev, family, guest)
        for n in selected
        if n not in supplied and installs[n].run_as_dev
    ]

    return _render_template(
        "l1.agent-cli.Dockerfile.template",
        {
            "BASE_IMAGE": l0_image,
            "guest": guest,
            "AGENT_CACHE_BUST": cache_bust,
            "bridge_install": _BRIDGE_INSTALL,
            "family": family,
            "kit": plan,
            "kit_env": kit_environment(plan) if plan else {},
            "install_root_snippets": root_snippets,
            "install_dev_snippets": dev_snippets,
            "installed_agents_csv": ",".join(selected),
            "agents_label": AGENTS_LABEL,
            "storage_generations_label": STORAGE_GENERATIONS_LABEL,
            "storage_generations": shlex.quote(
                json.dumps(
                    {name: generations[name] for name in selected},
                    separators=(",", ":"),
                )
            ),
            "inputs_protocol_label": INPUTS_PROTOCOL_LABEL,
            "inputs_protocol": INPUTS_PROTOCOL,
            "installed_env_path": INSTALLED_ENV_PATH,
            "agent_protocols_path": AGENT_PROTOCOLS_PATH,
            "provider_protocols_path": PROVIDER_PROTOCOLS_PATH,
        },
    )


def render_l1_sidecar(
    l0_image: str,
    *,
    guest: GuestIdentity = DEFAULT_GUEST,
    family: str,
    tool_name: str = "coderabbit",
    cache_bust: str = "0",
) -> str:
    """Render the L1 sidecar (tool-only) Dockerfile.

    The sidecar image is built FROM L0 (not L1) and installs a single
    tool binary — no agent CLIs, no LLMs.  *family* (required) selects
    the package-manager branch; *tool_name* selects which tool install
    block to activate via Jinja2 conditional.
    """
    return _render_template(
        "l1.sidecar.Dockerfile.template",
        {
            "BASE_IMAGE": l0_image,
            "guest": guest,
            "TOOL_CACHE_BUST": cache_bust,
            "inputs_protocol_label": INPUTS_PROTOCOL_LABEL,
            "inputs_protocol": INPUTS_PROTOCOL,
            "bridge_install": _BRIDGE_INSTALL,
            "tool_name": tool_name,
            "family": family,
        },
    )


# ── Resource staging ──


def stage_scripts(dest: Path) -> None:
    """Stage container helper scripts into *dest*.

    Copies executor's own ``resources/scripts/`` then overlays the
    socat-based bridge scripts that ship with ``terok_sandbox``
    (``ensure-bridges.sh`` + ``ssh-agent-bridge.sh``).  The bridges
    live in sandbox because they encode sandbox-level concerns with
    no executor-specific logic; executor still bundles them into the
    build context so the L1 Dockerfiles' ``COPY scripts/…`` lines keep
    finding them at their established names.

    Raises [`BuildError`][terok_executor.container.build.BuildError]
    when ``terok_sandbox`` is not importable — sandbox is a hard
    dependency in ``pyproject.toml``, but a broken install would
    otherwise surface as a raw ``ModuleNotFoundError`` traceback.
    """
    if dest.exists():
        shutil.rmtree(dest)
    _copy_package_tree("terok_executor", "resources/scripts", dest)
    try:
        _copy_package_tree("terok_sandbox", "resources/bridges", dest)
    except ModuleNotFoundError as exc:
        raise BuildError(
            "terok_sandbox is not importable — its bridge resources "
            "(resources/bridges/) could not be staged into the build "
            "context.  Reinstall terok-executor's dependencies to fix."
        ) from exc
    _clean_packaging_artifacts(dest)


def stage_toad_agents(dest: Path) -> None:
    """Stage Toad ACP agent TOML definitions into *dest*.

    These describe OpenCode-based agents (Blablador, KISSKI, etc.) that are
    injected into Toad's bundled agent directory at container build time.
    """
    if dest.exists():
        shutil.rmtree(dest)
    _copy_package_tree("terok_executor", "resources/toad-agents", dest)
    _clean_packaging_artifacts(dest)


def stage_help_fragments(dest: Path, agents: tuple[str, ...]) -> None:
    """Render the baked ``hilfe`` help fragments into *dest*.

    Writes one file per *bakeable* section — only ``dev_tool`` (see the
    module-level ``_HELP_SECTION_FILES`` map) — holding the labels of the
    selected entries that have a ``help:`` block, with backslash escapes
    (``\\033[...]``) interpreted into real ANSI so that ``hilfe`` only needs to
    ``cat`` them.  The ``agent`` section is deliberately not baked: ``hilfe``
    renders it at runtime so unusable agents can be dimmed (see
    [`stage_agent_facts`][terok_executor.container.build.stage_agent_facts]).  Empty sections are omitted;
    ``hilfe`` skips missing files.
    """
    from terok_executor.roster import AgentRoster

    helps = AgentRoster.shared().helps

    by_section: dict[str, list[str]] = {}
    for name in agents:
        spec = helps.get(name)
        if spec is None or not spec.label or spec.section not in _HELP_SECTION_FILES:
            continue
        by_section.setdefault(spec.section, []).append(spec.label)

    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for section, lines in by_section.items():
        decoded = "".join(_decode_label_escapes(line) + "\n" for line in lines)
        (dest / _HELP_SECTION_FILES[section]).write_text(decoded, encoding="utf-8")


def stage_agent_facts(dest_file: Path, agents: tuple[str, ...]) -> None:
    """Bake the per-agent facts the in-container readiness layer needs, as JSON.

    For every selected entry in the ``agent`` help section, records a small
    record — ``{"protocol", "label"}`` — so that ``terok-agents`` can decide, at
    runtime, whether each agent has an authenticated provider it can talk to,
    and ``hilfe`` can render it bright or dimmed:

    - ``protocol`` — the wire protocol the agent speaks (``None`` for entries
      with no fixed protocol, e.g. the ``toad`` frontend).  An agent is usable
      when *any* authenticated provider serves this protocol — not tied to a
      single default — so the protocol, not a provider name, is the fact that
      matters.  The provider→protocol universe is baked separately by
      [`stage_provider_protocols`][terok_executor.container.build.stage_provider_protocols].
    - ``label`` — the banner line, escapes already decoded to real ANSI.

    These facts are the only roster knowledge the container environment cannot
    reconstruct, so they travel into the image alongside the help fragments.
    The file is always written — an empty object when the selection has no
    agent-section entries — so the Dockerfile ``COPY`` always has a source.
    """
    from terok_executor.roster import AgentRoster

    roster = AgentRoster.shared()
    agents_by_name = roster.agents
    helps = roster.helps

    facts: dict[str, dict[str, str | None]] = {}
    for name in agents:
        spec = helps.get(name)
        if spec is None or not spec.label or spec.section != "agent":
            continue
        agent = agents_by_name.get(name)
        facts[name] = {
            "protocol": agent.protocol if agent else None,
            "label": _decode_label_escapes(spec.label),
        }
    dest_file.parent.mkdir(parents=True, exist_ok=True)
    dest_file.write_text(json.dumps(facts, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def stage_provider_protocols(dest_file: Path, agents: tuple[str, ...]) -> None:
    """Bake the wire-protocol → candidate-providers universe as JSON.

    For every protocol any selected agent speaks, records the sorted list of
    providers whose ``serves`` covers it — i.e. the providers a user could
    authenticate to make those agents usable.  This is what lets ``hilfe`` turn
    a dimmed agent's ``needs an openai-chat provider`` into an actionable list
    under the providers section, including providers not yet authenticated
    (which the container environment, carrying only *authenticated* providers,
    cannot enumerate on its own).

    Scoped to the protocols actually in play for this image, so an L1 without a
    given agent doesn't advertise providers for a protocol nothing speaks.  The
    file is always written — an empty object when no selected agent speaks a
    protocol — so the Dockerfile ``COPY`` always has a source.
    """
    from terok_executor.roster import AgentRoster

    roster = AgentRoster.shared()
    agents_by_name = roster.agents
    providers = roster.providers

    protocols = {
        agents_by_name[name].protocol
        for name in agents
        if name in agents_by_name and agents_by_name[name].protocol
    }
    universe = {
        protocol: sorted(name for name, prov in providers.items() if protocol in prov.serves)
        for protocol in protocols
    }
    dest_file.parent.mkdir(parents=True, exist_ok=True)
    dest_file.write_text(json.dumps(universe, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def stage_tmux_config(dest: Path) -> None:
    """Stage the container tmux configuration into *dest*.

    Copies ``container-tmux.conf`` — the green-status-bar config that
    distinguishes container tmux sessions from host tmux.
    """
    if dest.exists():
        shutil.rmtree(dest)
    _copy_package_tree("terok_executor", "resources/tmux", dest)
    _clean_packaging_artifacts(dest)


# ── Image naming ──


def l0_image_tag(base_image: str) -> str:
    """Return the L0 base dev image tag for *base_image*."""
    return f"terok-l0:{_base_tag(base_image)}"


def l1_image_tag(base_image: str, agents: tuple[str, ...] | None = None) -> str:
    """Return the L1 agent CLI image tag for *base_image* and a selection.

    When *agents* is ``None``, returns the unsuffixed **default-alias**
    (e.g. ``terok-l1-cli:fedora-44``).  This alias points at whichever
    L1 was last built with ``tag_as_default=True`` — i.e. the L1 that
    holds the user's configured default agent selection.  Project /
    per-agent / partial builds get only their suffixed tag and never
    touch the alias, so ``terok auth <provider>`` can rely on the alias
    actually containing every agent the user configured.

    When *agents* is a tuple of names, appends a sorted ``-a-b-c``
    suffix (``-`` is the only spec-valid separator that ``_base_tag``
    already uses) so multiple selections coexist in the local image
    store and stay individually addressable.  Agent name fragments are
    passed through the same ``_base_tag`` sanitiser to keep the final
    tag within the OCI tag charset (``[A-Za-z0-9_.-]``).

    The full tag (after ``:``) is bounded by `_MAX_TAG_LEN`.  When
    the readable ``base-a-b-c`` form would overflow, the agent portion
    is replaced with a SHA1 digest of the sorted selection — same
    collision-resistant fallback pattern `_base_tag` uses
    internally for overlong image names.
    """
    base_tag = _base_tag(base_image)
    if agents is None:
        return f"terok-l1-cli:{base_tag}"
    readable_suffix = "-".join(_base_tag(a) for a in sorted(agents)) if agents else "empty"
    if len(base_tag) + 1 + len(readable_suffix) <= _MAX_TAG_LEN:
        return f"terok-l1-cli:{base_tag}-{readable_suffix}"
    suffix = hashlib.sha1(
        ",".join(sorted(agents)).encode("utf-8"), usedforsecurity=False
    ).hexdigest()[:_AGENT_DIGEST_LEN]
    # Pathological case: a base already near _MAX_TAG_LEN leaves no room
    # even for the digest.  Trim base_tag further — same collision-resistant
    # shape as the digest fallback itself.
    max_base = _MAX_TAG_LEN - 1 - _AGENT_DIGEST_LEN
    if len(base_tag) > max_base:
        base_tag = base_tag[:max_base]
    return f"terok-l1-cli:{base_tag}-{suffix}"


def l1_sidecar_image_tag(base_image: str) -> str:
    """Return the L1 sidecar (tool-only) image tag for *base_image*."""
    return f"terok-l1-sidecar:{_base_tag(base_image)}"


# ── Private helpers ──


def _validate_build_dir(build_dir: Path | None) -> None:
    """Reject *build_dir* if it is a file or a non-empty directory."""
    if build_dir is None:
        return
    if build_dir.is_file():
        raise ValueError(f"build_dir is a file, not a directory: {build_dir}")
    if build_dir.exists() and any(build_dir.iterdir()):
        raise ValueError(f"build_dir must be empty or absent: {build_dir}")


def _normalize_base_image(base_image: str | None) -> str:
    """Normalize a base image string, falling back to the default."""
    return (base_image or "").strip() or DEFAULT_BASE_IMAGE


# Permissive OCI-ish reference shape; the WHY (Dockerfile-injection
# avoidance) lives in ``_validate_base_image``'s docstring.
#
# Three optional pieces compose: an upfront ``host[:port]/`` registry
# component (the ``:port`` is what made ``localhost:5000/ubuntu:24.04``
# previously fail — ``:`` was only allowed once, in the tag slot), the
# name body, and the usual ``:tag`` / ``@sha256:digest`` trailers.
#
# ``re.ASCII`` keeps ``\d`` and ``\w`` from accepting other scripts.
_IMAGE_REGISTRY = r"[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?(?::\d+)?"
_IMAGE_NAME = r"[A-Za-z0-9](?:[A-Za-z0-9._/-]*[A-Za-z0-9])?"
_IMAGE_TAG = r"\w[\w.-]*"
_IMAGE_DIGEST = r"sha256:[A-Fa-f0-9]{64}"
_BASE_IMAGE_RE = re.compile(
    f"(?:{_IMAGE_REGISTRY}/)?{_IMAGE_NAME}(?::{_IMAGE_TAG})?(?:@{_IMAGE_DIGEST})?", re.ASCII
)


def _validate_base_image(ref: str) -> str:
    """Reject base images that could inject Dockerfile directives at render time.

    ``ARG BASE_IMAGE={{ BASE_IMAGE }}`` interpolates *ref* into the
    rendered Dockerfile.  A value carrying ``\\n`` or other control
    bytes would terminate the ARG line and let the rest of the string
    be parsed as additional instructions (``RUN curl ... | sh``,
    ``ADD ...``).  Validate up-front; the loose OCI shape covers the
    real-world bases that ``detect_family`` already accepts without
    pretending to be a complete parser.
    """
    if any(c.isspace() or ord(c) < 0x20 for c in ref):
        raise BuildError(f"base_image {ref!r}: contains whitespace or control characters")
    if len(ref) > 256:
        raise BuildError(f"base_image {ref!r}: exceeds 256-character bound")
    if not _BASE_IMAGE_RE.fullmatch(ref):
        raise BuildError(f"base_image {ref!r}: not a recognisable OCI reference shape")
    return ref


def _split_image_ref(ref: str) -> tuple[str, str]:
    """Split an OCI image reference into ``(name_without_tag, tag)``.

    Strips an optional ``@digest`` suffix first, then peels off the
    trailing ``:tag`` only when the last ``:`` lies after the last ``/``
    — so ``localhost:5000/fedora:44`` keeps the registry port intact
    in *name* and yields ``"24.04"`` as *tag*.  Refs without a tag
    return an empty string for *tag*.
    """
    name = ref.split("@", 1)[0]  # drop digest
    if name.rfind(":") > name.rfind("/"):
        name, _, tag = name.rpartition(":")
        return name, tag
    return name, ""


def _base_tag(base_image: str) -> str:
    """Derive a safe OCI tag fragment from an arbitrary base image string.

    Replaces non-alphanumeric characters (except ``_``, ``.``, ``-``) with
    dashes, lowercases, and truncates with a SHA1 suffix if too long.
    """
    raw = _normalize_base_image(base_image)
    tag = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw).strip("-.").lower() or _DEFAULT_TAG
    if len(tag) > 120:
        digest = hashlib.sha1(raw.encode("utf-8"), usedforsecurity=False).hexdigest()[:8]
        tag = f"{tag[:111]}-{digest}"
    return tag


@lru_cache(maxsize=1)
def _jinja_env() -> Environment:
    """Shared stateless Jinja2 environment for all Dockerfile rendering."""
    return Environment(  # nosec B701 - Dockerfile output, not HTML
        loader=BaseLoader(), keep_trailing_newline=True, autoescape=False
    )


def _render_template(template_name: str, variables: dict[str, Any]) -> str:
    """Render a Jinja2 Dockerfile template from package resources.

    Templates live in ``resources/templates/``.  The L0/L1 templates
    branch on a ``family`` variable (``deb``/``rpm``); the L1 template
    also iterates over pre-rendered per-agent install snippets.
    """
    raw = (resources.files("terok_executor") / "resources" / "templates" / template_name).read_text(
        encoding="utf-8"
    )
    return _jinja_env().from_string(raw).render(**variables)


def _render_snippet(snippet: str, family: str, guest: GuestIdentity = DEFAULT_GUEST) -> str:
    """Render a per-agent install snippet with *family* in Jinja scope.

    Roster install snippets may contain ``{% if family == "deb" %}…{% else %}…
    {% endif %}`` branches; non-family-aware snippets pass through unchanged.
    """
    return (
        _jinja_env()
        .from_string(snippet)
        .render(family=family, guest=guest)
        .replace("/home/dev/", guest.home + "/")
    )


def _copy_package_tree(package: str, rel_path: str, dest: Path) -> None:
    """Copy a directory tree from package resources to a filesystem path.

    Uses ``importlib.resources`` Traversable API so it works from
    wheels and zip installs.
    """
    root = resources.files(package) / rel_path

    def _recurse(src, dst: Path) -> None:  # type: ignore[no-untyped-def]
        dst.mkdir(parents=True, exist_ok=True)
        for child in src.iterdir():
            out = dst / child.name
            if child.is_dir():
                _recurse(child, out)
            else:
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(child.read_bytes())

    _recurse(root, dest)


def _clean_packaging_artifacts(dest: Path) -> None:
    """Remove __pycache__ dirs and __init__.py from a staged directory."""
    for unwanted in dest.rglob("__pycache__"):
        shutil.rmtree(unwanted)
    init = dest / "__init__.py"
    if init.exists():
        init.unlink()


def _check_podman() -> None:
    """Raise [`BuildError`][terok_executor.container.build.BuildError] if podman is not on PATH."""
    if find_host_tool("podman") is None:
        raise BuildError(_NO_PODMAN)


def _image_exists(image: str) -> bool:
    """Check if a container image exists locally."""
    result = subprocess.run(
        [require_host_tool("podman"), "image", "exists", image],
        capture_output=True,
    )
    return result.returncode == 0


def image_agents(image: str) -> set[str]:
    """Return the set of agent names installed in *image*.

    Reads the ``ai.terok.agents`` OCI label baked into the L1 image at
    build time (see [`AGENTS_LABEL`][terok_executor.container.build.AGENTS_LABEL]).
    Returns an empty set if the image is missing, has no label, or its
    label is empty — never raises on inspection failure, since callers
    use the result to make a "image good enough?" decision and an
    empty set always means "no, rebuild".
    """
    try:
        result = subprocess.run(
            [
                require_host_tool("podman"),
                "image",
                "inspect",
                image,
                "--format",
                f'{{{{ index .Config.Labels "{AGENTS_LABEL}" }}}}',
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return set()
    if result.returncode != 0:
        return set()
    csv = result.stdout.strip()
    return {a for a in csv.split(",") if a} if csv else set()


def ensure_default_l1(
    base_image: str = DEFAULT_BASE_IMAGE,
    *,
    user: str | dict[str, Any] | None = None,
    family: str | None = None,
    agents: str | tuple[str, ...] = "all",
) -> str:
    """Return the default-alias L1 tag, building the user's default L1 if absent.

    Used by ``terok auth`` (and the equivalent standalone-executor flow)
    to resolve a host-wide L1 image that contains every agent the user
    has configured.  If the alias already exists locally, it is trusted
    and returned as-is — the alias is reserved for the user's default
    selection (see [`l1_image_tag`][terok_executor.container.build.l1_image_tag]),
    so its contents are well-defined.  When the alias is missing the
    function builds it via [`build_base_images`][terok_executor.container.build.build_base_images]
    with ``tag_as_default=True``.

    *agents* defaults to the literal string ``"all"`` so standalone
    callers get the whole roster.  terok passes the user's configured
    ``image.agents`` value here so the alias means *"every agent the
    user has enabled"* rather than the implementation-default roster.
    """
    alias = ImageBuilder(base_image, family, user).l1_tag()
    if not _image_exists(alias):
        build_base_images(
            base_image=base_image,
            family=family,
            user=user,
            agents=agents,
            tag_as_default=True,
        )
    return alias
