# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""First-run readiness gate for ``terok-executor run``.

Mandatory prerequisites (podman, sandbox services, container images)
block the launch if unmet after interactive remediation; optional
prerequisites (SSH key, per-agent credentials) print the consequence
of skipping and let the launch proceed.

The check-and-fix surface lives on the [`Preflight`][terok_executor.preflight.Preflight]
class: parameters that thread through every probe (provider, base
image, family, interactivity mode, ``--yes`` short-circuit) are held
once on the instance instead of being repeated in every free-function
signature.  Callers construct ``Preflight(provider="claude").run()``
in production; tests construct it with defaults and call individual
``check_*`` methods.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from terok_util import find_host_tool, require_host_tool

MIN_PODMAN_VERSION = (4, 3)
"""Oldest podman the launch path is tested against.

4.3 introduced the ``keep-id:uid=…`` userns mode terok prefers and
matches the oldest distro in the test matrix (Debian 12).  Older
clients are warned about, not blocked: terok-util downgrades the
userns args for them, so launches degrade rather than break."""


@dataclass(frozen=True)
class CheckResult:
    """Outcome of a single prerequisite check."""

    name: str
    ok: bool
    message: str


# Names of the checks that report from more than one branch.
_SANDBOX_SERVICES = "sandbox services"
_SSH_KEY = "ssh key"

#: Readiness message for the shield kill-switch — the hooks are installed,
#: the operator opted out, and every container gets an unrestricted network.
SHIELD_DISABLED_MESSAGE = "shield disabled by operator (containers have unrestricted network)"


@dataclass(frozen=True)
class Preflight:
    """Holds the parameters that thread through every prerequisite check.

    The orchestrator [`run`][terok_executor.preflight.Preflight.run]
    walks every gate / probe in order and reports a single
    "mandatory-everything-passed" verdict.  Individual probes
    ([`check_podman`][terok_executor.preflight.Preflight.check_podman]
    etc.) are exposed as methods so callers (doctor surfaces, tests)
    can ask narrow questions without paying for the full sweep.
    """

    provider: str
    base_image: str = "ubuntu:24.04"
    family: str | None = None
    interactive: bool = True
    assume_yes: bool = field(default=False)
    credential_set: str = "default"
    """Vault DB namespace to check for stored credentials.  Pairs with
    [`Authenticator.run`][terok_executor.credentials.auth.Authenticator.run]'s
    ``credential_set`` — a project running with per-project credentials
    passes its own value so the preflight verdict reflects what the
    runtime will actually load, not the shared host-wide bucket."""

    mounts_dir: Path | None = None
    """Override for the agent-config mount tree.  ``None`` means use the
    global [`paths.mounts_dir`][terok_executor.paths.mounts_dir].  Callers
    that pair a non-``"default"`` ``credential_set`` with a per-project
    mount tree (terok in scope=project mode) must override this too —
    otherwise the captured OAuth credential's post-capture writer drops
    the phantom marker into the wrong tree and the runtime never sees it."""

    # ── Orchestrator ───────────────────────────────────────────────

    def run(self) -> bool:
        """Run every prerequisite check and return ``True`` iff mandatory items pass.

        In non-interactive mode, missing mandatory prerequisites are
        reported once and the return is ``False``; in interactive mode
        each one is offered up as a y/N fix before counting against
        readiness.  Optional items never turn the return into ``False`` —
        their consequence is printed and the launch proceeds.
        """
        print()
        all_ready = True

        if not self._require_podman():
            return False

        self._offer_git()

        if not self._require_sandbox_services():
            all_ready = False

        if not self._require_images():
            all_ready = False

        self._offer_ssh_key()
        self._offer_credentials()
        self._note_shield_disabled()

        if all_ready and self.interactive:
            self._provider_hints()

        print()
        return all_ready

    # ── Mandatory gates ────────────────────────────────────────────

    def _require_podman(self) -> bool:
        """Hard-stop when podman is missing — nothing terok can install it with."""
        r = self.check_podman()
        _print_step(r)
        if not r.ok:
            print(
                "      Install podman first: https://podman.io/docs/installation",
                file=sys.stderr,
            )
            return False
        return True

    def _require_sandbox_services(self) -> bool:
        """Install shield hooks if needed; report remaining gap if not."""
        r = self.check_sandbox_services()
        if not r.ok and self.interactive:
            print(f"  {r.name}... {r.message}")
            if self._confirm("Install shield hooks now?") and _fix_sandbox_services():
                r = self.check_sandbox_services()
        _print_step(r)
        if not r.ok:
            print("      Run: terok-executor setup", file=sys.stderr)
        return r.ok

    def _offer_git(self) -> None:
        """Surface a missing ``git`` binary — gate stops working but launches proceed.

        A container without a gate is just as secure as one with: the gate
        only provides the git push channel.  So this is informational, not
        a remediation step — there's no "fix it for me" prompt because
        installing git is the operator's call (distro-specific package
        manager, root needed).  The consequence is named explicitly so the
        operator can decide whether the gate matters to them.
        """
        r = self.check_git()
        _print_step(r)
        if not r.ok:
            print("      Without git, the host-side git gate is disabled —")
            print("      containers will run without the git push channel.")

    def _require_images(self) -> bool:
        """Build L0+L1 images if missing — mandatory, first-run-heavy."""
        r = self.check_images()
        if not r.ok and self.interactive:
            print(f"  {r.name}... {r.message}")
            if self._confirm("Build container images now?") and _fix_images(
                self.base_image, family=self.family
            ):
                r = self.check_images()
        _print_step(r)
        if not r.ok:
            print("      Run: terok-executor build", file=sys.stderr)
        return r.ok

    # ── Optional offers ────────────────────────────────────────────

    def _offer_ssh_key(self) -> None:
        """Generate a gate-signing SSH key when missing; gate push is the consequence."""
        r = self.check_ssh_key()
        if not r.ok and self.interactive:
            print(f"  {r.name}... {r.message}")
            if self._confirm("Generate an SSH key for gate signing?") and _fix_ssh_key():
                r = self.check_ssh_key()
        _print_step(r)
        if not r.ok:
            print("      Without a gate SSH key, git push via the gate won't work.")

    def _offer_credentials(self) -> None:
        """Authenticate *provider* when missing; login-on-first-turn is the consequence."""
        r = self.check_credentials()
        if not r.ok and self.interactive:
            print(f"  {r.name}... {r.message}")
            if self._confirm(f"Authenticate {self.provider} now?") and _fix_credentials(
                self.provider,
                base_image=self.base_image,
                family=self.family,
                credential_set=self.credential_set,
                mounts_dir=self.mounts_dir,
            ):
                r = self.check_credentials()
        _print_step(r)
        if not r.ok:
            print(
                f"      Without credentials, {self.provider} will prompt for login on first turn."
            )

    def _note_shield_disabled(self) -> None:
        """Surface the kill-switch override when set — regular shield state is in sandbox-services."""
        from terok_executor.integrations.sandbox import check_environment

        if check_environment().health == "disabled":
            print("\n  Note: shield is disabled — containers have unrestricted network")

    # ── Prerequisite probes ────────────────────────────────────────

    def check_podman(self) -> CheckResult:  # noqa: PLR6301
        """Verify that podman is installed, responds, and meets the tested version floor.

        A podman older than [`MIN_PODMAN_VERSION`][terok_executor.preflight.MIN_PODMAN_VERSION]
        still passes (``ok``) — launches degrade rather than break, and
        blocking would kill unofficial use on frozen-distro hosts — but
        the result message carries the warning instead of a bare "ok".
        """
        if not (podman := find_host_tool("podman")):
            return CheckResult("podman", False, "not found on PATH")
        try:
            result = subprocess.run(
                [podman, "version", "--format", "{{.Client.Version}}"],
                capture_output=True,
                timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return CheckResult("podman", False, f"found but not responding: {exc}")
        if result.returncode != 0:
            detail = (result.stderr or b"").decode(errors="ignore").strip() or "non-zero exit"
            return CheckResult("podman", False, f"found but not responding: {detail}")
        version = (result.stdout or b"").decode(errors="ignore").strip()
        if _version_below_floor(version):
            floor = ".".join(map(str, MIN_PODMAN_VERSION))
            return CheckResult(
                "podman",
                True,
                f"version {version} is older than the tested minimum {floor} — "
                "unsupported; expect degraded behavior",
            )
        return CheckResult("podman", True, "ok")

    def check_git(self) -> CheckResult:  # noqa: PLR6301
        """Report whether ``git`` is available on the host PATH.

        Informational only: terok-sandbox's git gate uses the host git
        binary to mirror upstream repositories, but a container without a
        gate is functionally identical from a security perspective — the
        gate exists to provide a *push channel*, not to enforce isolation.
        A missing git therefore degrades the workflow (no in-container
        ``git push``) but never blocks a launch.
        """
        if not find_host_tool("git"):
            return CheckResult("git", False, "not found on PATH — git gate disabled")
        return CheckResult("git", True, "ok")

    def check_sandbox_services(self) -> CheckResult:  # noqa: PLR6301
        """Verify the shield OCI hooks are installed.

        The vault and git gate are not host services: the per-container
        supervisor (spawned by the terok-sandbox OCI hook) embeds the
        vault proxy *and* serves the git gate in-process, both starting
        on demand.  The only host-side service that must exist before a
        launch is therefore the shield OCI hooks; the git binary that
        drives gate mirrors is surfaced separately by
        [`check_git`][terok_executor.preflight.Preflight.check_git].
        """
        from terok_executor.integrations.sandbox import SandboxConfig, check_environment

        # One SandboxConfig read keeps the probe from rebuilding it from
        # layered YAML on every call.
        health = check_environment(SandboxConfig()).health
        # "disabled" means the hooks are installed but the operator opted
        # out — a ready environment, named as such so ``setup --check``
        # shows the unrestricted network; only a genuinely missing/broken
        # environment fails the check.
        if health == "disabled":
            return CheckResult(_SANDBOX_SERVICES, True, SHIELD_DISABLED_MESSAGE)
        if health != "ok":
            return CheckResult(_SANDBOX_SERVICES, False, "missing: shield hooks")
        return CheckResult(_SANDBOX_SERVICES, True, "shield ready")

    def check_images(self) -> CheckResult:
        """Check whether L0+L1 container images exist."""
        from terok_executor.container.build import ImageBuilder

        builder = ImageBuilder.configured(self.base_image, self.family)
        if builder.kit and not builder.experimental:
            return CheckResult("container images", False, "image.kit requires experimental: true")
        try:
            tag = builder.configured_l1_tag()
        except ValueError as exc:
            return CheckResult("container images", False, str(exc))
        try:
            result = subprocess.run(
                [require_host_tool("podman"), "image", "exists", tag],
                capture_output=True,
                timeout=10,
            )
            if result.returncode == 0:
                return CheckResult("container images", True, "ready")
        except (OSError, subprocess.TimeoutExpired):
            pass
        return CheckResult("container images", False, "not built")

    def check_credentials(self) -> CheckResult:
        """Check whether credentials are stored for the configured *provider*."""
        from terok_executor.integrations.sandbox import SandboxConfig

        try:
            db = SandboxConfig().open_credential_db()
        except Exception:  # noqa: BLE001
            return CheckResult(
                f"{self.provider} credentials", False, "credential database unavailable"
            )
        try:
            # Credentials are keyed by the resolved provider (claude → anthropic).
            from terok_executor.credentials.auth import credential_provider

            cred = db.load_credential(self.credential_set, credential_provider(self.provider))
        finally:
            db.close()
        if cred:
            return CheckResult(f"{self.provider} credentials", True, "stored")
        return CheckResult(f"{self.provider} credentials", False, "not found")

    def check_ssh_key(self, scope: str = "standalone") -> CheckResult:  # noqa: PLR6301
        """Check whether a gate-signing SSH key exists for *scope*."""
        from terok_executor.integrations.sandbox import SandboxConfig

        try:
            db = SandboxConfig().open_credential_db()
        except Exception:  # noqa: BLE001
            return CheckResult(_SSH_KEY, False, "credential database unavailable")
        try:
            keys = db.list_ssh_keys_for_scope(scope)
        finally:
            db.close()
        if keys:
            return CheckResult(_SSH_KEY, True, f"{len(keys)} key(s) registered for '{scope}'")
        return CheckResult(_SSH_KEY, False, f"none registered for '{scope}'")

    def check_shield(self) -> CheckResult:  # noqa: PLR6301
        """Check whether shield OCI hooks are installed (informational)."""
        from terok_executor.integrations.sandbox import check_environment

        ec = check_environment()
        if ec.health == "ok":
            return CheckResult("shield", True, "active")
        if ec.health == "disabled":
            return CheckResult("shield", True, SHIELD_DISABLED_MESSAGE)
        return CheckResult("shield", False, "not installed (containers have unrestricted network)")

    # ── Interactive remediation ────────────────────────────────────

    def _confirm(self, prompt: str) -> bool:
        """Ask a yes/no question; ``self.assume_yes`` short-circuits with True."""
        if self.assume_yes:
            print(f"  {prompt} [Y/n] y")
            return True
        try:
            answer = input(f"  {prompt} [Y/n] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return False
        return answer in ("", "y", "yes")

    def _provider_hints(self) -> None:
        """Print a hint about authenticating additional tools."""
        from terok_executor.roster import AgentRoster

        roster = AgentRoster.shared()
        others = sorted(name for name in roster.all_names if name != self.provider)
        if others:
            print("\n  Hint: authenticate additional tools with: terok-executor auth <name>")
            print(f"        Available: {', '.join(others)}")


# ── Remediation helpers (free; not parameterised by Preflight state) ───


def _fix_sandbox_services() -> bool:
    """Self-heal missing sandbox services via [`ensure_sandbox_ready`][terok_executor.sandbox.ensure_sandbox_ready]."""
    from terok_executor.sandbox import ensure_sandbox_ready

    try:
        ensure_sandbox_ready()
    except (SystemExit, Exception) as exc:  # noqa: BLE001  # NOSONAR(S5754) - setup exits on failure
        print(f"  sandbox setup failed: {exc}", file=sys.stderr)
        return False
    return True


def _fix_images(base_image: str, family: str | None = None) -> bool:
    """Build L0+L1 container images with a friendly first-run banner."""
    from terok_executor.container.build import BuildError, ImageBuilder

    _print_first_build_preamble()
    try:
        builder = ImageBuilder.configured(base_image, family)
        builder.build_base(agents=builder.configured_agents())
    except (BuildError, ValueError) as exc:
        print(f"  Build failed: {exc}", file=sys.stderr)
        return False
    _print_first_build_postamble()
    return True


def _fix_ssh_key(scope: str = "standalone") -> bool:
    """Generate a gate-signing SSH key for *scope* in the credential DB."""
    from terok_executor.integrations.sandbox import SandboxConfig, SSHManager

    try:
        with SSHManager.open_for_config(scope=scope, cfg=SandboxConfig()) as mgr:
            result = mgr.init()
    except Exception as exc:  # noqa: BLE001
        print(f"  SSH key generation failed: {exc}", file=sys.stderr)
        return False
    print(f"  Generated {result['key_type']} key (fingerprint SHA256:{result['fingerprint']}).")
    print(f"  Public line: {result['public_line']}")
    return True


def _fix_credentials(
    provider: str,
    *,
    base_image: str,
    family: str | None = None,
    credential_set: str = "default",
    mounts_dir: Path | None = None,
) -> bool:
    """Run the interactive authentication flow for *provider*.

    *family* threads through to the lazy image resolver so the auth-time
    build matches the family the rest of preflight builds against (an
    unknown base requires the explicit override).  *credential_set*
    selects the vault DB namespace the captured token is stored under;
    *mounts_dir* must override the host-wide default whenever
    *credential_set* is non-default, otherwise the OAuth post-capture
    writer drops phantom markers into the wrong tree.
    """
    from terok_executor.container.build import ImageBuilder
    from terok_executor.credentials.auth import Authenticator
    from terok_executor.credentials.vault_config import write_vault_config
    from terok_executor.paths import mounts_dir as _default_mounts_dir

    # Lazy image resolution — picking API key from the OAuth-or-API-key prompt
    # short-circuits before we ever invoke ensure_default_l1.
    try:
        Authenticator(provider).run(
            None,
            mounts_dir=mounts_dir if mounts_dir is not None else _default_mounts_dir(),
            image=lambda: ImageBuilder.configured(base_image, family=family).ensure_default_l1(
                ImageBuilder.configured_agents()
            ),
            credential_set=credential_set,
        )
    except SystemExit:  # NOSONAR(S5754) - a cancelled login exits; the caller reports it
        return False

    write_vault_config(provider, credential_set=credential_set)
    return True


# ── Printing ───────────────────────────────────────────────────────────


def _version_below_floor(version: str) -> bool:
    """Whether *version* parses and sits below the tested podman floor.

    Unparseable output counts as modern — the probe already proved the
    binary responds, and a false warning helps nobody.
    """
    try:
        major, minor = (int(part) for part in version.split(".")[:2])
    except ValueError:
        return False
    return (major, minor) < MIN_PODMAN_VERSION


def _print_step(result: CheckResult) -> None:
    """Print a preflight check result."""
    marker = "ok" if result.ok else "FAIL"
    print(f"  {result.name:<22} {marker} ({result.message})")


def _print_first_build_preamble() -> None:
    """Announce the first-run image build so the wait doesn't look like a hang."""
    print()
    print("  ─ Building agent images ────────────────────────────────────")
    print("  This is a first-run step and usually takes a few minutes.")
    print("  Subsequent runs reuse the cached layers and start instantly.")
    print("  ────────────────────────────────────────────────────────────")


def _print_first_build_postamble() -> None:
    """Close the build banner once the images are ready."""
    print("  ────────────────────────────────────────────────────────────")
    print("  Images ready.  Next run will skip this step.")
    print()
