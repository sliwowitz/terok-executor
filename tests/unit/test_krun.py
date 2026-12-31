# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Tests for `terok_executor.krun`: %host keypair materialisation + factory.

The vault is the system of record (``%host`` infrastructure scope);
these tests use a per-test ``CredentialDB`` patched in via ``cfg`` so
they keep the production wiring honest while exercising real key
generation + storage.  No subprocess is run — the runtime factory is
unit-tested only for the wiring shape, not for talking to krun.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from terok_executor.krun import (
    KrunHost,
    KrunHostKeypair,
    ensure_krun_host_keypair,
)


@pytest.fixture
def _vault_backed(tmp_path: Path):
    """Build a ``cfg`` MagicMock whose ``open_credential_db`` yields a real DB.

    Mirrors the production flow where each call opens and closes its own
    ``CredentialDB`` handle — the test injects a per-test temp path with
    a known passphrase, no real vault unlock needed.  Yields the cfg so
    individual tests can pass it into the helper.
    """
    from terok_sandbox import CredentialDB

    db_path = tmp_path / "vault" / "credentials.db"

    def _open(*, prompt_on_tty: bool = False) -> CredentialDB:
        return CredentialDB(db_path, passphrase="test")

    cfg = MagicMock()
    cfg.open_credential_db = _open
    return cfg


class TestEnsureKrunHostKeypair:
    """`ensure_krun_host_keypair` mints via the vault and materialises to tmpfs."""

    def test_creates_keypair_when_missing(self, tmp_path: Path, _vault_backed) -> None:
        """First call mints in the vault, writes 0600 OpenSSH PEM to tmpfs."""
        runtime_dir = tmp_path / "runtime"
        result = ensure_krun_host_keypair(cfg=_vault_backed, runtime_dir=runtime_dir)

        assert isinstance(result, KrunHostKeypair)
        assert result.created is True
        assert result.private_path == runtime_dir / "krun_host.key"
        assert result.public_path == runtime_dir / "krun_host.key.pub"

        private = result.private_path.read_bytes()
        assert private.startswith(b"-----BEGIN OPENSSH PRIVATE KEY-----")
        # 0o600 = owner-only read/write; matches what ``ssh -i`` requires.
        assert (result.private_path.stat().st_mode & 0o777) == 0o600

        line = result.public_path.read_text()
        assert line.startswith("ssh-ed25519 ")
        assert line.rstrip().endswith("krun-host (terok)")
        # The dataclass mirrors the on-disk public line exactly.
        assert result.public_line == line.rstrip("\n")

    def test_refuses_persistent_disk_when_no_xdg_runtime_dir(
        self, _vault_backed, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No ``$XDG_RUNTIME_DIR`` → refuse to write private bytes to disk.

        The default ``namespace_runtime_dir()`` would otherwise fall
        back to ``$XDG_STATE_HOME/terok`` (persistent disk).  Letting
        the vault-backed private key land there defeats the whole
        "vault is the system of record, tmpfs is a transient handle"
        property — fail closed instead.
        """
        monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
        with pytest.raises(SystemExit, match="requires .*XDG_RUNTIME_DIR"):
            ensure_krun_host_keypair(cfg=_vault_backed)  # no explicit runtime_dir

    def test_tightens_existing_dir_to_0700(self, tmp_path: Path, _vault_backed) -> None:
        """A pre-existing runtime dir wider than 0700 is re-tightened.

        ``mkdir(mode=0o700, exist_ok=True)`` is no-op for an existing
        dir, so a previous run under a more permissive umask could
        leave the cache dir world-listable.  Re-chmod every time.
        """
        runtime_dir = tmp_path / "runtime"
        runtime_dir.mkdir(mode=0o755)  # too wide
        ensure_krun_host_keypair(cfg=_vault_backed, runtime_dir=runtime_dir)
        assert (runtime_dir.stat().st_mode & 0o777) == 0o700

    def test_refuses_symlink_runtime_dir(self, tmp_path: Path, _vault_backed) -> None:
        """A symlink at the target path is refused before any key is written.

        Without ``lstat``, ``mkdir(exist_ok=True)`` is a no-op on a
        symlink-to-dir and ``chmod`` follows it — the keypair would be
        written into the symlink's target instead of the intended dir.
        ``_assert_owner_private_dir`` raises before the write happens.
        """
        real = tmp_path / "real"
        real.mkdir(mode=0o700)
        link = tmp_path / "via-symlink"
        link.symlink_to(real, target_is_directory=True)

        with pytest.raises(SystemExit, match="symlink"):
            ensure_krun_host_keypair(cfg=_vault_backed, runtime_dir=link)

        # The real target was never written into.
        assert list(real.iterdir()) == []

    def test_refuses_group_or_world_readable_runtime_dir(
        self, tmp_path: Path, _vault_backed
    ) -> None:
        """An ACL/filesystem oddity that prevents the chmod from taking is rejected.

        Hard to reproduce naturally on tmpfs, so simulate by stubbing
        ``os.chmod`` to a no-op for a directory that starts at 0755.
        The post-chmod ``lstat`` then sees the wide mode and refuses.
        """
        from unittest.mock import patch

        runtime_dir = tmp_path / "wide"
        runtime_dir.mkdir(mode=0o755)
        with (
            patch("terok_executor.krun.os.chmod"),  # chmod becomes a no-op
            pytest.raises(SystemExit, match="group/world-accessible"),
        ):
            ensure_krun_host_keypair(cfg=_vault_backed, runtime_dir=runtime_dir)

    def test_private_write_is_atomic_no_symlink_clobber(
        self, tmp_path: Path, _vault_backed
    ) -> None:
        """A symlink at the target path is replaced atomically, not followed.

        ``os.replace`` is atomic and never follows a symlink at the
        destination — so an attacker who pre-creates ``krun_host.key``
        as a symlink to ``/etc/passwd`` can't trick us into writing
        the PEM through to that target.  The replace cuts the symlink
        out of the way, leaving a regular file with the PEM bytes.
        """
        runtime_dir = tmp_path / "runtime"
        runtime_dir.mkdir(mode=0o700)
        decoy = tmp_path / "decoy-target"
        decoy.write_text("untouched")
        (runtime_dir / "krun_host.key").symlink_to(decoy)

        ensure_krun_host_keypair(cfg=_vault_backed, runtime_dir=runtime_dir)

        priv = runtime_dir / "krun_host.key"
        assert not priv.is_symlink()
        assert priv.read_bytes().startswith(b"-----BEGIN OPENSSH PRIVATE KEY-----")
        assert decoy.read_text() == "untouched"

    def test_public_write_also_resists_symlink_clobber(self, tmp_path: Path, _vault_backed) -> None:
        """Same atomic-replace protection applies to the public key file."""
        runtime_dir = tmp_path / "runtime"
        runtime_dir.mkdir(mode=0o700)
        decoy = tmp_path / "decoy-pub"
        decoy.write_text("untouched")
        (runtime_dir / "krun_host.key.pub").symlink_to(decoy)

        ensure_krun_host_keypair(cfg=_vault_backed, runtime_dir=runtime_dir)

        pub = runtime_dir / "krun_host.key.pub"
        assert not pub.is_symlink()
        assert pub.read_text().startswith("ssh-ed25519 ")
        assert decoy.read_text() == "untouched"

    def test_idempotent_returns_same_key_material(self, tmp_path: Path, _vault_backed) -> None:
        """Second call reloads the existing %host key — same public line.

        The on-disk private bytes differ across calls because OpenSSH
        PEM serialisation embeds a random ``checkint`` — compare the
        public line (stable identity) instead.  The second call also
        reports ``created=False`` so callers can surface "minted just
        now" diagnostics from the first call alone.
        """
        runtime_dir = tmp_path / "runtime"
        first = ensure_krun_host_keypair(cfg=_vault_backed, runtime_dir=runtime_dir)
        second = ensure_krun_host_keypair(cfg=_vault_backed, runtime_dir=runtime_dir)

        assert first.public_line == second.public_line
        assert first.fingerprint == second.fingerprint
        assert first.created is True
        assert second.created is False

    def test_tmpfs_cache_rewritten_from_vault_on_every_call(
        self, tmp_path: Path, _vault_backed
    ) -> None:
        """Out-of-band tmpfs tampering is overwritten from the vault.

        The vault is the source of truth — if an operator (or anything
        else) modifies the tmpfs private file between calls, the next
        call must restore it.  This is what makes vault-side rotation
        propagate without manual intervention.
        """
        runtime_dir = tmp_path / "runtime"
        ensure_krun_host_keypair(cfg=_vault_backed, runtime_dir=runtime_dir)
        priv = runtime_dir / "krun_host.key"
        priv.write_bytes(b"-----BEGIN OPENSSH PRIVATE KEY-----\nGARBAGE\n")

        ensure_krun_host_keypair(cfg=_vault_backed, runtime_dir=runtime_dir)

        restored = priv.read_bytes()
        assert restored.startswith(b"-----BEGIN OPENSSH PRIVATE KEY-----")
        assert b"GARBAGE" not in restored
        assert (priv.stat().st_mode & 0o777) == 0o600

    def test_pubkey_is_baked_in_authorized_keys_form(self, tmp_path: Path, _vault_backed) -> None:
        """The .pub file is exactly what L0 (bind-mounted in at task launch) consumes.

        Loose round-trip: parse the public line via cryptography to
        confirm it's a valid OpenSSH public key — that's the contract
        ``ssh`` and ``authorized_keys`` rely on.
        """
        from cryptography.hazmat.primitives import serialization

        runtime_dir = tmp_path / "runtime"
        ensure_krun_host_keypair(cfg=_vault_backed, runtime_dir=runtime_dir)
        line = (runtime_dir / "krun_host.key.pub").read_text().strip()
        key_part = " ".join(line.split()[:2])
        serialization.load_ssh_public_key(key_part.encode())  # no raise


class TestWriteAtomic:
    """`_write_atomic` cleans up its tmp file on any failure path."""

    def test_short_write_loop_completes_full_payload(self, tmp_path: Path) -> None:
        """``os.write`` is short-write-safe: the loop keeps going until all bytes land.

        Simulate a kernel that returns partial counts (one byte at a
        time) and confirm the resulting file holds the full payload.
        """
        from unittest.mock import patch

        from terok_executor.krun import _write_atomic

        target = tmp_path / "out.bin"
        payload = b"abcdef" * 1000

        real_write = os.write

        def _short_write(fd: int, buf) -> int:
            # Return one byte at a time so the loop runs many iterations.
            return real_write(fd, bytes(buf[:1]))

        with patch("terok_executor.krun.os.write", side_effect=_short_write):
            _write_atomic(target, payload, mode=0o600)

        assert target.read_bytes() == payload
        assert (target.stat().st_mode & 0o777) == 0o600

    def test_unlinks_tmp_file_on_write_failure(self, tmp_path: Path) -> None:
        """An ``OSError`` from ``os.write`` leaves no stranded ``out.bin.<rand>``.

        Without the cleanup, the runtime dir would accumulate one
        leftover tmp per failed mint attempt across the process
        lifetime, eventually leaking key bytes that didn't make it to
        the final file.
        """
        from unittest.mock import patch

        from terok_executor.krun import _write_atomic

        target = tmp_path / "out.bin"
        with (
            patch("terok_executor.krun.os.write", side_effect=OSError("disk full")),
            pytest.raises(OSError, match="disk full"),
        ):
            _write_atomic(target, b"payload", mode=0o600)

        # Final file was never created, and no tmp file is left behind.
        assert not target.exists()
        leftovers = list(tmp_path.glob("out.bin.*"))
        assert leftovers == [], f"stranded tmp files: {leftovers}"

    def test_unlinks_tmp_file_on_replace_failure(self, tmp_path: Path) -> None:
        """If the final ``os.replace`` fails, the tmp file still gets unlinked."""
        from unittest.mock import patch

        from terok_executor.krun import _write_atomic

        target = tmp_path / "out.bin"
        with (
            patch("terok_executor.krun.os.replace", side_effect=OSError("rename failed")),
            pytest.raises(OSError, match="rename failed"),
        ):
            _write_atomic(target, b"payload", mode=0o600)

        leftovers = list(tmp_path.glob("out.bin.*"))
        assert leftovers == [], f"stranded tmp files: {leftovers}"


class TestKrunHostRuntime:
    """`KrunHost.runtime()` wires the vault key into a TcpSSHTransport-backed runtime."""

    def test_returns_krun_runtime_with_tcp_transport(self, tmp_path: Path, _vault_backed) -> None:
        """Production factory: KrunRuntime + TcpSSHTransport, identity from %host."""
        from terok_sandbox import KrunRuntime, PodmanRuntime
        from terok_sandbox.runtime.krun_transport import TcpSSHTransport

        # Force the helper to use our temp runtime_dir by patching it at
        # call time — the factory itself doesn't expose runtime_dir.
        runtime_dir = tmp_path / "runtime"
        with patch("terok_executor.krun._ensure_safe_runtime_dir", return_value=runtime_dir):
            runtime_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
            rt = KrunHost(cfg=_vault_backed).runtime()

        assert isinstance(rt, KrunRuntime)
        assert isinstance(rt.transport, TcpSSHTransport)
        # The runtime composes a fresh PodmanRuntime for lifecycle verbs.
        assert isinstance(rt._podman, PodmanRuntime)


class TestKrunHostLaunchArgs:
    """`KrunHost.launch_args()` collects the four things that reach across the
    orchestrator/runtime boundary into executor's domain — the host-pubkey
    bind-mount, the init-script gate env var, the USER-directive override,
    and the pasta DNS forwarder — so terok doesn't have to know the
    in-container target path or any other in-guest detail."""

    def test_emits_pubkey_bind_mount_with_shared_selinux_relabel(
        self, tmp_path: Path, _vault_backed
    ) -> None:
        runtime_dir = tmp_path / "runtime"
        with patch("terok_executor.krun._ensure_safe_runtime_dir", return_value=runtime_dir):
            runtime_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
            args = KrunHost(cfg=_vault_backed).launch_args()

        v_idx = args.index("-v")
        spec = args[v_idx + 1]
        assert spec.endswith(":/etc/ssh/authorized_keys.d/terok:ro,z")
        # The source is the materialised public key — pull it via the
        # same helper terok would call and assert the prefix matches.
        kp = ensure_krun_host_keypair(cfg=_vault_backed, runtime_dir=runtime_dir)
        assert spec.startswith(f"{kp.public_path}:")
        # Shared relabel, never private — the source is host-wide.
        assert ",Z" not in spec
        assert ":Z" not in spec

    def test_emits_runtime_signal_env_var(self, tmp_path: Path, _vault_backed) -> None:
        with patch("terok_executor.krun._ensure_safe_runtime_dir", return_value=tmp_path):
            tmp_path.chmod(0o700)
            args = KrunHost(cfg=_vault_backed).launch_args()

        env_assignments = [args[i + 1] for i, t in enumerate(args) if t == "-e"]
        assert "TEROK_CONTAINER_RUNTIME=krun" in env_assignments

    def test_overrides_image_user_to_root(self, tmp_path: Path, _vault_backed) -> None:
        with patch("terok_executor.krun._ensure_safe_runtime_dir", return_value=tmp_path):
            tmp_path.chmod(0o700)
            args = KrunHost(cfg=_vault_backed).launch_args()

        user_idx = args.index("--user")
        assert args[user_idx + 1] == "root"

    def test_points_dns_at_pasta_link_local_forwarder(self, tmp_path: Path, _vault_backed) -> None:
        """``--dns 169.254.1.1`` — pasta's forwarder, the one address that's
        both reachable from inside the krun guest (TSI surfaces the connect
        to a host-side socket inside the netns where pasta answers) and
        permitted by terok-shield's nft policy (``PASTA_DNS`` in
        ``terok_shield.nft.constants``).  Hardcoded by design — anything
        else either gets dropped by shield or isn't routable from the guest.
        """
        with patch("terok_executor.krun._ensure_safe_runtime_dir", return_value=tmp_path):
            tmp_path.chmod(0o700)
            args = KrunHost(cfg=_vault_backed).launch_args()

        dns_idx = args.index("--dns")
        assert args[dns_idx + 1] == "169.254.1.1"

    def test_keypair_loaded_once_across_runtime_and_launch_args(
        self, tmp_path: Path, _vault_backed
    ) -> None:
        """``runtime()`` + ``launch_args()`` on the same host open the vault once."""
        with patch("terok_executor.krun._ensure_safe_runtime_dir", return_value=tmp_path):
            tmp_path.chmod(0o700)
            host = KrunHost(cfg=_vault_backed)
            with patch(
                "terok_executor.krun.ensure_krun_host_keypair", wraps=ensure_krun_host_keypair
            ) as spy:
                host.runtime()
                host.launch_args()
        assert spy.call_count == 1
