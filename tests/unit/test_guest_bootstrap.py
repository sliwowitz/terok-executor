# SPDX-FileCopyrightText: 2027 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Exercise guest bootstrap ordering with process stubs, never a container or root login."""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "src/terok_executor/resources/scripts/init-ssh-and-repo.sh"
KIT_START = "/usr/local/lib/terok/kit-start"
SSHD_RUN = "/run/sshd"


def _executable(path: Path, text: str) -> None:
    """Install one fixture executable into the isolated command lookup."""
    path.write_text("#!/bin/bash\n" + text)
    path.chmod(0o755)


@pytest.mark.parametrize("krun", [False, True])
def test_root_bootstrap_runs_hooks_once_then_drops_whole_workload(tmp_path, krun):
    """SSH setup precedes hooks, and re-entering guest init never repeats a root hook."""
    trace = tmp_path / "trace"
    home = tmp_path / "guest-home"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    kit = bin_dir / "kit-start"
    _executable(kit, 'echo KIT >> "$TRACE"\n')
    _executable(bin_dir / "id", "echo 0\n")
    _executable(bin_dir / "setsid", 'echo SSH >> "$TRACE"\n')
    _executable(
        bin_dir / "install", 'printf "INSTALL %s\\n" "$*" >> "$TRACE"\nmkdir -p "${@: -1}"\n'
    )
    _executable(bin_dir / "chown", 'printf "CHOWN %s\\n" "$*" >> "$TRACE"\n')
    _executable(
        bin_dir / "runuser",
        'printf "DROP %s %s %s\\n" "$1" "$2" "$3" >> "$TRACE"\nshift 3\nexec "$@"\n',
    )
    text = SCRIPT.read_text().split("# Per-task permission mode:", 1)[0]
    script = tmp_path / "bootstrap.sh"
    script.write_text(text.replace(KIT_START, str(kit)).replace(SSHD_RUN, str(tmp_path / "sshd")))
    env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "TRACE": str(trace),
        "TEROK_GUEST_USER": "builder",
        "TEROK_GUEST_HOME": str(home),
        "TEROK_GUEST_UID": "2301",
        "TEROK_GUEST_GID": "3402",
        "TEROK_CONTAINER_RUNTIME": "krun" if krun else "crun",
        "TEST_PAYLOAD": "guest-payload",
        "HOME": str(tmp_path / "bootstrap-home"),
    }
    result = subprocess.run(
        [
            "bash",
            str(script),
            "--bootstrap-only",
            "bash",
            "-c",
            'source "$1"; printf "WORKLOAD %s %s %s\\n" "$HOME" "$USER" "$TEROK_KIT_STARTED" >> "$TRACE"',
            "workload",
            str(script),
        ],
        env=env,
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    lines = trace.read_text().splitlines()
    assert lines.count("KIT") == 1
    assert lines.index("KIT") < lines.index("DROP -u builder --")
    assert lines[-1] == f"WORKLOAD {home} builder 1"
    if krun:
        assert lines.index("SSH") < lines.index("KIT")
        assert any("-o 2301 -g 3402" in line for line in lines)
        assert any("CHOWN 2301:3402" in line for line in lines)
        ssh_env = (home / ".ssh/environment").read_text()
        assert "TEST_PAYLOAD=guest-payload" in ssh_env
        assert not any(line.startswith("HOME=") for line in ssh_env.splitlines())
    else:
        assert "SSH" not in lines


def test_guest_start_runs_hooks_on_each_fresh_boot(tmp_path):
    """Only process inheritance suppresses a duplicate; an image restart reruns hooks."""
    trace = tmp_path / "trace"
    kit = tmp_path / "kit-start"
    _executable(kit, 'echo KIT >> "$TRACE"\n')
    text = SCRIPT.read_text().split("# Per-task permission mode:", 1)[0]
    script = tmp_path / "startup.sh"
    script.write_text(text.replace(KIT_START, str(kit)))
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "TRACE": str(trace)}
    for _ in range(2):
        subprocess.run(["bash", str(script)], env=env, capture_output=True, check=True, timeout=10)
    assert trace.read_text().splitlines() == ["KIT", "KIT"]
