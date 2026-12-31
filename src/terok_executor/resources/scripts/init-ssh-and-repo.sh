#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2025-2026 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0
# terok:container — this file is deployed into task containers, not used on the host.

set -euo pipefail

# Expected env:
#   REPO_ROOT               - target repo dir (e.g. /workspace/ultimate-container)
#   CODE_REPO               - git URL (https://, git@, or file://)
#   GIT_BRANCH              - optional, e.g. "main" or "master"
#   TEROK_INITIAL_CLONE     - request one clone into an empty workspace on first start
#   CLONE_FROM              - optional alternate source to seed the repo (e.g. file:///git-gate/gate.git)
#   EXTERNAL_REMOTE_URL     - optional URL for upstream repo in gatekeeping mode (added as "external" remote)
#   GATE_REMOTE_URL         - optional URL for the host-side gate in online mode (added as "gate" remote)
#   (bridge env vars — TEROK_SSH_SIGNER_PORT, TEROK_SSH_SIGNER_TOKEN, TEROK_TOKEN_BROKER_PORT, GH_TOKEN —
#    are consumed by ensure-bridges.sh, sourced below)

: "${HOME:=/home/dev}"

# Under krun ``podman exec`` can't enter the guest, so we ship an
# sshd inside the image and reach it via the per-task ``-p HOST:22``
# forward.  Done first so ``terok login`` can attach even if the rest
# of init fails (DNS-inside-guest is a separate follow-up).
#
# The gate is ``TEROK_CONTAINER_RUNTIME=krun`` — set by terok's
# ``_project_runtime_flags`` only when launching under krun, alongside
# the ``--user root`` override that gives this block the write access
# it needs (the L0's ``USER dev`` is the right default under crun for
# AI agents that refuse uid 0, but under krun sshd needs to start as
# root and drop to the authenticated user on connection).
#
# Sshd runs as root, listens on 22, and authenticates against
# ``/etc/ssh/authorized_keys.d/terok`` (set globally as
# ``AuthorizedKeysFile`` in the baked sshd_config.d/00-terok.conf, so
# both ``dev`` and ``root`` SSH logins look the same file up — no
# per-home wiring needed).  The bind-mounted host pubkey overlays
# that file at task launch.  ``-o`` overrides relax the baked
# ``PermitRootLogin no`` + ``AllowUsers dev`` for this sshd instance
# only — first-wins, ``-o`` is processed before the config file.
#
# The supervisor loop restarts sshd if it crashes (panic, OOM, etc.);
# ``setsid`` puts the loop in its own session so SIGHUP from the outer
# init shell (which exits after ``exec bash`` below) can't take it down.
if [[ "${TEROK_CONTAINER_RUNTIME:-}" == "krun" && "$(id -u)" == "0" ]]; then
  # sshd builds a clean session env via PAM — the daemon's inherited
  # podman ``-e`` env is intentionally NOT propagated to user sessions.
  # ``PermitUserEnvironment=yes`` makes sshd read ``~/.ssh/environment``
  # (NAME=VALUE, one per line, literal values) right after auth, before
  # any /etc/profile or /etc/bashrc — works regardless of distro or L1
  # image vintage.
  echo ">> starting sshd supervisor on TCP 22 (krun mode — root + dev login)"
  mkdir -p /run/sshd
  setsid bash -c '
    while :; do
      /usr/sbin/sshd -D -e \
        -o "AllowUsers dev root" \
        -o "PermitRootLogin without-password" \
        -o "PermitUserEnvironment yes"
      echo "[sshd-supervisor] sshd exited (code $?); restarting in 1s" >&2
      sleep 1
    done
  ' </dev/null &

  # Inverse-list filter: drop shell-internal / login-set vars (the PAM
  # session sets them) and bash's own exported namespace; everything
  # else is podman's ``-e`` payload, propagated automatically.  Newline
  # values would corrupt the line-oriented file and are skipped.
  install -d -m 0700 -o dev -g dev /home/dev/.ssh
  {
    while IFS= read -r name; do
      case "$name" in
        PATH|HOME|PWD|OLDPWD|USER|LOGNAME|SHELL|SHLVL|IFS|MAIL|HOSTNAME|TERM|LANG|LC_*|LS_COLORS) ;;
        _|BASH*|FUNCNAME|EUID|UID|GROUPS|PPID|RANDOM|LINENO|SECONDS|HISTFILE|HISTSIZE|HISTCONTROL) ;;
        *)
          val="${!name-}"
          [[ "$val" == *$'\n'* ]] && continue
          printf '%s=%s\n' "$name" "$val"
          ;;
      esac
    done < <(compgen -e)
  } > /home/dev/.ssh/environment
  chown dev:dev /home/dev/.ssh/environment
  chmod 0600 /home/dev/.ssh/environment

  # Drop to dev so git operations below produce dev-owned files (the
  # operator's ssh login can't ``git pull`` against root-owned ``.git``).
  # managed-settings.json is written by the post-drop block — /etc/claude-code
  # is dev-owned per agents/claude.yaml, so dev's write lands cleanly.
  exec runuser -u dev -- bash "$0" "$@"
fi

# Per-task permission mode: write managed settings for agents that need
# file-based config.  Must run BEFORE git operations — a clone failure under
# set -e would skip this if it were at the end of the script.
# Env-var-based agents (Vibe, OpenCode, Copilot) are handled by
# task_runners.py injecting env vars into the container.
# Codex has no env var or managed config — it uses CLI flags via the wrapper.
if [[ "${TEROK_UNRESTRICTED:-}" == "1" && -d /etc/claude-code ]]; then
  # Claude: managed-settings.json has highest precedence, per-container.  A
  # directory granted here needs no trust prompt, unlike one passed with
  # --add-dir, so the whole container is the agent's without asking.  A
  # restricted task grants no directory beyond the one Claude starts in.
  printf '{"permissions":{"defaultMode":"bypassPermissions","additionalDirectories":["/"]}}\n' \
    > /etc/claude-code/managed-settings.json
fi

# Socat bridges: SSH signer, vault, gate.  Delegates to ensure-bridges.sh, the
# single source of truth for all of them.  L1 installs that script, so a bare
# L0 container has none.  That is a base image running on its own, not a
# failure to abort init over.
if command -v ensure-bridges.sh >/dev/null 2>&1; then
  # shellcheck source=ensure-bridges.sh
  source ensure-bridges.sh
fi

# Export SSH_AUTH_SOCK from socket existence rather than the
# ensure-bridges.sh internal export (which only fires on a fresh
# bridge start, not when the bridge is already alive).
if [[ -S /tmp/ssh-agent.sock ]]; then
  export SSH_AUTH_SOCK=/tmp/ssh-agent.sock
  echo ">> bridges established (SSH_AUTH_SOCK=${SSH_AUTH_SOCK})"
fi

# ~/.ssh/config: ``StrictHostKeyChecking accept-new`` lets the first
# real fetch accept-and-pin the host key without an interactive prompt.
# Independent of SSH_AUTH_SOCK — even with no agent the operator still
# needs the host-key autoaccept for git over ssh.
mkdir -p "$HOME/.ssh"
chmod 700 "$HOME/.ssh"
cat > "$HOME/.ssh/config" << 'SSHEOF'
Host *
  StrictHostKeyChecking accept-new
SSHEOF
chmod 644 "$HOME/.ssh/config"

# Redact any per-container gate token embedded as Basic-Auth in a URL
# (``http://<token>@host:port/repo``) before printing it.  The real git
# commands below use the unredacted values; only console/log echoes are
# scrubbed (CWE-532 — token in logs).  ``//`` replaces all matches; the
# ``://*@`` glob is non-greedy enough for a single-credential URL.
redact_url() {
  # ``${1//:\/\/*@/://<redacted>@}`` collapses ``://anything@`` to
  # ``://<redacted>@``; a URL without credentials is returned unchanged.
  printf '%s' "${1//:\/\/*@/://<redacted>@}"
}

# The host spends its one-shot seed grant before launch. Podman replays
# the launch environment on every start, so latch the clone attempt in
# this container's private home *before* doing any Git work. Neither a
# missing .git nor a file in the workspace grants permission to clone.
initial_clone() {
  local attempt="${HOME}/.terok-clone-attempted" error
  [[ "${TEROK_INITIAL_CLONE:-}" == 1 ]] || return 0
  mkdir -m 700 "${attempt}" 2>/dev/null || return 0
  [[ -z "$(find "${REPO_ROOT}" -mindepth 1 -maxdepth 1 -print -quit)" ]] || return 0

  # Git cleans its destination on failure, including files created by
  # other writers during the clone. Never give it the live mount.
  local checkout="${attempt}/checkout"
  prepare_checkout "${checkout}" || return 0
  if [[ -f "${checkout}/.gitmodules" ]] &&
     ! error=$(git -C "${checkout}" submodule update --init --recursive 2>&1); then
    echo ">> WARNING: incomplete submodules: $(redact_url "${error}")" >&2
  fi
  if ! publish_checkout "${checkout}"; then
    echo ">> ERROR: could not finish publishing checkout; inspect ${REPO_ROOT} and ${checkout} before retrying" >&2
    return 1
  fi
}

prepare_checkout() {
  local checkout="$1" source="${CLONE_FROM:-${CODE_REPO}}" branch="${GIT_BRANCH:-}" error
  echo ">> initial clone from $(redact_url "${source}")"
  if [[ -n "${branch}" ]]; then
    if error=$(git clone -b "${branch}" -- "${source}" "${checkout}" 2>&1); then
      return 0
    fi
    if ! grep -Eiq "Remote branch .* not found|couldn't find remote ref" <<<"${error}"; then
      echo ">> WARNING: initial clone failed: $(redact_url "${error}")" >&2
      return 1
    fi
    # A stale gate may lack a branch already available upstream.
    if [[ "${source}" != "${CODE_REPO}" ]] &&
       error=$(git clone -b "${branch}" -- "${CODE_REPO}" "${checkout}" 2>&1); then
      return 0
    fi
    echo ">> WARNING: branch ${branch} unavailable; cloning default branch" >&2
  fi
  if ! error=$(git clone -- "${source}" "${checkout}" 2>&1); then
    echo ">> WARNING: initial clone failed: $(redact_url "${error}")" >&2
    return 1
  fi
}

# Preserve the mount itself. Check for intervening writes, then refuse
# collisions on each move as well. A mount can't be replaced atomically.
# Keep the interlock inside Git metadata, out of the tracked namespace.
# It can only block startup, never grant a clone. Publish metadata last.
publish_checkout() (
  local checkout="$1" entry
  shopt -s dotglob nullglob
  [[ -z "$(find "${REPO_ROOT}" -mindepth 1 -maxdepth 1 -print -quit)" ]] || return 1
  mkdir -- "${REPO_ROOT}/.git" || return 1
  mkdir -- "${publication_lock}" || return 1
  for entry in "${checkout}"/* "${checkout}/.git"/*; do
    [[ "${entry}" == "${checkout}/.git" ]] && continue
    mv -nT -- "${entry}" "${REPO_ROOT}/${entry#"${checkout}"/}" || return 1
    [[ ! -e "${entry}" && ! -L "${entry}" ]] || return 1
  done
  rmdir -- "${checkout}/.git" "${checkout}" && rmdir -- "${publication_lock}"
)

# Change routing, never the checkout. Removing and re-adding a remote
# would also discard its remote-tracking refs.
configure_remote() {
  local name="$1" url="$2" current
  if current=$(git -C "${REPO_ROOT}" remote get-url --all "${name}" 2>/dev/null); then
    if [[ "${current}" != "${url}" ]]; then
      echo ">> fixing ${name} remote"
      git -C "${REPO_ROOT}" config --local --replace-all "remote.${name}.url" "${url}" || return 1
    fi
    if [[ "$(git -C "${REPO_ROOT}" remote get-url --push --all "${name}")" != "${url}" ]]; then
      git -C "${REPO_ROOT}" config --local --replace-all "remote.${name}.pushurl" "${url}" || return 1
    fi
  else
    git -C "${REPO_ROOT}" remote add "${name}" "${url}" || return 1
  fi
  # Includes and URL rewrites can survive a successful local config edit.
  current=$(git -C "${REPO_ROOT}" remote get-url --all "${name}") || return 1
  [[ "${current}" == "${url}" ]] || return 1
  current=$(git -C "${REPO_ROOT}" remote get-url --push --all "${name}") || return 1
  [[ "${current}" == "${url}" ]]
}

require_remote() {
  local name="$1" url="$2"
  [[ -n "${url}" ]] || return 0
  if ! configure_remote "${name}" "${url}" 2>/dev/null; then
    echo ">> ERROR: cannot verify ${name} fetch and push destinations; check Git configuration and includes" >&2
    return 1
  fi
}

publication_lock="${REPO_ROOT:-}/.git/terok-checkout-incomplete"
if [[ -n "${REPO_ROOT:-}" && -d "${publication_lock}" ]]; then
  echo ">> ERROR: incomplete checkout; inspect ${REPO_ROOT} and ${HOME}/.terok-clone-attempted/checkout, then rmdir ${publication_lock} after repair" >&2
  exit 1
fi

if [[ -n "${REPO_ROOT:-}" && -n "${CODE_REPO:-}" ]]; then
  echo ">> syncing repo $(redact_url "${CODE_REPO}") -> ${REPO_ROOT}"
  initial_clone
  if [[ -d "${REPO_ROOT}/.git" ]]; then
    git config --global --add safe.directory "${REPO_ROOT}" || true
    # In gatekeeping mode, fetch from origin (the gate), not the real
    # upstream. The external remote identifies that upstream for tools;
    # a task with credentials for it can still push there directly.
    require_remote external "${EXTERNAL_REMOTE_URL:-}"
    require_remote gate "${GATE_REMOTE_URL:-}"
    require_remote origin "${CODE_REPO}"
    # A retained fetch refmap can target local branches. Ignore it, and
    # never let a new origin prune refs belonging to the previous one.
    if ! fetch_error=$(git -C "${REPO_ROOT}" fetch --no-prune --no-tags --no-recurse-submodules \
      --refmap= origin '+refs/heads/*:refs/remotes/origin/*' 2>&1); then
      echo ">> WARNING: fetch failed; keeping workspace: $(redact_url "${fetch_error}")" >&2
    fi
  fi

  # Check gate staleness (informational only)
  # This only works when EXTERNAL_REMOTE_URL is set (relaxed gatekeeping mode)
  if [[ -n "${EXTERNAL_REMOTE_URL:-}" && -d "${REPO_ROOT}/.git" ]]; then
    echo ">> checking gate freshness against upstream..."

    # Get local HEAD
    LOCAL_HEAD=$(git -C "${REPO_ROOT}" rev-parse HEAD 2>/dev/null || echo "")

    # Get upstream HEAD using ls-remote (cheap, just queries refs)
    # Use configured branch, or fall back to the current local branch
    TARGET_BRANCH="${GIT_BRANCH:-}"
    if [[ -z "${TARGET_BRANCH}" ]]; then
      TARGET_BRANCH=$(git -C "${REPO_ROOT}" rev-parse --abbrev-ref HEAD 2>/dev/null || echo "")
    fi
    UPSTREAM_HEAD=$(git ls-remote "${EXTERNAL_REMOTE_URL}" "refs/heads/${TARGET_BRANCH}" 2>/dev/null | cut -f1 || echo "")

    if [[ -n "${LOCAL_HEAD}" && -n "${UPSTREAM_HEAD}" ]]; then
      if [[ "${LOCAL_HEAD}" != "${UPSTREAM_HEAD}" ]]; then
        # Try to count commits behind (may fail if we don't have upstream commits locally)
        BEHIND_COUNT=""
        if git -C "${REPO_ROOT}" cat-file -e "${UPSTREAM_HEAD}" 2>/dev/null; then
          BEHIND_COUNT=$(git -C "${REPO_ROOT}" rev-list --count "${LOCAL_HEAD}..${UPSTREAM_HEAD}" 2>/dev/null || echo "")
        fi

        if [[ -n "${BEHIND_COUNT}" && "${BEHIND_COUNT}" != "0" ]]; then
          echo ""
          echo "=========================================="
          echo "NOTE: Gate is ${BEHIND_COUNT} commits behind upstream on ${TARGET_BRANCH}"
          echo "  Local:    ${LOCAL_HEAD:0:8}"
          echo "  Upstream: ${UPSTREAM_HEAD:0:8}"
          echo "  Run 'terok gate-sync <project>' on host to update"
          echo "=========================================="
          echo ""
        else
          echo ""
          echo "=========================================="
          echo "NOTE: Gate may be behind upstream on ${TARGET_BRANCH}"
          echo "  Local:    ${LOCAL_HEAD:0:8}"
          echo "  Upstream: ${UPSTREAM_HEAD:0:8}"
          echo "  (Cannot determine exact commit count)"
          echo "=========================================="
          echo ""
        fi
      else
        echo ">> gate is up to date with upstream"
      fi
    elif [[ -z "${UPSTREAM_HEAD}" ]]; then
      echo ">> could not query upstream (network may be restricted)"
    fi
  fi
fi

# Optional toolchain introspection
if command -v gcc >/dev/null 2>&1; then
  echo "gcc: $(gcc --version | head -1)"
fi
if command -v gfortran >/dev/null 2>&1; then
  echo "gfortran: $(gfortran --version | head -1)"
fi
if command -v cmake >/dev/null 2>&1; then
  echo "cmake: $(cmake --version | head -1)"
fi
if command -v clang-format-20 >/dev/null 2>&1; then
  echo "clang-format: $(clang-format-20 --version)"
fi
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi:"
  nvidia-smi || true
fi
if command -v nvcc >/dev/null 2>&1; then
  echo "nvcc:"
  nvcc --version || true
fi
if command -v nvc >/dev/null 2>&1; then
  echo "nvc:"
  nvc --version || true
fi
if command -v nvfortran >/dev/null 2>&1; then
  echo "nvfortran:"
  nvfortran --version || true
fi

# Refresh the agent/provider readiness manifest (/home/dev/.terok/agents.json)
# from the container's live state.  Advisory metadata: the command is absent
# in the sidecar image (which ships no agents), and a failure must never abort
# startup, so the launch stays best-effort.
if command -v terok-agents >/dev/null 2>&1; then
  terok-agents || true
fi

# Signal readiness for host tools that watch initial logs
echo ">> init complete"
exec bash
