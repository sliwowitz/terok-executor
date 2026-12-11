#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2025-2026 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0
# terok:container — this file is deployed into task containers, not used on the host.

set -euo pipefail

# Expected env:
#   REPO_ROOT               - target repo dir (e.g. /workspace/ultimate-container)
#   CODE_REPO               - git URL (https://, git@, or file://)
#   GIT_BRANCH              - optional, e.g. "main" or "master"
#   GIT_RESET_MODE          - "none" (default), "hard", or "soft"
#   CLONE_FROM              - optional alternate source to seed the repo (e.g. file:///git-gate/gate.git)
#   EXTERNAL_REMOTE_URL     - optional URL for upstream repo in gatekeeping mode (added as "external" remote)
#   GATE_REMOTE_URL         - optional URL for the host-side gate in online mode (added as "gate" remote)
#   (bridge env vars — TEROK_SSH_SIGNER_PORT, TEROK_SSH_SIGNER_TOKEN, TEROK_TOKEN_BROKER_PORT, GH_TOKEN —
#    are consumed by ensure-bridges.sh, sourced below)

: "${GIT_RESET_MODE:=none}"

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
if [[ "${TEROK_UNRESTRICTED:-}" == "1" ]]; then
  # Claude: managed-settings.json has highest precedence, per-container.  A
  # directory granted here needs no trust prompt, unlike one passed with
  # --add-dir, so the whole container is the agent's without asking.  A
  # restricted task grants no directory beyond the one Claude starts in.
  if [[ -d /etc/claude-code ]]; then
    printf '{"permissions":{"defaultMode":"bypassPermissions","additionalDirectories":["/"]}}\n' \
      > /etc/claude-code/managed-settings.json
  fi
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

# Reset current branch to its remote tracking counterpart.
# Used when no specific branch is configured or the configured branch is missing.
reset_to_current_remote() {
  local current
  current=$(git -C "${REPO_ROOT}" rev-parse --abbrev-ref HEAD 2>/dev/null || echo "")
  if [[ -n "${current}" && "${current}" != "HEAD" ]]; then
    if git -C "${REPO_ROOT}" rev-parse --verify "origin/${current}" >/dev/null 2>&1; then
      echo ">> resetting ${current} to origin/${current}"
      git -C "${REPO_ROOT}" reset --hard "origin/${current}" || true
    fi
  fi
}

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

if [[ -n "${REPO_ROOT:-}" && -n "${CODE_REPO:-}" ]]; then
  echo ">> syncing repo $(redact_url "${CODE_REPO}") -> ${REPO_ROOT}"

  # Make git happy about mounted host-owned dirs
  if command -v git >/dev/null 2>&1; then
    git config --global --add safe.directory "${REPO_ROOT}" || true
  fi

  # New Task Marker Protocol:
  # -------------------------
  # The marker file (.new-task-marker) is created by 'terok task new' to signal
  # that this workspace should be reset to the latest remote HEAD. This handles:
  #
  # 1. NEW TASK: Marker exists -> clone or reset to latest HEAD, then remove marker
  # 2. RESTARTED TASK: No marker -> fetch only, preserve local changes
  #
  # This ensures new tasks always start with fresh code while preserving work
  # in progress for restarted containers. It also handles edge cases like stale
  # workspaces from incompletely deleted tasks.
  NEW_TASK_MARKER="${REPO_ROOT}/.new-task-marker"
  IS_NEW_TASK=false
  if [[ -f "${NEW_TASK_MARKER}" ]]; then
    IS_NEW_TASK=true
    echo ">> detected new task marker - will reset to latest HEAD"
  fi

  # Sanity-check: if .git exists on a new task (from clone cache), verify
  # origin matches the expected repo.  The host-side seed rewrites origin
  # to CODE_REPO, so a mismatch means the cache was stale or wrong.
  if [[ -d "${REPO_ROOT}/.git" && "${IS_NEW_TASK}" == "true" ]]; then
    _actual=$(git -C "${REPO_ROOT}" remote get-url origin 2>/dev/null || echo "")
    _match=false
    for _url in "${CODE_REPO}" "${CLONE_FROM:-}"; do
      [[ -z "${_url}" ]] && continue
      [[ "${_actual}" == "${_url}" ]] && _match=true && break
    done
    if [[ "${_match}" != "true" ]]; then
      echo ">> cached .git origin mismatch (got: $(redact_url "${_actual:-<none>}")); wiping for fresh clone"
      find "${REPO_ROOT}" -mindepth 1 -maxdepth 1 -exec rm -rf -- {} +
    fi
  fi

  # Terok-managed origin must match the launch env, not whatever a previous
  # container generation persisted into .git/config: gate URLs embed a
  # per-task auth token, so a stale origin breaks every fetch with 403.
  # In both security modes the invariant is the same — origin is CODE_REPO
  # (the gate in gatekeeping mode, upstream in online mode) — and it must
  # hold BEFORE the first fetch below.
  if [[ -d "${REPO_ROOT}/.git" ]]; then
    CURRENT_ORIGIN=$(git -C "${REPO_ROOT}" remote get-url origin 2>/dev/null || echo "")
    if [[ -n "${CURRENT_ORIGIN}" && "${CURRENT_ORIGIN}" != "${CODE_REPO}" ]]; then
      echo ">> fixing origin remote (was: $(redact_url "${CURRENT_ORIGIN}"))"
      git -C "${REPO_ROOT}" remote set-url origin "${CODE_REPO}" || true
      git -C "${REPO_ROOT}" remote set-url --push origin "${CODE_REPO}" || true
    fi
  fi

  if [[ ! -d "${REPO_ROOT}/.git" ]]; then
    # No .git directory - perform initial clone
    # Remove marker first so the directory is empty for git clone
    rm -f "${NEW_TASK_MARKER}" 2>/dev/null || true

    # Fresh-task invariant: workspace must be empty before first clone.
    if [[ -n "$(find "${REPO_ROOT}" -mindepth 1 -maxdepth 1 -print -quit 2>/dev/null || true)" ]]; then
      echo ">> ERROR: ${REPO_ROOT} is not empty before initial clone" >&2
      find "${REPO_ROOT}" -mindepth 1 -maxdepth 1 -printf '   - %f\n' >&2 || true
      exit 128
    fi

    SRC_REPO="${CLONE_FROM:-${CODE_REPO}}"
    TARGET_BRANCH="${GIT_BRANCH:-}"

    # Clone directly to the target branch if specified, avoiding an extra checkout step
    CLONE_OK=false
    if [[ -n "${TARGET_BRANCH}" ]]; then
      echo ">> initial clone from $(redact_url "${SRC_REPO}") (branch: ${TARGET_BRANCH})"
      CLONE_ERR_FILE="$(mktemp)"
      if git clone --recurse-submodules -b "${TARGET_BRANCH}" "${SRC_REPO}" "${REPO_ROOT}" 2>"${CLONE_ERR_FILE}"; then
        CLONE_OK=true
      else
        CLONE_RC=$?
        if grep -Eiq "Remote branch .* not found|couldn't find remote ref" "${CLONE_ERR_FILE}"; then
          echo ">> branch ${TARGET_BRANCH} not found, cloning default branch"
        else
          cat "${CLONE_ERR_FILE}" >&2
          echo ">> ERROR: initial clone failed; aborting without fallback" >&2
          rm -f "${CLONE_ERR_FILE}" 2>/dev/null || true
          exit "${CLONE_RC}"
        fi
      fi
      rm -f "${CLONE_ERR_FILE}" 2>/dev/null || true
    fi

    # Fallback: clone without -b (uses remote's default HEAD)
    if [[ "${CLONE_OK}" != "true" ]]; then
      echo ">> initial clone from $(redact_url "${SRC_REPO}")"
      git clone --recurse-submodules "${SRC_REPO}" "${REPO_ROOT}"
    fi

    # If we cloned from a gate, repoint origin to the canonical repo for future updates
    if [[ -n "${CLONE_FROM:-}" && "${CLONE_FROM}" != "${CODE_REPO}" ]]; then
      git -C "${REPO_ROOT}" remote set-url origin "${CODE_REPO}" || true
      git -C "${REPO_ROOT}" remote set-url --push origin "${CODE_REPO}" || true
      # Fetch latest from upstream to ensure we have all refs
      git -C "${REPO_ROOT}" fetch origin --prune || true
      # After repointing, checkout the target branch from the new origin if specified
      if [[ -n "${TARGET_BRANCH}" ]]; then
        if git -C "${REPO_ROOT}" rev-parse --verify "origin/${TARGET_BRANCH}" >/dev/null 2>&1; then
          echo ">> checking out branch ${TARGET_BRANCH}"
          git -C "${REPO_ROOT}" checkout -B "${TARGET_BRANCH}" "origin/${TARGET_BRANCH}"
        fi
      fi
    elif [[ "${CLONE_OK}" != "true" && -n "${TARGET_BRANCH}" ]]; then
      # We cloned with default branch, try to switch to target if it exists
      if git -C "${REPO_ROOT}" rev-parse --verify "origin/${TARGET_BRANCH}" >/dev/null 2>&1; then
        CURRENT=$(git -C "${REPO_ROOT}" rev-parse --abbrev-ref HEAD 2>/dev/null || echo "")
        if [[ "${CURRENT}" != "${TARGET_BRANCH}" ]]; then
          echo ">> checking out branch ${TARGET_BRANCH}"
          git -C "${REPO_ROOT}" checkout -B "${TARGET_BRANCH}" "origin/${TARGET_BRANCH}"
        fi
      else
        echo ">> WARNING: Branch ${TARGET_BRANCH} not found, staying on cloned default"
      fi
    fi

  elif [[ "${IS_NEW_TASK}" == "true" ]]; then
    # .git exists and this is a new task (marker present).
    # Normal fast path when clone cache pre-populated the workspace.
    echo ">> new task — updating cached workspace to latest HEAD"
    # Fetch origin only: the "external" remote names the real upstream,
    # which this fetch must not depend on (the task may hold no credentials
    # for it), and the "gate" remote is re-added with a fresh URL further
    # down — ``--all`` would fetch both.
    git -C "${REPO_ROOT}" fetch origin --prune
    TARGET_BRANCH="${GIT_BRANCH:-}"

    # Checkout and reset to the target branch. Use checkout -B to create/reset
    # the local branch to track the remote.
    reset_ok=true
    if [[ -n "${TARGET_BRANCH}" ]]; then
      if git -C "${REPO_ROOT}" rev-parse --verify "origin/${TARGET_BRANCH}" >/dev/null 2>&1; then
        echo ">> checking out branch ${TARGET_BRANCH}"
        if ! git -C "${REPO_ROOT}" checkout -B "${TARGET_BRANCH}" "origin/${TARGET_BRANCH}"; then
          echo ">> WARNING: git checkout failed; preserving new task marker for retry"
          reset_ok=false
        fi
      else
        echo ">> WARNING: Branch origin/${TARGET_BRANCH} not found, staying on current branch"
        reset_to_current_remote
      fi
    else
      # No branch configured - reset to remote HEAD of current branch
      reset_to_current_remote
    fi
    git -C "${REPO_ROOT}" clean -fd || true
    # Remove marker only after successful checkout/reset
    if [[ "${reset_ok}" == "true" ]]; then
      rm -f "${NEW_TASK_MARKER}" 2>/dev/null || true
    fi

  else
    # .git exists and no marker - this is a restarted task
    # Only fetch updates, preserve local changes
    echo ">> restarted task - fetching updates (preserving local changes)"
    # origin only — see the new-task fetch above for why not ``--all``.
    git -C "${REPO_ROOT}" fetch origin --prune
    # Only reset if explicitly requested via GIT_RESET_MODE
    if [[ -n "${GIT_BRANCH:-}" && "${GIT_RESET_MODE}" != "none" ]]; then
      echo ">> git reset (${GIT_RESET_MODE}) to origin/${GIT_BRANCH}"
      case "${GIT_RESET_MODE}" in
        hard)
          git -C "${REPO_ROOT}" reset --hard "origin/${GIT_BRANCH}" || true
          ;;
        soft)
          git -C "${REPO_ROOT}" reset "origin/${GIT_BRANCH}" || true
          ;;
      esac
    fi
  fi

  # In gatekeeping mode, optionally add an "external" remote pointing to the
  # real upstream. This is informational only - nothing here fetches from it
  # or pushes to it. It is no barrier either: a task that holds credentials
  # for the upstream can reach this URL. Useful for IDEs on the host side
  # that want to know the canonical remote without having to track
  # individual task clones.
  if [[ -n "${EXTERNAL_REMOTE_URL:-}" ]]; then
    echo ">> adding 'external' remote: ${EXTERNAL_REMOTE_URL}"
    # Remove existing external remote if present (idempotent)
    git -C "${REPO_ROOT}" remote remove external 2>/dev/null || true
    git -C "${REPO_ROOT}" remote add external "${EXTERNAL_REMOTE_URL}"
  fi

  # In online mode, surface the host-side gate as a "gate" remote so the
  # agent can push WIP branches host-locally without going to upstream
  # (and so a human can review them on the host before promoting).
  # Mirror of the EXTERNAL_REMOTE_URL block above: gatekeeping mode adds
  # upstream as "external"; online mode adds the gate as "gate".  In
  # gatekeeping mode the gate is already origin, so terok only sets
  # GATE_REMOTE_URL in online mode — its absence here is the natural guard.
  if [[ -n "${GATE_REMOTE_URL:-}" ]]; then
    # Strip the per-task token from the printed URL — it's per-task Basic
    # Auth credentials embedded in `http://<token>@host:port/repo`.  The
    # actual git command below uses the unredacted URL.
    echo ">> adding 'gate' remote: ${GATE_REMOTE_URL/:\/\/*@/://<token>@}"
    git -C "${REPO_ROOT}" remote remove gate 2>/dev/null || true
    git -C "${REPO_ROOT}" remote add gate "${GATE_REMOTE_URL}"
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
