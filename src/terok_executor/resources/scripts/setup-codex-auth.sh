#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2025-2026 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0
# terok:container — this file is deployed into task containers, not used on the host.

# Setup port forwarding for codex auth (port 1455)
# This script configures port forwarding for OAuth callbacks using socat.
# In rootless podman, we need to forward from the container IP to localhost.

set -e

# Device-code login (terok auth codex --device-auth): the flow shows a code +
# URL to enter on another device and polls a remote endpoint, so there is no
# localhost browser callback — skip socat/port-forwarding and run it directly.
if [[ "${1:-}" == "--device-auth" ]]; then
  echo '>> Starting codex device-code login (no browser callback needed)...'
  exec codex login --device-auth
fi

SOCAT_PID=""
cleanup() { [[ -n "$SOCAT_PID" ]] && kill "$SOCAT_PID" 2>/dev/null || true; }
trap cleanup EXIT

echo '>> Setting up port forwarding for codex auth (port 1455)'

# Install required packages if not present
if ! command -v socat >/dev/null 2>&1 || ! command -v ip >/dev/null 2>&1; then
  echo '>> Installing required packages...'
  if command -v apt-get >/dev/null 2>&1; then
    sudo apt-get update -qq
    sudo apt-get install -y socat iproute2
  elif command -v dnf >/dev/null 2>&1; then
    sudo dnf install -y socat iproute
  else
    echo '>> ERROR: no supported package manager (apt-get/dnf)' >&2
    exit 1
  fi
else
  echo '>> Required packages already installed'
fi

# Get container IP address
echo '>> Getting container IP address...'
CIP=$(ip -4 -o addr show scope global | awk '{print $4}' | cut -d/ -f1 | head -n1)

if [[ -z "$CIP" ]]; then
  echo '>> ERROR: Could not detect container IP address' >&2
  exit 1
fi

echo ">> Container IP: $CIP"

# Start socat port forwarder in background
echo '>> Starting socat port forwarder in background...'
socat -v TCP-LISTEN:1455,bind=$CIP,fork,reuseaddr TCP:127.0.0.1:1455 &
SOCAT_PID=$!
echo ">> socat running (PID: $SOCAT_PID)"

# Run codex login — trap EXIT handles socat cleanup on success or failure
echo '>> Starting codex login...'
codex login
