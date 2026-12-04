#!/usr/bin/env bash
# Shared checkout discovery and Docker defaults for stage launchers.

REPOSITORY_ROOT="${VOICE_EVAL_REPOSITORY_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
if [[ ! -f "$REPOSITORY_ROOT/docker-compose.yml" || ! -d "$REPOSITORY_ROOT/src" ]]; then
  echo "VOICE_EVAL_REPOSITORY_ROOT must name a repository directory containing docker-compose.yml and src/." >&2
  exit 1
fi
cd "$REPOSITORY_ROOT"
REPOSITORY_ROOT="$(pwd -P)"
SCRIPT_DIR="$REPOSITORY_ROOT"
if [[ "$1" == docker ]]; then
  export MSYS_NO_PATHCONV="${MSYS_NO_PATHCONV:-1}"
fi

# Docker Desktop manages Windows bind ownership; Unix hosts use their own UID.
USER_FLAG=()
if [[ "${OS:-}" != "Windows_NT" ]] && command -v id >/dev/null 2>&1; then
  USER_FLAG=(--user "$(id -u):$(id -g)")
fi
ENV_VARS=(
  --env HOME=/tmp
  --env MPLCONFIGDIR=/tmp/matplotlib
  --env NUMBA_CACHE_DIR=/tmp/numba_cache
  --env XDG_CACHE_HOME=/tmp/.cache
  --env LHOTSE_TOOLS_DIR=/tmp/lhotse_tools
  --env LHOTSE_DATA_HOME=/tmp/lhotse_data
)
