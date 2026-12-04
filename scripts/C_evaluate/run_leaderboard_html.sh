#!/usr/bin/env bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/../shared/runtime_environment.sh" docker

"${VOICE_EVAL_DOCKER_BIN:-docker}" compose run --rm \
  "${USER_FLAG[@]}" \
  "${ENV_VARS[@]}" \
  --entrypoint python3 \
  egra-eval \
  -m evaluate.reporting.build_leaderboard_html "$@"
