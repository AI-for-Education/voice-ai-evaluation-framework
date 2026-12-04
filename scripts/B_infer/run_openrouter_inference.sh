#!/usr/bin/env bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/../shared/runtime_environment.sh" docker

if [[ -z "${OPENROUTER_API_KEY:-}" ]]; then
  echo "OPENROUTER_API_KEY for workspace 'QA facility ASR' is not available in this process." >&2
  echo "Start a new terminal or Codex process after setting the user variable." >&2
  exit 2
fi

echo "[INFO] Required OpenRouter workspace: QA facility ASR (selected by API-key ownership)"

source "$REPOSITORY_ROOT/scripts/shared/execution_environment_identity.sh"
pipeline_execution_environment_docker_args \
  "openrouter-asr" \
  "scripts/B_infer/run_openrouter_inference.sh"

exec "${VOICE_EVAL_DOCKER_BIN:-docker}" compose run --rm \
  "${USER_FLAG[@]}" \
  "${PIPELINE_EXECUTION_ENVIRONMENT_DOCKER_ARGS[@]}" \
  --env OPENROUTER_API_KEY \
  --entrypoint "" \
  "${PIPELINE_COMPOSE_SERVICE}" \
  python3 -m inference.runtimes.openrouter.infer "$@"
