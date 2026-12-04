#!/usr/bin/env bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/../shared/runtime_environment.sh" docker

source "$REPOSITORY_ROOT/scripts/shared/execution_environment_identity.sh"
pipeline_execution_environment_docker_args \
  "phi4-multimodal-asr" \
  "scripts/B_infer/run_phi4_multimodal_inference.sh"

exec "${VOICE_EVAL_DOCKER_BIN:-docker}" compose run --rm \
  "${USER_FLAG[@]}" \
  "${PIPELINE_EXECUTION_ENVIRONMENT_DOCKER_ARGS[@]}" \
  "${ENV_VARS[@]}" \
  --entrypoint "" \
  "${PIPELINE_COMPOSE_SERVICE}" \
  python3 -m inference.runtimes.multimodal.infer "$@"
