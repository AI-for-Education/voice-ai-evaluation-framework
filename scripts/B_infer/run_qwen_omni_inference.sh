#!/usr/bin/env bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/../shared/runtime_environment.sh" docker

# STRUCTURE ONLY ON THIS HOST: the tracked Qwen BF16 text-only profile requires
# >=40 GiB VRAM. The adapter will reject the present 16 GiB GPU before loading.

source "$REPOSITORY_ROOT/scripts/shared/execution_environment_identity.sh"
pipeline_execution_environment_docker_args \
  "qwen-omni-asr" \
  "scripts/B_infer/run_qwen_omni_inference.sh"

exec "${VOICE_EVAL_DOCKER_BIN:-docker}" compose --profile large-gpu run --rm \
  "${USER_FLAG[@]}" \
  "${PIPELINE_EXECUTION_ENVIRONMENT_DOCKER_ARGS[@]}" \
  "${ENV_VARS[@]}" \
  --entrypoint "" \
  "${PIPELINE_COMPOSE_SERVICE}" \
  python3 -m inference.runtimes.multimodal.infer "$@"
