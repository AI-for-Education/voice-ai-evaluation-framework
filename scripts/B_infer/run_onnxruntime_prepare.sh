#!/usr/bin/env bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/../shared/runtime_environment.sh" docker

exec "${VOICE_EVAL_DOCKER_BIN:-docker}" compose run --rm \
  "${USER_FLAG[@]}" \
  "${ENV_VARS[@]}" \
  --entrypoint "" \
  onnxruntime-prepare \
  python3 -m inference.runtimes.onnxruntime.prepare "$@"
