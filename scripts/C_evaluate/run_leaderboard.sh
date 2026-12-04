#!/usr/bin/env bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/../shared/runtime_environment.sh" docker

EVALUATIONS_ROOT="${1:-input_output_data/output/02_evaluate/evaluations}"
OUTPUT_DIR="${2:-input_output_data/output/02_evaluate/leaderboards}"

"${VOICE_EVAL_DOCKER_BIN:-docker}" compose run --rm \
  "${USER_FLAG[@]}" \
  "${ENV_VARS[@]}" \
  --entrypoint python3 \
  egra-eval \
  -m evaluate.reporting.leaderboard \
    --evaluations-root "$EVALUATIONS_ROOT" \
    --output-dir "$OUTPUT_DIR"
