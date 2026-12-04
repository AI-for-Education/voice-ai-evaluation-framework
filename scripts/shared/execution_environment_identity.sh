#!/usr/bin/env bash

# Build the Docker environment arguments used by every inference launcher.
# Image inspection is best-effort: missing immutable identity must not block a
# run, and metadata records unavailable values explicitly instead of guessing.
pipeline_execution_environment_docker_args() {
  PIPELINE_COMPOSE_SERVICE="$1"
  local launcher="$2"
  local docker_bin="${VOICE_EVAL_DOCKER_BIN:-docker}"
  local image_reference=""
  local image_id=""
  local repo_digests_json=""

  if command -v "$docker_bin" >/dev/null 2>&1; then
    image_reference="$("$docker_bin" compose config --images "$PIPELINE_COMPOSE_SERVICE" 2>/dev/null || true)"
    image_reference="${image_reference//$'\r'/}"
  fi

  PIPELINE_EXECUTION_ENVIRONMENT_DOCKER_ARGS=(
    --env "PIPELINE_LAUNCH_ORCHESTRATOR=docker_compose"
    --env "PIPELINE_LAUNCHER=$launcher"
    --env "PIPELINE_COMPOSE_SERVICE=$PIPELINE_COMPOSE_SERVICE"
    --env "PIPELINE_IMAGE_REFERENCE=$image_reference"
  )

  if [[ -n "$image_reference" ]]; then
    image_id="$("$docker_bin" image inspect --format '{{.Id}}' "$image_reference" 2>/dev/null || true)"
    repo_digests_json="$("$docker_bin" image inspect --format '{{json .RepoDigests}}' "$image_reference" 2>/dev/null || true)"
  fi

  if [[ -n "$image_id" ]]; then
    PIPELINE_EXECUTION_ENVIRONMENT_DOCKER_ARGS+=(
      --env "PIPELINE_IMAGE_ID=$image_id"
    )
  fi
  if [[ -n "$repo_digests_json" && "$repo_digests_json" != "null" ]]; then
    PIPELINE_EXECUTION_ENVIRONMENT_DOCKER_ARGS+=(
      --env "PIPELINE_IMAGE_REPO_DIGESTS_JSON=$repo_digests_json"
    )
  fi
}
