#!/usr/bin/env bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/../shared/runtime_environment.sh" docker

if [[ $# -eq 0 ]]; then
  cat <<'EOF' >&2
Usage:
  ./scripts/A_prepare/run_build_reference_views.sh \
    --dataset_root input_output_data/input/01_raw/<collection>/<dataset> \
    --manifest_in input_output_data/input/02_prepared/<collection>/<dataset>/manifests/ref_manifest.raw_segments.jsonl \
    --g2p-tool {africa_g2p|babygruut}
EOF
  exit 1
fi

"${VOICE_EVAL_DOCKER_BIN:-docker}" compose run --rm "${USER_FLAG[@]}" "${ENV_VARS[@]}" --entrypoint "" \
  --workdir /work \
  egra-eval \
  python3 -m scripts.A_prepare.build_reference_views "$@"
