#!/usr/bin/env bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/../shared/runtime_environment.sh" docker

usage() {
  cat <<'EOF' >&2
Usage:
  ./scripts/C_evaluate/run_manifest.sh --dataset_root PATH --audio_manifest PATH [extra options]

Example:
  ./scripts/C_evaluate/run_manifest.sh \
    --dataset_root input_output_data/input/01_raw/<collection>/1_Batch2_Data_16spk_subset \
    --audio_manifest input_output_data/input/02_prepared/<collection>/1_Batch2_Data_16spk_subset/manifests/ref_manifest.raw_segments.jsonl \
    --prediction_manifest input_output_data/output/01_infer/transcripts/<model>_<timestamp>/transcriptions.jsonl \
    [--g2p-tool {africa_g2p|babygruut}]

With the standard transcript path, output is inferred as:
  input_output_data/output/02_evaluate/evaluations/<model>_<timestamp>/manifests/

Supplying --g2p-tool generates or reuses that exact system's dataset IPA
reference view. Omit it when only orthographic scoring is needed.
EOF
  exit 1
}

DATASET_ROOT=""
AUDIO_MANIFEST=""
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset_root)
      DATASET_ROOT="$2"
      shift 2
      ;;
    --audio_manifest)
      AUDIO_MANIFEST="$2"
      EXTRA_ARGS+=(--audio_manifest "$2")
      shift 2
      ;;
    --help|-h)
      usage
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ -z "$DATASET_ROOT" || -z "$AUDIO_MANIFEST" ]]; then
  usage
fi

"${VOICE_EVAL_DOCKER_BIN:-docker}" compose run --rm "${USER_FLAG[@]}" "${ENV_VARS[@]}" --entrypoint "" \
  egra-eval \
  python3 -m evaluate.inputs.build_manifest \
    --dataset_root "$DATASET_ROOT" \
    "${EXTRA_ARGS[@]}"
