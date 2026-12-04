#!/usr/bin/env bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/../shared/runtime_environment.sh" docker

usage() {
  cat <<'EOF' >&2
Usage:
  ./scripts/C_evaluate/run_eval2.sh --dataset_root PATH --manifest_in PATH [--output_root PATH] [extra options]

Example:
  ./scripts/C_evaluate/run_eval2.sh \
    --dataset_root input_output_data/input/01_raw/<collection>/1_Batch2_Data_16spk_subset \
    --manifest_in input_output_data/output/02_evaluate/evaluations/<model>_<timestamp>/manifests/ref_manifest.clean.jsonl \
    [--scoring_representation ipa --g2p-tool {africa_g2p|babygruut}]

The default model-native evaluation is written under one of:
  input_output_data/output/02_evaluate/evaluations/<model>_<timestamp>/orthographic/
  input_output_data/output/02_evaluate/evaluations/<model>_<timestamp>/ipa/<g2p_system_id>/

Every IPA evaluation, including an auto-selected native-phoneme run, requires
exactly one --g2p-tool. Results from different exact systems never share a
directory or leaderboard.

EOF
  exit 1
}

DATASET_ROOT=""
OUTPUT_ROOT=""
MANIFEST_IN=""
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset_root)
      DATASET_ROOT="$2"
      shift 2
      ;;
    --output_root|--output_dir)
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    --manifest_in)
      MANIFEST_IN="$2"
      EXTRA_ARGS+=("$1" "$2")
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

if [[ -z "$DATASET_ROOT" || -z "$MANIFEST_IN" ]]; then
  usage
fi

OUTPUT_ARGS=()
if [[ -n "$OUTPUT_ROOT" ]]; then
  OUTPUT_ARGS=(--output_root "$OUTPUT_ROOT")
fi

"${VOICE_EVAL_DOCKER_BIN:-docker}" compose run --rm "${USER_FLAG[@]}" "${ENV_VARS[@]}" --entrypoint "" \
  egra-eval \
  python3 -m evaluate.pipeline \
    --dataset_root "$DATASET_ROOT" \
    "${OUTPUT_ARGS[@]}" \
    "${EXTRA_ARGS[@]}"
