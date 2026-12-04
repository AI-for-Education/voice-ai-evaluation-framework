#!/usr/bin/env bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/../shared/runtime_environment.sh" docker

# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

print_usage() {
  cat <<EOF
Usage:
  ./scripts/C_evaluate/run_nemo_offline_eval.sh [OPTIONS]

Key options (forwarded to make_nemo_manifests.py):
  --dataset_root PATH        Dataset folder under input/{01_raw,02_prepared}/<collection>/.
  --dataset_annotator NAME   Annotator folder inside 2_TextGrid/ to use.
  --output_dir PATH          Override the per-run NeMo scoring directory.
  --egra_csv PATH            Canonical EGRA CSV (overrides dataset discovery).
  --meta_csv PATH            Metadata CSV (optional for manifest creation).
  --textgrids_dir PATH       Explicit TextGrid directory.
  --audio_root PATH          Root containing audio folders.
  --nemo_hyp_manifest PATH   ASR manifest with predictions.
  --out_ref PATH             Output path for the REF vs HYP manifest.
  --out_can PATH             Output path for the CAN vs HYP manifest.

Any additional options are passed straight to make_nemo_manifests.py.

Note:
  --nemo_hyp_manifest derives output/02_evaluate/evaluations/<run_id>/nemo
  from its owning transcript run. Otherwise provide --output_dir explicitly.
EOF
}

# Parse CLI arguments to capture values we need later.
DATASET_ROOT=""
OUTPUT_DIR=""
OUT_REF=""
OUT_CAN=""
NEMO_MANIFEST=""

ARGS=("$@")

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset_root)
      DATASET_ROOT="$2"; shift 2 ;;
    --output_dir)
      OUTPUT_DIR="$2"; shift 2 ;;
    --out_ref)
      OUT_REF="$2"; shift 2 ;;
    --out_can)
      OUT_CAN="$2"; shift 2 ;;
    --nemo_hyp_manifest)
      NEMO_MANIFEST="$2"; shift 2 ;;
    --help|-h)
      print_usage
      exit 0 ;;
    *)
      shift ;;
  esac
done

# Reset positional parameters so we can pass everything (including the original args)
# to make_nemo_manifests.py after we determine default paths.
set -- "${ARGS[@]}"

# Determine where manifests should be written.
if [[ -n "$OUTPUT_DIR" ]]; then
  TARGET_DIR="$OUTPUT_DIR"
elif [[ -n "$NEMO_MANIFEST" ]]; then
  TARGET_DIR="$(
    "${VOICE_EVAL_DOCKER_BIN:-docker}" compose run --rm -T "${USER_FLAG[@]}" "${ENV_VARS[@]}" --entrypoint "" nemo-asr \
      python3 -c 'from contracts.output_paths import evaluation_run_from_transcript; import sys
run = evaluation_run_from_transcript(sys.argv[1])
if run is None:
    raise SystemExit("Error: transcript run cannot be determined; provide --output_dir explicitly.")
print((run / "nemo").as_posix())' \
      "$NEMO_MANIFEST"
  )"
else
  echo "Error: supply --nemo_hyp_manifest from a transcript run or provide --output_dir explicitly." >&2
  exit 1
fi

REF_PATH="${OUT_REF:-$TARGET_DIR/ref_manifest_norm.jsonl}"
CAN_PATH="${OUT_CAN:-$TARGET_DIR/can_manifest_norm.jsonl}"
MANIFEST_PATH="${NEMO_MANIFEST:-$TARGET_DIR/transcriptions.jsonl}"

# ------------------------------------------------------------
# Step 1: Generate normalized manifests (REF and CAN)
# ------------------------------------------------------------
"${VOICE_EVAL_DOCKER_BIN:-docker}" compose run --rm "${USER_FLAG[@]}" "${ENV_VARS[@]}" --entrypoint "" nemo-asr \
  python3 -m evaluate.inputs.make_nemo_manifests \
    --normalize_for_nemo \
    --output_dir "$TARGET_DIR" \
    --out_ref "$REF_PATH" \
    --out_can "$CAN_PATH" \
    --nemo_hyp_manifest "$MANIFEST_PATH" \
    "$@"

# ------------------------------------------------------------
# Step 2: Score REF vs HYP with the tracked NeMo reference script
# ------------------------------------------------------------
"${VOICE_EVAL_DOCKER_BIN:-docker}" compose run --rm "${USER_FLAG[@]}" "${ENV_VARS[@]}" --entrypoint "" nemo-asr \
  python3 -m scripts.C_evaluate.speech_to_text_eval \
    dataset_manifest="$REF_PATH" \
    only_score_manifest=true \
    scores_per_sample=true \
    use_cer=false

# ------------------------------------------------------------
# Step 3: Score CAN vs HYP with the tracked NeMo reference script
# ------------------------------------------------------------
"${VOICE_EVAL_DOCKER_BIN:-docker}" compose run --rm "${USER_FLAG[@]}" "${ENV_VARS[@]}" --entrypoint "" nemo-asr \
  python3 -m scripts.C_evaluate.speech_to_text_eval \
    dataset_manifest="$CAN_PATH" \
    only_score_manifest=true \
    scores_per_sample=true \
    use_cer=false

# ------------------------------------------------------------
# Summary
# ------------------------------------------------------------
echo
echo "Done! NeMo per-sample scores saved to:"
echo "  REF vs HYP -> $REF_PATH"
echo "  CAN vs HYP -> $CAN_PATH"
echo
