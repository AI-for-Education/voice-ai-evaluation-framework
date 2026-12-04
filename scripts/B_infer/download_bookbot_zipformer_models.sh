#!/usr/bin/env bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/../shared/runtime_environment.sh" native

# Recover only the files used by the six supported BookBot matrix profiles.
# Downloads are pinned to immutable Hugging Face revisions and copied from a
# short staging path to avoid Windows MAX_PATH failures in Hub metadata paths.

DRY_RUN=0
HF_BIN="${VOICE_EVAL_HF_BIN:-}"
usage() {
  cat <<'EOF'
Usage: bash ./scripts/B_infer/download_bookbot_zipformer_models.sh [options]

  --dry-run       Show pinned downloads without downloading or replacing files.
  --hf-bin PATH   Hugging Face executable or command; overrides VOICE_EVAL_HF_BIN.
                  Otherwise use hf on PATH or the repository's .venv.
  -h, --help      Show this help.
EOF
}
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --hf-bin)
      [[ $# -ge 2 && -n "$2" ]] || { echo "[ERROR] --hf-bin requires an executable" >&2; exit 2; }
      HF_BIN="$2"
      shift 2
      ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -n "$HF_BIN" ]]; then
  if ! command -v "$HF_BIN" >/dev/null 2>&1; then
    echo "[ERROR] Selected Hugging Face executable was not found: $HF_BIN" >&2
    exit 1
  fi
  HF_COMMAND=("$HF_BIN")
elif command -v hf >/dev/null 2>&1; then
  HF_COMMAND=(hf)
elif [[ -x "$SCRIPT_DIR/.venv/Scripts/hf.exe" ]]; then
  HF_COMMAND=("$SCRIPT_DIR/.venv/Scripts/hf.exe")
elif [[ -x "$SCRIPT_DIR/.venv/bin/hf" ]]; then
  HF_COMMAND=("$SCRIPT_DIR/.venv/bin/hf")
else
  echo "[ERROR] Hugging Face CLI 'hf' is required." >&2
  echo "        Install huggingface-hub==1.27.0, then rerun this script." >&2
  exit 1
fi

stage=""
cleanup() {
  if [[ -n "$stage" && "$stage" == "$SCRIPT_DIR"/.bookbot-download.* && -d "$stage" ]]; then
    rm -rf -- "$stage"
  fi
}
trap cleanup EXIT

if [[ $DRY_RUN -eq 1 ]]; then
  stage="$SCRIPT_DIR/.bookbot-download.<temporary>"
else
  stage="$(mktemp -d "$SCRIPT_DIR/.bookbot-download.XXXXXX")"
fi

download_snapshot_files() {
  local label="$1"
  local repo="$2"
  local revision="$3"
  local destination="$4"
  shift 4
  local files=("$@")
  local staging_directory="${stage}/${label}"
  local command=(
    "${HF_COMMAND[@]}" download "$repo" "${files[@]}"
    --revision "$revision"
    --local-dir "$staging_directory"
  )

  echo "[BOOKBOT] ${repo}@${revision}"
  if [[ $DRY_RUN -eq 1 ]]; then
    printf '  %q' "${command[@]}"
    printf '\n'
    return
  fi

  "${command[@]}"
  for relative_path in "${files[@]}"; do
    mkdir -p -- "$(dirname -- "$destination/$relative_path")"
    cp -f -- "$staging_directory/$relative_path" "$destination/$relative_path"
  done
}

download_snapshot_files \
  native \
  bookbot/zipformer-streaming-robust-sw-v4 \
  f27bc1620ac08c6a4bc6a1cf6072d592e7b09a49 \
  input_output_data/inference_models/torch/models/zipformer-streaming-robust-sw-v4 \
  exp-causal/jit_script_chunk_32_left_128.pt \
  data/lang_phone/tokens.txt

download_snapshot_files \
  onnx \
  bookbot/sherpa-onnx-zipformer-streaming-robust-sw-v4 \
  0e52da6c03294fd983f3a8621b32ac6a71b4787d \
  input_output_data/inference_models/sherpa_onnx/models/sherpa-onnx-zipformer-streaming-robust-sw-v4 \
  encoder-epoch-40-avg-7-chunk-16-left-128.int8.onnx \
  decoder-epoch-40-avg-7-chunk-16-left-128.int8.onnx \
  joiner-epoch-40-avg-7-chunk-16-left-128.int8.onnx \
  tokens.txt

download_snapshot_files \
  ort \
  bookbot/sherpa-onnx-ort-zipformer-streaming-robust-sw-v4 \
  311c41c8770242c02478d4569fcf5e0cd00c1218 \
  input_output_data/inference_models/sherpa_onnx/models/sherpa-onnx-ort-zipformer-streaming-robust-sw-v4 \
  encoder-epoch-40-avg-7-chunk-16-left-128.int8.ort \
  decoder-epoch-40-avg-7-chunk-16-left-128.int8.ort \
  joiner-epoch-40-avg-7-chunk-16-left-128.int8.ort \
  tokens.txt \
  required_operators.config

if [[ $DRY_RUN -eq 1 ]]; then
  echo "[BOOKBOT] Dry run only; no files were downloaded or replaced."
  exit 0
fi

if command -v sha256sum >/dev/null 2>&1; then
  sha256sum --check --strict src/inference/evidence/bookbot_zipformer_artifacts.sha256
elif command -v shasum >/dev/null 2>&1; then
  shasum --algorithm 256 --check src/inference/evidence/bookbot_zipformer_artifacts.sha256
else
  echo "[ERROR] SHA-256 verification requires sha256sum or shasum." >&2
  exit 1
fi
echo "[BOOKBOT] All pinned BookBot artifacts are downloaded and verified."
