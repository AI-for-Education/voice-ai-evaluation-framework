#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: run_onnxruntime_emulator_inference.sh [--python <executable>] [inference arguments]

Run the Android app on an existing, externally managed virtual phone.
Choose host installations with these arguments (paths containing spaces are supported):
  --python <executable>  Host Python with the Android orchestration dependencies.
                        Defaults to VOICE_EVAL_PYTHON, then python3/python on PATH.
  --sdk_root <path>      Android SDK (or ANDROID_SDK_ROOT / ANDROID_HOME).
  --java_home <path>     Java JDK (or JAVA_HOME).
  --avd_home <path>      Existing AVD registry directory (or ANDROID_AVD_HOME).
  --avd_name <name>      Existing virtual phone (or VOICE_EVAL_ANDROID_AVD_NAME).
  --emulator_port <port> Optional even emulator port.
  --audio_manifest <path> Required repository manifest.
  --build --smoke_test   Build the app and run a single-recording check.

Explicit path arguments take precedence over configuration and environment values.
Other arguments are forwarded to inference.runtimes.onnxruntime.android.emulator_infer.
Repository paths are relative to the checkout; a relative --python is relative to
the caller's directory. This command does not create or relocate a virtual phone.
USAGE
}

HOST_PYTHON="${VOICE_EVAL_PYTHON:-}"
INFERENCE_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --python)
      if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
        echo "--python requires an executable path or command." >&2
        exit 2
      fi
      HOST_PYTHON="$2"
      shift 2
      ;;
    --python=*)
      HOST_PYTHON="${1#*=}"
      if [[ -z "$HOST_PYTHON" ]]; then
        echo "--python requires an executable path or command." >&2
        exit 2
      fi
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      INFERENCE_ARGS+=("$@")
      break
      ;;
    *)
      INFERENCE_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ -z "$HOST_PYTHON" ]]; then
  if command -v python3 >/dev/null 2>&1; then
    HOST_PYTHON="$(command -v python3)"
  elif command -v python >/dev/null 2>&1; then
    HOST_PYTHON="$(command -v python)"
  else
    echo "No host Python was found; provide --python <executable>." >&2
    exit 1
  fi
fi
if [[ "$HOST_PYTHON" =~ ^[A-Za-z]:[/\\] ]] && command -v cygpath >/dev/null 2>&1; then
  HOST_PYTHON="$(cygpath -u "$HOST_PYTHON")"
fi
if ! HOST_PYTHON="$(command -v -- "$HOST_PYTHON")"; then
  echo "Host Python was not found; provide --python <executable>." >&2
  exit 1
fi
# Keep a caller-relative interpreter usable after switching to the checkout.
if [[ "$HOST_PYTHON" == */* && "$HOST_PYTHON" != /* && ! "$HOST_PYTHON" =~ ^[A-Za-z]:[/\\] ]]; then
  HOST_PYTHON="$PWD/$HOST_PYTHON"
fi

source "$(dirname -- "${BASH_SOURCE[0]}")/../shared/runtime_environment.sh" native

# Unlike the Docker launchers, this command runs host Python. Windows Python
# needs semicolon-separated native paths even when the caller uses Git Bash.
if ! PYTHON_PATH_SEPARATOR="$("$HOST_PYTHON" -c 'import os; print(os.pathsep)')"; then
  echo "Host Python could not run; provide --python <executable>." >&2
  exit 1
fi
PYTHON_PATH_SEPARATOR="${PYTHON_PATH_SEPARATOR//$'\r'/}"
case "$PYTHON_PATH_SEPARATOR" in
  ';')
    if command -v cygpath >/dev/null 2>&1; then
      PYTHON_REPOSITORY_ROOT="$(cygpath -m "$REPOSITORY_ROOT")"
    else
      PYTHON_REPOSITORY_ROOT="$REPOSITORY_ROOT"
    fi
    ;;
  ':') PYTHON_REPOSITORY_ROOT="$REPOSITORY_ROOT" ;;
  *)
    echo "Host Python returned an invalid path separator; check --python." >&2
    exit 1
    ;;
esac
export PYTHONPATH="$PYTHON_REPOSITORY_ROOT/src$PYTHON_PATH_SEPARATOR$PYTHON_REPOSITORY_ROOT${PYTHONPATH:+$PYTHON_PATH_SEPARATOR$PYTHONPATH}"
exec "$HOST_PYTHON" -m inference.runtimes.onnxruntime.android.emulator_infer "${INFERENCE_ARGS[@]}"
