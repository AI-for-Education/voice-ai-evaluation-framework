# Exp41 ONNX inference

Runs deployment variants of the same Exp41 NeMo checkpoint through the shared
manifest and transcript contract. Desktop, Android accuracy proxy and real
Android emulator execution remain separately identified results.

Run the commands below from the repository root in Bash or Git Bash. Replace
quoted placeholders with your own paths. Dataset preparation is described in
the [repository guide](../../../../README.md).

| Route | Profile | Execution |
|---|---|---|
| Desktop FP32 | `swahili-exp41-ctc-onnx-fp32.yaml` | Local export, desktop frontend |
| Desktop INT8 | `swahili-exp41-ctc-onnx-int8.yaml` | Local quantization, desktop frontend |
| Published INT8 + desktop frontend | `swahili-exp41-ctc-published-int8-desktop-frontend.yaml` | Published Android artifact, shared stack |
| Published INT8 + Android frontend | `swahili-exp41-ctc-published-int8-android-frontend.yaml` | Published artifact, Python frontend port, shared stack |
| Android accuracy proxy | `swahili-exp41-ctc-android-int8.yaml` | Published artifact, Python frontend port, pinned ORT |
| Android emulator | `swahili-exp41-ctc-android-emulator-int8.yaml` | Pinned Kotlin engine inside Android |

## Prepare and run desktop inference

Place the source checkpoint at
`input_output_data/inference_models/nemo/models/model_exp41_avg.nemo` before
preparing the ONNX bundle. These commands use Docker Compose; replace
`<small-audio-manifest>` with a small prepared manifest under `input_output_data/`:

```bash
docker compose build onnxruntime-prepare
./scripts/B_infer/run_onnxruntime_prepare.sh

./scripts/B_infer/run_onnxruntime_inference.sh \
  --inference_profile src/inference/runtimes/onnxruntime/profiles/swahili-exp41-ctc-onnx-fp32.yaml \
  --audio_manifest "<small-audio-manifest>" \
  --batch_size 1 \
  --num_threads 2 \
  --smoke_test
```

Preparation verifies the source checkpoint hash and writes FP32, dynamic
per-channel QUInt8, vocabulary and artifact metadata under
`input_output_data/inference_models/onnxruntime/models/swahili-exp41-ctc/`.
It verifies completed stages on resume and refuses to overwrite invalid files.
Both desktop formats preserve 16 kHz audio, 80 features, subsampling factor 8,
SentencePiece vocabulary and greedy CTC decoding. They are matched desktop
comparisons, not newly trained models or proof of phone performance.

Reuse existing segments. Select the INT8 desktop profile for its comparison.
For a short check, supply a small manifest; `--smoke_test` separates its output
and does not limit desktop inputs. Each run writes `transcriptions.jsonl` and
`run_metadata.json` for the normal evaluation commands.

## Android accuracy proxy

Place the published bundle (`config.json`, `model.int8.onnx`, `vocab.txt`) under
`input_output_data/inference_models/onnxruntime/models/swahili-exp41-ctc-android/`.
The model must be 139737438 bytes with SHA-256
`bef2607617aef3520a5313d76c08a03eda692f69f1f1561bc3e980dab49afaa7`.

```bash
docker compose build onnxruntime-android-asr
./scripts/B_infer/run_onnxruntime_android_inference.sh \
  --inference_profile src/inference/runtimes/onnxruntime/profiles/swahili-exp41-ctc-android-int8.yaml \
  --audio_manifest "input_output_data/input/02_prepared/<collection>/<dataset>/manifests/ref_manifest.raw_segments.jsonl" \
  --batch_size 1 \
  --num_threads 1
```

The dedicated proxy requires batch/thread values of one and ORT `1.22.0`.
Startup validates graph, vocabulary and artifact identity. It mirrors the
pinned Android PCM16 reader, linear resampler, log-mel frontend and greedy CTC
decoder. It is an accuracy proxy; phone performance requires device validation.

## Android emulator

Use the published Android bundle described above. The emulator runs on the host
and needs Git, an Android SDK with ADB and the emulator, and an existing Google
APIs x86_64 AVD for API 36. The app compiles against SDK platform 36.1; its
[Android build tools require JDK 17](https://developer.android.com/build/releases/agp-9-1-0-release-notes).
Install the matching SDK platform and build tools before building. The first
build downloads the pinned app source and Gradle dependencies. Runtime settings
are in [android/emulator.yaml](android/emulator.yaml). Install the orchestration
dependencies in your chosen host Python environment:

```bash
python -m pip install "onnx==1.17.0" PyYAML numpy soundfile tqdm
```

Supply your existing host installations and phone once through the environment:

```bash
export ANDROID_SDK_ROOT="<android-sdk-directory>"
export JAVA_HOME="<java-jdk-directory>"
export ANDROID_AVD_HOME="<avd-registry-directory>"
export VOICE_EVAL_ANDROID_AVD_NAME="<existing-phone-name>"
```

`ANDROID_AVD_HOME` contains the phone registration `.ini` files; it is distinct
from the selected phone's `.avd` disk directory. The SDK, Java installation and
virtual phone remain externally managed. The launcher uses `python3`/`python`
on `PATH`; select another interpreter with `VOICE_EVAL_PYTHON` or `--python`.
With Windows Python, supply host paths in Windows format. Quote paths containing
spaces. Then build and check one recording:

```bash
./scripts/B_infer/run_onnxruntime_emulator_inference.sh \
  --build --smoke_test \
  --audio_manifest "input_output_data/input/02_prepared/<collection>/<dataset>/manifests/ref_manifest.raw_segments.jsonl"
```

Alternatively, copy the shipped YAML to your own local configuration, fill its
nullable `sdk_root`, `java_home`, `avd_home` and `avd_name` fields, and pass
`--emulator_config "<your-config.yaml>"`. Individual `--sdk_root`, `--java_home`,
`--avd_home` and `--avd_name` arguments override that file; explicit file values
override the environment. `ANDROID_HOME` is also accepted when
`ANDROID_SDK_ROOT` is unset. Legacy `auto` values mean unset. Missing settings
fail before dataset access, and effective settings are recorded without editing
the configuration. `--emulator_port` selects another even port if needed.

Python transports WAVs over ADB; inference runs in the pinned Kotlin engine.
The default is a 24-item pilot, excluded from full-run leaderboards. Full runs
require an explicit `--max_items` covering the manifest; interrupted full runs
support `--resume_run`. Add `--comparison_transcripts "<proxy-transcriptions.jsonl>"`
to compare saved proxy predictions with the Android results. Reuse the build on
later runs by omitting `--build`.

Repository files follow the same model/input/output separation as desktop
inference:

| Material | Default location |
|---|---|
| Published model and vocabulary | `input_output_data/inference_models/onnxruntime/models/swahili-exp41-ctc-android/` |
| Pinned Android app source, APKs, Gradle cache and build identity | `input_output_data/inference_models/onnxruntime/android/` |
| Device/build logs, pilot manifests and run diagnostics | `input_output_data/output/98_support/android_emulator/` |
| Full-run transcripts and metadata | `input_output_data/output/01_infer/transcripts/<run_id>/` |
| Limited-check transcripts and metadata | `input_output_data/output/90_checks/smoke_tests/01_infer/transcripts/<run_id>/` |

The optional `environment_root` config field sets the app/build location;
`workspace` sets the run-support location. Neither location is the AVD disk.
Synthetic development leftovers belong under `dev/`, outside both stores.

Builds bundle synthetic silence, never an evaluation recording. Existing APKs
without the synthetic-audio identity must be rebuilt with `--build`. Audio is
pushed directly from its original host path and temporarily copied to the local
emulator for execution. Transfer and app-private batch files are removed on
success, failure and interruption; deletion failures stop the run. An abrupt
process or device failure can leave emulator copies until the next connection.
The external virtual phone therefore still receives temporary recordings in
its persistent disk; reorganizing repository files does not change that storage
boundary. Disabling snapshots does not erase the user-data disk.

Upstream revision `6cd031267aed45e47347bc05a0eb63eee285f0d8` and ORT
`1.22.0` define Android behavior. Emulator host paths, RAM, API/ABI and AVD name
describe the selected test environment; they do not define physical-phone
requirements. The desktop wrapper is pinned to `onnx-asr==0.12.0`.
