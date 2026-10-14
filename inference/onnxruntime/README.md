# Exp41 mobile-target ONNX validation on PC

This inference route tests two deployment artifacts derived from the
Exp41 NeMo checkpoint:

- `model.onnx`: FP32 portable reference.
- `model.int8.onnx`: dynamic per-channel QUInt8 weight quantization intended as
  the first mobile-target candidate.

They are two representations of the **same trained model**, not two newly
trained models. Both use the same 16 kHz audio, 80-feature frontend,
subsampling factor 8, SentencePiece vocabulary, and greedy CTC decoding.

## What this first implementation does

- Exports the exact local `model_exp41_avg.nemo` checkpoint after requiring its
  known SHA-256.
- Writes `vocab.txt` with the CTC blank as the final token, following the
  desktop convention used by `onnx-asr`.
- Records source and derived-file hashes in `artifact_metadata.json`.
- Resumes safely: a rerun verifies and skips a completed stage; it never
  overwrites an existing model file.
- Runs FP32 and INT8 through the shared manifest/output contract on
  PC CPU.

This step does **not** build an APK, package assets for Android, or emulate an
ARM phone. It tests model-format correctness and PC CPU accuracy/performance.
True phone latency, memory, battery use, Android audio preprocessing, and ARM
operator behavior still require a later physical-device test.

## Prepare the artifacts

Build the updated shared image once:

```bash
docker compose build onnxruntime-prepare
```

Then export FP32 and quantize INT8:

```bash
./run_onnxruntime_prepare.sh
```

The command writes only below:

```text
inference/onnxruntime/models/swahili-exp41-ctc/
├── artifact_metadata.json
├── config.json
├── model.onnx
├── model.int8.onnx
└── vocab.txt
```

If interrupted after FP32 completes, run the same command again. It verifies
FP32 and continues with INT8. If either existing artifact fails its integrity
check, preparation stops and reports the problem instead of deleting or
replacing it.

## Smoke tests

Use the same segment manifest for native NeMo, FP32 ONNX, and INT8 ONNX:

```bash
MANIFEST="input_output_data/output/segments/<run>/manifest.jsonl"

./run_onnxruntime_inference.sh \
  --inference_profile inference/onnxruntime/profiles/swahili-exp41-ctc-onnx-fp32.yaml \
  --audio_manifest "$MANIFEST" \
  --batch_size 1 \
  --num_threads 2 \
  --smoke_test

./run_onnxruntime_inference.sh \
  --inference_profile inference/onnxruntime/profiles/swahili-exp41-ctc-onnx-int8.yaml \
  --audio_manifest "$MANIFEST" \
  --batch_size 1 \
  --num_threads 2 \
  --smoke_test
```

No segmentation command is needed again. These commands read the already
segmented audio paths from the manifest and write the standard
`transcriptions.jsonl` plus `run_metadata.json` below
`input_output_data/output/smoke_tests/transcripts/`.

## Real tests

After smoke-test parity is acceptable, remove `--smoke_test` and keep the same
manifest and fixed thread/batch settings:

```bash
./run_onnxruntime_inference.sh \
  --inference_profile inference/onnxruntime/profiles/swahili-exp41-ctc-onnx-fp32.yaml \
  --audio_manifest "$MANIFEST" \
  --batch_size 8 \
  --num_threads 2

./run_onnxruntime_inference.sh \
  --inference_profile inference/onnxruntime/profiles/swahili-exp41-ctc-onnx-int8.yaml \
  --audio_manifest "$MANIFEST" \
  --batch_size 8 \
  --num_threads 2
```

Run the existing manifest/evaluation commands on each generated transcript
directory. Compare native NeMo, FP32, and INT8 as deployment variants with:

- identical input audio paths and references;
- exact-match transcript disagreement rate;
- WER/MER changes;
- wall time and peak memory;
- artifact file size.

## Android-parity accuracy proxy

This is a separate result instance; it does not replace the PC `onnx-asr`
baseline above. It runs the exact public mobile artifact with the pinned ONNX
Runtime version and mirrors the demo's PCM16 reader, linear resampler, log-mel
input processing, and greedy CTC decoder.

Place the bundle in this ignored directory:

```text
inference/onnxruntime/models/swahili-exp41-ctc-android/
├── config.json
├── model.int8.onnx
└── vocab.txt
```

`model.int8.onnx` must be the artifact linked from the pinned mobile repository:

- size: `139737438` bytes
- SHA-256: `bef2607617aef3520a5313d76c08a03eda692f69f1f1561bc3e980dab49afaa7`

Build the isolated image once:

```bash
docker compose build onnxruntime-android-asr
```

Run it with the existing segmented manifest:

```bash
./run_onnxruntime_android_inference.sh \
  --inference_profile inference/onnxruntime/profiles/swahili-exp41-ctc-android-int8.yaml \
  --audio_manifest "$MANIFEST" \
  --batch_size 1 \
  --num_threads 1
```

The launcher rejects other batch or thread values. Adapter startup also checks
the artifact hash and size, vocabulary/blank id, ONNX input/output contract,
quantized operator counts, and `onnxruntime==1.22.0`. Focused frontend and
decoder tests live in `tests/test_onnxruntime_android_backend.py`; the opt-in
real-artifact test is `tests/test_onnxruntime_android_artifact_smoke.py`.

This is an Android-behaviour **accuracy proxy**, not ARM emulation. Physical
phone tests remain authoritative for latency, memory, battery, and final
cross-environment numerical parity.

## Controlled cumulative comparison

The deployment transition is represented by three factors: artifact, input
processing, and execution stack. The four configurations are:

1. `000`: local INT8 artifact, desktop input processing, shared execution stack.
2. `100`: published Android artifact, desktop input processing, shared execution stack.
3. `110`: published Android artifact, Android input processing, shared execution stack.
4. `111`: published Android artifact, Android input processing, pinned Android-parity execution stack.

`000` and `111` are the existing endpoint profiles. The two intermediate
profiles use the existing `onnxruntime-asr` shared image; no additional
Dockerfile or image rebuild is required for their structure.

Prepare `100` with:

```bash
./run_onnxruntime_inference.sh \
  --inference_profile inference/onnxruntime/profiles/swahili-exp41-ctc-published-int8-desktop-frontend.yaml \
  --audio_manifest "$MANIFEST" \
  --batch_size 1 \
  --num_threads 1
```

Prepare `110` with:

```bash
./run_onnxruntime_inference.sh \
  --inference_profile inference/onnxruntime/profiles/swahili-exp41-ctc-published-int8-android-frontend.yaml \
  --audio_manifest "$MANIFEST" \
  --batch_size 1 \
  --num_threads 1
```

The shared entrypoint validates the published artifact in both intermediate
runs. For `110`, it uses Android input processing but records rather than pins the
shared image's ONNX Runtime version. The dedicated Android launcher remains
unchanged and continues to require `onnxruntime==1.22.0` for `111`.

Interpret adjacent results only:

1. `000 -> 100` measures the artifact change.
2. `100 -> 110` measures the input-processing change.
3. `110 -> 111` measures the execution-stack change.

## Virtual Android — real app test

`emulator_infer.py` runs the pinned Kotlin engine inside Android, with Python
used only for ADB transport and the existing transcript/metadata contract.
The PC proxy profile above remains separate. Emulator settings are in
`inference/onnxruntime/emulator.yaml`; the standard inference profile is
`swahili-exp41-ctc-android-emulator-int8.yaml`.

On Windows, configure the Android SDK and Android Studio's bundled Java.
Install the `platforms/android-36.1`, `build-tools/36.0.0`, and
`system-images/android-36/google_apis/x86_64` packages using SDK Manager or the
Android CLI. Create the `Exp41_API36` AVD with that image. Hardware acceleration
must be available. Set `ANDROID_SDK_ROOT` and `JAVA_HOME` to your installations
to override the paths in `emulator.yaml`.
The `.venv_test` environment also needs `onnx==1.17.0` for model
validation, plus the existing YAML, NumPy, soundfile and tqdm dependencies.
Python ONNX Runtime is not used for this route.

With those variables set and the command-line tools installed, create the AVD:

```powershell
'no' | & "$env:ANDROID_SDK_ROOT\cmdline-tools\latest\bin\avdmanager.bat" create avd `
  --name Exp41_API36 --package 'system-images;android-36;google_apis;x86_64' --device pixel_6
```

From the repository root, run a single-recording smoke test:

```powershell
$manifest = 'input_output_data/output/experiments/<experiment>/manifests/ref_manifest.raw_segments.jsonl'
$proxyTranscripts = 'input_output_data/output/transcripts/<proxy-run-id>/transcriptions.jsonl'
.\.venv_test\Scripts\python.exe -m inference.onnxruntime.emulator_infer `
  --build --smoke_test `
  --audio_manifest $manifest `
  --comparison_transcripts $proxyTranscripts
```

For a representative pilot, omit `--build --smoke_test` and use
`--max_items 24`. The default limit is 24; a full dataset run is not automatic.
Both limited tests are stored under the existing `smoke_tests` namespace and
excluded from full-run leaderboards. Metadata records the selection scope and
original manifest identity.
For a full run, set `--max_items` to the number of rows in your manifest.
This preserves original manifest order and enables the shared-runner
checkpoint. Resume an interrupted full run with the same arguments plus
`--resume_run <path-to-the-.in_progress-directory>`.
The runner selects short recordings across available tasks, preferring inputs
with non-empty saved proxy predictions. It does not re-segment or resample the
host WAVs. It uses ADB file transfers with checksum verification and processes
at most 24 recordings per Android invocation. Each guest input is hash-checked before the pinned WAV reader,
resampler, frontend and decoder execute.

The source checkout, Gradle cache, build identity and device logs are ignored
local files below `input_output_data/output/android_emulator`. The only Android
source addition is an instrumentation test; production inference code and
runtime dependencies are unchanged. Build and device evidence verifies the APK,
model, vocabulary, Android API/ABI, runtime version and ordered WAV identities.
Incomplete or mismatched results are rejected. The existing runner writes
`transcriptions.jsonl` and `run_metadata.json`; paired text comparisons are in
`pc_proxy_comparison.json` beside them. Metadata records the observed guest
environment separately from the Python orchestration host. Physical-device
validation remains false, and the test uses saved WAVs, not microphone capture.

The pinned upstream repository is the configuration authority for both routes.
The emulator executes its Kotlin engine; the PC proxy ports that engine's rules.
Matching predictions are an outcome to measure, not a reason to change settings.
The Android engine must not be adjusted to fit the proxy. A proxy correction
must instead be justified by the pinned upstream implementation.

| Setting | Evidence in the pinned upstream source | Treatment |
| --- | --- | --- |
| Published INT8 graph | README-linked model download, independently checked SHA-256 | Both routes require the same published bytes. |
| Vocabulary | `app/src/main/assets/asr/tokens.txt` | Both routes require its exact upstream SHA-256; local `vocab.txt` is its host filename. |
| Mono PCM16 RIFF WAV | `SimpleWaveReader.read` | Required by both routes; general audio formats are not substituted. |
| 16 kHz, 80 bins, 400-sample Hann window, 160-sample hop, 512-point FFT | `OnnxAsrEngine` fields and feature extraction | Source requirements shared by the two implementations. |
| Linear resampling, unpadded framing, log floor `1e-10`, population per-feature normalization, greedy CTC | `OnnxAsrEngine` methods | Follow the source algorithm; transcript agreement alone does not prove numerical equivalence. |
| ONNX Runtime `1.22.0` | `gradle/libs.versions.toml` | Pinned in both execution routes; record the version actually available when possible. |
| Intra-op and inter-op threads = 1 | Explicit session-options calls in `OnnxAsrEngine` | Source-configured values; these are not measurements queried from the live Android session. |
| Execution mode, graph optimizations and allocators | No explicit overrides in `OnnxAsrEngine` | Preserve library defaults and identify them as unspecified by the upstream source. |
| Execution provider | Android source does not register a provider | Android uses its runtime default; the PC proxy explicitly selects CPU. Treat Android's CPU label as source/default-derived, not a live provider query or a phone acceleration claim. |
| API 36, x86_64, Pixel 6 AVD, 4 GiB RAM, emulator port and host paths | Local `emulator.yaml` and AVD setup | Local test choices, not requirements for an unspecified physical phone. |

The artifact validator and dataset/output contracts can be shared. Android's
feature extraction and model execution remain in the upstream Kotlin engine;
the emulator never consumes features or predictions from the Python proxy.
The test bridge is limited to transporting WAVs, invoking that engine and
recording evidence. `frontend_implementation_sha256` identifies the Python
port used by new proxy runs, and vocabulary identity is now pinned in both routes.

The common YAML loader fields are framework schema values. The upstream Android
source specifies no AutoProcessor or PyTorch dtype setting, so those fields are
not presented as upstream-specified inference controls.
Agreement on a limited pilot does not establish bit-for-bit frontend
equivalence, full-dataset agreement, microphone-capture parity or
physical-phone performance.

## Provenance and reuse note

The conversion layout was checked against
`AI-for-Education/nemoasr-android` revision
`6cd031267aed45e47347bc05a0eb63eee285f0d8`. That repository has no license
file at this revision, so redistribution/reuse permission should be confirmed
with its owner before any external release. The PC wrapper is pinned to
`onnx-asr==0.12.0` (source tag revision
`b9e0ce0ae3223b3d24ce5a22a5e701a726ca35fc`).
