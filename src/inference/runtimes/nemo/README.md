# NeMo inference

This directory contains NVIDIA NeMo ASR inference while the shared input,
result, profile, and runner contracts live in `src/inference/`.

- `backend.py` restores a local `.nemo` artifact and preserves CTC, RNNT, and
  hybrid decoder selection.
- `infer.py` provides the profile-driven inference command.
- `profiles/` contains portable, tracked model descriptions.
- `input_output_data/inference_models/nemo/models/` at the repository root contains ignored local model artifacts.
- Audio preparation and resampling stay in memory. No temporary recording is written to the model store or operating-system temporary directory. The legacy `--tmp_dir` and `--debug` flags are accepted but cannot enable audio retention.

## Profile-driven inference

Place the Exp41 model at:

```text
input_output_data/inference_models/nemo/models/model_exp41_avg.nemo
```

Run from the repository root, replacing `<audio-manifest>` with your prepared
manifest under `input_output_data/`:

```bash
./scripts/B_infer/run_nemo_inference.sh \
  --inference_profile src/inference/runtimes/nemo/profiles/swahili-exp41-ctc.yaml \
  --audio_manifest "<audio-manifest>"
```

The default output is
`input_output_data/output/01_infer/transcripts/<inference-setup-id>_<YYYY_MM_DD_HH_MM_SS_UTC>/`. Pass
`--smoke_test` to use
`input_output_data/output/90_checks/smoke_tests/01_infer/transcripts/<inference-setup-id>_<YYYY_MM_DD_HH_MM_SS_UTC>/`.
Use a small manifest for a short check; the flag does not limit inputs.
The shared runner prints file progress, device, batch size, resolved output and
final success/error counts.

Use `--root_audio_dir` instead to discover pre-segmented WAV files recursively.
The inference command writes both `transcriptions.jsonl` and
`run_metadata.json`. Input order and the existing `audio_filepath`, `duration`,
and `pred_text` handoff are preserved; failures add an optional `error` field.

Inference is offline. Profiles contain model-root-relative artifacts and never
download them. Docker uses the fixed bind mount in `docker-compose.yml` and sets
`ASR_MODEL_ROOT=/models` inside the container. For direct Python runs,
`ASR_MODEL_ROOT` can select your own model directory.

Prepare TextGrid segments with `scripts/A_prepare/run_segment.sh` before inference. Audio is normalized to 16 kHz and unreadable inputs are reported per file.

## Optional NeMo scoring comparison

Use the saved inference run to compare NeMo's REF/HYP and CAN/HYP scores:

```bash
RUN_ID="<inference-setup-id>_<timestamp>"
./scripts/C_evaluate/run_nemo_offline_eval.sh \
  --dataset_root "input_output_data/input/01_raw/<collection>/<dataset>" \
  --nemo_hyp_manifest "input_output_data/output/01_infer/transcripts/$RUN_ID/transcriptions.jsonl"
```

For this transcript path, normalized comparison manifests and per-sample
scores use `input_output_data/output/02_evaluate/evaluations/$RUN_ID/nemo/`.
An explicit `--output_dir` selects another destination.

The launcher prepares comparison manifests with `evaluate.inputs.make_nemo_manifests`
and runs the bundled NVIDIA NeMo tools `scripts/C_evaluate/speech_to_text_eval.py`
and `scripts/C_evaluate/transcribe_speech.py`. Both retain their upstream NVIDIA
copyright and Apache 2.0 license headers.
