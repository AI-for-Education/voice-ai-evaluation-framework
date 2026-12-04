# Multimodal audio inference

Runs prompt-plus-audio models with the shared manifest and transcript contract.
These profiles request text transcription only. Adapters and profiles share
this package; separate Docker images provide compatible model dependencies.

## Prepare and run

Place complete snapshots under
`input_output_data/inference_models/multimodal/models/<profile-artifact>/`.
Models are mounted read-only and inference never downloads weights.

| Model | Artifact directory | Launcher | Compose service |
|---|---|---|---|
| Gemma E2B | `gemma-4-E2B-it` | `run_multimodal_inference.sh` | `multimodal-asr` |
| Gemma E4B | `gemma-4-E4B-it` | `run_multimodal_inference.sh` | `multimodal-asr` |
| Paza Phi-4 | `paza-Phi-4-multimodal-instruct` | `run_phi4_multimodal_inference.sh` | `phi4-multimodal-asr` |
| Qwen2.5-Omni | `Qwen2.5-Omni-7B` | `run_qwen_omni_inference.sh` | `qwen-omni-asr` |

Launchers live under `scripts/B_infer/`. Run from the repository root and
replace `<audio-manifest>` with your prepared manifest under `input_output_data/`:

```bash
docker compose build multimodal-asr

./scripts/B_infer/run_multimodal_inference.sh \
  --inference_profile src/inference/runtimes/multimodal/profiles/gemma-4-E2B-sw.yaml \
  --audio_manifest "<audio-manifest>"
```

Select the matching launcher and profile for another model. Build Phi-4 with
`docker compose build phi4-multimodal-asr`; build Qwen with
`docker compose --profile large-gpu build qwen-omni-asr`.
For a short check, use a small manifest and `--smoke_test` for separate output;
the flag does not limit inputs. `--root_audio_dir` also supports WAV discovery.

## Profile choices and requirements

Profiles remain authoritative for prompts, decoding, dtype, attention, audio
handling and hardware gates. These are fixed evaluation setups; their budgets
are not a description of the computer running the command.

- **Gemma E2B/E4B:** BF16 with a 30-second per-call limit. Sequential,
  zero-overlap chunks joined in source order are project choices. The adapter
  disables thinking; both profiles fix the Swahili instruction and 512-token
  cap. E4B has its own generation and memory settings.
- **Paza Phi-4:** the profile uses the owner's Swahili instruction, 40-second
  recommendation and 64-token generation example. Zero-overlap stitching,
  BF16/SDPA, text-only execution and CPU/disk offload are project choices.
  The **12 GiB minimum GPU, 13 GiB GPU cap and 12 GiB CPU cap are profile
  budgets**, to be checked against the target host; they are not universal
  model requirements. `device_map=auto` permits offload when needed.
- **Qwen2.5-Omni:** the project selects the Swahili prompt, 256-token output
  cap, 30-second zero-overlap chunks and SDPA for image compatibility. BF16
  follows the pinned config. The 40 GiB preflight gate is a conservative
  project threshold based on the owner's 31.11 GiB theoretical BF16 minimum
  and practical overhead. `disable_talker()` and `return_audio=False` keep
  output text-only; the owner reports about 2 GiB saved by disabling the talker.

Each original audio file still produces one result. Chunk transcripts, prompt,
model/processor class, effective device/dtype and generation settings are
recorded in `run_metadata.json`. Hardware preflight runs before model loading.

Phi-4 alone enables trusted code from its pinned local snapshot. Its adapter
creates a temporary processor-only view under
`input_output_data/inference_models/multimodal/tmp/phi4/`, rewriting remote-prefixed
`auto_map` entries to bundled Python files. Original model files stay unchanged
and inference remains offline.

This scratch directory is reserved for the allowlisted processor/tokenizer/code
assets and model weight offload. Recordings, manifests and development outputs
must never be copied here. The default applies to direct Python runs as well as
containers; completed or failed initialization removes the owned work directory,
and cleanup failures are reported.
