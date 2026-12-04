# Docker environments

Container definitions used by [`docker-compose.yml`](../docker-compose.yml).
Run Compose commands from the repository root, with Docker installed and running.
Build the shared NeMo and evaluation environment with:

```bash
docker compose build nemo-asr egra-eval
```

Use the Bash launchers in `scripts/A_prepare/`, `scripts/B_infer/` and
`scripts/C_evaluate/`; they share setup in `scripts/shared/runtime_environment.sh`.
They use Compose's service images for execution metadata and run checkout commands
under `scripts/` or application modules under `src/`.
Some runtimes use the separate images listed below; their
[runtime guides](../README.md#2-run-inference-asr) give the preparation and run
commands. See the root guide for CPU-only setup.

| File | Purpose |
|---|---|
| `Dockerfile` | Shared ASR runtimes, Gemma audio inference, G2P and evaluation. |
| `Dockerfile.multimodal-phi4` | Separate Phi-4 audio environment with its compatible dependencies. |
| `Dockerfile.multimodal-qwen` | Separate Qwen2.5-Omni audio environment. |
| `Dockerfile.omnilingual` | Omnilingual ASR and fairseq2 model preparation/inference. |
| `Dockerfile.onnxruntime-android` | PC inference using the Android-matched ONNX Runtime environment. |
| `Dockerfile.openrouter` | OpenRouter API transcription client. |
| `Dockerfile.streamlit` | Standalone Streamlit leaderboard dashboard. |

ASR services mount repository code and local models/data; the dashboard copies
its source and mounts evaluation results. See the [root README](../README.md)
for build and run commands.

Inference and evaluation services use these common container locations;
local-model services also mount their model directory at `/models`:

| Inside the container | Repository folder on your computer |
|---|---|
| `/work` | Checkout root |
| `/io` | `input_output_data/` |
| `/models` | The selected runtime's `input_output_data/inference_models/<runtime>/models/` |

Put host files in the repository folders; Compose supplies the mount points.
The data mount exposes original files at `/io/input/01_raw/<collection>/<dataset>/` and
prepared manifests and segments at `/io/input/02_prepared/<collection>/<dataset>/`.
Transcripts and evaluations remain under `/io/output/01_infer/` and
`/io/output/02_evaluate/`.

The leaderboard service uses copied source at `/app/src` and mounts only
`input_output_data/output/` at `/work/input_output_data/output/`, read-only.
