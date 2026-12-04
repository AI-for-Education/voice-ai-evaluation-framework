## Overview

The purpose of this project is to evaluate ASR models on early grade reading assessments (EGRA) for Kiswahili child speech. It supports local models and API-hosted models.

**Input (you need to provide)**

- An ASR model and its inference profile. The Exp41 NeMo checkpoint is available from the [model repository](https://huggingface.co/AI-for-Education/sw-tz-child-egra-fastconformer-ctc-110m/tree/main); the dataset and passage tables are separate inputs.
- A dataset of Kiswahili child speech comprising:
  - audio files,
  - canonical text, i.e. what the child should have uttered, and
  - reference text, i.e. what the child actually uttered.

**Output**

Evaluation produces an `egra_eval_summary.txt` report and an `egra_eval_detailed.csv` file. Written-text outputs are evaluated using word error rate (WER). IPA phoneme outputs are evaluated using phoneme error rate (PER).

## Repository organization

`src/` contains installed application packages: reusable processing logic plus supported command-line and user interfaces. `scripts/` contains checkout and environment workflow launchers, setup and download helpers, and maintenance tools, written in Python or Bash. Placement follows the role of the code; argument parsing or a `main()` function alone does not determine it.

The core workflow is **A Prepare → B Infer → C Evaluate**. Bash launchers live directly under `scripts/A_prepare`, `scripts/B_infer` and `scripts/C_evaluate` and share setup in `scripts/shared/runtime_environment.sh`. Compose defines the service images used for launch metadata. Storage and duration audits live under `scripts/maintenance/commands/diagnostics`; profiles and runtime assets live under `src/inference/runtimes/`.

The optional SkyRun cloud workflow lives separately under `scripts/skyrun/`: `run_cloud_nemo.py` coordinates native inference, reference joining and evaluation; `asr_source_bundle.py` prepares/verifies its source bundle. The sibling `source-manifest.json` is a generated reference copy for the current prepared bundle, not a hand-edited configuration or an automatically refreshed file. The cloud task uses the frozen manifest/helper copies in its selected workdir. The SkyRun task YAML remains in the separate SkyRun repository; these files do not replace the general A/B/C launchers.

Use a shell launcher such as `./scripts/A_prepare/run_make_ref_manifest.sh --help` for the Docker route. In a Python environment with the required dependencies, run `python -m scripts.A_prepare.make_ref_manifest --help` from the repository root for the corresponding checkout command.

Selected Python commands by role:

| Role | Module | Purpose |
|---|---|---|
| Checkout command | `scripts.A_prepare.make_ref_manifest` | Build a CAN/REF manifest from dataset CSVs and TextGrids. |
| Checkout command | `scripts.A_prepare.build_reference_views` | Build reusable orthographic and IPA reference views for the selected G2P system. |
| Installed application module | `evaluate.inputs.make_nemo_manifests` | Prepare normalized REF/HYP and CAN/HYP manifests for NeMo scoring. |
| Installed application module | `evaluate.reporting.build_leaderboard_html` | Export one eligible IPA leaderboard as a standalone HTML page. |
| Bundled checkout tool | `scripts.C_evaluate.speech_to_text_eval` | Run NVIDIA NeMo's optional scoring comparison. |
| Bundled checkout tool | `scripts.C_evaluate.transcribe_speech` | Provide the companion NVIDIA NeMo transcription program used by its evaluator. |

Package `__init__.py` files briefly describe each source and command folder. See also the [data folder guide](input_output_data/README.md) and [Docker environment guide](docker/README.md).

For local Python use, install repository code into your environment with `python -m pip install --no-deps -e .`. This does not install or alter model dependencies. Docker workflows use mounted source and do not require this host installation. Use the canonical commands under `scripts/` and `python -m inference.runtimes.<runtime>.infer`; former root commands and module aliases have been removed. Retired source and historical notes belong under the ignored `dev/docs/archive/` tree.

After moving the checkout, repository-owned defaults and Docker Compose mounts follow the new root. Generated virtual-environment launchers and absolute editable-install metadata are Python installer artifacts that can retain the old location. If the moved interpreter works, `python -m pytest` uses current source paths from the project configuration. Recreate the environment and reinstall the project to restore console commands and editable imports. Update external overrides that name the old folder, and recreate existing Docker containers to refresh their bind mounts.

Model storage lives under `input_output_data/inference_models/<runtime>/models/`. Reproducible Android app source, APKs, build cache and identity live separately under `input_output_data/inference_models/onnxruntime/android/`; Android run logs and manifests use `input_output_data/output/98_support/android_emulator/`. The Android SDK, Java and virtual phone remain externally managed in their existing locations; audio is temporarily transferred to the virtual phone and removed after inference. The only supported model scratch directory is `multimodal/tmp/phi4/`, for temporary processor assets and weight offload; it must never contain recordings, dataset manifests, transcripts, tests or development exports. NeMo prepares audio in memory, including when legacy `--debug` or `--tmp_dir` flags are supplied. Git ignore rules do not provide a privacy boundary. The `input_output_data/` tree keeps payloads ignored while exposing its folder guide and explicit empty `.gitkeep` scaffold; profiles and implementation stay under `src/`.

Keep original recordings, prepared inputs and normal workflow results within `input_output_data/`. Retired non-workflow artifacts belong under `dev/custom/history/`; historical reference notes and retired source belong under `dev/docs/archive/`. Use `dev/custom/tmp/<task>/` for custom synthetic development scratch; never use the model store as `python -m pytest --basetemp`. Run `python -m scripts.maintenance.commands.diagnostics.audit_inference_storage` to check model scratch contents without opening recordings. Tests reject temporary roots that overlap the real data tree.

Generated files follow three uses:

- **Normal application use:** data, models and results stay under `input_output_data/`; incidental Python caches such as `__pycache__/` remain ignored where Python creates them.
- **Supported testing and development:** tool caches use `dev/cache/`, temporary pytest files use `dev/tmp/pytest/`, and optional local environments can use `dev/environments/`. The test and lint commands create their output folders automatically.
- **Custom local workflows:** additional scripts or scaffolding outside the supported commands, and their outputs, belong under `dev/custom/`. This applies to any tool or author.

The whole `dev/` tree is ignored by Git and excluded from Docker builds. Personal notes may use `dev/docs/`; outputs requiring custom helpers belong under `dev/custom/`.

Pytest and Ruff are declared in the development dependency group in `pyproject.toml`, separately from the `dashboard` extra. In a Python environment with the dependencies for the code you are testing, run `uv pip install --group dev`, then `python -m pytest` or `python -m ruff check src scripts tests`. No private helper scripts or pre-created `dev/` folders are required.

Use your own external installations. The optional selectors below let you choose
tool and cache locations; omit them when your `PATH`, environment or configuration
already supplies the value. Repository data and model defaults are relative to
the checkout. Run metadata records the locations used for that run.

| Host dependency | High-level input |
|---|---|
| Android host tools and existing phone | [Emulator launcher](scripts/B_infer/run_onnxruntime_emulator_inference.sh): `--python`, `--sdk_root`, `--java_home`, `--avd_home`, `--avd_name` |
| Docker executable | [BookBot matrix](scripts/B_infer/run_bookbot_zipformer_matrix.sh) `--docker-bin "<docker-executable>"`; direct Docker launchers accept `VOICE_EVAL_DOCKER_BIN="<docker-executable>"` |
| Hugging Face executable | [BookBot downloader](scripts/B_infer/download_bookbot_zipformer_models.sh) `--hf-bin "<hf-executable>"` |

Replace each angle-bracket placeholder with your own value and quote paths with
spaces. Docker and Hugging Face commands otherwise use the executable on your
`PATH`. Android paths have no installation-location defaults; see the
[Android runtime guide](src/inference/runtimes/onnxruntime/README.md#android-emulator)
for configuration and environment alternatives. Container paths such as `/work`,
`/io` and `/models` name internal mount points defined by Compose.

## Straightforward steps

Run the commands from the repository root in Bash (Git Bash on Windows), with
Docker installed and running. Choose your collection and dataset folders once;
replace `<collection>` and `<dataset_name>` before running:

```bash
COLLECTION="<collection>"
DATASET_NAME="<dataset_name>"
DATASET_ROOT="input_output_data/input/01_raw/$COLLECTION/$DATASET_NAME"
PREPARED_ROOT="input_output_data/input/02_prepared/$COLLECTION/$DATASET_NAME"
PASSAGES_CSV="input_output_data/input/01_raw/$COLLECTION/oral_passages.csv"
```

1. **Build the Docker image**

   The NeMo example below uses the shared inference and evaluation image:

   ```bash
   docker compose build nemo-asr egra-eval
   ```

   The default setup uses an NVIDIA GPU. See [How to run (Docker)](#how-to-run-docker) for CPU setup and other inference routes.

2. **Prepare the dataset and model**

   - Copy the original dataset into `$DATASET_ROOT/`. It should contain `0_Audio/`, `2_TextGrid/`, and the `Student_*` CSV files described below. Prepared manifests and audio segments go under `$PREPARED_ROOT/`.
   - Place the passages CSV at `$PASSAGES_CSV`, beside the raw dataset folders within this collection.
   - For this example, place `model_exp41_avg.nemo` in `input_output_data/inference_models/nemo/models/` and use `src/inference/runtimes/nemo/profiles/swahili-exp41-ctc.yaml`.
   - For another model, use its matching profile under `src/inference/runtimes/`; model payloads remain under `input_output_data/inference_models/<runtime>/models/`.

3. **Build the base manifest**

   ```bash
   ./scripts/A_prepare/run_make_ref_manifest.sh \
     --dataset_root "$DATASET_ROOT" \
     --passages_csv "$PASSAGES_CSV" \
     --output_jsonl "$PREPARED_ROOT/manifests/ref_manifest.raw.jsonl"
   ```

4. **Segment the manifest and generate audio segments**

   ```bash
   ./scripts/A_prepare/run_segment.sh \
     --textgrid_root "$DATASET_ROOT/0_IAR/2_TextGrid" \
     --manifest_in "$PREPARED_ROOT/manifests/ref_manifest.raw.jsonl" \
     --manifest_out "$PREPARED_ROOT/manifests/ref_manifest.raw_segments.jsonl" \
     --segments_out_root "$PREPARED_ROOT/audio_segments"
   ```

   Adjust `--textgrid_root` if your TextGrid folder is directly under `$DATASET_ROOT/`.

5. **Run ASR inference on the segments**

   ```bash
   ./scripts/B_infer/run_nemo_inference.sh \
     --inference_profile src/inference/runtimes/nemo/profiles/swahili-exp41-ctc.yaml \
     --audio_manifest "$PREPARED_ROOT/manifests/ref_manifest.raw_segments.jsonl"
   ```

   The command prints a run ID and writes `transcriptions.jsonl` and `run_metadata.json` under `input_output_data/output/01_infer/transcripts/<run_id>/`.

6. **Attach the predictions and clean the manifest**

   Set `RUN_ID` to the value printed by inference:

   ```bash
   RUN_ID="<inference_setup_id>_<timestamp>"

   ./scripts/C_evaluate/run_manifest.sh \
     --dataset_root "$DATASET_ROOT" \
     --audio_manifest "$PREPARED_ROOT/manifests/ref_manifest.raw_segments.jsonl" \
     --prediction_manifest "input_output_data/output/01_infer/transcripts/$RUN_ID/transcriptions.jsonl"
   ```

   This writes `ref_manifest.raw.jsonl` and `ref_manifest.clean.jsonl` under `input_output_data/output/02_evaluate/evaluations/$RUN_ID/manifests/`. The supplied predictions replace any predictions already present in the base manifest.

7. **Run evaluation**

   ```bash
   ./scripts/C_evaluate/run_eval2.sh \
     --dataset_root "$DATASET_ROOT" \
     --manifest_in "input_output_data/output/02_evaluate/evaluations/$RUN_ID/manifests/ref_manifest.clean.jsonl"
   ```

   This example produces orthographic WER results. For native phoneme models or an IPA comparison, use the [IPA evaluation commands](#6-run-evaluation) below.

8. **Inspect the outputs**

   Results for this run are under `input_output_data/output/02_evaluate/evaluations/$RUN_ID/orthographic/`:

   - `egra_eval_detailed.csv` contains item-level scores.
   - `egra_eval_summary.txt` contains overall and per-task metrics.
   - `evaluation_metadata.json` records the inputs and scoring settings.

9. **Explore results interactively**

   To inspect the detailed CSV or leaderboard, install the `dashboard` extra in a Python 3.11+ virtual environment. Preparation, inference and evaluation use the Docker environments described above:

   ```bash
   python -m venv dev/environments/dashboard
   source dev/environments/dashboard/bin/activate  # Windows: source dev/environments/dashboard/Scripts/activate
   python -m pip install -e ".[dashboard]"
   streamlit run src/evaluate/views/egra_dashboard2.py -- \
     --csv "input_output_data/output/02_evaluate/evaluations/$RUN_ID/orthographic/egra_eval_detailed.csv"
   ```

   Open `http://localhost:8501`. To compare completed runs in the leaderboard dashboard instead:

   ```bash
   docker compose --profile dashboard up --build leaderboard
   ```

   The leaderboard dashboard also uses port 8501; stop the first dashboard before starting it.

## Full example for your dataset

Set your dataset folder below. This example uses TextGrids under
`0_IAR/2_TextGrid/` below the raw dataset folder and the NeMo checkpoint from
step 2. Adjust the TextGrid path to match your files. Prepared files stay under
`input/02_prepared/<collection>/<dataset_name>/`.

```bash
COLLECTION="<collection>"
DATASET_NAME="<dataset_name>"
DATASET_ROOT="input_output_data/input/01_raw/$COLLECTION/$DATASET_NAME"
PREPARED_ROOT="input_output_data/input/02_prepared/$COLLECTION/$DATASET_NAME"
PASSAGES_CSV="input_output_data/input/01_raw/$COLLECTION/oral_passages.csv"

./scripts/A_prepare/run_make_ref_manifest.sh \
  --dataset_root "$DATASET_ROOT" \
  --passages_csv "$PASSAGES_CSV" \
  --output_jsonl "$PREPARED_ROOT/manifests/ref_manifest.raw.jsonl"

./scripts/A_prepare/run_segment.sh \
  --textgrid_root "$DATASET_ROOT/0_IAR/2_TextGrid" \
  --manifest_in "$PREPARED_ROOT/manifests/ref_manifest.raw.jsonl" \
  --manifest_out "$PREPARED_ROOT/manifests/ref_manifest.raw_segments.jsonl" \
  --segments_out_root "$PREPARED_ROOT/audio_segments"

./scripts/B_infer/run_nemo_inference.sh \
  --inference_profile src/inference/runtimes/nemo/profiles/swahili-exp41-ctc.yaml \
  --audio_manifest "$PREPARED_ROOT/manifests/ref_manifest.raw_segments.jsonl"

# Replace this with the run ID printed by inference.
RUN_ID="swahili-exp41-ctc_<timestamp>"

./scripts/C_evaluate/run_manifest.sh \
  --dataset_root "$DATASET_ROOT" \
  --audio_manifest "$PREPARED_ROOT/manifests/ref_manifest.raw_segments.jsonl" \
  --prediction_manifest "input_output_data/output/01_infer/transcripts/$RUN_ID/transcriptions.jsonl"

./scripts/C_evaluate/run_eval2.sh \
  --dataset_root "$DATASET_ROOT" \
  --manifest_in "input_output_data/output/02_evaluate/evaluations/$RUN_ID/manifests/ref_manifest.clean.jsonl"

streamlit run src/evaluate/views/egra_dashboard2.py -- \
  --csv "input_output_data/output/02_evaluate/evaluations/$RUN_ID/orthographic/egra_eval_detailed.csv"
```

The last command uses the Python environment set up in step 9.

---

## Working Modes

The usual workflow separates segmentation, inference, and evaluation:

- `scripts/A_prepare/run_segment.sh` creates the audio segments and their manifest.
- The selected `run_*_inference.sh` launcher transcribes those segments.
- `scripts/C_evaluate/run_manifest.sh` combines references and predictions into a cleaned manifest.
- `scripts/C_evaluate/run_eval2.sh` scores the cleaned manifest.
- `scripts/C_evaluate/run_leaderboard.sh` creates CSV leaderboards from completed evaluations.

Segment the audio once and reuse the same manifest for each model. Repeat inference, manifest building, and evaluation for each run.

---

## Contents

- [Straightforward steps](#straightforward-steps)
- [Full example for your dataset](#full-example-for-your-dataset)
- [Working Modes](#working-modes)
- [Project structure](#project-structure)
- [What the pipeline does](#what-the-pipeline-does)
- [Input data format](#input-data-format)
- [How to run (Docker)](#how-to-run-docker)
- [Outputs & how to interpret them](#outputs--how-to-interpret-them)
- [Metrics & definitions](#metrics--definitions)
- [Configuration knobs](#configuration-knobs)
- [Troubleshooting](#troubleshooting)
- [Source files](#source-files)

---

## Project structure

```text
src/
  prepare/{manifests,segmentation}/
  inference/{runtimes,evidence}/
  evaluate/{inputs,scoring,reporting,views}/
  reference/
  contracts/
scripts/
  A_prepare/*.sh                    # Reference preparation and segmentation
  B_infer/*.sh                      # Model preparation and inference
  C_evaluate/*.sh                   # Evaluation inputs, scoring and reports
  maintenance/commands/diagnostics/  # Current storage and duration-policy audits
  shared/*.sh                       # Sourced shell support
docker/                             # Model/evaluation/dashboard images
tests/
dev/                                # Ignored development-only files
  docs/, custom/, environments/, cache/, tmp/
  custom/history/                   # Retired non-workflow artifacts
input_output_data/                  # Payloads ignored; guide and scaffold .gitkeep files tracked
  input/{01_raw,02_prepared}/<collection>/<dataset>/
  output/{01_infer,02_evaluate,90_checks,98_support}/
  inference_models/<runtime>/models/
  inference_models/onnxruntime/android/ # Reproducible Android app/build assets
  inference_models/multimodal/tmp/phi4/  # Model assets/weight offload only
```

Local model files go in the corresponding `input_output_data/inference_models/<runtime>/models/` directory. Profiles are stored under `src/inference/runtimes/<runtime>/profiles/`.

---

## What the pipeline does

**Inference**

Reads the segmented audio and transcribes it with the selected model. Each run writes `transcriptions.jsonl` with `audio_filepath`, `duration`, and `pred_text`, plus `run_metadata.json` with the model and execution settings.

**Manifest build**

Loads the audio manifest, attaches predictions from `--prediction_manifest`, and writes the raw and cleaned evaluation manifests.

**Evaluation**

Compares the canonical text (CAN), human reference (REF), and model hypothesis (HYP). It produces item-level scores and overall and per-task summaries.

---

## Input data format

Group related datasets under a collection in `input_output_data/input/01_raw/`.
Prepared inputs use the same collection and dataset names under
`input_output_data/input/02_prepared/`:

```text
input_output_data/input/
├── 01_raw/
│   └── <collection>/
│       ├── oral_passages.csv
│       └── <dataset_name>/
│           ├── 0_IAR/
│           │   ├── 0_Audio/             # Learner audio files
│           │   └── 2_TextGrid/          # Human transcriptions and intervals
│           ├── Student_Full_Canonical_EGRA_*.csv
│           └── Student_MetaData_EGRA_*.csv
└── 02_prepared/
    └── <collection>/
        └── <dataset_name>/
            ├── manifests/              # Reference and segment manifests
            ├── audio_segments/         # Reusable inference inputs
            └── _derived/reference_views/ # Shared orthographic and IPA references
```

Place the passage table at
`input_output_data/input/01_raw/<collection>/oral_passages.csv`, beside the
collection's dataset folders. Keep local correction records beside it. See the [data folder guide](input_output_data/README.md)
for the existing passage files and their provenance limits.

Pass `input_output_data/input/01_raw/<collection>/<dataset_name>` as `--dataset_root`.
The corresponding `input/02_prepared/<collection>/<dataset_name>` root is also accepted
and resolves to the same raw sources. Audio and TextGrid filenames must have
matching stems. Prepared manifests, segments and reference views belong under
the prepared dataset root.

The examples use repository-relative paths. Docker mounts the repository at
`/work` and `input_output_data/` at `/io`, so `/io/input/01_raw/<collection>/<dataset_name>`
also works as the dataset root inside the containers.

## How to run (Docker)

These examples use `DATASET_ROOT` from the quickstart and the `RUN_ID` printed
by inference. Keep using the same dataset and run ID through evaluation.

### 1) Build the image

The default shared image uses CUDA 12.8. An NVIDIA driver and Docker GPU support are required for the GPU services.

```bash
docker compose build nemo-asr egra-eval
```

For a CPU-only shared image:

```bash
docker compose build --build-arg TORCH_CUDA=cpu nemo-asr egra-eval
```

Also remove or override `gpus: all` for the inference service when running on a CPU-only host.

### 2) Run inference (ASR)

Choose the launcher and profile for your model. Each profile sets the model location, language, and decoding options.

| Inference route | Launcher | Model-specific instructions |
|---|---|---|
| NeMo | `scripts/B_infer/run_nemo_inference.sh` | [NeMo](src/inference/runtimes/nemo/README.md) |
| Transformers | `scripts/B_infer/run_transformers_inference.sh` | [Transformers](src/inference/runtimes/transformers/README.md) |
| Sherpa-ONNX | `scripts/B_infer/run_sherpa_onnx_inference.sh` | [Sherpa-ONNX](src/inference/runtimes/sherpa_onnx/README.md) |
| TorchScript | `scripts/B_infer/run_torch_inference.sh` | [TorchScript](src/inference/runtimes/torch/README.md) |
| ONNX Runtime | `scripts/B_infer/run_onnxruntime_inference.sh` | [ONNX Runtime](src/inference/runtimes/onnxruntime/README.md) |
| Multimodal audio | `scripts/B_infer/run_multimodal_inference.sh` | [Gemma, Phi-4, and Qwen](src/inference/runtimes/multimodal/README.md) |
| Omnilingual ASR | `scripts/B_infer/run_omnilingual_inference.sh` | [Omnilingual](src/inference/runtimes/omnilingual/README.md) |
| OpenRouter | `scripts/B_infer/run_openrouter_inference.sh` | [Profiles](src/inference/runtimes/openrouter/profiles/) |

Some routes need a separate image or model preparation step; follow the linked instructions. OpenRouter uses the `OPENROUTER_API_KEY` environment variable.

For example, run a Transformers model on the same segments:

```bash
./scripts/B_infer/run_transformers_inference.sh \
  --inference_profile src/inference/runtimes/transformers/profiles/bookbot-orthographic-ctc.yaml \
  --audio_manifest "$PREPARED_ROOT/manifests/ref_manifest.raw_segments.jsonl" \
  --batch_size 8
```

NeMo inference uses `--inference_profile`; prepare TextGrid segments through A Prepare before inference.

### 3) Run standalone segmentation

`scripts/A_prepare/run_segment.sh` cuts audio at TextGrid intervals and writes a segment manifest. Rows without matching audio or valid intervals are skipped. The command is shown in step 4 above.

### 4) Run inference on segments

Pass the same `--audio_manifest` to each model's launcher. This keeps the input segments and their order consistent. Audio resampling and long-input handling follow the selected model's profile.

### 5) Build final segment manifest (REF/CAN/HYP source for evaluation)

Use `scripts/C_evaluate/run_manifest.sh` with the original `--audio_manifest` and the new `--prediction_manifest`, as shown in step 6. The evaluation directory is derived from the transcript run ID.

### 6) Run evaluation

The default evaluation uses the model's output type. Written-text models produce WER results. Native phoneme models need an IPA reference view and an explicit G2P choice.

For an IPA comparison, first prepare the references:

```bash
./scripts/A_prepare/run_build_reference_views.sh \
  --dataset_root "$DATASET_ROOT" \
  --manifest_in "$PREPARED_ROOT/manifests/ref_manifest.raw_segments.jsonl" \
  --g2p-tool babygruut
```

Then evaluate the run:

```bash
./scripts/C_evaluate/run_eval2.sh \
  --dataset_root "$DATASET_ROOT" \
  --manifest_in "input_output_data/output/02_evaluate/evaluations/$RUN_ID/manifests/ref_manifest.clean.jsonl" \
  --scoring_representation ipa \
  --g2p-tool babygruut
```

Use the same G2P tool for reference preparation and evaluation. Both `babygruut` and `africa_g2p` are supported. Written hypotheses are converted to IPA; native phoneme hypotheses use the matching inventory mapping. Results from different G2P systems are stored and ranked separately.

### 7) Optional: compare with NeMo offline scoring

`scripts/C_evaluate/run_nemo_offline_eval.sh` prepares normalized manifests and runs NeMo's own scoring script for REF/HYP and CAN/HYP comparisons.

```bash
./scripts/C_evaluate/run_nemo_offline_eval.sh \
  --dataset_root "$DATASET_ROOT" \
  --nemo_hyp_manifest "input_output_data/output/01_infer/transcripts/$RUN_ID/transcriptions.jsonl"
```

For this transcript path, comparison manifests and per-sample scores go under
`input_output_data/output/02_evaluate/evaluations/$RUN_ID/nemo/`. Use
`--output_dir` to select another destination explicitly.

---

## Outputs & how to interpret them

Each inference run has its own directory. The same run ID is used for its evaluation:

```text
input_output_data/output/
├── 01_infer/transcripts/<run_id>/
│   ├── transcriptions.jsonl
│   └── run_metadata.json
├── 02_evaluate/
│   ├── evaluations/<run_id>/
│   │   ├── manifests/
│   │   ├── orthographic/             # WER
│   │   ├── ipa/<g2p_system_id>/      # PER for the selected G2P system
│   │   └── nemo/                     # Optional NeMo comparison
│   └── leaderboards/
├── 90_checks/smoke_tests/           # Trial runs use the same numbered stages
└── 98_support/android_emulator/    # Android run support
```

Each evaluation directory for WER or PER contains:

- **`egra_eval_detailed.csv`** — one row per scored item, including CAN/REF/HYP, learner metadata, and alignment counts.
- **`egra_eval_summary.txt`** — overall and per-task WER or PER, mistake error rate (MER), and agreement metrics.
- **`evaluation_metadata.json`** — the scoring settings and source inputs.

Preparation stays with its source dataset under `input/02_prepared/<collection>/<dataset>/`. Output stages use `01_infer` and `02_evaluate`. Run IDs and filenames stay the same across inference and evaluation. Explicit per-run evaluation output paths remain supported.

Pass `--detailed` to evaluation to save `scatter_<task>.png` beside that
representation's detailed CSV and summary. Inference with `--smoke_test`
writes below `90_checks/smoke_tests/01_infer/transcripts/`; its evaluation
belongs below the same check's `02_evaluate/evaluations/`.

Retired non-workflow artifacts belong under `dev/custom/history/`, outside the
active input, model and output trees. This ignored history has no fresh-clone
folder marker. Normal saved run results remain in their workflow directories.
Current commands create the folders needed for the selected workflow.

Saved manifests, checkpoints and metrics retain their original recorded paths.
Current readers resolve supported historical paths through maintained aliases;
new runs use the dataset and output layout above. Completed migration journals
and retired non-workflow artifacts are retained under `dev/custom/history/`.

Generate CSV leaderboards with:

```bash
./scripts/C_evaluate/run_leaderboard.sh
```

They are saved under `input_output_data/output/02_evaluate/leaderboards/`. Only completed, compatible evaluations are included; smoke tests are excluded. WER and each G2P system's PER results have separate leaderboards.

To export an IPA leaderboard as standalone HTML, use its exact G2P system ID
from `leaderboard_metadata.json`:

```bash
G2P_SYSTEM_ID="<g2p_system_id>"
./scripts/C_evaluate/run_leaderboard_html.sh --g2p-system-id "$G2P_SYSTEM_ID"
```

In a local Python environment with the required dependencies, the equivalent is:

```bash
python -m evaluate.reporting.build_leaderboard_html --g2p-system-id "$G2P_SYSTEM_ID"
```

Both routes default to `ipa/leaderboard_<g2p_system_id>.html` beside the selected
CSV under the leaderboard directory. Use `--leaderboards-root` to select another
leaderboard directory or `--output` to choose the HTML destination.

---

## Metrics & definitions

- **CAN** is the canonical text the child was expected to read.
- **REF** is the human transcription of what the child said.
- **HYP** is the model's transcription.

Text is normalized before scoring. Alignment counts are **S** (substitutions), **D** (deletions), **I** (insertions), **C** (correct matches), and **N** (reference tokens).

**WER/PER** is calculated as `(S + D + I) / N × 100`. WER uses word tokens; PER uses phoneme tokens.

**Mistake error rate (MER)** compares the child's CAN-relative error sequence with the model's CAN-relative error sequence. It measures how well the model captures reading mistakes.

For passage and grid tasks, the evaluator also reports correlation between human and model correct-token counts, plus substitution/deletion/insertion precision, recall, and F1. Isolated tasks report accuracy for detecting whether a response contains a reading error.

### Metric ranges & units

| Metric | Range / unit | Interpretation |
|---|---|---|
| WER/PER | Percentage; can exceed 100 with many insertions | Lower is better |
| MER | Percentage; can exceed 100 | Lower is better |
| Correlation | −1 to 1 | Higher means stronger agreement |
| Precision, recall, F1 | 0–100% | Higher is better |
| Isolated-task accuracy | 0–100% | Higher is better |
| S/D/I/C/N | Integer counts | Used to calculate the aggregate scores |

Error rates with no reference tokens and correlations with zero variance are undefined and reported as `NaN`.

---

## Configuration knobs

### Inference profiles and launchers

- `--inference_profile <profile.yaml>` selects the model and decoding settings.
- `--audio_manifest <segments.jsonl>` reads the listed audio in order. Use `--root_audio_dir` instead to discover WAV files.
- `--output_root <directory>` changes the output base, which defaults to `input_output_data/output`.
- `--smoke_test` keeps output separate from benchmark results. Supply a small manifest; only the Android emulator automatically limits it to one recording.
- Batch size, device, and thread options vary by launcher. Check its `--help` output and the model-specific README.
- `ASR_MODEL_ROOT` selects the model directory for direct Python runs. Compose uses the fixed host bind mounts in `docker-compose.yml` and sets `ASR_MODEL_ROOT=/models` inside containers.

### Manifest build (`evaluate.inputs.build_manifest`)

- `--dataset_root` selects the dataset.
- `--audio_manifest` preserves the segment rows used for inference.
- `--prediction_manifest` supplies the transcripts to attach.
- Joined manifests stay beside their inference run in the numbered evaluation layout; choose the output base during inference.
- `--g2p-tool` optionally prepares an IPA reference view during manifest building.

### Evaluation (`src/evaluate/pipeline.py`)

- `--dataset_root` and `--manifest_in` are required.
- `--scoring_representation` accepts `auto`, `orthographic`, or `ipa`.
- `--g2p-tool` selects `babygruut` or `africa_g2p` for IPA evaluation.
- `--output_root` changes the evaluation run directory. WER or PER results are written into the appropriate child directory.
- `--detailed` enables additional plots.

---

## Troubleshooting

- **No GPU used:** Check the NVIDIA driver, Docker GPU access, and `gpus: all` on the selected service.
- **Model not found:** Check the profile's artifact path and the matching `input_output_data/inference_models/<runtime>/models/` folder.
- **Missing REF or skipped segments:** Check `--textgrid_root`, audio/TextGrid filename matches, and the TextGrid intervals.
- **Predictions not attached:** Check that `--prediction_manifest` points to the intended run and that its audio paths match the segment manifest.
- **IPA reference missing:** Build the reference view with `scripts/A_prepare/run_build_reference_views.sh` and use the same `--g2p-tool` for evaluation.
- **Unexpected WER/PER:** Check the model's output type. Native phoneme output cannot be scored as written text.
- **Permissions:** The repository and data directories must be writable. Model files are mounted read-only.

---

## Source files

- **`src/inference/`** — model adapters, profiles, shared audio handling, and run metadata.
- **`src/evaluate/inputs/build_manifest.py`** — builds and cleans the evaluation manifest.
- **`src/evaluate/pipeline.py`** — runs evaluation and writes the detailed CSV and summary.
- **`src/evaluate/scoring/evaluate.py` and `src/evaluate/scoring/metrics.py`** — item-level and aggregate scoring.
- **`src/reference/` and `src/evaluate/scoring/scoring_text.py`** — G2P reference preparation and orthographic/IPA comparison.
- **`src/prepare/manifests/textgrid_io.py` and `src/prepare/manifests/dataset_layout.py`** — locate and read dataset files.
- **`src/prepare/segmentation/segment_manifests.py`** — creates audio segments from TextGrid intervals and writes their manifest.
- **`src/evaluate/reporting/leaderboard.py` and `src/evaluate/views/egra_leaderboard.py`** — generate and display leaderboards.
- **`docker-compose.yml` and `scripts/`** — Docker services and command wrappers.
