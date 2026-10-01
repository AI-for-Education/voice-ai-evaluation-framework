## Overview

The purpose of this project is to evaluate ASR models on early grade reading assessments (EGRA) for Kiswahili child speech. It supports local models and API-hosted models.

**Input (you need to provide)**

- An ASR model and its inference profile. A first NeMo model is [provided here](https://drive.google.com/file/d/1NQTC8532QluX7KXQNGcebKj9FseUzrO-).
- A dataset of Kiswahili child speech comprising:
  - audio files,
  - canonical text, i.e. what the child should have uttered, and
  - reference text, i.e. what the child actually uttered.

**Output**

Evaluation produces an `egra_eval_summary.txt` report and an `egra_eval_detailed.csv` file. Written-text outputs are evaluated using word error rate (WER). IPA phoneme outputs are evaluated using phoneme error rate (PER).

## Straightforward steps

Run the commands from the repository root in Bash (Git Bash on Windows). Replace `<dataset_name>` with your dataset folder name.

1. **Build the Docker image**

   The NeMo example below uses the shared inference and evaluation image:

   ```bash
   docker compose build nemo-asr egra-eval
   ```

   The default setup uses an NVIDIA GPU. See [How to run (Docker)](#how-to-run-docker) for CPU setup and other inference routes.

2. **Prepare the dataset and model**

   - Copy the dataset under `input_output_data/input/<dataset_name>/`. It should contain `0_Audio/`, `2_TextGrid/`, and the `Student_*` CSV files described below.
   - Place the passages CSV at `input_output_data/input/oral_passages.csv`.
   - For this example, place `model_exp41_avg.nemo` in `inference/nemo/models/` and use `inference/nemo/profiles/swahili-exp41-ctc.yaml`.
   - For another model, use its matching profile and model directory under `inference/`.

3. **Build the base manifest**

   ```bash
   ./run_make_ref_manifest.sh \
     --dataset_root input_output_data/input/<dataset_name> \
     --passages_csv input_output_data/input/oral_passages.csv \
     --output_jsonl input_output_data/output/experiments/<dataset_name>/manifests/ref_manifest.raw.jsonl
   ```

4. **Segment the manifest and generate audio segments**

   ```bash
   ./run_segment.sh \
     --textgrid_root input_output_data/input/<dataset_name>/0_IAR/2_TextGrid \
     --manifest_in input_output_data/output/experiments/<dataset_name>/manifests/ref_manifest.raw.jsonl \
     --manifest_out input_output_data/output/experiments/<dataset_name>/manifests/ref_manifest.raw_segments.jsonl \
     --segments_out_root input_output_data/output/experiments/<dataset_name>/audio_segments
   ```

   Adjust `--textgrid_root` if your TextGrid folder is directly under the dataset root.

5. **Run ASR inference on the segments**

   ```bash
   ./run_nemo_inference.sh \
     --inference_profile inference/nemo/profiles/swahili-exp41-ctc.yaml \
     --audio_manifest input_output_data/output/experiments/<dataset_name>/manifests/ref_manifest.raw_segments.jsonl
   ```

   The command prints a run ID and writes `transcriptions.jsonl` and `run_metadata.json` under `input_output_data/output/transcripts/<run_id>/`.

6. **Attach the predictions and clean the manifest**

   Set `RUN_ID` to the value printed by inference:

   ```bash
   RUN_ID="<inference_setup_id>_<timestamp>"

   ./run_manifest.sh \
     --dataset_root input_output_data/input/<dataset_name> \
     --audio_manifest input_output_data/output/experiments/<dataset_name>/manifests/ref_manifest.raw_segments.jsonl \
     --prediction_manifest input_output_data/output/transcripts/$RUN_ID/transcriptions.jsonl
   ```

   This writes `ref_manifest.raw.jsonl` and `ref_manifest.clean.jsonl` under `input_output_data/output/evaluations/$RUN_ID/manifests/`. The supplied predictions replace any predictions already present in the base manifest.

7. **Run evaluation**

   ```bash
   ./run_eval2.sh \
     --dataset_root input_output_data/input/<dataset_name> \
     --manifest_in input_output_data/output/evaluations/$RUN_ID/manifests/ref_manifest.clean.jsonl
   ```

   This example produces orthographic WER results. For native phoneme models or an IPA comparison, use the [IPA evaluation commands](#6-run-evaluation) below.

8. **Inspect the outputs**

   Results for this run are under `input_output_data/output/evaluations/$RUN_ID/orthographic/`:

   - `egra_eval_detailed.csv` contains item-level scores.
   - `egra_eval_summary.txt` contains overall and per-task metrics.
   - `evaluation_metadata.json` records the inputs and scoring settings.

9. **Explore results interactively**

   To inspect the detailed CSV, install the dashboard dependencies in a Python virtual environment:

   ```bash
   python3 -m venv .venv_streamlit
   source .venv_streamlit/bin/activate  # Git Bash on Windows: .venv_streamlit/Scripts/activate
   python -m pip install streamlit pandas numpy matplotlib
   streamlit run egra_dashboard2.py -- \
     --csv input_output_data/output/evaluations/$RUN_ID/orthographic/egra_eval_detailed.csv
   ```

   Open `http://localhost:8501`. To compare completed runs in the leaderboard dashboard instead:

   ```bash
   docker compose --profile dashboard up --build leaderboard
   ```

   The leaderboard dashboard also uses port 8501; stop the first dashboard before starting it.

## Full example for held-out data

This example assumes the dataset is in `input_output_data/input/heldout/`, with TextGrids under `0_IAR/2_TextGrid/`, and the model is at `inference/nemo/models/model_exp41_avg.nemo`.

```bash
./run_make_ref_manifest.sh \
  --dataset_root input_output_data/input/heldout \
  --passages_csv input_output_data/input/oral_passages.csv \
  --output_jsonl input_output_data/output/experiments/heldout/manifests/ref_manifest.raw.jsonl

./run_segment.sh \
  --textgrid_root input_output_data/input/heldout/0_IAR/2_TextGrid \
  --manifest_in input_output_data/output/experiments/heldout/manifests/ref_manifest.raw.jsonl \
  --manifest_out input_output_data/output/experiments/heldout/manifests/ref_manifest.raw_segments.jsonl \
  --segments_out_root input_output_data/output/experiments/heldout/audio_segments

./run_nemo_inference.sh \
  --inference_profile inference/nemo/profiles/swahili-exp41-ctc.yaml \
  --audio_manifest input_output_data/output/experiments/heldout/manifests/ref_manifest.raw_segments.jsonl

# Replace this with the run ID printed by inference.
RUN_ID="swahili-exp41-ctc_<timestamp>"

./run_manifest.sh \
  --dataset_root input_output_data/input/heldout \
  --audio_manifest input_output_data/output/experiments/heldout/manifests/ref_manifest.raw_segments.jsonl \
  --prediction_manifest input_output_data/output/transcripts/$RUN_ID/transcriptions.jsonl

./run_eval2.sh \
  --dataset_root input_output_data/input/heldout \
  --manifest_in input_output_data/output/evaluations/$RUN_ID/manifests/ref_manifest.clean.jsonl

streamlit run egra_dashboard2.py -- \
  --csv input_output_data/output/evaluations/$RUN_ID/orthographic/egra_eval_detailed.csv
```

The last command uses the Python environment set up in step 9.

---

## Working Modes

The usual workflow separates segmentation, inference, and evaluation:

- `run_segment.sh` creates the audio segments and their manifest.
- The selected `run_*_inference.sh` launcher transcribes those segments.
- `run_manifest.sh` combines references and predictions into a cleaned manifest.
- `run_eval2.sh` scores the cleaned manifest.
- `run_leaderboard.sh` creates CSV leaderboards from completed evaluations.

Segment the audio once and reuse the same manifest for each model. Repeat inference, manifest building, and evaluation for each run.

---

## Contents

- [Straightforward steps](#straightforward-steps)
- [Full example for held-out data](#full-example-for-held-out-data)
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
.
├── docker/                       # Inference and evaluation images
├── docker-compose.yml            # Inference, evaluation, and dashboard services
├── inference/
│   ├── nemo/                     # NeMo models
│   ├── transformers/             # CTC and speech-seq2seq models
│   ├── sherpa_onnx/              # ONNX streaming transducers
│   ├── torch/                    # TorchScript streaming transducers
│   ├── onnxruntime/              # Desktop ONNX and Android frontend proxy
│   ├── multimodal/               # Gemma, Phi-4, and Qwen audio models
│   ├── omnilingual/              # Omnilingual ASR
│   ├── openrouter/               # API-hosted models
│   ├── profile.py                # Read and validate inference profiles
│   └── runner.py                 # Run inference and write outputs
├── egra_eval2/                    # Manifests, scoring, references, and leaderboards
├── manifest_pipeline.py          # Build and clean evaluation manifests
├── eval_pipeline2.py             # Evaluate a cleaned manifest
├── egra_dashboard2.py            # Inspect detailed evaluation results
├── egra_leaderboard.py           # Compare completed runs
├── infer.py                      # Legacy NeMo command
├── run_*.sh                      # Docker launchers
├── tools/                        # Reference preparation, exports, and migrations
├── tests/
└── input_output_data/
    ├── input/                    # Local datasets
    └── output/                   # Transcripts, evaluations, and leaderboards
```

Local model files go in the corresponding `inference/<runtime>/models/` directory. Profiles are stored beside them in `profiles/`.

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

Place each dataset in its own folder under `input_output_data/input/`. A typical layout is:

```text
input_output_data/input/<dataset_name>/
├── 0_IAR/
│   ├── 0_Audio/                         # Learner audio files
│   └── 2_TextGrid/                      # Human transcriptions and intervals
├── Student_Full_Canonical_EGRA_*.csv
└── Student_MetaData_EGRA_*.csv
```

Place the shared passages file at `input_output_data/input/oral_passages.csv`.

The scripts search for the audio, TextGrid, and CSV files inside the dataset folder, including nested layouts. Audio and TextGrid filenames must have matching stems.

The examples use repository-relative paths. Docker mounts the repository at `/work` and `input_output_data/` at `/io`, so `/io/input/<dataset_name>` also works inside the containers.

## How to run (Docker)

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
| NeMo | `run_nemo_inference.sh` | [NeMo](inference/nemo/README.md) |
| Transformers | `run_transformers_inference.sh` | [Transformers](inference/transformers/README.md) |
| Sherpa-ONNX | `run_sherpa_onnx_inference.sh` | [Sherpa-ONNX](inference/sherpa_onnx/README.md) |
| TorchScript | `run_torch_inference.sh` | [TorchScript](inference/torch/README.md) |
| ONNX Runtime | `run_onnxruntime_inference.sh` | [ONNX Runtime](inference/onnxruntime/README.md) |
| Multimodal audio | `run_multimodal_inference.sh` | [Gemma, Phi-4, and Qwen](inference/multimodal/README.md) |
| Omnilingual ASR | `run_omnilingual_inference.sh` | [Omnilingual](inference/omnilingual/README.md) |
| OpenRouter | `run_openrouter_inference.sh` | [Profiles](inference/openrouter/profiles/) |

Some routes need a separate image or model preparation step; follow the linked instructions. OpenRouter uses the `OPENROUTER_API_KEY` environment variable.

For example, run a Transformers model on the same segments:

```bash
./run_transformers_inference.sh \
  --inference_profile inference/transformers/profiles/bookbot-orthographic-ctc.yaml \
  --audio_manifest input_output_data/output/experiments/<dataset_name>/manifests/ref_manifest.raw_segments.jsonl \
  --batch_size 8
```

Root `infer.py` remains available for legacy NeMo commands that use `--model`.

### 3) Run standalone segmentation

`run_segment.sh` cuts audio at TextGrid intervals and writes a segment manifest. Rows without matching audio or valid intervals are skipped. The command is shown in step 4 above.

### 4) Run inference on segments

Pass the same `--audio_manifest` to each model's launcher. This keeps the input segments and their order consistent. Audio resampling and long-input handling follow the selected model's profile.

### 5) Build final segment manifest (REF/CAN/HYP source for evaluation)

Use `run_manifest.sh` with the original `--audio_manifest` and the new `--prediction_manifest`, as shown in step 6. The evaluation directory is derived from the transcript run ID.

### 6) Run evaluation

The default evaluation uses the model's output type. Written-text models produce WER results. Native phoneme models need an IPA reference view and an explicit G2P choice.

For an IPA comparison, first prepare the references:

```bash
./run_build_reference_views.sh \
  --dataset_root input_output_data/input/<dataset_name> \
  --manifest_in input_output_data/output/experiments/<dataset_name>/manifests/ref_manifest.raw_segments.jsonl \
  --g2p-tool babygruut
```

Then evaluate the run:

```bash
./run_eval2.sh \
  --dataset_root input_output_data/input/<dataset_name> \
  --manifest_in input_output_data/output/evaluations/$RUN_ID/manifests/ref_manifest.clean.jsonl \
  --scoring_representation ipa \
  --g2p-tool babygruut
```

Use the same G2P tool for reference preparation and evaluation. Both `babygruut` and `africa_g2p` are supported. Written hypotheses are converted to IPA; native phoneme hypotheses use the matching inventory mapping. Results from different G2P systems are stored and ranked separately.

### 7) Optional: compare with NeMo offline scoring

`run_nemo_offline_eval.sh` prepares normalized manifests and runs NeMo's own scoring script for REF/HYP and CAN/HYP comparisons.

```bash
./run_nemo_offline_eval.sh \
  --dataset_root input_output_data/input/<dataset_name> \
  --output_dir input_output_data/output/nemo_comparison \
  --nemo_hyp_manifest input_output_data/output/transcripts/$RUN_ID/transcriptions.jsonl
```

---

## Outputs & how to interpret them

Each inference run has its own directory. The same run ID is used for its evaluation:

```text
input_output_data/output/
├── transcripts/<run_id>/
│   ├── transcriptions.jsonl
│   └── run_metadata.json
├── evaluations/<run_id>/
│   ├── manifests/
│   ├── orthographic/             # WER
│   └── ipa/<g2p_system_id>/      # PER for the selected G2P system
└── leaderboards/
```

Each evaluation directory for WER or PER contains:

- **`egra_eval_detailed.csv`** — one row per scored item, including CAN/REF/HYP, learner metadata, and alignment counts.
- **`egra_eval_summary.txt`** — overall and per-task WER or PER, mistake error rate (MER), and agreement metrics.
- **`evaluation_metadata.json`** — the scoring settings and source inputs.

Pass `--detailed` to evaluation to also save the supported scatter plots. Inference with `--smoke_test` writes to a separate `smoke_tests/` directory.

Generate CSV leaderboards with:

```bash
./run_leaderboard.sh
```

They are saved under `input_output_data/output/leaderboards/`. Only completed, compatible evaluations are included; smoke tests are excluded. WER and each G2P system's PER results have separate leaderboards.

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
- `--smoke_test` keeps a trial run separate from benchmark results.
- Batch size, device, and thread options vary by launcher. Check its `--help` output and the model-specific README.
- `ASR_MODEL_ROOT` overrides the local model directory. Docker services mount it read-only at `/models`.

### Manifest build (`manifest_pipeline.py`)

- `--dataset_root` selects the dataset.
- `--audio_manifest` preserves the segment rows used for inference.
- `--prediction_manifest` supplies the transcripts to attach.
- `--output_root` overrides the evaluation directory normally derived from the transcript path.
- `--g2p-tool` optionally prepares an IPA reference view during manifest building.

### Evaluation (`eval_pipeline2.py`)

- `--dataset_root` and `--manifest_in` are required.
- `--scoring_representation` accepts `auto`, `orthographic`, or `ipa`.
- `--g2p-tool` selects `babygruut` or `africa_g2p` for IPA evaluation.
- `--output_root` changes the evaluation run directory. WER or PER results are written into the appropriate child directory.
- `--detailed` enables additional plots.

---

## Troubleshooting

- **No GPU used:** Check the NVIDIA driver, Docker GPU access, and `gpus: all` on the selected service.
- **Model not found:** Check the profile's artifact path and the matching `inference/<runtime>/models/` folder.
- **Missing REF or skipped segments:** Check `--textgrid_root`, audio/TextGrid filename matches, and the TextGrid intervals.
- **Predictions not attached:** Check that `--prediction_manifest` points to the intended run and that its audio paths match the segment manifest.
- **IPA reference missing:** Build the reference view with `run_build_reference_views.sh` and use the same `--g2p-tool` for evaluation.
- **Unexpected WER/PER:** Check the model's output type. Native phoneme output cannot be scored as written text.
- **Permissions:** The repository and data directories must be writable. Model files are mounted read-only.

---

## Source files

- **`inference/`** — model adapters, profiles, shared audio handling, and run metadata.
- **`manifest_pipeline.py`** — builds and cleans the evaluation manifest.
- **`eval_pipeline2.py`** — runs evaluation and writes the detailed CSV and summary.
- **`egra_eval2/evaluate.py` and `egra_eval2/metrics.py`** — item-level and aggregate scoring.
- **`egra_eval2/reference/` and `egra_eval2/scoring_text.py`** — G2P reference preparation and orthographic/IPA comparison.
- **`egra_eval2/textgrid_io.py` and `egra_eval2/dataset_layout.py`** — locate and read dataset files.
- **`segment_manifests.py` and `egra_eval2/segmenter.py`** — create audio segments from TextGrid intervals.
- **`egra_eval2/leaderboard.py` and `egra_leaderboard.py`** — generate and display leaderboards.
- **`docker-compose.yml` and `run_*.sh`** — Docker services and command wrappers.

See [Vocabulary](docs/vocabulary.md) for the terms used in this repository.
