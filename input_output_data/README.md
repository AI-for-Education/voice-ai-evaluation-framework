# Local inputs and results

Data and model storage for **Prepare → Infer → Evaluate**.

Replace `<collection>` and `<dataset>` with your folder names. Place original files under
`input/01_raw/<collection>/<dataset>/` and model weights under the matching runtime's
`inference_models/<runtime>/models/` folder. The preparation, inference and
evaluation commands create their generated output folders.

| Folder | Purpose |
|---|---|
| `input/01_raw/<collection>/<dataset>/` | Original recordings, TextGrids, canonical text and learner metadata. |
| `input/02_prepared/<collection>/<dataset>/` | Prepared manifests, audio segments and reference views for the same dataset. |
| `inference_models/` | Model assets under `<runtime>/models/`; reproducible Android app/build assets under `onnxruntime/android/`; Phi-4 processor/offload scratch under `multimodal/tmp/phi4/`. |
| `output/` | Model transcripts, evaluations, leaderboards and operational support. |

`output/` contains current workflow files:

- `01_infer/transcripts/` — model transcripts and run metadata, grouped by run ID.
- `02_evaluate/` — per-run evaluations, optional per-run NeMo scores and leaderboards. Detailed scatter plots stay beside each evaluation's CSV and summary.
- `90_checks/` — supported smoke-test runs.
- `98_support/` — Android run-support logs, pilot manifests and diagnostics.

Retired non-workflow exports, backup copies and one-off audit material belong
outside this tree under `dev/custom/history/`. Historical reference documents and
retired source belong under `dev/docs/archive/`; extra synthetic test or debugging
scaffolding belongs under `dev/custom/`. Normal inputs, model assets and saved run
results remain here. Current commands create the folders needed for a selected run.

Raw and prepared roots use the same collection and dataset names under their respective
stages. Output stages use `01_infer` and `02_evaluate`; shared reference views use
`input/02_prepared/<collection>/<dataset>/_derived/reference_views/`.
Keep all original same-level collection files beside its datasets; unrelated
collections belong in separate collection folders.

The active `input/01_raw/sw_tz_child_egra/oral_passages.csv` stays beside the
`heldout_combined_fixed_20260525` dataset folder. Its earlier correction record
is retained at
`dev/custom/history/input_corrections_20261023/OLD_oral_passages_problematic_rows_20260813.csv`
from the repository root.
`sw_tz_child_egra` is a local collection label, not a verified source attribution.
Current preparation commands use the active file. The CSVs' original source is
unconfirmed. The [Exp41 model repository](https://huggingface.co/AI-for-Education/sw-tz-child-egra-fastconformer-ctc-110m/tree/main)
supplies the model checkpoint; it does not supply these CSVs or the child
speech dataset. Model storage remains under `inference_models/nemo/models/`.

Tracked, empty `.gitkeep` files preserve the generic folder structure in a fresh
clone. Create your dataset folders under `input/01_raw/` and `input/02_prepared/`,
and put model packages inside the matching runtime's `models/` folder. The
markers can stay in place; normal commands create any remaining subfolders.

Git tracks this guide and the empty `.gitkeep` scaffold files. The rest of this
tree stays ignored, including recordings, manifests, model payloads and results.
Only add another folder marker when a supported command needs that location.
Keep possible future outputs, historical notes and test scaffolding out of this
tracked structure. Create an empty `.gitkeep` and add only that file explicitly:

```bash
git add -f -- "input_output_data/<new-folder>/.gitkeep"
```

Keep dataset-specific folders and run IDs local. Synthetic tests and development
exports belong under `dev/`.

For Android inference, `inference_models/onnxruntime/android/` holds the pinned
app source, APKs, Gradle cache and build identity. Run-specific material stays
under `output/98_support/android_emulator/`; transcripts use the normal
`01_infer/` or `90_checks/` paths. The Android SDK, Java and virtual phone are
externally managed. Select your own installed tools and existing virtual phone.
Audio is temporarily transferred to that external phone for inference and then removed; the phone's
persistent disk is not moved into this tree.

Use the [Android emulator launcher](../scripts/B_infer/run_onnxruntime_emulator_inference.sh)
with your own paths and phone name, or configure them once through YAML or
environment variables. See the [Android setup guide](../src/inference/runtimes/onnxruntime/README.md#android-emulator)
for the minimal command and available settings.

See the [root README](../README.md) for dataset layout and workflow commands.
