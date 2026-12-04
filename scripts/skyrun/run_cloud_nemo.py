#!/usr/bin/env python3
"""Run a GPU ASR evaluation using the framework's existing entry points.

Workflow
    1. Infer predictions from the ordered audio manifest and local NeMo model.
    2. Join predictions with references to prepare the evaluation manifest.
    3. Score that manifest and write orthographic reports.

Files beneath --output-root
    01_infer/transcripts/<inference-run>/transcriptions.jsonl
        Model predictions and inference metadata.
    02_evaluate/evaluations/<inference-run>/manifests/
        Reference/prediction joins and the cleaned scoring manifest.
    02_evaluate/evaluations/<inference-run>/orthographic/
        Detailed scores, summaries, plots, and evaluation metadata.

Inference writes the predictions. The preparation stage joins them with the
references; the scoring stage reads the resulting cleaned manifest.
The caller supplies mounted input/model locations and handles cloud transfers.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset-root", required=True, type=Path,
        help="Raw dataset directory containing canonical text and learner metadata.",
    )
    parser.add_argument(
        "--audio-manifest", required=True, type=Path,
        help="Ordered audio/reference JSONL used by inference and evaluation.",
    )
    parser.add_argument(
        "--output-root", required=True, type=Path,
        help="Writable root for numbered inference and evaluation output folders.",
    )
    parser.add_argument(
        "--inference-profile", required=True, type=Path,
        help="NeMo profile selecting the local model and decoding settings.",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if not args.dataset_root.is_dir() or not args.audio_manifest.is_file():
        parser.error("Dataset directory and audio manifest must exist")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    # Check GPU availability before loading the model or starting inference.
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("This GPU task requires CUDA; no CPU fallback is allowed")

    # Stage 1: audio -> predictions.
    # The native runner writes predictions and returns their exact manifest path.
    from inference.runtimes.nemo.infer import main as run_inference
    print("[Stage 1/3] Running NeMo inference", flush=True)
    prediction_manifest = Path(run_inference([
        "--inference_profile", str(args.inference_profile),
        "--audio_manifest", str(args.audio_manifest),
        "--output_root", str(args.output_root),
        "--batch_size", str(args.batch_size),
    ]))
    print(f"Predictions: {prediction_manifest}", flush=True)

    # Stage 2: reference manifest + predictions -> cleaned evaluation manifest.
    # Preserve the inference run name so reports can be traced to their source.
    evaluation_root = (
        args.output_root / "02_evaluate" / "evaluations"
        / prediction_manifest.parent.name
    )
    scoring_manifest = evaluation_root / "manifests" / "ref_manifest.clean.jsonl"
    print("[Stage 2/3] Joining references and predictions", flush=True)
    subprocess.run([
        sys.executable, "-m", "evaluate.inputs.build_manifest",
        "--dataset_root", str(args.dataset_root),
        "--audio_manifest", str(args.audio_manifest),
        "--prediction_manifest", str(prediction_manifest),
        "--match_on", "path",
    ], check=True)
    print(f"Scoring manifest: {scoring_manifest}", flush=True)

    # Stage 3: cleaned evaluation manifest -> orthographic scores and reports.
    # check=True stops the workflow if either preparation or scoring fails.
    print("[Stage 3/3] Computing evaluation scores and reports", flush=True)
    subprocess.run([
        sys.executable, "-m", "evaluate.pipeline",
        "--dataset_root", str(args.dataset_root),
        "--manifest_in", str(scoring_manifest),
        "--output_root", str(evaluation_root),
        "--scoring_representation", "orthographic",
        "--detailed",
    ], check=True)
    print(f"Evaluation reports: {evaluation_root / 'orthographic'}", flush=True)
    print(f"Completed inference and evaluation under {args.output_root}", flush=True)


if __name__ == "__main__":
    main()
