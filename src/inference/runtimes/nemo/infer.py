#!/usr/bin/env python3
"""Profile-driven NeMo ASR command-line entrypoint."""

from __future__ import annotations

import argparse
import warnings
from collections.abc import Sequence
from pathlib import Path

from contracts.output_paths import DEFAULT_OUTPUT_ROOT
from inference.profile import ProfileError, load_profile, resolve_model_path
from inference.runner import run_backend
from inference.runtimes.nemo.backend import NemoBackend


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the shared inference-launcher contract."""
    parser = argparse.ArgumentParser(description="Offline profile-driven NeMo transcription")
    parser.add_argument(
        "--inference_profile",
        dest="inference_profile",
        required=True,
        help="Tracked NeMo inference profile YAML.",
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--root_audio_dir",
        default=None,
        help="Audio root to search recursively for WAV files.",
    )
    input_group.add_argument(
        "--audio_manifest",
        default=None,
        help="Manifest containing ordered audio_filepath values.",
    )
    parser.add_argument(
        "--output_root",
        default=DEFAULT_OUTPUT_ROOT.as_posix(),
        help=(
            "Output base; results are written below "
            "01_infer/transcripts/<inference_setup_id>_<UTC timestamp> "
            "(default: input_output_data/output)."
        ),
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="NeMo transcribe batch size (default: 32).",
    )
    parser.add_argument(
        "--tmp_dir",
        default=None,
        help="Deprecated compatibility option; ignored. Audio stays in memory.",
    )
    parser.add_argument(
        "--cpu_workers",
        type=int,
        default=0,
        help="NeMo workers and CPU thread hint when CUDA is unavailable.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Deprecated compatibility option; ignored. Audio is never retained.",
    )
    parser.add_argument(
        "--smoke_test",
        action="store_true",
        help=(
            "Write below "
            "90_checks/smoke_tests/01_infer/transcripts/<inference_setup_id>_<UTC timestamp>."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> Path:
    """Run NeMo through a validated, portable inference profile."""
    args = parse_args(argv)
    if args.batch_size < 1:
        raise SystemExit("--batch_size must be at least 1")

    try:
        print(f"[INFO] Loading inference profile: {args.inference_profile}")
        profile = load_profile(
            args.inference_profile,
            expected_inference_library="nemo",
        )
        model_path = resolve_model_path(profile)
        print(f"[INFO] Loading local model: {model_path}")
        with warnings.catch_warnings(record=True) as startup_warnings:
            warnings.simplefilter("always")
            backend = NemoBackend(
                profile=profile,
                model_path=model_path,
                batch_size=args.batch_size,
                cpu_workers=args.cpu_workers,
                tmp_dir=args.tmp_dir,
                debug=args.debug,
            )
    except (ProfileError, RuntimeError, OSError) as exc:
        raise SystemExit(f"Unable to initialize NeMo inference: {exc}") from exc
    return run_backend(
        backend=backend,
        profile=profile,
        profile_path=args.inference_profile,
        model_path=str(model_path),
        root_audio_dir=args.root_audio_dir,
        audio_manifest=args.audio_manifest,
        output_root=args.output_root,
        batch_size=args.batch_size,
        smoke_test=args.smoke_test,
        startup_warnings=startup_warnings,
    )


if __name__ == "__main__":
    main()
