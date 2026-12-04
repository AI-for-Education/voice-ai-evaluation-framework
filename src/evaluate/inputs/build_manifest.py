"""Build run-specific evaluation inputs from reusable CAN/REF manifests."""

from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

from contracts.output_paths import (
    evaluation_run_from_transcript,
    output_directory,
    resolve_output_path,
)
from contracts.reference_integrity import ReferenceIntegrityError
from evaluate.inputs.linking import attach_hypotheses
from evaluate.inputs.prediction_manifest import load_prediction_manifests
from prepare.manifests.audio_keys import add_audio_keys
from prepare.manifests.dataset_layout import DatasetLayoutError, resolve_dataset_paths
from prepare.manifests.manifest_builder import write_manifest_jsonl
from prepare.manifests.manifest_cleaner import clean_manifest_jsonl
from prepare.manifests.pipeline import (
    _validate_reference_dataframe,
    build_reference_dataframe,
    load_base_manifest_dataframe,
    load_reference_dataframe,
)
from reference.g2p import SUPPORTED_G2P_TOOLS
from reference.views import ReferenceViewError, prepare_ipa_reference_view


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("egra_eval_manifest")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(
                "[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        logger.addHandler(handler)
    return logger



def _default_evaluation_root(prediction_manifests: list[str] | None) -> Path:
    """Reuse the model/timestamp directory created by standard inference output."""
    runs = [evaluation_run_from_transcript(path) for path in prediction_manifests or []]
    if len({run.resolve() if run is not None else None for run in runs}) > 1:
        raise SystemExit("Prediction manifests must belong to one inference run; evaluate different runs separately.")
    if runs and runs[0] is not None:
        return runs[0]

    timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    return output_directory("evaluations") / f"evaluation_{timestamp}"



def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build and clean EGRA manifest.")
    p.add_argument("--dataset_root", required=True)
    p.add_argument("--egra_csv", default=None)
    p.add_argument("--passages_csv", default=None)
    p.add_argument(
        "--audio_manifest",
        dest="audio_manifest",
        default=None,
        help=(
            "Audio manifest whose rows define the evaluation inputs; normally the "
            "same segmented manifest supplied to inference."
        ),
    )
    p.add_argument(
        "--prediction_manifest",
        dest="prediction_manifests",
        action="append",
        default=None,
        help="Prediction transcriptions.jsonl to attach; repeat for multiple manifests.",
    )
    p.add_argument(
        "--g2p_tool",
        "--g2p-tool",
        choices=SUPPORTED_G2P_TOOLS,
        default=None,
        help=(
            "Build this exact G2P tool's IPA reference view. Any later IPA "
            "evaluation must name the same tool explicitly."
        ),
    )
    p.add_argument("--manifest_audio_key", default="audio_filepath")
    p.add_argument("--manifest_hyp_key", default="pred_text")
    p.add_argument("--manifest_can_key", default=None)
    p.add_argument("--match_on", choices=["stem", "name", "path"], default="stem")
    p.add_argument(
        "--manifest_clean_drop_empty",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop rows where cleaned ref_text becomes empty (default: true). Use --no-manifest_clean_drop_empty to keep them.",
    )
    p.add_argument("--manifest_path_prefix", default=None)
    return p.parse_args()



def _safe_hyp_text(value: object) -> str:
    """Normalize missing values without rewriting literal model output such as 'nan'."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:  # noqa: BLE001, S110 - Preserve the existing missing-value fallback.
        pass
    return str(value)



def _attach_authoritative_hypotheses(
    raw_df: pd.DataFrame,
    asr_df: pd.DataFrame,
    *,
    match_on: str,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Attach a supplied ASR run without retaining hypotheses from the base."""
    base_df = raw_df.rename(columns={"audio_filepath": "audio_file"}).copy()
    base_df = add_audio_keys(base_df, audio_col="audio_file")
    # attach_hypotheses fills blank values by design. Blank the base explicitly so
    # the newly supplied ASR manifest is authoritative, including missing rows.
    base_df["hyp_text"] = ""
    merged = attach_hypotheses(base_df, asr_df, match_on=match_on, logger=logger)
    updated = raw_df.copy()
    updated["pred_text"] = merged.get("hyp_text", "").apply(_safe_hyp_text)
    return updated



def main() -> None:
    logger = setup_logger()
    args = parse_args()
    if args.audio_manifest:
        args.audio_manifest = str(resolve_output_path(args.audio_manifest))
    if args.prediction_manifests:
        args.prediction_manifests = [
            str(resolve_output_path(path)) for path in args.prediction_manifests
        ]

    run_root = _default_evaluation_root(args.prediction_manifests)

    try:
        layout = resolve_dataset_paths(args.dataset_root)
    except DatasetLayoutError as exc:
        raise SystemExit(str(exc)) from exc

    try:
        prepare_ipa_reference_view(
            dataset_root=layout.root,
            audio_manifest=args.audio_manifest,
            prediction_manifests=args.prediction_manifests,
            logger=logger,
            g2p_tool=args.g2p_tool,
        )
    except ReferenceViewError as exc:
        raise SystemExit(str(exc)) from exc

    args.egra_csv = args.egra_csv or str(layout.canonical_csv)
    manifests_dir = run_root / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    raw_manifest_path = manifests_dir / "ref_manifest.raw.jsonl"
    clean_manifest_path = manifests_dir / "ref_manifest.clean.jsonl"

    if args.audio_manifest:
        logger.info("Stage A: loading audio manifest (preserve granularity) -> %s", args.audio_manifest)
        raw_df = load_base_manifest_dataframe(args.audio_manifest, logger)

        if args.prediction_manifests:
            logger.info("Loading %d prediction manifest(s) to attach pred_text...", len(args.prediction_manifests))
            asr_df = load_prediction_manifests(
                args.prediction_manifests,
                audio_key=args.manifest_audio_key,
                hyp_key=args.manifest_hyp_key,
                can_key=args.manifest_can_key,
                logger=logger,
            )
            raw_df = _attach_authoritative_hypotheses(
                raw_df,
                asr_df,
                match_on=args.match_on,
                logger=logger,
            )
        else:
            logger.info("No --prediction_manifest supplied; keeping pred_text from audio manifest.")
    else:
        if not args.passages_csv:
            raise SystemExit("--passages_csv is required when --audio_manifest is not provided.")
        passages_path = resolve_output_path(args.passages_csv)
        if not passages_path.exists():
            raise SystemExit(f"--passages_csv file not found: {passages_path}")

        df_egra = load_reference_dataframe(args.egra_csv, logger)

        if args.prediction_manifests:
            logger.info("Loading %d prediction manifest(s)...", len(args.prediction_manifests))
            asr_df = load_prediction_manifests(
                args.prediction_manifests,
                audio_key=args.manifest_audio_key,
                hyp_key=args.manifest_hyp_key,
                can_key=args.manifest_can_key,
                logger=logger,
            )
            df_egra = attach_hypotheses(df_egra, asr_df, match_on=args.match_on, logger=logger)
        else:
            logger.info("No --prediction_manifest supplied; pred_text will be empty in output manifest.")
            df_egra["hyp_text"] = ""

        logger.info("Stage A: building reference manifest -> %s", raw_manifest_path)
        raw_df = build_reference_dataframe(
            df_egra,
            layout=layout,
            passages_csv=args.passages_csv,
            path_prefix=args.manifest_path_prefix,
            logger=logger,
        )
    try:
        _validate_reference_dataframe(raw_df, source=str(raw_manifest_path))
    except ReferenceIntegrityError as exc:
        raise SystemExit(str(exc)) from exc
    write_manifest_jsonl(raw_df, raw_manifest_path)

    logger.info(
        "Stage B: cleaning manifest (train_aggressive, drop_empty=%s) -> %s",
        args.manifest_clean_drop_empty,
        clean_manifest_path,
    )
    stats = clean_manifest_jsonl(
        input_path=raw_manifest_path,
        output_path=clean_manifest_path,
        drop_empty_text=args.manifest_clean_drop_empty,
        text_input_key="ref_text",
        text_output_key="ref_text",
    )
    logger.info(
        "Manifest cleaning stats: total=%d, bad_json=%d, written=%d, dropped_empty=%d",
        stats["total_lines"],
        stats["bad_json_skipped"],
        stats["written_lines"],
        stats["dropped_empty_text"],
    )

    print("Raw manifest:", raw_manifest_path)
    print("Clean manifest:", clean_manifest_path)



if __name__ == "__main__":
    main()
