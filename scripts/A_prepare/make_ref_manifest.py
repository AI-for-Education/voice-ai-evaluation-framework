#!/usr/bin/env python3
"""Build a NeMo-style reference manifest (audio_filepath, duration, ref_text, can_text)."""

from __future__ import annotations

# Support direct invocation as well as an editable installation.
if __package__ in {None, ""}:
    import sys
    from pathlib import Path
    for _checkout in Path(__file__).resolve().parents:
        if (_checkout / "src").is_dir() and (_checkout / "docker-compose.yml").is_file():
            sys.path[:0] = [str(_checkout / "src"), str(_checkout)]
            break


import argparse
import logging

import pandas as pd

from contracts.output_paths import resolve_output_path
from prepare.manifests.audio_keys import add_audio_keys
from prepare.manifests.dataset_layout import DatasetLayoutError, resolve_dataset_paths
from prepare.manifests.manifest_builder import (
    build_reference_manifest_dataframe,
    write_manifest_jsonl,
)
from prepare.manifests.passage_merge import attach_passage_texts
from prepare.manifests.textgrid_io import add_refs_from_textgrid
from reference.text import adjust_letter_canonical_text

LOGGER = logging.getLogger("make_ref_manifest")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build reference manifest from dataset CSV + TextGrid.")
    p.add_argument("--dataset_root", required=True)
    p.add_argument("--output_jsonl", required=True)
    p.add_argument("--passages_csv", required=True)
    p.add_argument("--dataset_annotator", default=None)
    p.add_argument("--tier_name", default="child")
    p.add_argument("--path_prefix", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    try:
        layout = resolve_dataset_paths(args.dataset_root, annotator=args.dataset_annotator)
    except DatasetLayoutError as exc:
        raise SystemExit(str(exc)) from exc

    passages_path = resolve_output_path(args.passages_csv)
    if not passages_path.exists():
        raise SystemExit(f"--passages_csv file not found: {passages_path}")

    df = pd.read_csv(layout.canonical_csv)
    df = adjust_letter_canonical_text(df, LOGGER)
    df = add_audio_keys(df, audio_col="audio_file")
    df = add_refs_from_textgrid(
        df,
        base_dir=str(layout.textgrid_root),
        textgrid_col="textgrid",
        tier_name=args.tier_name,
        logger=LOGGER,
    )
    df = attach_passage_texts(df, str(passages_path), logger=LOGGER)

    manifest_df = build_reference_manifest_dataframe(
        df,
        dataset_root=layout.root,
        audio_root=layout.audio_root,
        path_prefix=args.path_prefix,
        logger=LOGGER,
    )
    write_manifest_jsonl(manifest_df, args.output_jsonl)
    LOGGER.info("Done. Wrote manifest: %s (rows=%d)", args.output_jsonl, len(manifest_df))


if __name__ == "__main__":
    main()

