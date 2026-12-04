"""Reusable base-manifest loading and CAN/REF construction."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
import soundfile as sf

from contracts.output_paths import resolve_output_path
from contracts.reference_integrity import validate_reference_rows
from prepare.manifests.audio_keys import add_audio_keys
from prepare.manifests.manifest_builder import build_reference_manifest_dataframe
from prepare.manifests.passage_merge import attach_passage_texts
from prepare.manifests.textgrid_io import add_refs_from_textgrid
from reference.text import adjust_letter_canonical_text


def _load_json_objects(path: Path) -> list[dict]:
    text = resolve_output_path(path).read_text(encoding="utf-8")
    objects: list[dict] = []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            objects = [parsed]
        elif isinstance(parsed, list):
            objects = [obj for obj in parsed if isinstance(obj, dict)]
        return objects
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    idx = 0
    n = len(text)
    while idx < n:
        while idx < n and text[idx].isspace():
            idx += 1
        if idx >= n:
            break
        try:
            obj, next_idx = decoder.raw_decode(text, idx)
        except json.JSONDecodeError:
            idx += 1
            continue
        if isinstance(obj, dict):
            objects.append(obj)
        idx = next_idx
    return objects



def _safe_text(value: object) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:  # noqa: BLE001, S110 - Preserve the existing missing-value fallback.
        pass
    s = str(value)
    return "" if s.lower() == "nan" else s



def _validate_reference_dataframe(df: pd.DataFrame, *, source: str) -> None:
    validate_reference_rows(
        df.to_dict(orient="records"),
        text_fields=("ref_text", "can_text"),
        audio_field="audio_filepath",
        source=source,
    )



def _compute_duration_if_missing(audio_path: str, duration_value: object) -> float:
    try:
        if duration_value is not None and not pd.isna(duration_value):
            return float(duration_value)
    except Exception:  # noqa: BLE001, S110 - Preserve the existing missing-value fallback.
        pass
    try:
        with sf.SoundFile(str(resolve_output_path(audio_path))) as f:
            return float(len(f) / f.samplerate)
    except Exception:  # noqa: BLE001 - Unreadable headers retain the zero-duration fallback.
        return 0.0



def load_base_manifest_dataframe(path: str, logger: logging.Logger) -> pd.DataFrame:
    in_path = resolve_output_path(path)
    if not in_path.exists():
        raise SystemExit(f"--audio_manifest file not found: {in_path}")
    objs = _load_json_objects(in_path)
    rows = []
    for obj in objs:
        audio = _safe_text(obj.get("audio_filepath", ""))
        if not audio:
            continue
        rows.append(
            {
                "audio_filepath": audio,
                "duration": _compute_duration_if_missing(audio, obj.get("duration")),
                "pred_text": _safe_text(obj.get("pred_text", "")),
                "ref_text": _safe_text(obj.get("ref_text", "")),
                "can_text": _safe_text(obj.get("can_text", "")),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        logger.info("Loaded base manifest rows: %d from %s", len(out), in_path)
        return out

    before = len(out)
    out = out.drop_duplicates(subset=["audio_filepath"], keep="first")
    removed = before - len(out)
    if removed:
        logger.warning(
            "Dropped %d duplicate row(s) by audio_filepath from base manifest: %s",
            removed,
            in_path,
        )
    logger.info("Loaded base manifest rows: %d from %s", len(out), in_path)
    return out



def load_reference_dataframe(egra_csv: str, logger: logging.Logger) -> pd.DataFrame:
    """Load canonical dataset rows before evaluation-specific HYP attachment."""
    df = pd.read_csv(resolve_output_path(egra_csv))
    logger.info("Loaded EGRA rows: %d", len(df))
    df = adjust_letter_canonical_text(df, logger)
    return add_audio_keys(df, audio_col="audio_file")


def build_reference_dataframe(
    df: pd.DataFrame,
    *,
    layout,
    passages_csv: str,
    path_prefix: str | None,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Attach annotation references and construct the reusable manifest columns."""
    df = add_refs_from_textgrid(
        df,
        base_dir=str(layout.textgrid_root),
        textgrid_col="textgrid",
        tier_name="child",
        logger=logger,
    )
    df = attach_passage_texts(df, passages_csv, logger=logger)
    return build_reference_manifest_dataframe(
        df,
        dataset_root=layout.root,
        audio_root=layout.audio_root,
        path_prefix=path_prefix,
        logger=logger,
    )
