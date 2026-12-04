#!/usr/bin/env python3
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
import json
from pathlib import Path

import pandas as pd

from contracts.output_paths import canonical_output_path, resolve_output_path
from evaluate.inputs.prediction_manifest import load_prediction_manifests
from prepare.manifests.audio_keys import add_audio_keys
from prepare.manifests.dataset_layout import DatasetLayoutError, resolve_dataset_paths
from prepare.manifests.passage_merge import attach_passage_texts
from prepare.manifests.textgrid_io import add_refs_from_textgrid
from reference.text import text_normalize


def _abs_audio_path(audio_root: Path, learner_id: str, audio_file: str) -> str:
    return str((audio_root / learner_id / Path(audio_file).name).as_posix())


def _audio_lookup_key(path: str | Path) -> Path:
    """Match physical audio locations while retaining the recorded row IDs."""
    return canonical_output_path(resolve_output_path(path)).resolve()


def _write_jsonl(rows, out_path: str):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fo:
        fo.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def _maybe_norm(s: str, do_norm: bool) -> str:
    if not s:
        return s
    return text_normalize(s) if do_norm else s


def main():
    ap = argparse.ArgumentParser(description="Create NeMo JSONL manifests for offline scoring.")
    ap.add_argument("--dataset_root", default=None, help="Dataset folder under input/01_raw/ or input/02_prepared/ (or a legacy raw layout).")
    ap.add_argument("--dataset_annotator", default=None, help="Specific annotator folder under 2_TextGrid/ to use.")
    ap.add_argument("--output_dir", default=None, help="Directory where manifests will be written (defaults to input/02_prepared/<collection>/<dataset>/nemo_asr_output).")

    ap.add_argument("--egra_csv", default=None)
    ap.add_argument("--passages_csv", default=None)
    ap.add_argument("--textgrids_dir", default=None, help="Root with <learner_id> subfolders.")
    ap.add_argument("--audio_root", default=None, help="Root containing learner audio folders.")
    ap.add_argument("--nemo_hyp_manifest", default=None,
                    help="ASR output JSONL with audio_filepath + pred_text")
    ap.add_argument("--out_ref", default=None, help="Output JSONL: text=REF, pred_text from ASR if available.")
    ap.add_argument("--out_can", default=None, help="Output JSONL: text=CAN, pred_text from ASR if available.")
    ap.add_argument("--normalize_for_nemo", action="store_true",
                    help="If set, normalize both text and pred_text like in the main pipeline (recommended).")
    args = ap.parse_args()

    if args.dataset_root:
        try:
            layout = resolve_dataset_paths(args.dataset_root, annotator=args.dataset_annotator)
        except DatasetLayoutError as exc:  # pragma: no cover - CLI validation
            raise SystemExit(str(exc)) from exc

        args.egra_csv = args.egra_csv or str(layout.canonical_csv)
        args.textgrids_dir = args.textgrids_dir or str(layout.textgrid_root)
        args.audio_root = args.audio_root or str(layout.audio_root)
        args.passages_csv = args.passages_csv or ""

        if args.output_dir:
            output_dir = Path(args.output_dir)
        else:
            output_dir = layout.prepared_root / "nemo_asr_output"
        output_dir.mkdir(parents=True, exist_ok=True)
        args.out_ref = args.out_ref or str(output_dir / "ref_manifest_norm.jsonl")
        args.out_can = args.out_can or str(output_dir / "can_manifest_norm.jsonl")
        args.nemo_hyp_manifest = args.nemo_hyp_manifest or str(output_dir / "transcriptions.jsonl")
    else:
        if not all((args.egra_csv, args.textgrids_dir, args.audio_root, args.nemo_hyp_manifest, args.out_ref, args.out_can)):
            raise SystemExit("Please provide either --dataset_root or explicit paths for CSVs, audio/textgrid roots, manifests, and outputs.")
        if args.output_dir:
            output_dir = Path(args.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            if args.out_ref is None:
                args.out_ref = str(output_dir / "ref_manifest_norm.jsonl")
            if args.out_can is None:
                args.out_can = str(output_dir / "can_manifest_norm.jsonl")

    prediction_manifest = resolve_output_path(args.nemo_hyp_manifest)
    if not prediction_manifest.exists():
        raise SystemExit(f"NeMo hypothesis manifest not found: {args.nemo_hyp_manifest}")

    # 1) EGRA rows + join keys
    egra = pd.read_csv(resolve_output_path(args.egra_csv))
    egra = add_audio_keys(egra, audio_col="audio_file")

    # 2) REF from TextGrid (tier 'child')
    egra = add_refs_from_textgrid(
        egra,
        base_dir=str(resolve_output_path(args.textgrids_dir)),
        textgrid_col="textgrid",
        tier_name="child",
        logger=None,
    )

    # 3) CAN from passages table
    passages_csv = resolve_output_path(args.passages_csv) if args.passages_csv else None
    if passages_csv is not None and passages_csv.exists():
        egra = attach_passage_texts(egra, str(passages_csv), logger=None)

    # 4) Audio absolute path
    audio_root = Path(args.audio_root)
    egra["audio_abs"] = [
        _abs_audio_path(audio_root, r["learner_id"], r["audio_file"]) for _, r in egra.iterrows()
    ]

    # 5) Load HYP (pred_text) from NeMo manifest
    hyp_df = load_prediction_manifests(
        [str(prediction_manifest)],
        audio_key="audio_filepath",
        hyp_key="pred_text",
    )
    hyp_map = {
        _audio_lookup_key(r["audio_path"]): (r["audio_path"], r.get("hyp_text") or "")
        for _, r in hyp_df.iterrows()
    }

    # 6) Build REF manifest
    rows_ref = []
    for _, r in egra.iterrows():
        audio_path, pred = hyp_map.get(
            _audio_lookup_key(r["audio_abs"]), (r["audio_abs"], "")
        )
        ref = (r.get("ref_text") or "").strip()

        if not ref or not pred:
            continue

        row = {
            "audio_filepath": audio_path,
            "text": _maybe_norm(ref, args.normalize_for_nemo),
            "pred_text": _maybe_norm(pred, args.normalize_for_nemo),
        }
        rows_ref.append(row)
    _write_jsonl(rows_ref, args.out_ref)

    # 7) Build CAN manifest
    rows_can = []
    for _, r in egra.iterrows():
        audio_path, pred = hyp_map.get(
            _audio_lookup_key(r["audio_abs"]), (r["audio_abs"], "")
        )
        can = (r.get("canonical_text") or "").strip()

        if not can or not pred:
            continue

        row = {
            "audio_filepath": audio_path,
            "text": _maybe_norm(can, args.normalize_for_nemo),
            "pred_text": _maybe_norm(pred, args.normalize_for_nemo),
        }
        rows_can.append(row)
    _write_jsonl(rows_can, args.out_can)

    print(f"Wrote: {args.out_ref}  (rows={len(rows_ref)})")
    print(f"Wrote: {args.out_can}  (rows={len(rows_can)})")


if __name__ == "__main__":
    main()
