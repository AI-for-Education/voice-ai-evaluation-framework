from pathlib import Path

import pytest

from prepare.manifests.dataset_layout import DatasetLayoutError, resolve_dataset_paths
from prepare.manifests.manifest_builder import build_reference_manifest_dataframe


def _source_tree(root: Path, *, audio: bool = True) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "Student_Full_Canonical_EGRA_test.csv").touch()
    (root / "Student_MetaData_EGRA_test.csv").touch()
    (root / "0_IAR" / "2_TextGrid" / "reviewer").mkdir(parents=True)
    if audio:
        (root / "0_IAR" / "0_Audio" / "learner").mkdir(parents=True)


@pytest.mark.parametrize("physical_layout", ["stage_first", "dataset_first", "flat"])
@pytest.mark.parametrize("boundary", ["old_root", "old_raw", "old_prepared", "raw", "prepared"])
def test_numbered_dataset_discovers_only_raw_sources(
    tmp_path: Path, physical_layout: str, boundary: str,
) -> None:
    inputs = tmp_path / "input_output_data" / "input"
    dataset_id = "heldout_combined_fixed_20260525"
    collection = "sw_tz_child_egra"
    old_root = inputs / dataset_id
    canonical_raw = inputs / "01_raw" / collection / dataset_id
    canonical_prepared = inputs / "02_prepared" / collection / dataset_id
    raw = (
        canonical_raw if physical_layout == "stage_first"
        else old_root / "01_raw" if physical_layout == "dataset_first"
        else old_root
    )
    prepared = canonical_prepared if physical_layout == "stage_first" else old_root / "02_prepared"
    _source_tree(raw)
    _source_tree(prepared)
    requested = {
        "old_root": old_root,
        "old_raw": old_root / "01_raw",
        "old_prepared": old_root / "02_prepared",
        "raw": canonical_raw,
        "prepared": canonical_prepared,
    }[boundary]

    layout = resolve_dataset_paths(requested, annotator="reviewer")

    assert layout.root == canonical_raw.resolve()
    assert layout.raw_root == raw.resolve()
    assert layout.prepared_root == canonical_prepared.resolve()
    assert layout.dataset_id == dataset_id
    assert layout.canonical_csv.parent == raw.resolve()
    assert layout.metadata_csv.parent == raw.resolve()
    assert layout.audio_root == raw / "0_IAR" / "0_Audio"
    assert layout.textgrid_root == raw / "0_IAR" / "2_TextGrid" / "reviewer"
    assert layout.annotator == "reviewer"


@pytest.mark.parametrize("collection", ["", "future_collection"])
@pytest.mark.parametrize("stage", ["01_raw", "02_prepared"])
def test_explicit_stage_first_collections_preserve_unknown_dataset_names(
    tmp_path: Path, collection: str, stage: str,
) -> None:
    inputs = tmp_path / "input_output_data" / "input"
    dataset_id = "independent_dataset_exp41"
    raw = inputs / "01_raw" / collection / dataset_id
    prepared = inputs / "02_prepared" / collection / dataset_id
    _source_tree(raw)
    _source_tree(prepared)

    layout = resolve_dataset_paths(inputs / stage / collection / dataset_id)

    assert layout.root == raw.resolve()
    assert layout.raw_root == raw.resolve()
    assert layout.prepared_root == prepared.resolve()
    assert layout.dataset_id == dataset_id
    assert layout.canonical_csv.parent == raw.resolve()


def test_legacy_flat_dataset_keeps_root_and_source_paths(tmp_path: Path) -> None:
    dataset = tmp_path / "legacy_dataset"
    _source_tree(dataset)
    _source_tree(dataset / "02_prepared")

    layout = resolve_dataset_paths(dataset)

    assert layout.root == dataset.resolve()
    assert layout.raw_root == dataset.resolve()
    assert layout.prepared_root == dataset / "02_prepared"
    assert layout.canonical_csv.parent == dataset.resolve()
    assert layout.audio_root == dataset / "0_IAR" / "0_Audio"


def test_prepared_copies_cannot_substitute_for_missing_raw_sources(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    _source_tree(dataset / "02_prepared")
    (dataset / "01_raw").mkdir()

    with pytest.raises(DatasetLayoutError, match="Student Full Canonical CSV"):
        resolve_dataset_paths(dataset)


def test_legacy_scan_excludes_prepared_only_sources(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    _source_tree(dataset / "02_prepared")

    with pytest.raises(DatasetLayoutError, match="Student Full Canonical CSV"):
        resolve_dataset_paths(dataset)


def test_evaluation_without_audio_uses_dummy_path_inside_raw(tmp_path: Path) -> None:
    dataset = tmp_path / "input_output_data" / "input" / "01_raw" / "dataset"
    _source_tree(dataset, audio=False)

    layout = resolve_dataset_paths(dataset)

    assert layout.audio_root == dataset / "0_Audio"


def test_missing_annotator_still_fails_at_raw_textgrid_boundary(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    _source_tree(dataset / "01_raw")

    with pytest.raises(DatasetLayoutError, match="Annotator 'missing' not found"):
        resolve_dataset_paths(dataset, annotator="missing")


@pytest.mark.parametrize("legacy_layout", ["flat", "dataset_first"])
def test_path_prefix_uses_physical_raw_boundary_before_and_after_stage_move(
    tmp_path: Path, legacy_layout: str,
) -> None:
    import wave

    import pandas as pd

    inputs = tmp_path / "input_output_data" / "input"
    dataset_id = "heldout_combined_fixed_20260525"
    collection = "sw_tz_child_egra"
    old_root = inputs / dataset_id
    old_raw = old_root / "01_raw" if legacy_layout == "dataset_first" else old_root
    new_raw = inputs / "01_raw" / collection / dataset_id
    _source_tree(old_raw)
    relative_audio = Path("0_IAR/0_Audio/learner/task.wav")
    with wave.open(str(old_raw / relative_audio), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\0\0" * 160)
    original_audio = (old_raw / relative_audio).read_bytes()
    rows = pd.DataFrame([{
        "learner_id": "learner", "audio_file": "task.wav",
        "canonical_text": "canonical", "ref_text": "reference",
    }])
    prefix = f"/io/input/01_raw/{collection}/{dataset_id}"

    def manifest_records():
        layout = resolve_dataset_paths(old_root)
        assert layout.root == new_raw
        return build_reference_manifest_dataframe(
            rows, dataset_root=layout.root, audio_root=layout.audio_root,
            path_prefix=prefix,
        ).to_dict(orient="records")

    before = manifest_records()
    new_raw.parent.mkdir(parents=True)
    old_raw.rename(new_raw)
    if legacy_layout == "dataset_first":
        old_root.rmdir()
    after = manifest_records()

    assert before == after == [{
        "audio_filepath": str(Path(prefix) / relative_audio),
        "duration": 0.01, "pred_text": "", "ref_text": "reference",
        "can_text": "canonical",
    }]
    assert (new_raw / relative_audio).read_bytes() == original_audio


def test_fallback_manifest_reads_explicit_legacy_csv_aliases(tmp_path, monkeypatch):
    import csv
    import json
    import sys
    import wave

    from praatio import textgrid

    from evaluate.inputs import build_manifest

    storage = tmp_path / "input_output_data"
    dataset_id = "heldout_combined_fixed_20260525"
    collection = storage / "input/01_raw/sw_tz_child_egra"
    raw = collection / dataset_id
    _source_tree(raw)
    canonical = raw / "Student_Full_Canonical_EGRA_test.csv"
    row = {"learner_id": "learner", "audio_file": "fixture.wav", "textgrid": "fixture.TextGrid",
           "audio_type": "passage_num1", "canonical_text": "fallback"}
    with canonical.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    passages = collection / "oral_passages.csv"
    passages.write_text("1,canonical fixture\n", encoding="utf-8")
    grid = textgrid.Textgrid()
    grid.addTier(textgrid.IntervalTier("child", [(0, 1, "reference fixture")], 0, 1))
    grid.save(str(raw / "0_IAR/2_TextGrid/fixture.TextGrid"), format="long_textgrid", includeBlankSpaces=True)
    audio = raw / "0_IAR/0_Audio/learner/fixture.wav"
    with wave.open(str(audio), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(16000)
        target.writeframes(b"\0\0" * 160)
    original = {path: path.read_bytes() for path in (canonical, passages, audio)}
    output = storage / "output/02_evaluate/evaluations"
    monkeypatch.setattr(build_manifest, "output_directory", lambda kind: output)
    monkeypatch.setattr(sys, "argv", [
        "build_manifest", "--dataset_root", str(raw),
        "--egra_csv", str(storage / "input" / dataset_id / canonical.name),
        "--passages_csv", str(storage / "input/oral_passages.csv"),
    ])

    build_manifest.main()

    manifest = next(output.glob("evaluation_*/manifests/ref_manifest.clean.jsonl"))
    result = json.loads(manifest.read_text(encoding="utf-8"))
    assert result["audio_filepath"] == str(audio)
    assert result["can_text"] == "canonical fixture"
    assert result["ref_text"] == "reference fixture"
    assert result["pred_text"] == ""
    assert {path: path.read_bytes() for path in original} == original
