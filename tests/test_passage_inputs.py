"""Saved passage-table paths resolve at physical reads during reference preparation."""

from __future__ import annotations

import csv
import json
import sys
import wave

from praatio import textgrid

from prepare.manifests import passage_merge
from scripts.A_prepare import make_ref_manifest


def test_passage_loader_reads_resolved_source(tmp_path):
    inputs = tmp_path / "input_output_data/input"
    recorded = inputs / "oral_passages.csv"
    physical = inputs / "01_raw/sw_tz_child_egra/oral_passages.csv"
    physical.parent.mkdir(parents=True)
    physical.write_text("1,canonical fixture\n", encoding="utf-8")
    original = physical.read_bytes()

    result = passage_merge._read_passages_csv(str(recorded))

    assert result.to_dict("records") == [{"raw_num": 1, "passage_text": "canonical fixture"}]
    assert physical.read_bytes() == original
    assert not recorded.exists()


def test_reference_builder_checks_and_reads_resolved_passages(tmp_path, monkeypatch):
    inputs = tmp_path / "input_output_data/input"
    dataset = inputs / "01_raw/sw_tz_child_egra/dataset with spaces"
    audio = dataset / "0_Audio/learner/fixture.wav"
    audio.parent.mkdir(parents=True)
    with wave.open(str(audio), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        output.writeframes(b"\x00\x00" * 160)
    textgrids = dataset / "2_TextGrid"
    textgrids.mkdir()
    grid = textgrid.Textgrid()
    grid.addTier(textgrid.IntervalTier("child", [(0, 1, "reference fixture")], 0, 1))
    grid.save(str(textgrids / "fixture.TextGrid"), format="long_textgrid", includeBlankSpaces=True)
    row = {
        "learner_id": "learner",
        "audio_file": "fixture.wav",
        "textgrid": "fixture.TextGrid",
        "audio_type": "passage_num1",
        "canonical_text": "original fixture",
    }
    with (dataset / "Student_Full_Canonical_EGRA_fixture.csv").open(
        "w", encoding="utf-8", newline=""
    ) as output:
        writer = csv.DictWriter(output, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    (dataset / "Student_MetaData_EGRA_fixture.csv").touch()
    recorded = inputs / "oral_passages.csv"
    physical = inputs / "01_raw/sw_tz_child_egra/oral_passages.csv"
    physical.write_text("1,canonical fixture\n", encoding="utf-8")
    original = physical.read_bytes()
    manifest = tmp_path / "custom output/reference.jsonl"
    monkeypatch.setattr(sys, "argv", [
        "make_ref_manifest", "--dataset_root", str(dataset),
        "--passages_csv", str(recorded), "--output_jsonl", str(manifest),
    ])

    make_ref_manifest.main()

    result = json.loads(manifest.read_text(encoding="utf-8"))
    assert result["audio_filepath"] == str(audio)
    assert result["can_text"] == "canonical fixture"
    assert result["ref_text"] == "reference fixture"
    assert physical.read_bytes() == original
    assert not recorded.exists()
