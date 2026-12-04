"""Synthetic checks for numbered outputs and saved-path compatibility."""

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from contracts.identity import file_identity, sha256_file
from contracts.output_paths import (
    canonical_output_path,
    evaluation_roots,
    evaluation_run_from_manifest,
    evaluation_run_from_transcript,
    output_directory,
    resolve_output_path,
    transcript_metadata_candidates,
)
from inference.common import (
    discover_wavs,
    discover_wavs_from_manifest,
    load_audio_and_resample,
)


def test_output_stages_and_smoke_scope(tmp_path):
    with pytest.raises(KeyError):
        output_directory("prepare", tmp_path)
    assert output_directory("transcripts", tmp_path, smoke_test=True) == (
        tmp_path / "90_checks/smoke_tests/01_infer/transcripts"
    )
    assert output_directory("evaluations", tmp_path) == tmp_path / "02_evaluate/evaluations"
    assert output_directory("android_emulator", tmp_path) == tmp_path / "98_support/android_emulator"


@pytest.mark.parametrize("old,new", [
    ("transcripts/.run.in_progress/run_state.json", "01_infer/transcripts/.run.in_progress/run_state.json"),
    ("02_infer/transcripts/run/data.json", "01_infer/transcripts/run/data.json"),
    ("03_evaluate/evaluations/run/data.json", "02_evaluate/evaluations/run/data.json"),
    ("smoke_tests/transcripts/run", "90_checks/saved_smoke_tests/transcripts/run"),
    ("configuration_corrected/evaluations/run", "90_checks/configuration_comparisons/evaluations/run"),
    ("model_downloads/log.txt", "98_support/downloads/log.txt"),
    ("exp41.log", "98_support/logs/exp41.log"),
])
def test_mapping_does_not_need_existing_leaf(tmp_path, old, new):
    root = tmp_path / "input_output_data/output"
    assert canonical_output_path(root / old) == root / new


def test_literal_path_wins_and_unrelated_paths_are_not_mapped(tmp_path):
    root = tmp_path / "output"
    old = root / "transcripts/run/data.json"
    new = root / "01_infer/transcripts/run/data.json"
    old.parent.mkdir(parents=True)
    new.parent.mkdir(parents=True)
    old.write_text("old")
    new.write_text("new")
    assert resolve_output_path(old) == old
    unrelated = tmp_path / "unrelated/transcripts/run/data.json"
    assert canonical_output_path(unrelated) == unrelated
    assert resolve_output_path(unrelated) == unrelated


@pytest.mark.parametrize("prefix", ["/work/input_output_data/output", "/io/output", "Q:/other/input_output_data/output"])
def test_recorded_container_and_other_host_paths_resolve_locally(tmp_path, monkeypatch, prefix):
    monkeypatch.setattr("contracts.output_paths.repository_root", lambda: tmp_path)
    monkeypatch.setattr("contracts.dataset_paths.repository_root", lambda: tmp_path)
    target = tmp_path / "input_output_data/input/d/02_prepared/audio.wav"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"synthetic")
    assert resolve_output_path(prefix + "/experiments/d/audio.wav") == target


def test_foreign_saved_paths_also_read_an_unmoved_tree(tmp_path, monkeypatch):
    monkeypatch.setattr("contracts.output_paths.repository_root", lambda: tmp_path)
    target = tmp_path / "input_output_data/output/experiments/d/audio.wav"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"synthetic")
    assert resolve_output_path("/work/input_output_data/output/experiments/d/audio.wav") == target


@pytest.mark.parametrize("prefix", ["/work/input_output_data", "/io", "Q:/other/input_output_data"])
@pytest.mark.parametrize("old,tail", [
    ("archive/run/result.json", "run/result.json"),
    ("history/run/result.json", "run/result.json"),
    ("output/99_archive/run/result.json", "run/result.json"),
    ("output/Z_ignored/result.json", "legacy/result.json"),
])
def test_history_canonical_mapping_does_not_need_existing_paths(prefix, old, tail):
    assert canonical_output_path(f"{prefix}/{old}") == Path(prefix).parent / "dev/custom/history" / tail


def test_history_move_and_rollback_preserve_saved_references(tmp_path, monkeypatch):
    monkeypatch.setattr("contracts.output_paths.repository_root", lambda: tmp_path)
    monkeypatch.setattr("contracts.dataset_paths.repository_root", lambda: tmp_path)
    old = tmp_path / "input_output_data/archive/old-run/run_metadata.json"
    intermediate = tmp_path / "input_output_data/output/99_archive/old-run/run_metadata.json"
    transient = tmp_path / "input_output_data/history/old-run/run_metadata.json"
    current = tmp_path / "dev/custom/history/old-run/run_metadata.json"
    old.parent.mkdir(parents=True)
    recorded = {"audio_filepath": str(old.parent / "saved-audio.wav"), "output_path": str(old)}
    payload = (json.dumps(recorded) + "\n").encode("utf-8")
    old.write_bytes(payload)
    requests = (
        old, intermediate, transient, current,
        "/work/input_output_data/archive/old-run/run_metadata.json",
        "/io/archive/old-run/run_metadata.json",
        "Q:/other/input_output_data/output/99_archive/old-run/run_metadata.json",
        "/work/input_output_data/history/old-run/run_metadata.json",
        "/io/history/old-run/run_metadata.json",
        "/work/dev/custom/history/old-run/run_metadata.json",
        "Q:/other/dev/custom/history/old-run/run_metadata.json",
    )
    assert canonical_output_path(old) == current
    assert canonical_output_path(intermediate) == current

    def verify(physical):
        for request in requests:
            assert resolve_output_path(request) == physical
        assert physical.read_bytes() == payload
        assert json.loads(physical.read_text(encoding="utf-8")) == recorded
        assert file_identity(old)["path"] == str(old)
        assert sha256_file(old) == sha256_file(physical)

    verify(old)
    intermediate.parent.parent.parent.mkdir(parents=True)
    old.parent.parent.rename(intermediate.parent.parent)
    verify(intermediate)
    intermediate.parent.parent.rename(transient.parent.parent)
    verify(transient)
    current.parent.parent.parent.mkdir(parents=True)
    transient.parent.parent.rename(current.parent.parent)
    verify(current)
    current.parent.parent.rename(transient.parent.parent)
    verify(transient)
    transient.parent.parent.rename(intermediate.parent.parent)
    verify(intermediate)
    intermediate.parent.parent.rename(old.parent.parent)
    verify(old)


def test_literal_history_alias_wins_when_both_locations_exist(tmp_path):
    storage = tmp_path / "input_output_data"
    old = storage / "output/99_archive/run/metadata.json"
    current = tmp_path / "dev/custom/history/run/metadata.json"
    for path, payload in ((old, "old"), (current, "current")):
        path.parent.mkdir(parents=True)
        path.write_text(payload, encoding="utf-8")
    assert canonical_output_path(old) == current
    assert resolve_output_path(old) == old
    assert resolve_output_path(current) == current


def test_custom_named_output_history_and_legacy_aliases(tmp_path):
    storage = tmp_path / "custom"
    old = storage / "output/Z_ignored/notes.txt"
    intermediate = storage / "output/99_archive/legacy/notes.txt"
    current = tmp_path / "dev/custom/history/legacy/notes.txt"
    assert canonical_output_path(old) == current
    assert canonical_output_path(intermediate) == current
    old.parent.mkdir(parents=True)
    old.write_bytes(b"synthetic history\n")
    for request in (old, intermediate):
        assert resolve_output_path(request) == old
    current.parent.mkdir(parents=True)
    old.rename(current)
    for request in (old, intermediate, current):
        assert resolve_output_path(request) == current
    assert current.read_bytes() == b"synthetic history\n"


def test_absolute_custom_output_keeps_its_root_anchor():
    assert canonical_output_path("/output/Z_ignored/notes.txt") == Path("/dev/custom/history/legacy/notes.txt")


def test_normal_outputs_do_not_probe_development_history(tmp_path, monkeypatch):
    monkeypatch.setattr("contracts.output_paths.repository_root", lambda: tmp_path)
    monkeypatch.setattr("contracts.dataset_paths.repository_root", lambda: tmp_path)
    old = tmp_path / "input_output_data/output/transcripts/run/data.json"
    current = tmp_path / "input_output_data/output/01_infer/transcripts/run/data.json"
    current.parent.mkdir(parents=True)
    current.write_bytes(b"synthetic normal workflow\n")
    exists = Path.exists

    def normal_path_exists(path):
        assert "dev/custom/history" not in path.as_posix()
        return exists(path)

    monkeypatch.setattr(Path, "exists", normal_path_exists)
    assert canonical_output_path(old) == current
    assert resolve_output_path(old) == current
    assert not exists(tmp_path / "dev")


def test_cross_stage_links_and_explicit_manifest_owner(tmp_path):
    root = tmp_path / "output"
    metadata = root / "01_infer/transcripts/run/run_metadata.json"
    metadata.parent.mkdir(parents=True)
    metadata.write_text("{}")
    evaluation = root / "02_evaluate/evaluations/run"
    assert evaluation_run_from_transcript(metadata) == evaluation
    assert evaluation_run_from_transcript(root / "transcripts/run/transcriptions.jsonl") == evaluation
    assert transcript_metadata_candidates(evaluation.parent, "run")[0] == metadata
    old_manifest = root / "evaluations/run/manifests/source.jsonl"
    old_manifest.parent.mkdir(parents=True)
    old_manifest.write_text("{}")
    assert evaluation_run_from_manifest(old_manifest) == old_manifest.parent.parent
    assert evaluation_run_from_manifest(tmp_path / "custom/source.jsonl") is None
    assert evaluation_roots(evaluation.parent) == (evaluation.parent, root / "03_evaluate/evaluations", root / "evaluations")
    assert evaluation_roots(tmp_path / "custom-results") == (tmp_path / "custom-results",)


def test_relocated_audio_io_preserves_manifest_ids_and_file_identity(tmp_path):
    root = tmp_path / "output"
    recorded = root / "experiments/d/audio/a.wav"
    physical = root / "01_prepare/datasets/d/audio/a.wav"
    physical.parent.mkdir(parents=True)
    sf.write(physical, np.zeros(160, dtype=np.float32), 16000)
    manifest_old = root / "experiments/d/manifest.jsonl"
    manifest_new = root / "01_prepare/datasets/d/manifest.jsonl"
    manifest_new.write_text(json.dumps({"audio_filepath": str(recorded)}) + "\n")
    assert discover_wavs_from_manifest(str(manifest_old)) == [str(recorded)]
    assert discover_wavs(str(recorded.parent)) == [str(recorded)]
    audio, sample_rate, duration, resampled = load_audio_and_resample(str(recorded), 16000)
    assert audio.size == 160 and sample_rate == 16000
    assert duration == .01 and not resampled
    assert sha256_file(recorded) == sha256_file(physical)
    identity = file_identity(recorded)
    assert identity["path"] == str(recorded)
    assert identity["exists"] is True
    assert identity["sha256"] == sha256_file(physical)
