"""Synthetic raw/prepared path compatibility without changing saved IDs."""

import json

import numpy as np
import pytest
import soundfile as sf

from contracts.dataset_paths import (
    canonical_input_path,
    dataset_root,
    prepared_directory,
    raw_directory,
    resolve_input_path,
)
from contracts.identity import file_identity
from contracts.output_paths import (
    canonical_output_path,
    evaluation_roots,
    output_directory,
    resolve_output_path,
    transcript_metadata_candidates,
)
from inference.common import (
    discover_wavs,
    discover_wavs_from_manifest,
    load_audio_and_resample,
)

DATASET = "heldout_combined_fixed_20260525"
PREPARED = DATASET + "_exp41"
COLLECTION = "sw_tz_child_egra"


def _record_alias_plan(storage, journal, **mapping):
    """Write only the validated naming fields consumed by runtime path readers."""
    path = storage / "output/98_support/migrations" / journal / "plan.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "schema_version": 1,
        "data_root": str(storage.resolve()),
        **mapping,
    }), encoding="utf-8")


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setattr("contracts.dataset_paths.repository_root", lambda: tmp_path)
    monkeypatch.setattr("contracts.output_paths.repository_root", lambda: tmp_path)
    return tmp_path / "input_output_data"


@pytest.mark.parametrize("old", [
    f"output/experiments/{PREPARED}/audio_segments/a.wav",
    f"output/01_prepare/datasets/{PREPARED}/audio_segments/a.wav",
    f"input/{DATASET}/02_prepared/audio_segments/a.wav",
])
def test_prepared_aliases_keep_explicit_dataset_identity(data, old):
    target = data / "input/02_prepared" / COLLECTION / DATASET / "audio_segments/a.wav"
    assert canonical_input_path(data / old) == target
    assert canonical_output_path(data / old) == target
    other = data / "output/01_prepare/datasets/unrelated_exp41/a.wav"
    assert canonical_input_path(other) == data / "input/02_prepared/unrelated_exp41/a.wav"


def test_raw_nested_once_shared_files_and_logical_dataset_roots(data):
    root = data / "input" / DATASET
    raw = data / "input/01_raw" / COLLECTION / DATASET
    prepared = data / "input/02_prepared" / COLLECTION / DATASET
    assert canonical_input_path(root / "0_Audio/a.wav") == raw / "0_Audio/a.wav"
    assert canonical_input_path(root / "01_raw/0_Audio/a.wav") == raw / "0_Audio/a.wav"
    assert canonical_input_path(root / "02_prepared/manifests/a.jsonl") == prepared / "manifests/a.jsonl"
    assert canonical_input_path(data / "input/oral_passages.csv") == raw.parent / "oral_passages.csv"
    assert dataset_root(root) == raw
    assert dataset_root(root / "01_raw") == raw
    assert dataset_root(root / "02_prepared") == raw
    assert prepared_directory(root / "01_raw") == prepared
    assert raw_directory(root) == raw
    (root / "01_raw").mkdir(parents=True)
    assert raw_directory(root) == root / "01_raw"


@pytest.mark.parametrize("prefix", ["/work/input_output_data", "/io", "Q:/other/input_output_data"])
def test_foreign_recorded_inputs_read_before_and_after_both_migrations(data, prefix):
    intermediate = data / "output/01_prepare/datasets" / PREPARED / "manifest.jsonl"
    intermediate.parent.mkdir(parents=True)
    intermediate.write_text("{}\n")
    old = prefix + "/output/experiments/" + PREPARED + "/manifest.jsonl"
    assert resolve_output_path(old) == intermediate
    assert resolve_input_path(old) == intermediate
    new = data / "input" / DATASET / "02_prepared/manifest.jsonl"
    new.parent.parent.mkdir(parents=True)
    intermediate.parent.rename(new.parent)
    assert resolve_output_path(old) == new
    assert resolve_output_path(prefix + "/output/01_prepare/datasets/" + PREPARED + "/manifest.jsonl") == new
    assert resolve_output_path(prefix + "/input/" + DATASET + "/02_prepared/manifest.jsonl") == new


def test_raw_audio_directory_excludes_prepared_copies_and_preserves_checkpoint_ids(data):
    root = data / "input" / DATASET
    raw = root / "01_raw/0_Audio/a.wav"
    prepared = root / "02_prepared/audio_segments/a.wav"
    for path in (raw, prepared):
        path.parent.mkdir(parents=True)
        sf.write(path, np.zeros(160, dtype=np.float32), 16000)
    recorded = root / "0_Audio/a.wav"
    assert discover_wavs(str(root)) == [str(recorded)]
    assert discover_wavs(str(recorded.parent)) == [str(recorded)]
    audio, rate, duration, resampled = load_audio_and_resample(str(recorded), 16000)
    assert len(audio) == 160 and rate == 16000 and duration == .01 and not resampled
    identity = file_identity(recorded)
    assert identity["exists"] and identity["path"] == str(recorded)
    assert identity["sha256"] == file_identity(raw)["sha256"]


def test_prepared_manifest_audio_ids_remain_recorded_strings(data):
    old_root = data / "output/01_prepare/datasets" / PREPARED
    target = data / "input" / DATASET / "02_prepared"
    audio = target / "audio_segments/a.wav"
    audio.parent.mkdir(parents=True)
    sf.write(audio, np.zeros(160, dtype=np.float32), 16000)
    recorded = str(old_root / "audio_segments/a.wav")
    manifest = target / "manifests/base.jsonl"
    manifest.parent.mkdir()
    payload = (json.dumps({"audio_filepath": recorded}) + "\n").encode()
    manifest.write_bytes(payload)
    assert discover_wavs_from_manifest(str(old_root / "manifests/base.jsonl")) == [recorded]
    assert discover_wavs(str(old_root / "audio_segments")) == [recorded]
    assert manifest.read_bytes() == payload


def test_output_renumbering_reads_both_saved_generations(data):
    output = data / "output"
    metadata = output / "01_infer/transcripts/run/run_metadata.json"
    metadata.parent.mkdir(parents=True)
    metadata.write_text("{}")
    evaluations = output / "02_evaluate/evaluations"
    evaluations.mkdir(parents=True)
    for old in ("transcripts/run/run_metadata.json", "02_infer/transcripts/run/run_metadata.json"):
        assert resolve_output_path(output / old) == metadata
    for old in ("evaluations", "03_evaluate/evaluations"):
        assert resolve_output_path(output / old) == evaluations
        assert transcript_metadata_candidates(output / old, "run")[0] == metadata
        assert evaluation_roots(output / old) == (evaluations,)
    assert output_directory("transcripts", output) == output / "01_infer/transcripts"
    assert output_directory("evaluations", output) == evaluations
    foreign_output = "/work/input_output_data/output/01_infer/transcripts/run/run_metadata.json"
    # Input-specific aliases must leave output host rebasing to output_paths.
    from pathlib import Path
    assert resolve_input_path(foreign_output) == Path(foreign_output)


@pytest.mark.parametrize("leaf,stage", [
    ("transcripts", "02_infer/transcripts"),
    ("evaluations", "03_evaluate/evaluations"),
    ("leaderboards", "03_evaluate/leaderboards"),
    ("figures", "03_evaluate/figures"),
])
def test_flat_saved_output_paths_read_the_intermediate_layout(data, leaf, stage):
    physical = data / "output" / stage / "run/file.json"
    physical.parent.mkdir(parents=True)
    physical.write_text("{}")
    assert resolve_output_path(data / "output" / leaf / "run/file.json") == physical
    assert resolve_output_path(f"/work/input_output_data/output/{leaf}/run/file.json") == physical


def test_custom_migration_root_and_explicit_dataset_alias_use_recorded_plan(tmp_path):
    root = tmp_path / "arbitrary_data"
    raw = root / "input/custom_v2/0_Audio/a.wav"
    prepared = root / "output/01_prepare/datasets/independent-build-7/audio_segments/a.wav"
    physical_raw = root / "input/custom_v2/01_raw/0_Audio/a.wav"
    expected = root / "input/custom_v2/02_prepared/audio_segments/a.wav"
    for path in (physical_raw, expected):
        path.parent.mkdir(parents=True)
        path.write_bytes(b"synthetic")
    _record_alias_plan(
        root, "dataset-input-layout-v1", dataset_name="custom_v2",
        prepared_name="independent-build-7", operations=[
            {"source": "input/custom_v2/0_Audio", "target": "input/custom_v2/01_raw/0_Audio"},
            {"source": "output/01_prepare/datasets/independent-build-7", "target": "input/custom_v2/02_prepared"},
        ],
    )
    assert resolve_output_path(raw) == physical_raw
    assert canonical_input_path(prepared) == root / "input/02_prepared/custom_v2/audio_segments/a.wav"
    assert resolve_output_path(prepared) == expected
    flat = root / "output/experiments/independent-build-7/audio_segments/a.wav"
    assert resolve_output_path(flat) == expected


@pytest.mark.parametrize("stage", ["01_raw", "02_prepared"])
def test_collected_stage_roots_resolve_every_historical_generation(data, stage):
    raw_root = data / "input/01_raw" / COLLECTION / DATASET
    prepared_root = data / "input/02_prepared" / COLLECTION / DATASET
    target = (raw_root if stage == "01_raw" else prepared_root) / "a.bin"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"synthetic")
    aliases = [
        data / "input" / DATASET / stage / "a.bin",
        data / "input" / stage / DATASET / "a.bin",
        target,
    ]
    if stage == "01_raw":
        aliases.append(data / "input" / DATASET / "a.bin")
    else:
        aliases.extend(data / relative / PREPARED / "a.bin" for relative in ("output/experiments", "output/01_prepare/datasets"))
    for alias in aliases:
        assert resolve_input_path(alias) == target
    assert dataset_root(prepared_root) == raw_root
    assert prepared_directory(raw_root) == prepared_root


def test_collection_sibling_file_aliases_work_before_and_after_move(data):
    source = data / "input/oral_passages.csv"
    target = data / "input/01_raw" / COLLECTION / source.name
    source.parent.mkdir(parents=True)
    source.write_text("synthetic")
    assert resolve_input_path(target) == source
    target.parent.mkdir(parents=True)
    source.rename(target)
    assert resolve_input_path(source) == target
    assert resolve_input_path("/io/input/oral_passages.csv") == target


def test_recorded_arbitrary_collection_sibling_and_custom_aliases(tmp_path):
    data = tmp_path / "custom_storage"
    operations = []
    for stage in ("01_raw", "02_prepared"):
        source = f"input/dataset_custom/{stage}"
        target = f"input/{stage}/custom_collection/dataset_custom"
        operations.append({"source": source, "target": target})
        path = data / target / "item.bin"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"synthetic")
    sibling = data / "input/source-notes.txt"
    target = data / "input/01_raw/custom_collection/source-notes.txt"
    target.write_text("synthetic")
    operations.append({"source": "input/source-notes.txt", "target": "input/01_raw/custom_collection/source-notes.txt"})
    _record_alias_plan(
        data, "input-stage-layout-v1", dataset_name="dataset_custom",
        collection_name="custom_collection", operations=operations,
    )
    assert resolve_input_path(sibling) == target
    assert canonical_input_path(sibling) == target
    assert resolve_input_path(data / "input/dataset_custom/01_raw/item.bin") == target.parent / "dataset_custom/item.bin"


def test_stage_selection_does_not_replace_an_ancestor_with_the_same_name(tmp_path):
    base = tmp_path / "01_raw/work/input_output_data/input"
    raw = base / "01_raw/future_collection/dataset"
    prepared = base / "02_prepared/future_collection/dataset"
    assert prepared_directory(raw) == prepared
    assert dataset_root(prepared) == raw


def test_generated_reference_aliases_follow_the_prepared_boundary(data):
    raw = data / "input/01_raw" / COLLECTION / DATASET / "_derived/reference_views/view.jsonl"
    prepared = data / "input/02_prepared" / COLLECTION / DATASET / "_derived/reference_views/view.jsonl"
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b'{"text":"synthetic"}\n')
    original_bytes = raw.read_bytes()
    assert canonical_input_path(raw) == prepared
    assert resolve_input_path(prepared) == raw
    prepared.parent.parent.mkdir(parents=True)
    raw.parent.rename(prepared.parent)
    assert resolve_input_path(raw) == prepared
    assert resolve_input_path(data / "input" / DATASET / "_derived/reference_views/view.jsonl") == prepared
    assert prepared.read_bytes() == original_bytes


@pytest.mark.parametrize("declared_root", [None, "/io", "/work/input_output_data", "Q:/old/input_output_data"])
def test_moved_checkout_keeps_recorded_dataset_aliases(tmp_path, monkeypatch, declared_root):
    old_repo, new_repo = tmp_path / "before", tmp_path / "after"
    old_data = old_repo / "input_output_data"
    raw = old_data / "input/01_raw/custom_collection/custom_dataset/a.bin"
    manifest = old_data / "input/02_prepared/custom_collection/custom_dataset/m.jsonl"
    raw.parent.mkdir(parents=True)
    manifest.parent.mkdir(parents=True)
    raw.write_bytes(b"synthetic source")
    recorded_audio = str(old_data / "input/custom_dataset/a.bin")
    recorded_manifest = old_data / "output/experiments/independent-build/m.jsonl"
    manifest.write_text(json.dumps({"audio_filepath": recorded_audio}) + "\n", encoding="utf-8")
    mapping = {
        "dataset_name": "custom_dataset", "prepared_name": "independent-build",
        "collection_name": "custom_collection", "operations": [
            {"source": "input/custom_dataset/01_raw", "target": "input/01_raw/custom_collection/custom_dataset"},
            {"source": "input/custom_dataset/02_prepared", "target": "input/02_prepared/custom_collection/custom_dataset"},
        ],
    }
    if declared_root is not None:
        mapping["data_root"] = declared_root
    _record_alias_plan(old_data, "input-stage-layout-v1", **mapping)
    journal = old_data / "output/98_support/migrations/input-stage-layout-v1/plan.json"
    original_journal, original_manifest, original_raw = journal.read_bytes(), manifest.read_bytes(), raw.read_bytes()
    (old_repo / "scripts").mkdir()
    (old_repo / "pyproject.toml").write_text("# synthetic checkout", encoding="utf-8")
    (old_repo / "docker-compose.yml").write_text("# synthetic checkout", encoding="utf-8")
    source_anchor = old_repo / "src/contracts/paths.py"
    source_anchor.parent.mkdir(parents=True)
    source_anchor.write_text("# synthetic discovery anchor", encoding="utf-8")
    assert old_repo.resolve().is_relative_to(tmp_path.resolve())
    assert new_repo.resolve().is_relative_to(tmp_path.resolve())
    old_repo.rename(new_repo)
    monkeypatch.setattr("contracts.paths.__file__", str(new_repo / "src/contracts/paths.py"))

    current_data = new_repo / "input_output_data"
    current_raw = current_data / "input/01_raw/custom_collection/custom_dataset/a.bin"
    current_manifest = current_data / "input/02_prepared/custom_collection/custom_dataset/m.jsonl"
    assert resolve_input_path(recorded_audio) == current_raw
    assert resolve_output_path(recorded_manifest) == current_manifest
    assert discover_wavs_from_manifest(str(recorded_manifest)) == [recorded_audio]
    identity = file_identity(recorded_audio)
    assert identity["path"] == recorded_audio and identity["exists"]
    assert identity["sha256"] == file_identity(current_raw)["sha256"]
    assert current_raw.read_bytes() == original_raw
    assert current_manifest.read_bytes() == original_manifest
    assert (current_data / journal.relative_to(old_data)).read_bytes() == original_journal
    assert not old_repo.exists()


@pytest.mark.parametrize("declared_root", ["input_output_data", "C:input_output_data", "/old/arbitrary_data", None, 17])
def test_relocated_plan_rejects_unrecognized_declared_storage(data, declared_root):
    from contracts.dataset_paths import _read_plan

    _record_alias_plan(
        data, "input-stage-layout-v1", data_root=declared_root,
        dataset_name="custom_dataset", collection_name="custom_collection",
    )
    journal = data / "output/98_support/migrations/input-stage-layout-v1/plan.json"
    info = journal.stat()
    assert _read_plan(journal, info.st_mtime_ns, info.st_size, data) == {}


@pytest.mark.parametrize("location", ["outside-journal-slot", "custom-storage"])
def test_relocated_plan_requires_current_checkout_journal_slot(data, tmp_path, location):
    from contracts.dataset_paths import _read_plan

    storage = data if location == "outside-journal-slot" else tmp_path / "custom_storage"
    _record_alias_plan(
        storage, "input-stage-layout-v1", data_root="/old/input_output_data",
        dataset_name="custom_dataset", collection_name="custom_collection",
    )
    journal = storage / "output/98_support/migrations/input-stage-layout-v1/plan.json"
    if location == "outside-journal-slot":
        moved = tmp_path / "unowned-plan.json"
        journal.rename(moved)
        journal = moved
    info = journal.stat()
    assert _read_plan(journal, info.st_mtime_ns, info.st_size, storage) == {}


@pytest.mark.parametrize("discovery_error", [RuntimeError, ValueError])
def test_custom_plan_exact_match_works_without_repository_discovery(tmp_path, monkeypatch, discovery_error):
    from contracts.dataset_paths import _read_plan

    storage = tmp_path / "custom_storage"
    _record_alias_plan(storage, "input-stage-layout-v1", dataset_name="custom_dataset")
    journal = storage / "output/98_support/migrations/input-stage-layout-v1/plan.json"

    def unavailable():
        raise discovery_error("synthetic unavailable repository")

    monkeypatch.setattr("contracts.dataset_paths.repository_root", unavailable)
    info = journal.stat()
    assert _read_plan(journal, info.st_mtime_ns, info.st_size, storage)["dataset_name"] == "custom_dataset"
    payload = json.loads(journal.read_text(encoding="utf-8"))
    payload["data_root"] = "/old/input_output_data"
    journal.write_text(json.dumps(payload), encoding="utf-8")
    info = journal.stat()
    assert _read_plan(journal, info.st_mtime_ns, info.st_size, storage) == {}
