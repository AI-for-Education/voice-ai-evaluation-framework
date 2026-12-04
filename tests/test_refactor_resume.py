"""Functional compatibility of checkpoint resumes across the source migration."""
from __future__ import annotations

import json
import wave
from copy import deepcopy
from pathlib import Path

import pytest

from contracts import output_paths
from contracts.identity import canonical_json_sha256
from contracts.output_paths import canonical_output_path
from inference import runner
from inference.contracts import TranscriptionResult
from inference.profile import load_profile, parse_profile
from inference.provenance import legacy_evidence_profile_sha256


class Backend:
    def __init__(self, *, interrupt=False):
        self.interrupt = interrupt
        self.processed = []

    def transcribe_batch(self, paths):
        if self.interrupt and self.processed:
            raise RuntimeError("fixture interrupted")
        self.processed.extend(paths)
        return [TranscriptionResult(path, 1.0, "same transcript") for path in paths]

    def metadata(self):
        return {"device": "cpu", "processed": len(self.processed)}

    def close(self):
        pass


@pytest.fixture
def interrupted_legacy_profile(tmp_path, monkeypatch):
    repository = Path(__file__).resolve().parents[1]
    profile_path = repository / "src/inference/runtimes/multimodal/profiles/gemma-4-E2B-sw.yaml"
    current = load_profile(profile_path)
    legacy_payload = deepcopy(current.to_dict())
    for evidence in legacy_payload["parameter_evidence"]:
        if evidence["source"] == "repo:src/inference/runtimes/multimodal/README.md":
            evidence["source"] = "repo:inference/multimodal/README.md"
    legacy = parse_profile(legacy_payload)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text('\n'.join(json.dumps({"audio_filepath": path}) for path in ["first.wav", "second.wav"]) + '\n')
    monkeypatch.setattr(runner, "git_identity", dict)
    monkeypatch.setattr(runner, "package_versions", dict)
    args = {
        "profile_path": str(profile_path), "model_path": "model", "root_audio_dir": None,
        "audio_manifest": str(manifest), "output_root": str(tmp_path / "output"),
        "batch_size": 1, "checkpoint": True,
    }
    with pytest.raises(RuntimeError, match="fixture interrupted"):
        runner.run_backend(backend=Backend(interrupt=True), profile=legacy, **args)
    staging = next((tmp_path / "output/01_infer/transcripts").glob(".*.in_progress"))
    state_before = json.loads((staging / "run_state.json").read_text())
    return current, legacy, staging, state_before, args


def test_source_path_only_migration_resumes_without_rewriting_old_attempts(interrupted_legacy_profile):
    current, legacy, staging, before, args = interrupted_legacy_profile
    current_payload = current.to_dict()
    untouched = deepcopy(current_payload)
    assert legacy_evidence_profile_sha256(current_payload) == canonical_json_sha256(legacy.to_dict())
    assert current_payload == untouched
    backend = Backend()
    result = runner.run_backend(backend=backend, profile=current, resume_run=str(staging), **args)
    assert backend.processed == ["second.wav"]
    metadata = json.loads((result.parent / "run_metadata.json").read_text())
    state_after = json.loads((result.parent / "run_state.json").read_text())
    assert metadata["attempts"][0] == before["attempts"][0]
    assert state_after["profile_sha256"] == before["profile_sha256"]
    assert metadata["inference_profile"] == current_payload
    assert metadata["profile_evidence_path_migration"] == {
        "checkpoint_profile_sha256": before["profile_sha256"],
        "current_profile_sha256": canonical_json_sha256(current_payload),
        "scope": "reviewed_repository_evidence_paths_only",
    }


@pytest.mark.parametrize("change", ["decoding", "artifact", "evidence"])
def test_migration_does_not_accept_real_configuration_changes(interrupted_legacy_profile, change):
    current, _legacy, staging, before, args = interrupted_legacy_profile
    payload = current.to_dict()
    if change == "decoding":
        payload["decoding"]["generation_kwargs"]["num_beams"] = 2
    elif change == "artifact":
        payload["artifact"] = "different-model"
    else:
        payload["parameter_evidence"][0]["source"] = "repo:src/inference/runtimes/unknown/README.md"
    with pytest.raises(ValueError, match="Resume profile does not match"):
        runner.run_backend(backend=Backend(), profile=parse_profile(payload), resume_run=str(staging), **args)
    after = json.loads((staging / "run_state.json").read_text())
    assert after == before


@pytest.fixture
def old_output_checkpoint(tmp_path, monkeypatch, request):
    """Create an actual interrupted run using the pre-numbering output layout."""
    repository = Path(__file__).resolve().parents[1]
    profile_path = repository / "src/inference/runtimes/multimodal/profiles/gemma-4-E2B-sw.yaml"
    profile = load_profile(profile_path)
    root = tmp_path / "input_output_data/output"
    audio_paths = [str(root / "experiments/dataset/audio_segments" / name)
                   for name in ("first.wav", "second.wav")]
    directory_input = getattr(request, "param", None) == "directory"
    for recorded in audio_paths:
        physical = Path(recorded) if directory_input else canonical_output_path(recorded)
        physical.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(physical), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(16000)
            audio.writeframes(b"\x00\x00" * 16)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps({"audio_filepath": path}) + "\n" for path in audio_paths))
    args = {
        "profile": profile, "profile_path": str(profile_path), "model_path": "model",
        "root_audio_dir": str(Path(audio_paths[0]).parent) if directory_input else None,
        "audio_manifest": None if directory_input else str(manifest), "output_root": str(root),
        "batch_size": 1, "checkpoint": True,
    }
    monkeypatch.setattr(runner, "git_identity", dict)
    monkeypatch.setattr(runner, "package_versions", dict)
    destination = root / "transcripts/layout-test_2026_10_23_UTC"
    with monkeypatch.context() as patch:
        patch.setattr(runner, "resolve_transcript_output_dir", lambda **kwargs: destination)
        with pytest.raises(RuntimeError, match="fixture interrupted"):
            runner.run_backend(backend=Backend(interrupt=True), **args)
    old_staging = destination.with_name("." + destination.name + ".in_progress")
    before = json.loads((old_staging / "run_state.json").read_text())
    return old_staging, before, audio_paths, args


@pytest.mark.parametrize("relocate", [False, True])
def test_output_layout_resume_preserves_saved_identity_and_attempts(old_output_checkpoint, relocate):
    old_staging, before, audio_paths, args = old_output_checkpoint
    staging = old_staging
    if relocate:
        staging = canonical_output_path(old_staging)
        staging.parent.mkdir(parents=True, exist_ok=True)
        old_staging.rename(staging)
    input_bytes = Path(args["audio_manifest"]).read_bytes()
    previous_transcript = (staging / "transcriptions.jsonl").read_bytes()
    backend = Backend()
    result = runner.run_backend(backend=backend, resume_run=str(old_staging), **args)
    assert result.parent == staging.with_name(staging.name[1:-len(".in_progress")])
    assert backend.processed == audio_paths[1:]
    assert Path(args["audio_manifest"]).read_bytes() == input_bytes
    assert result.read_bytes().startswith(previous_transcript)
    rows = [json.loads(line) for line in result.read_text().splitlines()]
    assert [row["audio_filepath"] for row in rows] == audio_paths
    after = json.loads((result.parent / "run_state.json").read_text())
    metadata = json.loads((result.parent / "run_metadata.json").read_text())
    assert after["destination"] == before["destination"]
    assert after["profile_sha256"] == before["profile_sha256"]
    assert after["audio_paths_sha256"] == before["audio_paths_sha256"]
    assert after["attempts"][0] == before["attempts"][0]
    assert metadata["attempts"][0] == before["attempts"][0]
    assert metadata["input"]["audio_header_summary"]["files_inspected"] == 2


@pytest.mark.parametrize("invalid", ["outside", "different_run", "already_exists"])
def test_relocated_checkpoint_keeps_destination_safety_checks(old_output_checkpoint, invalid):
    old_staging, before, _audio_paths, args = old_output_checkpoint
    staging = canonical_output_path(old_staging)
    staging.parent.mkdir(parents=True, exist_ok=True)
    old_staging.rename(staging)
    state_path = staging / "run_state.json"
    if invalid == "outside":
        before["destination"] = str(staging.parent.parent / "unrelated/run")
    elif invalid == "different_run":
        before["destination"] = str(Path(before["destination"]).with_name("different_run"))
    else:
        canonical_output_path(before["destination"]).mkdir()
    state_path.write_text(json.dumps(before))
    state_bytes = state_path.read_bytes()
    transcript_bytes = (staging / "transcriptions.jsonl").read_bytes()
    with pytest.raises(ValueError, match="Resume destination"):
        runner.run_backend(backend=Backend(), resume_run=str(old_staging), **args)
    assert state_path.read_bytes() == state_bytes
    assert (staging / "transcriptions.jsonl").read_bytes() == transcript_bytes


def test_relocated_checkpoint_rejects_rewritten_audio_ids(old_output_checkpoint):
    old_staging, _before, audio_paths, args = old_output_checkpoint
    staging = canonical_output_path(old_staging)
    staging.parent.mkdir(parents=True, exist_ok=True)
    old_staging.rename(staging)
    manifest = Path(args["audio_manifest"])
    manifest.write_text("".join(json.dumps({"audio_filepath": str(canonical_output_path(path))}) + "\n"
                                for path in audio_paths))
    state_bytes = (staging / "run_state.json").read_bytes()
    with pytest.raises(ValueError, match="Resume audio input does not match"):
        runner.run_backend(backend=Backend(), resume_run=str(old_staging), **args)
    assert (staging / "run_state.json").read_bytes() == state_bytes


@pytest.mark.parametrize("foreign_root", ["/work/input_output_data/output", "/io/output"])
def test_relocated_checkpoint_resolves_foreign_saved_destination(
    old_output_checkpoint, tmp_path, monkeypatch, foreign_root
):
    old_staging, before, audio_paths, args = old_output_checkpoint
    staging = canonical_output_path(old_staging)
    staging.parent.mkdir(parents=True, exist_ok=True)
    old_staging.rename(staging)
    saved_destination = f"{foreign_root}/transcripts/{Path(before['destination']).name}"
    before["destination"] = saved_destination
    (staging / "run_state.json").write_text(json.dumps(before))
    monkeypatch.setattr(output_paths, "repository_root", lambda: tmp_path)
    backend = Backend()
    result = runner.run_backend(backend=backend, resume_run=str(old_staging), **args)
    after = json.loads((result.parent / "run_state.json").read_text())
    assert after["destination"] == saved_destination
    assert after["audio_paths_sha256"] == before["audio_paths_sha256"]
    assert after["profile_sha256"] == before["profile_sha256"]
    assert after["attempts"][0] == before["attempts"][0]
    assert backend.processed == audio_paths[1:]
    assert [json.loads(line)["audio_filepath"] for line in result.read_text().splitlines()] == audio_paths


@pytest.mark.parametrize("old_output_checkpoint", ["directory"], indirect=True)
def test_root_audio_dir_resume_hash_survives_audio_directory_relocation(old_output_checkpoint):
    old_staging, before, audio_paths, args = old_output_checkpoint
    recorded_audio_root = Path(args["root_audio_dir"])
    physical_audio_root = canonical_output_path(recorded_audio_root)
    physical_audio_root.parent.mkdir(parents=True, exist_ok=True)
    recorded_audio_root.rename(physical_audio_root)
    staging = canonical_output_path(old_staging)
    staging.parent.mkdir(parents=True, exist_ok=True)
    old_staging.rename(staging)
    backend = Backend()
    result = runner.run_backend(backend=backend, resume_run=str(old_staging), **args)
    after = json.loads((result.parent / "run_state.json").read_text())
    assert after["audio_paths_sha256"] == before["audio_paths_sha256"]
    assert after["attempts"][0] == before["attempts"][0]
    assert backend.processed == audio_paths[1:]
    assert [json.loads(line)["audio_filepath"] for line in result.read_text().splitlines()] == audio_paths
