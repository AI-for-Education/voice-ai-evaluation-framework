"""Protect original speech and duration boundary semantics during scoping."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

from scripts.maintenance.commands.diagnostics.audit_audio_durations import (
    chunk_scope,
    read_audio_headers,
    scope_policy,
    validate_register,
    write_scope,
)

ROOT = Path(__file__).resolve().parents[1]
REGISTER = ROOT / "src/inference/evidence/audio_duration_requirements.yaml"


def test_reviewed_register_covers_every_current_profile():
    register = yaml.safe_load(REGISTER.read_text(encoding="utf-8"))
    profiles = validate_register(register)
    assert set(profiles) == set(register["profiles"])
    del register["profiles"][next(iter(profiles))]
    with pytest.raises(ValueError, match="coverage differs"):
        validate_register(register)


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"], ids=["lf", "crlf"])
def test_register_accepts_checkout_newlines_but_rejects_content_changes(tmp_path, newline):
    register = yaml.safe_load(REGISTER.read_text(encoding="utf-8"))
    evidence_paths = {
        evidence["path"]
        for policy in register["policies"].values()
        for evidence in policy.get("implementation_evidence", [])
    }
    profile_paths = {entry["path"] for entry in register["profiles"].values()}
    for relative in evidence_paths | profile_paths:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / relative).read_text(encoding="utf-8").encode("utf-8").replace(b"\n", newline))

    assert set(validate_register(register, tmp_path)) == set(register["profiles"])
    profile_path = tmp_path / min(profile_paths)
    profile_path.write_bytes(profile_path.read_bytes() + b"# changed profile\n")
    with pytest.raises(ValueError, match="Profile changed since duration review"):
        validate_register(register, tmp_path)

    implementation_path = tmp_path / min(evidence_paths)
    implementation_path.write_bytes(implementation_path.read_bytes() + b"# changed implementation\n")
    with pytest.raises(ValueError, match="Duration implementation changed since review"):
        validate_register(register, tmp_path)


def test_scope_uses_wav_frames_and_only_corrects_duration_in_a_copy(tmp_path):
    audio = tmp_path / "tiny.wav"
    sf.write(audio, np.zeros(19456, dtype=np.float32), 8000, subtype="PCM_16")
    original = {"audio_filepath": str(audio), "duration": 80.256, "ref_text": "original reference", "can_text": "canonical reference", "pred_text": "existing answer"}
    manifest = tmp_path / "source.jsonl"
    manifest.write_bytes((json.dumps(original) + "\r\n").encode("utf-8"))
    original_manifest_bytes, original_audio_bytes = manifest.read_bytes(), audio.read_bytes()
    register = {"manifest_duration_tolerance_seconds": 0.01, "profiles": {}, "policies": {}}
    report = write_scope(register, REGISTER, manifest, tmp_path / "scope")
    assert report["source_manifest_sha256"] == hashlib.sha256(original_manifest_bytes).hexdigest()
    assert report["maximum_actual_seconds"] == 2.432
    assert report["counts_above_seconds"]["30"] == 0
    corrected = json.loads((tmp_path / "scope/ref_manifest.actual_durations.jsonl").read_text(encoding="utf-8"))
    assert corrected == {**original, "duration": 2.432}
    assert manifest.read_bytes() == original_manifest_bytes
    assert audio.read_bytes() == original_audio_bytes


@pytest.mark.parametrize("absolute_key", [False, True], ids=["explicit-root-relative", "absolute"])
def test_scope_reads_relocated_audio_without_changing_saved_ids(tmp_path, monkeypatch, absolute_key):
    workspace = tmp_path / "selected-root"
    dataset = "heldout_combined_fixed_20260525"
    relative = Path("input_output_data/input") / dataset / "child/task.wav"
    physical = workspace / "input_output_data/input/01_raw/sw_tz_child_egra" / dataset / "child/task.wav"
    physical.parent.mkdir(parents=True)
    sf.write(physical, np.zeros(8000, dtype=np.float32), 8000, subtype="PCM_16")
    recorded = str(workspace / relative) if absolute_key else relative.as_posix()
    original = {"audio_filepath": recorded, "duration": 9.0, "ref_text": "synthetic reference"}
    manifest = tmp_path / "saved.jsonl"
    manifest.write_text(json.dumps(original) + "\n", encoding="utf-8")
    manifest_bytes, audio_bytes = manifest.read_bytes(), physical.read_bytes()
    outside = tmp_path / "unrelated-cwd"
    outside.mkdir()
    monkeypatch.chdir(outside)

    records, originals = read_audio_headers(manifest, workspace, 0.01)

    assert records[0]["audio_filepath"] == recorded
    assert records[0]["actual_duration_seconds"] == 1.0
    assert records[0]["sample_frames"] == 8000
    assert records[0]["duration_label_requires_correction"] is True
    assert originals == [original]
    assert manifest.read_bytes() == manifest_bytes
    assert physical.read_bytes() == audio_bytes


def test_chunk_slicing_keeps_a_short_last_piece_and_no_empty_boundary_chunk():
    records = [{"audio_filepath": "exact.wav", "sample_frames": 240000, "sample_rate_hz": 8000}, {"audio_filepath": "tail.wav", "sample_frames": 240220, "sample_rate_hz": 8000}]
    scope = chunk_scope(records, 30)
    assert scope["source_files_requiring_multiple_calls"] == 1
    assert scope["candidates"] == [{"audio_filepath": "tail.wav", "chunks": 2, "last_chunk_seconds": 0.0275}]
    assert scope["last_chunks_under_half_second"] == 1


def test_official_window_is_not_a_whole_file_failure_and_unknown_is_not_unlimited():
    register = yaml.safe_load(REGISTER.read_text(encoding="utf-8"))
    rows = [{"audio_filepath": "40s.wav", "sample_frames": 320000, "sample_rate_hz": 8000, "actual_duration_seconds": 40}]
    result = scope_policy(register["policies"]["whisper_native"], {"audio": None, "long_form": {"threshold_seconds": 30}}, rows)
    assert result["original_files_above_single_call_window_or_guidance"] == 1
    assert result["native_long_form"]["files_routed_long_form"] == 1
    assert result["automatic_rerun_order"] is False
    omni = scope_policy(register["policies"]["omnilingual_limited"], {}, rows)
    assert omni["original_files_above_single_call_window_or_guidance"] == 0
    remote = scope_policy(register["policies"]["remote_chirp"], {}, rows)
    assert remote["official_maximum_seconds"] is None
    assert remote["original_files_above_single_call_window_or_guidance"] is None
