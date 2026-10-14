from copy import deepcopy
from pathlib import Path
import json

import pytest
import yaml

from egra_eval2.leaderboard_context import execution_stack_context, execution_target_label
from inference.onnxruntime.emulator_infer import (
    ANDROID_MODEL_SHA256, LABEL, load_emulator_config, select_pilot,
    task_group, validate_android_evidence, validate_results, AndroidEmulatorBackend,
)
from inference.profile import load_profile
from inference.onnxruntime import emulator_infer

ROOT = Path(__file__).resolve().parents[1]


def config():
    return load_emulator_config(ROOT / "inference/onnxruntime/emulator.yaml")


def evidence():
    return {
        "android_app_executed": True, "physical_device_validated": False,
        "api_level": 36, "app_id": "com.example.nemoasrdemo",
        "onnxruntime_version": "1.22.0", "model_sha256": ANDROID_MODEL_SHA256,
        "vocab_sha256": "vocab", "supported_abis": ["x86_64"],
        "intra_op_threads": 1, "inter_op_threads": 1,
    }


@pytest.mark.parametrize("key,value", [
    ("model_sha256", "wrong-model"), ("vocab_sha256", "wrong-vocab"),
    ("onnxruntime_version", "1.23.2"), ("android_app_executed", False),
    ("android_app_executed", 1), ("physical_device_validated", True),
    ("api_level", 37), ("supported_abis", ["arm64-v8a", "x86_64"]),
])
def test_wrong_android_evidence_cannot_publish_a_real_app_result(key, value):
    observed = evidence()
    observed[key] = value
    with pytest.raises(RuntimeError):
        validate_android_evidence(observed, config(), "vocab")


def test_complete_android_evidence_is_accepted():
    validate_android_evidence(evidence(), config(), "vocab")
    missing = evidence()
    missing.pop("model_sha256")
    with pytest.raises(RuntimeError, match="model_sha256"):
        validate_android_evidence(missing, config(), "vocab")


@pytest.mark.parametrize("key,value", [
    ("workspace", "../outside"), ("emulator_port", 5555),
    ("avd_name", "other;command"), ("api_level", True),
    ("reference_revision", "main"), ("onnxruntime_version", "latest"),
])
def test_invalid_emulator_configuration_is_rejected(tmp_path, key, value):
    values = config()
    values[key] = value
    path = tmp_path / "emulator.yaml"
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    with pytest.raises(ValueError):
        load_emulator_config(path)


def test_results_preserve_text_and_reject_missing_reordered_or_changed_wavs():
    items = [{"audio_filepath": "one.wav", "audio_sha256": "one", "duration": 1.0},
             {"audio_filepath": "two.wav", "audio_sha256": "two", "duration": 2.0}]
    rows = [{**item, "pred_text": "  mtoto ▁anasoma  "} for item in items]
    assert validate_results(rows, items)[0].pred_text == "  mtoto ▁anasoma  "
    for invalid in (rows[:1], list(reversed(rows))):
        with pytest.raises(RuntimeError):
            validate_results(invalid, items)
    changed = deepcopy(rows)
    changed[0]["audio_sha256"] = "modified"
    with pytest.raises(RuntimeError):
        validate_results(changed, items)


def test_pilot_is_limited_and_covers_each_available_task(tmp_path):
    rows = []
    baseline = {}
    for task in ("letters_grid", "passage_passage", "nonwords_isolated", "syllables_grid"):
        for index in range(3):
            path = tmp_path / f"010102_080205_G_{task}_segment{index}.wav"
            path.write_bytes(b"fixture")
            row = {"audio_filepath": str(path), "duration": index + 1}
            rows.append(row)
            baseline[str(path).replace("\\", "/")] = "" if index == 0 else "mtoto"
    selected = select_pilot(rows, 4, baseline)
    assert len(selected) == 4
    assert all("segment1" in row["audio_filepath"] for row in selected)
    assert {Path(row["audio_filepath"]).stem.split("_", 3)[-1].rsplit("_segment", 1)[0] for row in selected} == {
        "letters_grid", "passage_passage", "nonwords_isolated", "syllables_grid"}


@pytest.mark.parametrize("arguments,selected,excluded", [
    ([], 24, True), (["--smoke_test"], 1, True), (["--max_items", "50"], 50, False),
])
def test_cli_defaults_to_limited_validation_and_bounds_android_batches(tmp_path, monkeypatch, arguments, selected, excluded):
    rows = []
    for index in range(50):
        path = tmp_path / f"010102_080205_G_passage_segment{index}.wav"
        path.write_bytes(b"fixture")
        rows.append({"audio_filepath": str(path), "duration": 1.0})
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    backend = type("TestBackend", (), {"workspace": tmp_path, "model_path": tmp_path / "model.int8.onnx"})()
    calls = []
    monkeypatch.setattr(emulator_infer, "AndroidEmulatorBackend", lambda *args: backend)
    monkeypatch.setattr(emulator_infer, "resolve_model_path", lambda profile: backend.model_path)

    def collect(**kwargs):
        calls.append(kwargs)
        return tmp_path / "transcriptions.jsonl"

    monkeypatch.setattr(emulator_infer, "run_backend", collect)
    emulator_infer.main(["--audio_manifest", str(manifest), "--inference_profile",
                        str(ROOT / "inference/onnxruntime/profiles/swahili-exp41-ctc-android-emulator-int8.yaml"), *arguments])
    assert len(calls) == 1
    assert calls[0]["smoke_test"] is excluded
    assert calls[0]["batch_size"] == min(24, selected)
    assert calls[0]["checkpoint"] is (not excluded)
    assert len(Path(calls[0]["audio_manifest"]).read_text().splitlines()) == selected
    assert backend.input_selection["selected_items"] == selected
    assert backend.input_selection["excluded_from_full_run_leaderboards"] is excluded
    if not excluded:
        assert backend.input_selection["selection_policy"] == "original_manifest_order"


def test_full_manifest_order_is_independent_of_proxy_predictions(tmp_path):
    paths = [tmp_path / f"010102_080205_G_{task}_segment1.wav"
             for task in ("passage", "letters_grid", "iso_letter_1")]
    for path in paths:
        path.write_bytes(b"fixture")
    rows = [{"audio_filepath": str(path), "duration": 10 - index} for index, path in enumerate(paths)]
    baseline = {str(path).replace("\\", "/"): "" if index == 0 else "a" for index, path in enumerate(paths)}
    assert select_pilot(rows, 3, baseline) == rows
    assert select_pilot(rows, 100, {}) == rows


@pytest.mark.parametrize("name,group", [
    ("iso_letter_1", "letters_isolated"), ("iso_letter_3", "letters_isolated"),
    ("iso_random_letters4_2", "letters_isolated"), ("letters_grid", "letters_grid"),
    ("non_words_grid", "nonwords_grid"), ("iso_non_word4", "nonwords_isolated"),
    ("iso_random_nw_jami", "nonwords_isolated"), ("iso_syllable3_2", "syllables_isolated"),
    ("random_syl12_3", "syllables_isolated"), ("syllables_grid_3", "syllables_grid"),
    ("passage25", "passage_passage"),
])
def test_item_numbers_do_not_split_task_categories(name, group):
    assert task_group(f"010102_080205_G_{name}_segment1.wav") == group


@pytest.mark.parametrize("intact", [True, False])
def test_binary_transfer_checks_private_copy_before_accepting_success(tmp_path, monkeypatch, intact):
    backend = object.__new__(AndroidEmulatorBackend)
    backend.workspace = tmp_path
    import hashlib
    from subprocess import CompletedProcess
    contents = b"complete-wav\x00\r\n\xff"
    calls = []

    def adb(*args, **kwargs):
        calls.append(args)
        if args[0] == "push":
            assert Path(args[1]).read_bytes() == contents
        observed = contents if intact else contents[:3]
        output = hashlib.sha256(observed).hexdigest().encode() if "sha256sum" in args else b""
        return CompletedProcess(args, 0, output, b"")

    monkeypatch.setattr(backend, "adb_command", adb)
    if intact:
        backend.write_device_file("files/evaluation_ab/00000.wav", contents)
    else:
        with pytest.raises(RuntimeError, match="checksum mismatch"):
            backend.write_device_file("files/evaluation_ab/00000.wav", contents)
    assert calls[0][0] == "push"
    assert "cp" in calls[1] and "sha256sum" in calls[2]
    assert calls[-1][:3] == ("shell", "rm", "-f")
    assert not list(tmp_path.iterdir())


def test_emulator_profile_and_reporting_cannot_be_confused_with_pc_proxy():
    profile = load_profile(ROOT / "inference/onnxruntime/profiles/swahili-exp41-ctc-android-emulator-int8.yaml")
    assert profile.adapter == "android_app"
    assert profile.pipeline_contract.execution_stack == "android_app_on_emulator"
    assert execution_target_label(profile.to_dict(), {}, {}) == "android-emulator-unverified"
    label, verified = execution_stack_context(profile.to_dict(), {}, {})
    assert not verified
    assert "execution not verified" in label
    metadata = {"inference_adapter": {"android_app_executed": True,
                "execution_platform": "android_emulator", "onnxruntime_version": "1.22.0"}}
    assert execution_target_label(profile.to_dict(), metadata, {}) == "android-emulator"
    label, verified = execution_stack_context(profile.to_dict(), metadata, {})
    assert verified and LABEL in label


@pytest.fixture
def finalized_android_resume(tmp_path, monkeypatch):
    from inference import runner
    from inference.contracts import TranscriptionResult

    class Backend:
        def __init__(self):
            self.executed = False

        def transcribe_batch(self, paths):
            self.executed = True
            return [TranscriptionResult(path, 1.0, "test") for path in paths]

        def metadata(self):
            return {"inference_library": "onnxruntime", "adapter": "android_app",
                    "execution_platform": "android_emulator", "android_app_executed": self.executed,
                    "onnxruntime_version": "1.22.0" if self.executed else None}

        def close(self):
            pass

    profile_path = ROOT / "inference/onnxruntime/profiles/swahili-exp41-ctc-android-emulator-int8.yaml"
    profile = load_profile(profile_path)
    manifest = tmp_path / "input.jsonl"
    manifest.write_text(json.dumps({"audio_filepath": "example.wav"}) + "\n", encoding="utf-8")
    monkeypatch.setattr(runner, "git_identity", lambda: {})
    monkeypatch.setattr(runner, "package_versions", lambda: {})

    def interrupt_after_last_batch(paths):
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "summarize_wav_headers", interrupt_after_last_batch)
    arguments = dict(profile=profile, profile_path=str(profile_path), model_path="model.int8.onnx",
                     model_identity={"kind": "file"}, root_audio_dir=None, audio_manifest=str(manifest),
                     output_root=str(tmp_path / "output"), batch_size=24, checkpoint=True)
    with pytest.raises(KeyboardInterrupt):
        runner.run_backend(backend=Backend(), **arguments)
    checkpoint = next((tmp_path / "output").rglob("run_state.json")).parent
    monkeypatch.setattr(runner, "summarize_wav_headers", lambda paths: {})
    result = runner.run_backend(backend=Backend(), resume_run=str(checkpoint), **arguments)
    metadata = json.loads((result.parent / "run_metadata.json").read_text(encoding="utf-8"))
    return profile.to_dict(), metadata


def test_finalization_only_resume_uses_prior_android_evidence_without_changing_attempts(finalized_android_resume):
    profile, metadata = finalized_android_resume
    assert metadata["inference_adapter"]["android_app_executed"] is False
    assert metadata["attempts"][0]["inference_adapter"]["android_app_executed"] is True
    assert metadata["attempts"][-1]["completed_items"] == 0
    before = deepcopy(metadata)
    label, verified = execution_stack_context(profile, metadata, {})
    assert verified and "ONNX Runtime Android 1.22.0" in label
    assert execution_target_label(profile, metadata, {}) == "android-emulator"
    assert metadata == before


@pytest.mark.parametrize("attempt_index,key,value", [
    (-1, "completed_items", 1),
    (-1, "start_item", 0),
    (0, "observations_complete", False),
    (0, "inference_adapter", {"android_app_executed": False, "execution_platform": "android_emulator"}),
    (0, "inference_adapter", {"android_app_executed": True, "execution_platform": "pc_proxy"}),
])
def test_resume_does_not_reuse_missing_or_inapplicable_android_evidence(
    finalized_android_resume, attempt_index, key, value
):
    profile, metadata = finalized_android_resume
    metadata["attempts"][attempt_index][key] = value
    assert execution_stack_context(profile, metadata, {})[1] is False
    assert execution_target_label(profile, metadata, {}) == "android-emulator-unverified"
