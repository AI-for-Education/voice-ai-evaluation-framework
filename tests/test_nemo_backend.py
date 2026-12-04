from __future__ import annotations

from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from inference.profile import parse_profile
from inference.runtimes.nemo import backend as nemo_backend
from inference.runtimes.nemo.backend import NemoBackend
from inference.runtimes.nemo.infer import parse_args


def _profile():
    return parse_profile(
        {
            "profile_schema_version": 2,
            "inference_setup_id": "nemo-characterization",
            "inference_library": "nemo",
            "adapter": "nemo",
            "artifact": "model.nemo",
            "decoding": {"strategy": "ctc"},
        }
    )


def test_nemo_backend_preserves_order_and_writes_read_errors(monkeypatch) -> None:
    backend = NemoBackend.__new__(NemoBackend)
    backend.profile = _profile()
    backend.model = object()
    backend.override_cfg = object()

    good_paths = {"first.wav": 1.25, "second.wav": 2.5}

    def fake_load(path: str, target_sr: int):
        if path == "unreadable.wav":
            raise RuntimeError("cannot decode")
        return np.zeros(16, dtype=np.float32), target_sr, good_paths[path], False

    monkeypatch.setattr(nemo_backend, "load_audio_and_resample", fake_load)
    monkeypatch.setattr(
        nemo_backend,
        "transcribe_batches",
        lambda **kwargs: [" KWANZA ", "pili"],
    )

    rows = backend.transcribe_batch(["first.wav", "unreadable.wav", "second.wav"])

    assert [row.audio_filepath for row in rows] == [
        "first.wav",
        "unreadable.wav",
        "second.wav",
    ]
    assert [row.pred_text for row in rows] == ["KWANZA", "", "pili"]
    assert rows[0].duration == 1.25
    assert rows[1].duration == 0.0
    assert rows[1].error == "failed_to_read_audio: cannot decode"
    assert rows[2].duration == 2.5


def test_nemo_backend_turns_batch_failure_into_one_error_per_input(
    monkeypatch,
) -> None:
    backend = NemoBackend.__new__(NemoBackend)
    backend.profile = _profile()
    backend.model = object()
    backend.override_cfg = object()

    monkeypatch.setattr(
        nemo_backend,
        "load_audio_and_resample",
        lambda path, target_sr: (
            np.zeros(16, dtype=np.float32),
            target_sr,
            1.0,
            False,
        ),
    )

    def fail_transcription(**kwargs):
        raise RuntimeError("model failed")

    monkeypatch.setattr(nemo_backend, "transcribe_batches", fail_transcription)

    rows = backend.transcribe_batch(["one.wav", "two.wav"])

    assert len(rows) == 2
    assert all(row.pred_text == "" for row in rows)
    assert all(row.error == "inference_failed: model failed" for row in rows)


def test_nemo_backend_keeps_preparation_failure_local_to_its_input(monkeypatch) -> None:
    backend = NemoBackend.__new__(NemoBackend)
    backend.model = object()
    backend.override_cfg = object()
    monkeypatch.setattr(
        nemo_backend,
        "load_audio_and_resample",
        lambda path, target_sr: (np.zeros(16, dtype=np.float32), target_sr, 1.0, True),
    )
    attempts = 0

    def prepare(audio, sample_rate, *, was_resampled):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("conversion failed")
        return audio

    monkeypatch.setattr(nemo_backend, "prepare_audio_in_memory", prepare)
    monkeypatch.setattr(nemo_backend, "transcribe_batches", lambda **kwargs: ["moja"])

    rows = backend.transcribe_batch(["bad.wav", "good.wav"])

    assert rows[0].error == "failed_to_prepare_audio: conversion failed"
    assert rows[0].duration == 1.0
    assert rows[1].pred_text == "moja"
    assert rows[1].error is None


@pytest.mark.parametrize("debug", [False, True])
@pytest.mark.parametrize("outcome", ["success", "failure", "count_mismatch"])
def test_nemo_prepares_audio_without_disk_storage(
    monkeypatch, tmp_path: Path, debug: bool, outcome: str
) -> None:
    class FakeModel:
        def to(self, device):
            return self

        def eval(self):
            return self

        def get_transcribe_config(self):
            return SimpleNamespace()

    model = FakeModel()
    monkeypatch.setattr(nemo_backend, "torch", object())
    monkeypatch.setattr(
        nemo_backend,
        "ASRModel",
        SimpleNamespace(restore_from=lambda *args, **kwargs: model),
    )
    monkeypatch.setattr(nemo_backend, "configure_execution", lambda workers: ("cpu", 0))
    monkeypatch.setattr(nemo_backend, "configure_decoding_strategy", lambda *args, **kwargs: None)
    requested_tmp = tmp_path / "must-not-be-created"
    backend = NemoBackend(
        profile=_profile(),
        model_path="model.nemo",
        batch_size=2,
        tmp_dir=requested_tmp,
        debug=debug,
    )

    original = np.array([-1.2, -0.123456, 0, 0.123456, 1.2], dtype=np.float32)
    native = np.array([-0.123456, 0.123456], dtype=np.float32)
    # Compare with the former default WAV encoding, entirely in memory.
    with BytesIO() as legacy_wav:
        sf.write(legacy_wav, original, 16000, format="WAV")
        legacy_wav.seek(0)
        expected_resampled, _ = sf.read(legacy_wav, dtype="float32")

    def fake_load(path, target_sr):
        if path == "unreadable.wav":
            raise RuntimeError("cannot decode")
        audio = original if path == "resampled.wav" else native
        return audio, target_sr, 1.0, path == "resampled.wav"

    monkeypatch.setattr(nemo_backend, "load_audio_and_resample", fake_load)
    real_write = sf.write

    def memory_only_write(destination, *args, **kwargs):
        assert isinstance(destination, BytesIO), "audio must never be written to a file"
        return real_write(destination, *args, **kwargs)

    monkeypatch.setattr(sf, "write", memory_only_write)

    def transcribe(*, model, audio, override_cfg):
        assert len(audio) == 2
        assert all(isinstance(waveform, np.ndarray) for waveform in audio)
        np.testing.assert_array_equal(audio[0], expected_resampled)
        np.testing.assert_array_equal(audio[1], native)
        if outcome == "failure":
            raise RuntimeError("model failed")
        return ["moja", "mbili"] if outcome == "success" else ["moja"]

    monkeypatch.setattr(nemo_backend, "transcribe_batches", transcribe)
    rows = backend.transcribe_batch(["resampled.wav", "unreadable.wav", "native.wav"])

    assert [row.audio_filepath for row in rows] == [
        "resampled.wav", "unreadable.wav", "native.wav"
    ]
    assert rows[1].error == "failed_to_read_audio: cannot decode"
    if outcome == "success":
        assert [row.pred_text for row in rows] == ["moja", "", "mbili"]
    elif outcome == "failure":
        assert rows[0].error == rows[2].error == "inference_failed: model failed"
    else:
        assert rows[0].error == rows[2].error
        assert "expected 2, got 1" in rows[0].error
    assert not requested_tmp.exists()
    assert list(tmp_path.iterdir()) == []
    assert backend.metadata()["audio_storage"] == "memory"


def test_nemo_transcribe_batches_passes_arrays_and_preserves_order(monkeypatch) -> None:
    monkeypatch.setattr(nemo_backend, "torch", SimpleNamespace(no_grad=nullcontext))
    monkeypatch.setattr(nemo_backend, "ASRModel", object())
    waveforms = [np.full(index + 1, index, dtype=np.float32) for index in range(3)]
    override_cfg = SimpleNamespace(batch_size=2)
    calls = []

    class FakeModel:
        def eval(self):
            return self

        def transcribe(self, *, audio, override_config):
            assert override_config is override_cfg
            calls.append(audio)
            return [SimpleNamespace(text=str(int(samples[0]))) for samples in audio]

    predictions = nemo_backend.transcribe_batches(FakeModel(), waveforms, override_cfg)

    assert predictions == ["0", "1", "2"]
    assert [len(batch) for batch in calls] == [2, 1]
    assert all(
        actual is expected
        for actual, expected in zip([sample for batch in calls for sample in batch], waveforms)
    )


def test_nemo_cli_accepts_legacy_audio_storage_flags_without_enabling_storage() -> None:
    args = parse_args([
        "--inference_profile", "profile.yaml", "--root_audio_dir", "audio",
        "--tmp_dir", "unused", "--debug",
    ])

    assert args.tmp_dir == "unused"
    assert args.debug is True


def test_nemo_metadata_records_effective_decoder_and_override_config() -> None:
    backend = NemoBackend.__new__(NemoBackend)
    backend.profile = _profile()
    backend._model_class = "EncDecCTCModel"
    backend.device = "cuda:0"
    backend._effective_decoder_type = "ctc"
    backend._effective_decoding_config = {"strategy": "greedy_batch"}
    backend._transcribe_override_config = {"batch_size": 4, "num_workers": 0}
    backend.num_workers = 0

    metadata = backend.metadata()

    assert metadata["effective_decoder_type"] == "ctc"
