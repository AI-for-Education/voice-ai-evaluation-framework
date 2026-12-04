from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from inference.runtimes.multimodal import infer as multimodal_infer
from inference.runtimes.nemo import infer as nemo_infer
from inference.runtimes.omnilingual import infer as omnilingual_infer
from inference.runtimes.onnxruntime import infer as onnxruntime_infer
from inference.runtimes.sherpa_onnx import infer as sherpa_infer
from inference.runtimes.torch import infer as torch_infer
from inference.runtimes.transformers import infer as transformers_infer


def _load_eval_manifest(path: Path) -> pd.DataFrame:
    from evaluate.pipeline import load_eval_manifest

    return load_eval_manifest(
        str(path),
        audio_key="audio_filepath",
        ref_key="ref_text",
        can_key="can_text",
        hyp_key="pred_text",
        logger=logging.getLogger("test"),
    )


@pytest.mark.parametrize(
    "parse_args",
    [
        multimodal_infer.parse_args,
        nemo_infer.parse_args,
        omnilingual_infer.parse_args,
        onnxruntime_infer.parse_args,
        sherpa_infer.parse_args,
        torch_infer.parse_args,
        transformers_infer.parse_args,
    ],
)
def test_inference_launchers_require_inference_profile(parse_args) -> None:
    with pytest.raises(SystemExit) as exc_info:
        parse_args(
            [
                "--root_audio_dir",
                "audio",
                "--output_root",
                "output",
            ]
        )
    assert exc_info.value.code == 2


@pytest.mark.parametrize(
    "parse_args",
    [
        multimodal_infer.parse_args,
        nemo_infer.parse_args,
        omnilingual_infer.parse_args,
        onnxruntime_infer.parse_args,
        sherpa_infer.parse_args,
        torch_infer.parse_args,
        transformers_infer.parse_args,
    ],
)
def test_inference_launchers_default_to_standard_output_base(parse_args) -> None:
    args = parse_args(
        [
            "--inference_profile",
            "profile.yaml",
            "--root_audio_dir",
            "audio",
            "--smoke_test",
        ]
    )

    assert args.output_root == "input_output_data/output"
    assert args.smoke_test is True


def test_sherpa_launcher_provider_override_defaults_to_auto() -> None:
    common = [
        "--inference_profile",
        "profile.yaml",
        "--root_audio_dir",
        "audio",
    ]

    assert sherpa_infer.parse_args(common).provider == "auto"
    assert sherpa_infer.parse_args([*common, "--provider", "cpu"]).provider == "cpu"


@pytest.mark.parametrize(
    "parse_args",
    [omnilingual_infer.parse_args, transformers_infer.parse_args],
)
def test_long_local_launchers_accept_resume_checkpoint(parse_args) -> None:
    args = parse_args(
        [
            "--inference_profile",
            "profile.yaml",
            "--root_audio_dir",
            "audio",
            "--resume_run",
            ".run.in_progress",
        ]
    )

    assert args.resume_run == ".run.in_progress"


@pytest.mark.parametrize(
    ("provider_args", "expected_provider"),
    [([], None), (["--provider", "cpu"], "cpu")],
)
def test_sherpa_launcher_forwards_provider_override(
    monkeypatch,
    tmp_path: Path,
    provider_args: list[str],
    expected_provider: str | None,
) -> None:
    observed: dict[str, object] = {}
    profile = object()

    monkeypatch.setattr(sherpa_infer, "load_profile", lambda *args, **kwargs: profile)
    monkeypatch.setattr(sherpa_infer, "resolve_model_path", lambda loaded: tmp_path)

    def fake_backend(loaded_profile, model_path, **kwargs):
        observed.update(kwargs)
        return object()

    monkeypatch.setattr(sherpa_infer, "SherpaOnnxOnlineTransducerBackend", fake_backend)
    monkeypatch.setattr(
        sherpa_infer,
        "run_backend",
        lambda **kwargs: tmp_path / "transcripts",
    )

    sherpa_infer.main(
        [
            "--inference_profile",
            "profile.yaml",
            "--root_audio_dir",
            "audio",
            *provider_args,
        ]
    )

    assert observed["provider"] == expected_provider


@pytest.mark.parametrize(
    "module",
    [
        multimodal_infer,
        nemo_infer,
        omnilingual_infer,
        onnxruntime_infer,
        sherpa_infer,
        torch_infer,
        transformers_infer,
    ],
)
def test_invalid_batch_size_fails_before_profile_or_model_loading(
    monkeypatch,
    module,
) -> None:
    monkeypatch.setattr(
        module,
        "load_profile",
        lambda *args, **kwargs: pytest.fail("profile/model loading must not start"),
    )
    with pytest.raises(SystemExit, match="--batch_size must be at least 1"):
        module.main(
            [
                "--inference_profile",
                "profile.yaml",
                "--root_audio_dir",
                "audio",
                "--output_root",
                "output",
                "--batch_size",
                "0",
            ]
        )


def test_transformers_launcher_rejects_wrong_library_before_backend_creation(
    monkeypatch,
    tmp_path: Path,
) -> None:
    profile_path = tmp_path / "nemo.yaml"
    profile_path.write_text(
        yaml.safe_dump(
            {
                "profile_schema_version": 2,
                "inference_setup_id": "wrong-library",
                "inference_library": "nemo",
                "adapter": "nemo",
                "artifact": "model.nemo",
                "language": "sw",
                "task": "transcribe",
                "output_units": "orthographic",
                "decoding": {"strategy": "ctc"},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        transformers_infer,
        "create_backend",
        lambda *args, **kwargs: pytest.fail("backend creation must not start"),
    )

    with pytest.raises(SystemExit, match="expected 'transformers'"):
        transformers_infer.main(
            [
                "--inference_profile",
                str(profile_path),
                "--root_audio_dir",
                str(tmp_path),
                "--output_root",
                str(tmp_path / "output"),
            ]
        )


def test_nemo_launcher_rejects_missing_artifact_before_backend_creation(
    monkeypatch,
    tmp_path: Path,
) -> None:
    profile_path = tmp_path / "nemo.yaml"
    profile_path.write_text(
        yaml.safe_dump(
            {
                "profile_schema_version": 2,
                "inference_setup_id": "missing-model",
                "inference_library": "nemo",
                "adapter": "nemo",
                "artifact": "missing.nemo",
                "language": "sw",
                "task": "transcribe",
                "output_units": "orthographic",
                "decoding": {"strategy": "ctc"},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        nemo_infer,
        "NemoBackend",
        lambda *args, **kwargs: pytest.fail("backend creation must not start"),
    )

    with pytest.raises(SystemExit, match="Model artifact not found"):
        nemo_infer.main(
            [
                "--inference_profile",
                str(profile_path),
                "--root_audio_dir",
                str(tmp_path),
                "--output_root",
                str(tmp_path / "output"),
            ]
        )


def test_evaluation_output_defaults_follow_transcript_run() -> None:
    from evaluate.inputs.build_manifest import _default_evaluation_root as manifest_root
    from evaluate.pipeline import _default_evaluation_root as evaluation_root

    run_name = "bookbot-orthographic-ctc_2026_08_12_13_14_15"
    normal_transcript = (
        Path("input_output_data")
        / "output"
        / "01_infer"
        / "transcripts"
        / run_name
        / "transcriptions.jsonl"
    )
    smoke_transcript = (
        Path("input_output_data")
        / "output"
        / "90_checks"
        / "smoke_tests"
        / "01_infer"
        / "transcripts"
        / run_name
        / "transcriptions.jsonl"
    )

    normal_evaluation = (
        Path("input_output_data") / "output" / "02_evaluate" / "evaluations" / run_name
    )
    smoke_evaluation = (
        Path("input_output_data")
        / "output"
        / "90_checks"
        / "smoke_tests"
        / "02_evaluate"
        / "evaluations"
        / run_name
    )

    assert manifest_root([str(normal_transcript)]) == normal_evaluation
    assert manifest_root([str(smoke_transcript)]) == smoke_evaluation
    assert evaluation_root(
        str(normal_evaluation / "manifests" / "ref_manifest.clean.jsonl")
    ) == normal_evaluation
    assert evaluation_root(
        str(smoke_evaluation / "manifests" / "ref_manifest.clean.jsonl")
    ) == smoke_evaluation


@pytest.mark.parametrize("other_scope,other_run", [
    ("output", "another_run"), ("another_output", "model_run"),
])
def test_manifest_join_rejects_different_inference_runs(tmp_path, other_scope, other_run):
    from evaluate.inputs.build_manifest import _default_evaluation_root

    first = tmp_path / "output/01_infer/transcripts/model_run/transcriptions.jsonl"
    second = tmp_path / other_scope / "01_infer/transcripts" / other_run / "transcriptions.jsonl"
    with pytest.raises(SystemExit, match="one inference run"):
        _default_evaluation_root([str(first), str(second)])


def test_manifest_join_accepts_relative_and_absolute_paths_to_the_same_run(tmp_path, monkeypatch):
    from evaluate.inputs.build_manifest import _default_evaluation_root

    monkeypatch.chdir(tmp_path)
    transcript = Path("output/01_infer/transcripts/model_run/transcriptions.jsonl")
    expected = Path("output/02_evaluate/evaluations/model_run")
    assert _default_evaluation_root([str(transcript), str(tmp_path / transcript)]) == expected


@pytest.mark.parametrize("option", [
    "--output_root", "--output_dir", "--manifest_raw_out", "--manifest_clean_out",
])
def test_manifest_join_rejects_output_overrides(monkeypatch, capsys, option):
    from evaluate.inputs.build_manifest import parse_args

    monkeypatch.setattr(sys, "argv", [
        "build_manifest", "--dataset_root", "dataset", option, "custom destination",
    ])
    with pytest.raises(SystemExit) as error:
        parse_args()
    assert error.value.code == 2
    assert f"unrecognized arguments: {option}" in capsys.readouterr().err


def test_openrouter_reads_relocated_wav_without_reencoding(tmp_path):
    import base64
    import wave

    from contracts.output_paths import canonical_output_path
    from inference.runtimes.openrouter.backend import _prepare_wav

    recorded = tmp_path / "input_output_data/output/experiments/dataset/audio_segments/sample.wav"
    physical = canonical_output_path(recorded)
    physical.parent.mkdir(parents=True)
    with wave.open(str(physical), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x00\x00" * 16)
    prepared = _prepare_wav(str(recorded))
    assert prepared.duration_seconds == pytest.approx(0.001)
    assert base64.b64decode(prepared.base64_data) == physical.read_bytes()


def test_manifest_pipeline_accepts_current_manifest_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from evaluate.inputs.build_manifest import parse_args

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate.inputs.build_manifest.py",
            "--dataset_root",
            "dataset",
            "--audio_manifest",
            "segments.jsonl",
            "--prediction_manifest",
            "predictions.jsonl",
        ],
    )

    args = parse_args()

    assert args.audio_manifest == "segments.jsonl"
    assert args.prediction_manifests == ["predictions.jsonl"]



def test_supplied_prediction_manifest_replaces_stale_base_hypotheses() -> None:
    from evaluate.inputs.build_manifest import _attach_authoritative_hypotheses

    raw = pd.DataFrame(
        [
            {"audio_filepath": "audio/a.wav", "pred_text": "stale a"},
            {"audio_filepath": "audio/b.wav", "pred_text": "stale b"},
            {"audio_filepath": "audio/c.wav", "pred_text": "stale c"},
        ]
    )
    supplied = pd.DataFrame(
        [
            {
                "audio_path": "audio/a.wav",
                "audio_name": "a.wav",
                "audio_stem": "a",
                "hyp_text": "fresh a",
            },
            {
                "audio_path": "audio/c.wav",
                "audio_name": "c.wav",
                "audio_stem": "c",
                "hyp_text": "nan",
            },
        ]
    )

    result = _attach_authoritative_hypotheses(
        raw,
        supplied,
        match_on="stem",
        logger=logging.getLogger("test"),
    )

    assert result["pred_text"].tolist() == ["fresh a", "", "nan"]


def test_eval_manifest_rejects_corrupted_reference_text(tmp_path: Path) -> None:
    manifest = tmp_path / "corrupt.jsonl"
    manifest.write_text(
        '{"audio_filepath":"a.wav","ref_text":"safi","can_text":"ng\ufffdambo","pred_text":"hyp"}\n',
        encoding="utf-8",
    )

    with pytest.raises(SystemExit, match="Reference integrity check failed"):
        _load_eval_manifest(manifest)


def test_eval_manifest_allows_ipa_and_corrupted_model_output(tmp_path: Path) -> None:
    ipa_ref = "\u014b\u0261ombe"
    model_output = "model\ufffdoutput"
    manifest = tmp_path / "valid.jsonl"
    manifest.write_text(
        '{"audio_filepath":"a.wav","ref_text":"'
        + ipa_ref
        + '","can_text":"ngombe","pred_text":"'
        + model_output
        + '"}\n',
        encoding="utf-8",
    )

    result = _load_eval_manifest(manifest)

    assert result.loc[0, "manifest_ref_text"] == ipa_ref
    assert result.loc[0, "manifest_hyp_text"] == model_output
