"""Synthetic coverage for NeMo offline manifests across output relocation."""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import pytest
from praatio import textgrid

from contracts.output_paths import canonical_output_path, resolve_output_path
from evaluate.inputs import make_nemo_manifests


@pytest.mark.parametrize("relocate", [False, True])
def test_nemo_manifest_reads_preserve_audio_ids_and_output_destinations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, relocate: bool
) -> None:
    def physical_path(path: Path) -> Path:
        return canonical_output_path(path) if relocate else path

    root = tmp_path / "input_output_data/output"
    dataset = root / "experiments/fixture"
    textgrids = dataset / "textgrids"
    physical_path(textgrids).mkdir(parents=True)
    grid = textgrid.Textgrid()
    grid.addTier(textgrid.IntervalTier("child", [(0, 1, "reference fixture")], 0, 1))
    grid.save(str(physical_path(textgrids / "fixture.TextGrid")), format="long_textgrid", includeBlankSpaces=True)
    egra_csv = dataset / "egra.csv"
    with physical_path(egra_csv).open("w", encoding="utf-8", newline="") as stream:
        row = {
            "learner_id": "learner",
            "audio_file": "fixture.wav",
            "textgrid": "fixture.TextGrid",
            "audio_type": "passage_num1",
            "canonical_text": "fallback fixture",
        }
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    passages_csv = dataset / "passages.csv"
    physical_path(passages_csv).write_text("1,canonical fixture\n", encoding="utf-8")
    audio_root = dataset / "audio"
    recorded_audio = (audio_root / "learner/fixture.wav").as_posix()
    prediction_manifest = root / "transcripts/run/transcriptions.jsonl"
    physical_path(prediction_manifest).parent.mkdir(parents=True)
    physical_path(prediction_manifest).write_text(
        json.dumps({"audio_filepath": recorded_audio, "pred_text": "prediction fixture"}) + "\n",
        encoding="utf-8",
    )
    originals = {
        path: physical_path(path).read_bytes()
        for path in (egra_csv, passages_csv, textgrids / "fixture.TextGrid", prediction_manifest)
    }
    # Explicit old-shaped destinations remain exact, even after source relocation.
    out_ref = root / "evaluations/custom/ref.jsonl"
    out_can = root / "evaluations/custom/can.jsonl"
    monkeypatch.setattr(sys, "argv", [
        "make_nemo_manifests",
        "--egra_csv", str(egra_csv),
        "--passages_csv", str(passages_csv),
        "--textgrids_dir", str(textgrids),
        "--audio_root", str(audio_root),
        "--nemo_hyp_manifest", str(prediction_manifest),
        "--out_ref", str(out_ref),
        "--out_can", str(out_can),
    ])

    make_nemo_manifests.main()

    for output, expected_text in ((out_ref, "reference fixture"), (out_can, "canonical fixture")):
        assert [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()] == [
            {"audio_filepath": recorded_audio, "text": expected_text, "pred_text": "prediction fixture"}
        ]
        assert not canonical_output_path(output).exists()
    for recorded, content in originals.items():
        assert resolve_output_path(recorded).read_bytes() == content


@pytest.mark.parametrize("boundary", ["01_raw", "02_prepared"])
@pytest.mark.parametrize("explicit_output", [False, True])
def test_nemo_dataset_defaults_use_prepared_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    boundary: str,
    explicit_output: bool,
) -> None:
    input_root = tmp_path / "input_output_data/input"
    dataset_name = "dataset with spaces"
    collection = "synthetic collection"
    raw = input_root / "01_raw" / collection / dataset_name
    prepared = input_root / "02_prepared" / collection / dataset_name
    textgrids = raw / "0_IAR/2_TextGrid"
    textgrids.mkdir(parents=True)
    audio_root = raw / "0_IAR/0_Audio"
    (audio_root / "learner").mkdir(parents=True)
    grid = textgrid.Textgrid()
    grid.addTier(textgrid.IntervalTier("child", [(0, 1, "reference fixture")], 0, 1))
    grid.save(str(textgrids / "fixture.TextGrid"), format="long_textgrid", includeBlankSpaces=True)
    row = {
        "learner_id": "learner",
        "audio_file": "fixture.wav",
        "textgrid": "fixture.TextGrid",
        "canonical_text": "canonical fixture",
    }
    with (raw / "Student_Full_Canonical_EGRA_fixture.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    (raw / "Student_MetaData_EGRA_fixture.csv").touch()
    prepared.mkdir(parents=True)
    expected_output = (
        tmp_path / "output/evaluations/custom offline inputs"
        if explicit_output
        else prepared / "nemo_asr_output"
    )
    expected_output.mkdir(parents=True)
    recorded_audio = (audio_root / "learner/fixture.wav").as_posix()
    prediction_manifest = expected_output / "transcriptions.jsonl"
    prediction_manifest.write_text(
        json.dumps({"audio_filepath": recorded_audio, "pred_text": "prediction fixture"}) + "\n",
        encoding="utf-8",
    )
    prediction_bytes = prediction_manifest.read_bytes()
    arguments = [
        "make_nemo_manifests", "--dataset_root", str(input_root / boundary / collection / dataset_name)
    ]
    if explicit_output:
        arguments.extend(["--output_dir", str(expected_output)])
    monkeypatch.setattr(sys, "argv", arguments)

    make_nemo_manifests.main()

    for filename, expected_text in (
        ("ref_manifest_norm.jsonl", "reference fixture"),
        ("can_manifest_norm.jsonl", "canonical fixture"),
    ):
        assert json.loads((expected_output / filename).read_text(encoding="utf-8")) == {
            "audio_filepath": recorded_audio,
            "text": expected_text,
            "pred_text": "prediction fixture",
        }
    assert prediction_manifest.read_bytes() == prediction_bytes
    assert not (input_root / dataset_name / "nemo_asr_output").exists()
    assert not (raw / "nemo_asr_output").exists()
    if explicit_output:
        assert not (prepared / "nemo_asr_output").exists()


@pytest.mark.parametrize("saved_layout", [
    "flat", "dataset_first", "uncollected_stage", "collected_stage", "docker_flat", "io_dataset_first",
])
def test_dataset_scoring_joins_saved_hypotheses_and_preserves_their_audio_ids(
    tmp_path, monkeypatch, saved_layout,
):
    monkeypatch.setattr("contracts.dataset_paths.repository_root", lambda: tmp_path)
    monkeypatch.setattr("contracts.output_paths.repository_root", lambda: tmp_path)
    storage = tmp_path / "input_output_data"
    dataset = "heldout_combined_fixed_20260525"
    collection = "sw_tz_child_egra"
    raw = storage / "input/01_raw" / collection / dataset
    audio_relative = Path("0_IAR/0_Audio/learner/fixture.wav")
    audio = raw / audio_relative
    audio.parent.mkdir(parents=True)
    with wave.open(str(audio), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(b"\0\0" * 160)
    original_audio = audio.read_bytes()
    grids = raw / "0_IAR/2_TextGrid"
    grids.mkdir()
    grid = textgrid.Textgrid()
    grid.addTier(textgrid.IntervalTier("child", [(0, 1, "reference fixture")], 0, 1))
    grid.save(str(grids / "fixture.TextGrid"), format="long_textgrid", includeBlankSpaces=True)
    row = {
        "learner_id": "learner", "audio_file": "fixture.wav",
        "textgrid": "fixture.TextGrid", "canonical_text": "canonical fixture",
    }
    with (raw / "Student_Full_Canonical_EGRA_fixture.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    (raw / "Student_MetaData_EGRA_fixture.csv").touch()
    saved_roots = {
        "flat": str(storage / "input" / dataset),
        "dataset_first": str(storage / "input" / dataset / "01_raw"),
        "uncollected_stage": str(storage / "input/01_raw" / dataset),
        "collected_stage": str(raw),
        "docker_flat": f"/work/input_output_data/input/{dataset}",
        "io_dataset_first": f"/io/input/{dataset}/01_raw",
    }
    recorded_audio = saved_roots[saved_layout] + "/" + audio_relative.as_posix()
    manifest = storage / "output/01_infer/transcripts/run/transcriptions.jsonl"
    manifest.parent.mkdir(parents=True)
    payload = (json.dumps({"audio_filepath": recorded_audio, "pred_text": "saved hypothesis"}) + "\n").encode()
    manifest.write_bytes(payload)
    destination = storage / "output/02_evaluate/evaluations/run/nemo"
    monkeypatch.setattr(sys, "argv", [
        "make_nemo_manifests", "--dataset_root", str(raw),
        "--nemo_hyp_manifest", str(manifest), "--output_dir", str(destination),
    ])

    make_nemo_manifests.main()

    for filename, reference in (("ref_manifest_norm.jsonl", "reference fixture"),
                                ("can_manifest_norm.jsonl", "canonical fixture")):
        assert json.loads((destination / filename).read_text(encoding="utf-8")) == {
            "audio_filepath": recorded_audio, "text": reference, "pred_text": "saved hypothesis",
        }
    assert manifest.read_bytes() == payload
    assert audio.read_bytes() == original_audio
    assert not (storage / "input/02_prepared" / collection / dataset / "nemo_asr_output").exists()


@pytest.fixture
def scoring_launcher(tmp_path):
    candidates = []
    if os.name == "nt" and (git := shutil.which("git")):
        installation = Path(git).resolve().parent.parent
        candidates.extend([installation / "bin/bash.exe", installation / "usr/bin/bash.exe"])
    if found := shutil.which("bash"):
        candidates.append(Path(found))
    for bash in dict.fromkeys(candidates):
        if not bash.is_file():
            continue
        try:
            probe = subprocess.run(
                [str(bash), "--noprofile", "--norc", "-c", "printf ready"],
                capture_output=True, text=True, timeout=15, check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if probe.returncode == 0 and probe.stdout == "ready":
            break
    else:
        pytest.skip("A runnable Bash is required for NeMo scoring launcher checks")

    root = Path(__file__).resolve().parents[1]
    log = tmp_path / "docker-calls.jsonl"
    helper = tmp_path / "fake-docker.py"
    helper.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "arguments = sys.argv[1:]\n"
        "with Path(os.environ['TEST_DOCKER_LOG']).open('a', encoding='utf-8') as target:\n"
        "    target.write(json.dumps(arguments) + '\\n')\n"
        "index = arguments.index('python3')\n"
        "if arguments[index + 1] == '-c':\n"
        "    sys.path.insert(0, str(Path(os.environ['TEST_REPOSITORY']) / 'src'))\n"
        "    sys.argv = ['-c', *arguments[index + 3:]]\n"
        "    exec(arguments[index + 2], {'__name__': '__main__'})\n",
        encoding="utf-8",
    )
    docker = tmp_path / "selected docker.sh"
    docker.write_text(
        '#!/usr/bin/env bash\nexec "$TEST_PYTHON" "$TEST_DOCKER_HELPER" "$@"\n',
        encoding="utf-8", newline="\n",
    )
    docker.chmod(0o755)
    environment = dict(os.environ)
    environment.update(
        VOICE_EVAL_REPOSITORY_ROOT=root.as_posix(),
        VOICE_EVAL_DOCKER_BIN=docker.as_posix(),
        TEST_REPOSITORY=root.as_posix(),
        TEST_PYTHON=Path(sys.executable).as_posix(),
        TEST_DOCKER_HELPER=helper.as_posix(),
        TEST_DOCKER_LOG=log.as_posix(),
    )

    def launch(*arguments):
        result = subprocess.run(
            [str(bash), str(root / "scripts/C_evaluate/run_nemo_offline_eval.sh"), *arguments],
            env=environment, capture_output=True, text=True, timeout=30, check=False,
        )
        calls = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
        return result, calls

    return launch


@pytest.mark.parametrize("transcript_stage", ["transcripts", "02_infer/transcripts", "01_infer/transcripts"])
def test_offline_scoring_defaults_to_the_owning_evaluation_run(
    tmp_path, scoring_launcher, transcript_stage,
):
    output = tmp_path / "input_output_data/output"
    manifest = output / transcript_stage / "run with spaces/transcriptions.jsonl"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("{}\n", encoding="utf-8")
    expected = output / "02_evaluate/evaluations/run with spaces/nemo"

    result, calls = scoring_launcher(
        "--dataset_root", "synthetic raw dataset", "--nemo_hyp_manifest", manifest.as_posix(),
    )

    assert result.returncode == 0, result.stderr
    assert len(calls) == 4
    prepare = calls[1]
    assert prepare[prepare.index("--output_dir") + 1] == expected.as_posix()
    assert prepare[prepare.index("--out_ref") + 1] == (expected / "ref_manifest_norm.jsonl").as_posix()
    assert prepare[prepare.index("--out_can") + 1] == (expected / "can_manifest_norm.jsonl").as_posix()
    assert prepare[prepare.index("--nemo_hyp_manifest") + 1] == manifest.as_posix()
    for scoring_call in calls[2:]:
        python_index = scoring_call.index("python3")
        assert scoring_call[python_index + 1:python_index + 3] == [
            "-m", "scripts.C_evaluate.speech_to_text_eval",
        ]
    assert f"dataset_manifest={(expected / 'ref_manifest_norm.jsonl').as_posix()}" in calls[2]
    assert f"dataset_manifest={(expected / 'can_manifest_norm.jsonl').as_posix()}" in calls[3]


@pytest.mark.parametrize("manifest", [None, "unowned-predictions.jsonl"])
def test_offline_scoring_requires_an_explicit_destination_without_a_run(
    scoring_launcher, manifest,
):
    arguments = ["--dataset_root", "synthetic raw dataset"]
    if manifest:
        arguments.extend(["--nemo_hyp_manifest", manifest])

    result, calls = scoring_launcher(*arguments)

    assert result.returncode != 0
    assert "--output_dir" in result.stderr
    assert len(calls) == int(manifest is not None)


def test_offline_scoring_preserves_explicit_output_destinations(tmp_path, scoring_launcher):
    destination = (tmp_path / "custom scoring outputs").as_posix()
    ref = (tmp_path / "explicit ref.jsonl").as_posix()
    can = (tmp_path / "explicit can.jsonl").as_posix()

    result, calls = scoring_launcher(
        "--dataset_root", "synthetic raw dataset", "--output_dir", destination,
        "--nemo_hyp_manifest", "unowned-predictions.jsonl", "--out_ref", ref, "--out_can", can,
    )

    assert result.returncode == 0, result.stderr
    assert len(calls) == 3
    assert calls[0][calls[0].index("--output_dir") + 1] == destination
    assert calls[0][calls[0].index("--out_ref") + 1] == ref
    assert calls[0][calls[0].index("--out_can") + 1] == can
    assert f"dataset_manifest={ref}" in calls[1]
    assert f"dataset_manifest={can}" in calls[2]
