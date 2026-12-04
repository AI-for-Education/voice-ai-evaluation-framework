"""Golden workflow behavior recorded before the source-layout migration.

The subprocess avoids module state left by tests that stub evaluation imports.
Only the backend is fake: preparation, segmentation, manifest joining, scoring,
metadata handoffs and leaderboard CSV export use their real implementations.
The committed golden was recorded from revision
7c51f4035c7ab847e6f82c2325c23a44b86d8505 in an independent subprocess.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import struct
import subprocess
import sys
import wave
from pathlib import Path

TASKS = (
    "iso_letter_1",
    "letters_grid",
    "iso_non_word1",
    "non_words_grid",
    "iso_syllable1",
    "syllables_grid_1",
    "passage1",
)


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _invoke(module, args: list[str]) -> None:
    sys.argv = [module.__name__, *args]
    module.main()


def _workflow(workspace: Path) -> dict:
    import pandas as pd

    workspace = workspace.resolve()
    segmentation = importlib.import_module("prepare.segmentation.segment_manifests")
    manifest_command = importlib.import_module("evaluate.inputs.build_manifest")
    evaluation = importlib.import_module("evaluate.pipeline")
    reporting = importlib.import_module("evaluate.reporting.leaderboard")
    runner = importlib.import_module("inference.runner")
    contracts = importlib.import_module("inference.contracts")
    profile_module = importlib.import_module("inference.profile")

    dataset = workspace / "input dataset"
    audio_root = dataset / "0_Audio"
    textgrid_root = dataset / "2_TextGrid"
    audio_root.mkdir(parents=True, exist_ok=True)
    textgrid_root.mkdir(exist_ok=True)
    (dataset / "Student_Full_Canonical_EGRA.csv").write_text("learner_id,audio_file\n", encoding="utf-8")
    learners = ["100001_200001_A", "100002_200002_B"]
    pd.DataFrame([
        {"learner_id": learner, "gender": "F", "child_grade": 2, "child_age": 8, "region": "fixture"}
        for learner in learners
    ]).to_csv(dataset / "Student_MetaData_EGRA.csv", index=False)

    input_rows = []
    for learner_index, learner in enumerate(learners):
        for task in TASKS:
            name = f"{learner}-audio_{task}"
            audio = audio_root / f"{name}.wav"
            # Fixed PCM bytes avoid platform-dependent random or codec data.
            with wave.open(str(audio), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(16000)
                stream.writeframes(b"".join(struct.pack("<h", (index % 101) * 30 - 1500) for index in range(16000)))
            letters = "letter" in task
            if learner_index == 0:
                intervals = [(0.0, 0.5, "Ba!" if letters else "Kijiko!"), (0.5, 1.0, "Ga?" if letters else "Nzuri?")]
                canonical = "B D" if letters else "Kijiko mzuri"
            else:
                intervals = [(0.0, 1.0, "A e" if letters else "Kijiko nzuri")]
                canonical = "A e" if letters else "Kijiko nzuri"
            blocks = [
                f'intervals [{index}]:\n xmin = {start}\n xmax = {end}\n text = "{text}"\n'
                for index, (start, end, text) in enumerate(intervals, 1)
            ]
            (textgrid_root / f"{name}.TextGrid").write_text("".join(blocks), encoding="utf-8")
            input_rows.append({
                "audio_filepath": str(audio), "duration": 1.0,
                "can_text": canonical, "ref_text": "obsolete base reference",
                "pred_text": "STALE BASE HYP",
            })
    prepared = workspace / "prepared.jsonl"
    prepared.write_text("".join(json.dumps(row) + "\n" for row in input_rows), encoding="utf-8")
    segmented = workspace / "segments.jsonl"
    segmentation.process_manifest(str(prepared), str(textgrid_root), str(workspace / "segments"), str(segmented), False)

    class FixtureBackend:
        closed = False

        def transcribe_batch(self, paths):
            result = []
            for path in paths:
                name = Path(path).name
                if "letter" in name:
                    text = "Ba" if "_segment1.wav" in name else "ka!" if "_segment2.wav" in name else "A, e"
                else:
                    text = "Kijiko" if "_segment1.wav" in name else "mbaya!" if "_segment2.wav" in name else "KIJIKO, nzuri"
                duration = 0.5 if "_segment" in name else 1.0
                result.append(contracts.TranscriptionResult(path, duration, text))
            return result

        def metadata(self):
            return {"inference_library": "fake", "device": "cpu"}

        def close(self):
            self.closed = True

    package_root = Path(profile_module.__file__).parent
    profile_path = package_root / "runtimes/transformers/profiles/whisper-large-sw-beam5.yaml"
    backend = FixtureBackend()
    model_path = workspace / "fake model"
    model_path.mkdir(exist_ok=True)
    (model_path / "fixture.txt").write_text("mock backend; no model weights\n", encoding="utf-8")
    transcripts = runner.run_backend(
        backend=backend, profile=profile_module.load_profile(profile_path),
        profile_path=str(profile_path), model_path=str(model_path), root_audio_dir=None,
        audio_manifest=str(segmented), output_root=str(workspace / "output"), batch_size=4,
    )
    assert backend.closed
    from contracts.output_paths import evaluation_run_from_transcript, output_directory
    run_root = evaluation_run_from_transcript(transcripts)
    assert run_root is not None
    evaluations_root = output_directory("evaluations", workspace / "output")
    board_root = output_directory("leaderboards", workspace / "output")
    _invoke(manifest_command, [
        "--dataset_root", str(dataset), "--audio_manifest", str(segmented),
        "--prediction_manifest", str(transcripts),
    ])
    clean = run_root / "manifests/ref_manifest.clean.jsonl"
    _invoke(evaluation, ["--dataset_root", str(dataset), "--manifest_in", str(clean), "--output_root", str(run_root)])
    paths, skipped = reporting.write_leaderboards(evaluations_root, board_root)
    assert skipped["orthographic"] == []
    board = pd.read_csv(paths["orthographic"])
    assert len(board) == 1
    metric_columns = [column for column in board if column.startswith(("global_", "passage_", "syllables_", "nonwords_", "letters_"))]
    evaluation_root = run_root / "orthographic"
    metadata = json.loads((evaluation_root / "evaluation_metadata.json").read_text(encoding="utf-8"))
    segment_rows = _jsonl(segmented)
    sample_hashes = []
    for row in segment_rows:
        with wave.open(row["audio_filepath"], "rb") as stream:
            sample_hashes.append(hashlib.sha256(stream.readframes(stream.getnframes())).hexdigest())
    result = {
        "segments": segment_rows,
        "segment_pcm_sha256": sample_hashes,
        "predictions": _jsonl(transcripts),
        "raw_manifest": _jsonl(run_root / "manifests/ref_manifest.raw.jsonl"),
        "clean_manifest": _jsonl(clean),
        "detailed_scores": json.loads(pd.read_csv(evaluation_root / "egra_eval_detailed.csv").to_json(orient="records")),
        "summary": (evaluation_root / "egra_eval_summary.txt").read_text(encoding="utf-8"),
        "evaluation_contract": {key: metadata[key] for key in ("schema_version", "status", "effective_scoring_units", "output_namespace", "representation_compatible")},
        "leaderboard_metrics": json.loads(board[metric_columns].to_json(orient="records")),
    }
    def normalize(value):
        if isinstance(value, str):
            return value.replace("\\", "/").replace(str(workspace).replace("\\", "/"), "<fixture>")
        if isinstance(value, list):
            return [normalize(item) for item in value]
        if isinstance(value, dict):
            return {key: normalize(item) for key, item in value.items()}
        return value
    return normalize(result)


def test_prepare_infer_evaluate_and_csv_export_match_baseline(tmp_path: Path) -> None:
    script = Path(__file__).resolve()
    repository = script.parents[1]
    actual = tmp_path / "actual.json"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(repository / "src"), str(repository)])}
    process = subprocess.run(
        [sys.executable, str(script), "--fixture", str(tmp_path / "workflow space"), "--result", str(actual)],
        cwd=repository, env=env, capture_output=True, text=True, check=False,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    expected = json.loads((script.parent / "fixtures/refactor_parity.json").read_text(encoding="utf-8"))
    assert json.loads(actual.read_text(encoding="utf-8")) == expected


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    options = parser.parse_args()
    options.result.parent.mkdir(parents=True, exist_ok=True)
    options.result.write_text(json.dumps(_workflow(options.fixture), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
