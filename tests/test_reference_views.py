from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from reference.views import (
    ReferenceViewError,
    build_reference_views,
    default_output_dir,
    existing_output_dir,
    phonemize_with_africa_g2p,
    prepare_ipa_reference_view,
)
from scripts.A_prepare.build_reference_views import parse_args


def _write_manifest(path: Path) -> None:
    rows = [
        {
            "audio_filepath": "segments/first.wav",
            "duration": 1.25,
            "can_text": "Kijiko!",
            "ref_text": "kijiko",
            "pred_text": "must not be copied",
        },
        {
            "audio_filepath": "segments/second.wav",
            "duration": 2.5,
            "can_text": "Dhahabu",
            "ref_text": "dhahabu",
        },
    ]
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def _fake_ipa(texts):
    return [f"ɪ p a {text}" for text in texts]


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_phonemize_with_africa_g2p_calls_the_package_directly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    class FakePipeline:
        def __init__(self, **kwargs):
            calls.append(("init", kwargs))

        def run(self, texts, **kwargs):
            calls.append(("run", texts, kwargs))
            return [f"ipa:{text}" for text in texts]

    monkeypatch.setitem(
        sys.modules,
        "africa_g2p",
        SimpleNamespace(AfricaPipeline=FakePipeline),
    )

    result = phonemize_with_africa_g2p(["kijiko", "dhahabu"], language="swh")

    assert result == ["ipa:kijiko", "ipa:dhahabu"]
    assert calls == [
        ("init", {"lang": "swh", "output": "ipa", "unknown": "passthrough"}),
        ("run", ["kijiko", "dhahabu"], {"sep": " "}),
    ]


def test_builds_dataset_adjacent_views_with_provenance(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    manifest = tmp_path / "references.jsonl"
    _write_manifest(manifest)

    paths = build_reference_views(
        dataset_root=dataset,
        manifest_in=manifest,
        phonemize=_fake_ipa,
        phonemizer_version="0.1.0-test",
    )

    assert paths.output_dir == dataset / "02_prepared" / "_derived" / "reference_views"
    assert paths.reused is False
    assert paths.orthographic.name == "orthographic.sw.v1.jsonl"
    assert paths.ipa.name == (
        f"phonemic.ipa.{paths.g2p_system.system_id}.jsonl"
    )

    orthographic = _read_jsonl(paths.orthographic)
    ipa = _read_jsonl(paths.ipa)
    assert [row["audio_filepath"] for row in orthographic] == [
        row["audio_filepath"] for row in ipa
    ]
    assert orthographic[0]["can_text"] == "kijiko"
    assert "pred_text" not in orthographic[0]
    assert ipa[0]["can_text"] == "ɪ p a kijiko"

    metadata = json.loads(paths.metadata.read_text(encoding="utf-8"))
    assert set(metadata) == {
        "schema_version",
        "source",
        "orthographic",
        "ipa_views",
    }
    assert metadata["schema_version"] == 2
    assert metadata["source"]["rows"] == 2
    assert metadata["orthographic"]["path"] == "orthographic.sw.v1.jsonl"
    assert metadata["orthographic"]["rows"] == 2
    assert len(metadata["orthographic"]["sha256"]) == 64
    ipa_metadata = metadata["ipa_views"][paths.g2p_system.system_id]
    assert ipa_metadata["tool_id"] == "africa_g2p"
    assert ipa_metadata["identity"]["packages"] == {
        "africa-g2p": "0.1.0-test"
    }
    assert ipa_metadata["inventory"] == "africa_g2p_swh_ipa_v1"
    assert ipa_metadata["rows"] == 2
    assert len(ipa_metadata["sha256"]) == 64


def test_reuses_only_an_exact_matching_cache(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    manifest = tmp_path / "references.jsonl"
    _write_manifest(manifest)

    first = build_reference_views(
        dataset_root=dataset,
        manifest_in=manifest,
        phonemize=_fake_ipa,
        phonemizer_version="test-version",
    )
    second = build_reference_views(
        dataset_root=dataset,
        manifest_in=manifest,
        phonemize=lambda _: pytest.fail("an exact cache must not be regenerated"),
        phonemizer_version="test-version",
    )

    assert first.reused is False
    assert second.reused is True

    manifest.write_text(
        manifest.read_text(encoding="utf-8") + json.dumps(
            {
                "audio_filepath": "segments/third.wav",
                "can_text": "tatu",
                "ref_text": "tatu",
            }
        ) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ReferenceViewError, match="--force"):
        build_reference_views(
            dataset_root=dataset,
            manifest_in=manifest,
            phonemize=_fake_ipa,
            phonemizer_version="test-version",
        )


def test_rejects_duplicate_item_ids(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    manifest = tmp_path / "references.jsonl"
    duplicate = {"audio_filepath": "same.wav", "can_text": "a", "ref_text": "a"}
    manifest.write_text(
        json.dumps(duplicate) + "\n" + json.dumps(duplicate) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ReferenceViewError, match="Duplicate audio_filepath"):
        build_reference_views(
            dataset_root=dataset,
            manifest_in=manifest,
            phonemize=_fake_ipa,
            phonemizer_version="test-version",
        )


def test_cli_requires_a_tool_and_defaults_to_swahili_output() -> None:
    args = parse_args(
        [
            "--dataset_root",
            "dataset",
            "--manifest_in",
            "manifest.jsonl",
            "--g2p-tool",
            "babygruut",
        ]
    )

    assert args.language == "swh"
    assert args.g2p_tool == "babygruut"
    assert args.output_dir is None
    assert args.force is False


def test_rejects_unsafe_language_component(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    manifest = tmp_path / "references.jsonl"
    _write_manifest(manifest)

    with pytest.raises(ReferenceViewError, match="Language must contain"):
        build_reference_views(
            dataset_root=dataset,
            manifest_in=manifest,
            language="../swh",
            phonemize=_fake_ipa,
            phonemizer_version="test-version",
        )


def test_manifest_pipeline_prepares_cache_for_all_declared_model_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transcript_dir = tmp_path / "transcripts" / "phoneme-run"
    transcript_dir.mkdir(parents=True)
    transcript = transcript_dir / "transcriptions.jsonl"
    transcript.touch()
    (transcript_dir / "run_metadata.json").write_text(
        json.dumps(
            {"inference_profile": {"output_units": "phoneme", "language": "sw"}}
        ),
        encoding="utf-8",
    )
    calls = []

    class Views:
        reused = False
        ipa = tmp_path / "view.jsonl"
        g2p_system = SimpleNamespace(system_id="test-system")

    monkeypatch.setattr(
        "reference.views.build_reference_views",
        lambda **kwargs: calls.append(kwargs) or Views(),
    )

    prepare_ipa_reference_view(
        dataset_root=tmp_path,
        audio_manifest="base.jsonl",
        prediction_manifests=[str(transcript)],
        logger=logging.getLogger("test_reference_views"),
        g2p_tool="africa_g2p",
    )

    assert calls == [
        {
            "dataset_root": tmp_path,
            "manifest_in": "base.jsonl",
            "language": "swh",
            "g2p_tool": "africa_g2p",
        }
    ]

    (transcript_dir / "run_metadata.json").write_text(
        json.dumps({"inference_profile": {"output_units": "orthographic"}}),
        encoding="utf-8",
    )
    calls.clear()
    prepare_ipa_reference_view(
        dataset_root=tmp_path,
        audio_manifest="base.jsonl",
        prediction_manifests=[str(transcript)],
        logger=logging.getLogger("test_reference_views"),
        g2p_tool="babygruut",
    )
    assert calls == [
        {
            "dataset_root": tmp_path,
            "manifest_in": "base.jsonl",
            "language": "swh",
            "g2p_tool": "babygruut",
        }
    ]


def test_reference_cache_keeps_two_exact_g2p_systems(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    manifest = tmp_path / "references.jsonl"
    _write_manifest(manifest)

    africa = build_reference_views(
        dataset_root=dataset,
        manifest_in=manifest,
        g2p_tool="africa_g2p",
        phonemize=_fake_ipa,
        phonemizer_version="africa-test",
    )
    baby = build_reference_views(
        dataset_root=dataset,
        manifest_in=manifest,
        g2p_tool="babygruut",
        phonemize=lambda values: [f"baby {value}" for value in values],
        phonemizer_version="baby-test",
    )

    assert africa.ipa != baby.ipa
    assert africa.ipa.is_file() and baby.ipa.is_file()
    metadata = json.loads(baby.metadata.read_text(encoding="utf-8"))
    assert set(metadata["ipa_views"]) == {
        africa.g2p_system.system_id,
        baby.g2p_system.system_id,
    }


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("path", "missing.jsonl", "file does not exist"),
        ("sha256", "0" * 64, "SHA-256 does not match"),
    ],
)
def test_rejects_any_broken_indexed_reference_view(
    tmp_path: Path,
    field: str,
    value: str,
    message: str,
) -> None:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    manifest = tmp_path / "references.jsonl"
    _write_manifest(manifest)

    africa = build_reference_views(
        dataset_root=dataset,
        manifest_in=manifest,
        g2p_tool="africa_g2p",
        phonemize=_fake_ipa,
        phonemizer_version="africa-test",
    )
    baby = build_reference_views(
        dataset_root=dataset,
        manifest_in=manifest,
        g2p_tool="babygruut",
        phonemize=lambda values: [f"baby {value}" for value in values],
        phonemizer_version="baby-test",
    )
    metadata = json.loads(baby.metadata.read_text(encoding="utf-8"))
    metadata["ipa_views"][africa.g2p_system.system_id][field] = value
    baby.metadata.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ReferenceViewError, match=message):
        build_reference_views(
            dataset_root=dataset,
            manifest_in=manifest,
            g2p_tool="babygruut",
            phonemize=lambda _: pytest.fail("invalid index must not be reused"),
            phonemizer_version="baby-test",
        )


@pytest.mark.parametrize("legacy_boundary", ["", "01_raw"])
def test_reuses_intact_legacy_cache_without_rewriting_it(
    tmp_path: Path, legacy_boundary: str,
) -> None:
    dataset = tmp_path / "dataset"
    raw = dataset / "01_raw"
    raw.mkdir(parents=True)
    manifest = tmp_path / "references.jsonl"
    _write_manifest(manifest)
    legacy = dataset / legacy_boundary / "_derived" / "reference_views"
    first = build_reference_views(
        dataset_root=dataset, manifest_in=manifest, output_dir=legacy,
        phonemize=_fake_ipa, phonemizer_version="legacy-test",
    )
    original_files = {path.name: path.read_bytes() for path in legacy.iterdir()}

    reused = build_reference_views(
        dataset_root=raw, manifest_in=manifest,
        phonemize=lambda _: pytest.fail("an intact legacy cache must be reused"),
        phonemizer_version="legacy-test",
    )

    assert reused.reused is True
    assert reused.output_dir == first.output_dir == legacy
    assert existing_output_dir(raw) == legacy
    assert default_output_dir(raw) == dataset / "02_prepared" / "_derived" / "reference_views"
    assert not default_output_dir(dataset).exists()
    assert {path.name: path.read_bytes() for path in legacy.iterdir()} == original_files
    assert [row["audio_filepath"] for row in _read_jsonl(reused.ipa)] == [
        row["audio_filepath"] for row in _read_jsonl(manifest)
    ]


@pytest.mark.parametrize("force", [False, True])
def test_new_legacy_cache_generation_stays_inside_prepared_boundary(
    tmp_path: Path, force: bool,
) -> None:
    dataset = tmp_path / "dataset"
    raw = dataset / "01_raw"
    raw.mkdir(parents=True)
    manifest = tmp_path / "references.jsonl"
    _write_manifest(manifest)
    legacy = raw / "_derived" / "reference_views"
    build_reference_views(
        dataset_root=dataset, manifest_in=manifest, output_dir=legacy,
        phonemize=_fake_ipa, phonemizer_version="legacy-test",
    )
    original_files = {path.name: path.read_bytes() for path in legacy.iterdir()}

    generated = build_reference_views(
        dataset_root=raw, manifest_in=manifest, force=force,
        phonemize=_fake_ipa,
        phonemizer_version="legacy-test" if force else "new-system-test",
    )

    assert generated.reused is False
    assert generated.output_dir == default_output_dir(dataset)
    assert existing_output_dir(dataset) == generated.output_dir
    assert {path.name: path.read_bytes() for path in legacy.iterdir()} == original_files


def test_invalid_legacy_cache_is_not_reused_or_modified(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    raw = dataset / "01_raw"
    raw.mkdir(parents=True)
    manifest = tmp_path / "references.jsonl"
    _write_manifest(manifest)
    legacy = raw / "_derived" / "reference_views"
    old = build_reference_views(
        dataset_root=dataset, manifest_in=manifest, output_dir=legacy,
        phonemize=_fake_ipa, phonemizer_version="legacy-test",
    )
    old.ipa.write_text("corrupted\n", encoding="utf-8")
    original_files = {path.name: path.read_bytes() for path in legacy.iterdir()}

    assert existing_output_dir(dataset) == default_output_dir(dataset)
    generated = build_reference_views(
        dataset_root=dataset, manifest_in=manifest,
        phonemize=_fake_ipa, phonemizer_version="legacy-test",
    )

    assert generated.reused is False
    assert generated.output_dir == default_output_dir(dataset)
    assert {path.name: path.read_bytes() for path in legacy.iterdir()} == original_files


@pytest.mark.parametrize("legacy_layout", ["flat", "dataset_first"])
def test_stage_first_move_reuses_raw_cache_and_preserves_saved_audio_ids(
    tmp_path: Path, legacy_layout: str,
) -> None:
    storage = tmp_path / "input_output_data"
    dataset_id = "heldout_combined_fixed_20260525"
    old_prepared_id = dataset_id + "_exp41"
    old_root = storage / "input" / dataset_id
    old_raw = old_root / "01_raw" if legacy_layout == "dataset_first" else old_root
    old_raw.mkdir(parents=True)
    collection = "sw_tz_child_egra"
    new_raw = storage / "input" / "01_raw" / collection / dataset_id
    new_prepared = storage / "input" / "02_prepared" / collection / dataset_id
    old_prepared = storage / "output" / "01_prepare" / "datasets" / old_prepared_id
    manifest = old_prepared / "manifests" / "references.jsonl"
    manifest.parent.mkdir(parents=True)
    audio_ids = [
        str(old_root / "0_IAR/0_Audio/learner/learner_task.wav"),
        f"/work/input_output_data/output/experiments/{old_prepared_id}/segments/second.wav",
    ]
    manifest.write_text(
        "".join(json.dumps({"audio_filepath": value, "can_text": "neno", "ref_text": "neno"}) + "\n"
                for value in audio_ids),
        encoding="utf-8",
    )
    original_manifest = manifest.read_bytes()
    legacy = old_raw / "_derived" / "reference_views"
    build_reference_views(
        dataset_root=old_root, manifest_in=manifest, output_dir=legacy,
        phonemize=_fake_ipa, phonemizer_version="legacy-test",
    )
    original_cache = {path.name: path.read_bytes() for path in legacy.iterdir()}
    expected_default = new_prepared / "_derived" / "reference_views"
    assert default_output_dir(old_root) == expected_default
    assert existing_output_dir(new_raw) == legacy

    new_raw.parent.mkdir(parents=True, exist_ok=True)
    old_raw.rename(new_raw)
    if legacy_layout == "dataset_first":
        old_root.rmdir()
    new_prepared.parent.mkdir(parents=True)
    old_prepared.rename(new_prepared)

    reused = build_reference_views(
        dataset_root=old_root, manifest_in=manifest,
        phonemize=lambda _: pytest.fail("relocation must not regenerate a valid cache"),
        phonemizer_version="legacy-test",
    )

    physical_cache = new_raw / "_derived" / "reference_views"
    assert reused.reused is True
    assert reused.output_dir == physical_cache
    assert default_output_dir(new_raw) == expected_default
    assert default_output_dir(new_prepared) == expected_default
    assert {path.name: path.read_bytes() for path in physical_cache.iterdir()} == original_cache
    assert (new_prepared / "manifests/references.jsonl").read_bytes() == original_manifest
    assert [row["audio_filepath"] for row in _read_jsonl(reused.ipa)] == audio_ids
    assert not expected_default.exists()


@pytest.mark.parametrize("collection,boundary", [
    ("", "raw"), ("", "prepared"), ("", "old"),
    ("future_collection", "raw"), ("future_collection", "prepared"),
])
def test_builds_stage_first_views_inside_the_prepared_dataset(
    tmp_path: Path, collection: str, boundary: str,
) -> None:
    inputs = tmp_path / "input_output_data" / "input"
    raw = inputs / "01_raw" / collection / "dataset_exp41"
    prepared = inputs / "02_prepared" / collection / "dataset_exp41"
    raw.mkdir(parents=True)
    manifest = prepared / "manifests" / "references.jsonl"
    manifest.parent.mkdir(parents=True)
    _write_manifest(manifest)
    requested = {"raw": raw, "prepared": prepared, "old": inputs / "dataset_exp41"}[boundary]

    generated = build_reference_views(
        dataset_root=requested, manifest_in=manifest,
        phonemize=_fake_ipa, phonemizer_version="stage-first-test",
    )

    assert generated.reused is False
    assert generated.output_dir == prepared / "_derived" / "reference_views"
    assert not (raw / "_derived").exists()
    assert [row["audio_filepath"] for row in _read_jsonl(generated.ipa)] == [
        row["audio_filepath"] for row in _read_jsonl(manifest)
    ]
