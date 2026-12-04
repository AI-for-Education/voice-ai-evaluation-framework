from __future__ import annotations

from pathlib import Path

import pytest
import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('service,family', [
    ('nemo-asr', 'nemo'), ('transformers-asr', 'transformers'),
    ('sherpa-onnx-asr', 'sherpa_onnx'), ('torch-asr', 'torch'),
    ('onnxruntime-asr', 'onnxruntime'), ('onnxruntime-android-asr', 'onnxruntime'),
    ('multimodal-asr', 'multimodal'), ('phi4-multimodal-asr', 'multimodal'),
    ('qwen-omni-asr', 'multimodal'), ('omnilingual-asr', 'omnilingual'),
])
def test_model_storage_is_read_only_at_each_container_alias(service, family):
    compose = yaml.safe_load((REPOSITORY_ROOT / 'docker-compose.yml').read_text(encoding='utf-8'))
    mounts = compose['services'][service]['volumes']
    model_source = f'./input_output_data/inference_models/{family}/models'
    for target in ('/models', f'/work/input_output_data/inference_models/{family}/models',
                   f'/io/inference_models/{family}/models'):
        assert f'{model_source}:{target}:ro' in mounts


def test_only_model_preparation_and_phi4_offload_need_writable_storage():
    compose = yaml.safe_load((REPOSITORY_ROOT / 'docker-compose.yml').read_text(encoding='utf-8'))
    services = compose['services']
    assert './input_output_data/inference_models/onnxruntime/models:/models:rw' in services['onnxruntime-prepare']['volumes']
    assert './input_output_data/inference_models/omnilingual/models:/models:rw' in services['omnilingual-prepare']['volumes']
    assert not any('/tmp_segments' in mount or '/nemo/tmp' in mount
                   for mount in services['nemo-asr']['volumes'])
    assert './input_output_data/inference_models/multimodal/tmp/phi4:/offload:rw' in services['phi4-multimodal-asr']['volumes']


def test_leaderboard_service_is_isolated_from_model_images() -> None:
    compose = yaml.safe_load(
        (REPOSITORY_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    )
    service = compose["services"]["leaderboard"]

    assert service["image"] == "voice-ai-evaluation-framework-leaderboard:latest"
    assert service["build"]["dockerfile"] == "docker/Dockerfile.streamlit"
    assert service["profiles"] == ["dashboard"]
    assert "gpus" not in service
    assert service["read_only"] is True
    assert service["volumes"] == [
        "./input_output_data/output:/work/input_output_data/output:ro"
    ]


def test_leaderboard_dockerfile_is_minimal_and_does_not_inherit_asr() -> None:
    dockerfile = (REPOSITORY_ROOT / "docker/Dockerfile.streamlit").read_text(
        encoding="utf-8"
    )

    assert dockerfile.startswith("FROM python:3.11-slim\n")
    assert "voice-ai-evaluation-framework-asr" not in dockerfile
    assert "streamlit==1.51.0" in dockerfile
    assert "COPY src /app/src" in dockerfile
    assert "/app/src/evaluate/views/egra_leaderboard.py" in dockerfile
    assert "PYTHONPATH=/app/src" in dockerfile
    ignore = (REPOSITORY_ROOT / ".dockerignore").read_text(encoding="utf-8")
    assert "/dev/" in ignore
    for asset in (
        "src/evaluate/reporting/model_presentation.json",
        "src/contracts/pipeline_contracts.json",
    ):
        assert (REPOSITORY_ROOT / asset).is_file()
    assert "COPY input_output_data" not in dockerfile
    assert "egra_dashboard.py" not in dockerfile



def test_leaderboard_saved_paths_resolve_without_checkout_markers(tmp_path, monkeypatch):
    from contracts.output_paths import resolve_output_path
    from contracts.paths import repository_root

    compose = yaml.safe_load((REPOSITORY_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    service = compose["services"]["leaderboard"]
    assert service["environment"]["VOICE_EVAL_REPOSITORY_ROOT"] == "/work"
    assert service["volumes"] == ["./input_output_data/output:/work/input_output_data/output:ro"]

    # The real dashboard image contains /app/src and the output mount only.
    # Hide checkout markers in this synthetic container view, including ancestors.
    workspace = tmp_path / "work"
    metadata = workspace / "input_output_data/output/01_infer/transcripts/synthetic/run_metadata.json"
    metadata.parent.mkdir(parents=True)
    metadata.write_bytes(b"{}\n")
    original = metadata.read_bytes()
    monkeypatch.chdir(workspace)
    monkeypatch.delenv("VOICE_EVAL_REPOSITORY_ROOT", raising=False)
    is_file = Path.is_file

    def container_file(path):
        return False if path.name in {"pyproject.toml", "docker-compose.yml"} else is_file(path)

    monkeypatch.setattr(Path, "is_file", container_file)
    recorded = "Q:/former-checkout/input_output_data/output/transcripts/synthetic/run_metadata.json"
    with pytest.raises(RuntimeError, match="Cannot locate repository storage"):
        resolve_output_path(recorded)

    # Map configured container /work to its synthetic physical counterpart.
    monkeypatch.setenv("VOICE_EVAL_REPOSITORY_ROOT", str(workspace))
    assert repository_root() == workspace.resolve()
    assert resolve_output_path(recorded) == metadata
    assert metadata.read_bytes() == original
