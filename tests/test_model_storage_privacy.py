"""Protect the distinction between model scratch and private/development data."""

import os
from pathlib import Path
from types import SimpleNamespace

import conftest
import pytest
from conftest import pytest_configure

from contracts.model_storage import model_scratch_issues


def test_model_scratch_audit_accepts_only_model_assets(tmp_path):
    root = tmp_path / "inference_models"
    processor = root / "multimodal/tmp/phi4/phi4_example/processor"
    weights = processor.parent / "weights"
    processor.mkdir(parents=True)
    weights.mkdir()
    (processor / "config.json").touch()
    (processor / "processing_phi4mm.py").touch()
    (weights / "encoder.weight.dat").touch()
    (weights / "index.json").touch()
    assert model_scratch_issues(root) == []

    private = processor / "recording.wav"
    private.touch()
    manifest = weights / "manifest.jsonl"
    manifest.touch()
    development = root / "transformers/tmp/pytest_development"
    development.mkdir(parents=True)
    found = {path for path, _ in model_scratch_issues(root)}
    assert found == {private, manifest, development}


def test_model_scratch_audit_does_not_open_files_or_mutate_them(tmp_path, monkeypatch):
    scratch = tmp_path / "nemo/tmp"
    scratch.mkdir(parents=True)
    recording = scratch / "prepared.wav"
    recording.write_bytes(b"synthetic")

    def forbidden(*args, **kwargs):
        raise AssertionError("Audit must inspect metadata only")

    monkeypatch.setattr(Path, "open", forbidden)
    assert {path for path, _ in model_scratch_issues(tmp_path)} == {recording}
    assert recording.stat().st_size == len(b"synthetic")


@pytest.mark.parametrize("relative", ["input_output_data", "input_output_data/inference_models/nemo/tmp", "."])
def test_pytest_rejects_temporary_roots_overlapping_real_data(relative):
    root = Path(__file__).resolve().parents[1]
    config = SimpleNamespace(getoption=lambda name: str(root / relative))
    with pytest.raises(pytest.UsageError, match="must not overlap input_output_data"):
        pytest_configure(config)


@pytest.mark.parametrize("relative", [None, "dev/tmp/pytest-synthetic"])
def test_pytest_allows_separate_synthetic_scratch(relative, tmp_path, monkeypatch):
    monkeypatch.setattr(conftest, "__file__", str(tmp_path / "tests/conftest.py"))
    monkeypatch.delenv("PYTEST_DEBUG_TEMPROOT", raising=False)
    config = SimpleNamespace(
        getoption=lambda name: str(tmp_path / relative) if relative else None
    )
    pytest_configure(config)


def test_pytest_creates_default_development_scratch(tmp_path, monkeypatch):
    monkeypatch.setattr(conftest, "__file__", str(tmp_path / "tests/conftest.py"))
    monkeypatch.delenv("PYTEST_DEBUG_TEMPROOT", raising=False)
    expected = tmp_path / "dev/tmp/pytest"
    assert not expected.exists()
    pytest_configure(SimpleNamespace(getoption=lambda name: None))
    assert expected.is_dir()
    assert os.environ["PYTEST_DEBUG_TEMPROOT"] == str(expected.resolve())
    assert not (tmp_path / "dev/custom").exists()


@pytest.mark.parametrize("override", ["basetemp", "environment"])
def test_pytest_preserves_explicit_temporary_storage(override, tmp_path, monkeypatch):
    monkeypatch.setattr(conftest, "__file__", str(tmp_path / "tests/conftest.py"))
    custom = tmp_path / "dev/custom/tmp/example"
    monkeypatch.delenv("PYTEST_DEBUG_TEMPROOT", raising=False)
    if override == "environment":
        monkeypatch.setenv("PYTEST_DEBUG_TEMPROOT", str(custom))
    pytest_configure(SimpleNamespace(
        getoption=lambda name: str(custom) if override == "basetemp" else None
    ))
    assert not (tmp_path / "dev/tmp/pytest").exists()
    if override == "environment":
        assert os.environ["PYTEST_DEBUG_TEMPROOT"] == str(custom)
    else:
        assert "PYTEST_DEBUG_TEMPROOT" not in os.environ


def test_pytest_rejects_temp_root_environment_inside_data(monkeypatch):
    private = Path(__file__).resolve().parents[1] / "input_output_data/inference_models"
    monkeypatch.setenv("PYTEST_DEBUG_TEMPROOT", str(private))
    with pytest.raises(pytest.UsageError, match="must not overlap input_output_data"):
        pytest_configure(SimpleNamespace(getoption=lambda name: None))
