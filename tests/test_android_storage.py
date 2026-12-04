"""Repository build/output roles must not redirect through filesystem links."""

import os
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from inference.runtimes.onnxruntime.android.storage import (
    DEFAULT_ENVIRONMENT_ROOT,
    DEFAULT_WORKSPACE,
    AndroidStoragePaths,
)


def test_android_storage_keeps_reusable_assets_separate_from_private_output(tmp_path):
    storage = AndroidStoragePaths(tmp_path)
    environment = tmp_path / DEFAULT_ENVIRONMENT_ROOT
    workspace = tmp_path / DEFAULT_WORKSPACE
    assert storage.environment_root == environment
    assert storage.workspace == workspace
    assert storage.source == environment / "source"
    assert storage.project == environment / "source/android/NemoAsrDemo"
    assert storage.gradle_cache == environment / "gradle_cache"
    assert storage.build_identity == environment / "build_identity.json"
    assert not environment.exists()
    assert not workspace.exists()
    storage.create()
    assert environment.is_dir() and workspace.is_dir()
    assert not storage.source.exists()
    assert not storage.gradle_cache.exists()
    assert not (tmp_path / ".android").exists()
    storage.validate(workspace / "pilot.jsonl", workspace / "transfer.bin")


@pytest.mark.parametrize("setting,value", [
    ("environment_root", "../outside"),
    ("environment_root", "input_output_data/input/android"),
    ("environment_root", "input_output_data/output/android"),
    ("environment_root", "input_output_data/inference_models/onnxruntime"),
    ("environment_root", "input_output_data/inference_models/onnxruntime/models"),
    ("environment_root", "input_output_data/inference_models/onnxruntime/models/bundle/android"),
    ("environment_root", "input_output_data/inference_models/onnxruntime/../../input/android"),
    ("workspace", "../outside"),
    ("workspace", "input_output_data/input/android"),
    ("workspace", "input_output_data/output"),
    ("workspace", "input_output_data/inference_models/onnxruntime/android/transfers"),
    ("workspace", "input_output_data/output/../../dev/android"),
])
def test_android_storage_rejects_roots_outside_their_roles(tmp_path, setting, value):
    with pytest.raises(ValueError):
        AndroidStoragePaths(tmp_path, **{setting: value})
    assert not (tmp_path / "input_output_data").exists()


def test_android_storage_accepts_explicit_absolute_roots(tmp_path):
    environment = tmp_path / DEFAULT_ENVIRONMENT_ROOT
    workspace = tmp_path / DEFAULT_WORKSPACE
    storage = AndroidStoragePaths(tmp_path, environment, workspace)
    assert storage.environment_root == environment
    assert storage.workspace == workspace


def test_android_storage_canonicalizes_legacy_output_writes(tmp_path):
    legacy = tmp_path / "input_output_data/output/android_emulator"
    legacy.mkdir(parents=True)
    storage = AndroidStoragePaths(tmp_path, workspace=legacy)
    assert storage.workspace == tmp_path / DEFAULT_WORKSPACE
    assert legacy.is_dir()
    assert not storage.workspace.exists()


def test_android_storage_rejects_external_absolute_roots(tmp_path):
    with pytest.raises(ValueError):
        AndroidStoragePaths(tmp_path, workspace=tmp_path.parent / "external-android")


def test_android_storage_validates_dynamic_child_destinations(tmp_path):
    storage = AndroidStoragePaths(tmp_path)
    storage.validate(storage.project / "app/src/main/assets/asr/model.int8.onnx")
    storage.validate(storage.workspace / "evaluation_example.log")
    with pytest.raises(ValueError, match="outside its roots"):
        storage.validate(tmp_path / "input_output_data/input/recording.wav")
    with pytest.raises(ValueError):
        storage.validate(storage.project / "../../../../../../private.wav")


def _directory_link(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    target.mkdir(parents=True, exist_ok=True)
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Directory symlinks are unavailable: {exc}")


@pytest.mark.parametrize("role", ["environment", "workspace"])
@pytest.mark.parametrize("inward", [False, True])
def test_android_storage_rejects_linked_roots_even_when_link_target_is_inward(tmp_path, role, inward):
    relative = DEFAULT_ENVIRONMENT_ROOT if role == "environment" else DEFAULT_WORKSPACE
    link = tmp_path / relative
    target = link.parent / "alternate" if inward else tmp_path / "external"
    _directory_link(link, target)
    with pytest.raises(ValueError, match="Linked Android storage"):
        AndroidStoragePaths(tmp_path)


@pytest.mark.parametrize("relative", [
    "source", "source/android", "source/android/NemoAsrDemo", "gradle_cache",
])
def test_android_storage_rechecks_linked_build_children_after_initialization(tmp_path, relative):
    storage = AndroidStoragePaths(tmp_path)
    storage.create()
    _directory_link(storage.environment_root / relative, tmp_path / "external")
    with pytest.raises(ValueError, match="Linked Android storage"):
        storage.validate()


def test_android_storage_rejects_deep_child_links_at_the_io_boundary(tmp_path):
    storage = AndroidStoragePaths(tmp_path)
    storage.create()
    link = storage.project / "app/src/main/assets/asr"
    _directory_link(link, storage.environment_root / "alternate-assets")
    with pytest.raises(ValueError, match="Linked Android storage"):
        storage.validate(link / "model.int8.onnx")


def test_android_storage_rejects_links_on_dynamic_private_output(tmp_path):
    storage = AndroidStoragePaths(tmp_path)
    storage.create()
    link = storage.workspace / "transfers"
    _directory_link(link, tmp_path / "outside-output")
    with pytest.raises(ValueError, match="Linked Android storage"):
        storage.validate(link / "manifest.bin")


@pytest.mark.parametrize("relative", [
    DEFAULT_ENVIRONMENT_ROOT,
    DEFAULT_ENVIRONMENT_ROOT + "/source",
    DEFAULT_ENVIRONMENT_ROOT + "/source/android",
    DEFAULT_ENVIRONMENT_ROOT + "/source/android/NemoAsrDemo",
    DEFAULT_ENVIRONMENT_ROOT + "/gradle_cache",
    DEFAULT_ENVIRONMENT_ROOT + "/build_identity.json",
    DEFAULT_WORKSPACE,
])
@pytest.mark.parametrize("link_kind", ["symlink", "reparse"])
def test_android_storage_rejects_link_metadata_without_platform_privileges(
    tmp_path, monkeypatch, relative, link_kind,
):
    storage = AndroidStoragePaths(tmp_path)
    original = Path.lstat
    link = tmp_path / relative

    def reparse_stat(path, *args, **kwargs):
        if path == link:
            return SimpleNamespace(
                st_mode=stat.S_IFLNK if link_kind == "symlink" else stat.S_IFDIR,
                st_file_attributes=0 if link_kind == "symlink" else 0x400,
            )
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", reparse_stat)
    with pytest.raises(ValueError, match="Linked Android storage"):
        storage.validate()


@pytest.mark.skipif(os.name != "nt", reason="Windows junction behavior")
def test_android_storage_rejects_windows_junctions(tmp_path):
    storage = AndroidStoragePaths(tmp_path)
    storage.create()
    target = tmp_path / "outside-output"
    target.mkdir()
    # No shell interpretation of paths: mklink receives separate arguments.
    result = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(storage.gradle_cache), str(target)],
        capture_output=True, check=False,
    )
    if result.returncode:
        pytest.skip("Windows junction creation is unavailable")
    with pytest.raises(ValueError, match="Linked Android storage"):
        storage.validate()
