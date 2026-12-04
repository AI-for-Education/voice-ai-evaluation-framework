"""Separate reusable Android build assets from private runtime output files.

This contract governs repository files only. Host Android SDKs, AVDs and their
virtual disks remain managed by the user's Android installation.
"""

from __future__ import annotations

import stat
from pathlib import Path

from contracts.output_paths import canonical_output_path

DEFAULT_ENVIRONMENT_ROOT = "input_output_data/inference_models/onnxruntime/android"
DEFAULT_WORKSPACE = "input_output_data/output/98_support/android_emulator"


def _reject_links(path: Path, repository: Path) -> None:
    """Reject existing links/reparse points without following a directory tree."""
    try:
        relative = path.relative_to(repository)
    except ValueError as exc:
        raise ValueError(f"Android storage path is outside the repository: {path}") from exc
    current = repository
    for component in (None, *relative.parts):
        if component is not None:
            current = current / component
        try:
            info = current.lstat()
        except FileNotFoundError:
            continue
        # lstat preserves the link itself. Windows junctions and other reparse
        # points are included even on Python versions without Path.is_junction.
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError(f"Linked Android storage paths are not allowed: {current}")


class AndroidStoragePaths:
    """Checked build/output locations, without moving or creating host AVDs.

    Call ``validate(destination)`` immediately before accessing a dynamically
    named file. ``validate()`` checks the fixed roots and named build paths.
    Validation does not read recordings or scan cache directory contents.
    """

    def __init__(
        self,
        repository: Path,
        environment_root: str | Path = DEFAULT_ENVIRONMENT_ROOT,
        workspace: str | Path = DEFAULT_WORKSPACE,
    ) -> None:
        self.repository = Path(repository).absolute()
        # Check the supplied repository itself before resolving it, so a link
        # cannot silently become the storage trust anchor.
        _reject_links(self.repository, self.repository)
        self.repository = self.repository.resolve()
        self._model_scope = self.repository / "input_output_data/inference_models/onnxruntime"
        self._output_scope = self.repository / "input_output_data/output"
        self.environment_root = self._configured(environment_root)
        self.workspace = self._configured(workspace, output=True)
        self.validate()

    def _configured(self, configured: str | Path, *, output: bool = False) -> Path:
        if not str(configured).strip():
            raise ValueError("Android storage roots must not be empty")
        requested = self.repository / configured
        _reject_links(requested, self.repository)
        # Canonicalize writes; saved output identities remain unchanged and
        # their read compatibility is handled separately at the I/O boundary.
        candidate = canonical_output_path(requested) if output else requested
        _reject_links(candidate, self.repository)
        return candidate.resolve()

    @property
    def source(self) -> Path:
        return self.environment_root / "source"

    @property
    def project(self) -> Path:
        return self.source / "android/NemoAsrDemo"

    @property
    def gradle_cache(self) -> Path:
        return self.environment_root / "gradle_cache"

    @property
    def build_identity(self) -> Path:
        return self.environment_root / "build_identity.json"

    def _contained(self, path: Path, scope: Path, label: str) -> None:
        _reject_links(path, self.repository)
        physical = path.resolve()
        if physical == scope or not physical.is_relative_to(scope):
            raise ValueError(f"Android {label} must be below {scope}: {path}")

    def validate(self, *paths: str | Path) -> None:
        """Recheck fixed paths and any concrete destinations before file I/O."""
        self._contained(self.environment_root, self._model_scope, "environment_root")
        self._contained(self.workspace, self._output_scope, "workspace")
        if self.environment_root.is_relative_to(self._model_scope / "models"):
            raise ValueError("Android build environment must not overlap model weights")
        if (self.environment_root.is_relative_to(self.workspace)
                or self.workspace.is_relative_to(self.environment_root)):
            raise ValueError("Android environment_root and workspace must not overlap")
        for path in (self.source, self.project, self.gradle_cache, self.build_identity):
            self._contained(path, self.environment_root, "build path")
        for configured in paths:
            path = self.repository / configured
            _reject_links(path, self.repository)
            physical = path.resolve()
            if not any(physical.is_relative_to(root) for root in (
                self.environment_root, self.workspace,
            )):
                raise ValueError(f"Android storage destination is outside its roots: {path}")

    def create(self) -> None:
        """Create only the checked environment/output roots, never an AVD."""
        self.validate()
        for root in (self.environment_root, self.workspace):
            root.mkdir(parents=True, exist_ok=True)
        self.validate()
