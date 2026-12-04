from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from contracts.dataset_paths import (
    dataset_root as logical_dataset_root,
)
from contracts.dataset_paths import (
    prepared_directory,
    raw_directory,
)
from contracts.output_paths import resolve_output_path


@dataclass
class DatasetPaths:
    """Canonical raw dataset identity with separately resolved source locations."""

    root: Path
    audio_root: Path
    textgrid_root: Path
    canonical_csv: Path
    metadata_csv: Path
    annotator: str | None = None

    @property
    def raw_root(self) -> Path:
        return raw_directory(self.root)

    @property
    def prepared_root(self) -> Path:
        return prepared_directory(self.root)

    @property
    def dataset_id(self) -> str:
        return self.root.name


class DatasetLayoutError(ValueError):
    pass


def _pick_one(paths: list[Path], description: str) -> Path:
    if not paths:
        raise DatasetLayoutError(f"Could not find {description} in dataset")
    return min(paths)


def _find_csv(root: Path, pattern: str, description: str) -> Path:
    matches = [
        path for path in root.rglob(pattern)
        if "02_prepared" not in path.relative_to(root).parts
    ]
    return _pick_one(matches, description)


def _find_directory(root: Path, name: str) -> Path:
    matches = [
        path for path in root.rglob(name)
        if path.is_dir() and "02_prepared" not in path.relative_to(root).parts
    ]
    return _pick_one(matches, f"directory '{name}'")


def resolve_dataset_paths(dataset_root: str | Path, annotator: str | None = None) -> DatasetPaths:
    """Discover raw sources while retaining the canonical stage-first dataset ID."""
    requested_root = resolve_output_path(dataset_root).expanduser().resolve()
    root = logical_dataset_root(requested_root)
    raw_root = raw_directory(requested_root)
    if not raw_root.is_dir():
        raise DatasetLayoutError(f"Dataset root '{raw_root}' does not exist")

    canonical_csv = _find_csv(raw_root, "Student_Full_Canonical_EGRA*.csv", "Student Full Canonical CSV")
    metadata_csv = _find_csv(raw_root, "Student_MetaData_EGRA*.csv", "Student MetaData CSV")

    # locate 0_IAR or 0IAR hub directory if present; otherwise rely on specific subdirectories
    iar_dir = None
    for iar_name in ["0_IAR", "0IAR"]:
        try:
            iar_dir = _find_directory(raw_root, iar_name)
            break
        except DatasetLayoutError:
            continue
    
    # Try to find audio directory (optional for evaluation if transcriptions already exist)
    audio_root = None
    for audio_name in ["0_Audio", "0Audio"]:
        try:
            audio_root = _find_directory(iar_dir if iar_dir else raw_root, audio_name)
            break
        except DatasetLayoutError:
            continue
    
    # If audio not found, create a dummy path (evaluation doesn't always need audio)
    if audio_root is None:
        audio_root = raw_root / "0_Audio"  # Dummy path, won't be used if transcriptions exist
    
    textgrid_parent = _find_directory(iar_dir if iar_dir else raw_root, "2_TextGrid")

    chosen_textgrid_dir = textgrid_parent
    chosen_annotator: str | None = None
    if annotator:
        candidate = textgrid_parent / annotator
        if candidate.is_dir():
            chosen_textgrid_dir = candidate
            chosen_annotator = annotator
        else:
            raise DatasetLayoutError(
                f"Annotator '{annotator}' not found under '{textgrid_parent}'."
            )

    return DatasetPaths(
        root=root,
        audio_root=audio_root,
        textgrid_root=chosen_textgrid_dir,
        canonical_csv=canonical_csv,
        metadata_csv=metadata_csv,
        annotator=chosen_annotator,
    )
