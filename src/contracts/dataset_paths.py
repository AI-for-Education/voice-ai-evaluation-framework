"""Stage-first dataset locations and read aliases for saved input paths."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path, PurePosixPath, PureWindowsPath

from contracts.paths import repository_root

DEFAULT_INPUT_ROOT = Path("input_output_data/input")
DEFAULT_COLLECTION = "sw_tz_child_egra"
_DATASET = "heldout_combined_fixed_20260525"
LEGACY_PREPARED_DATASETS = {_DATASET + "_exp41": _DATASET}
_SIDECARS = {"oral_passages.csv", "OLD_oral_passages_problematic_rows_20260813.csv"}
_STAGES = {"01_raw", "02_prepared"}
_JOURNALS = (
    Path("output/98_support/migrations/dataset-input-layout-v1/plan.json"),
    Path("output/98_support/migrations/input-stage-layout-v1/plan.json"),
)


def _plain_name(value: object) -> bool:
    return isinstance(value, str) and bool(value) and value not in {".", ".."} and not any(c in value for c in "/\\:")


def _relocated_local_plan(plan: dict, path: Path, storage: Path) -> bool:
    """Trust moved naming metadata only in this checkout's known journal slots."""
    declared = plan.get("data_root")
    if not isinstance(declared, str):
        return False
    recorded = PurePosixPath(declared.replace("\\", "/"))
    if recorded.name not in {"input_output_data", "io"} or not (
        recorded.is_absolute() or PureWindowsPath(declared).is_absolute()
    ):
        return False
    try:
        local_storage = (repository_root() / "input_output_data").resolve()
    except (OSError, RuntimeError, ValueError):
        return False
    return storage.resolve() == local_storage and path.resolve() in {
        local_storage / relative for relative in _JOURNALS
    }


@lru_cache(maxsize=32)
def _read_plan(path: Path, modified_ns: int, size: int, storage: Path) -> dict:
    # Cache only naming metadata from the large, immutable inventory plan.
    try:
        plan = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(plan, dict) or plan.get("schema_version") != 1:
        return {}
    if plan.get("data_root") != str(storage.resolve()) and not _relocated_local_plan(plan, path, storage):
        return {}
    if not _plain_name(plan.get("dataset_name")):
        return {}
    result = {"dataset_name": plan["dataset_name"]}
    if _plain_name(plan.get("prepared_name")):
        result["prepared_name"] = plan["prepared_name"]
    if "collection_name" in plan:
        collection = plan["collection_name"]
        if collection is not None and not _plain_name(collection):
            return {}
        result["collection_name"] = collection
    moves = []
    for operation in plan.get("operations", []):
        if not isinstance(operation, dict):
            continue
        source, target = operation.get("source"), operation.get("target")
        if not all(isinstance(p, str) and p and not Path(p).is_absolute() and ":" not in p and ".." not in p.replace("\\", "/").split("/") for p in (source, target)):
            continue
        moves.append((source, target))
    result["moves"] = tuple(moves)
    return result


def _plans(storage: Path) -> tuple[dict, ...]:
    result = []
    for relative in _JOURNALS:
        path = storage / relative
        try:
            info = path.stat()
        except OSError:
            continue
        plan = _read_plan(path, info.st_mtime_ns, info.st_size, storage)
        if plan:
            result.append(plan)
    return tuple(result)


def _effective_plans(storage: Path) -> tuple[dict, ...]:
    plans = _plans(storage)
    if not plans and storage.name in {"input_output_data", "io"} and not storage.is_dir():
        return _plans(repository_root() / "input_output_data")
    return plans


def _storage_parts(path: str | Path) -> tuple[Path, tuple[str, ...]] | None:
    parts = tuple(str(path).replace("\\", "/").split("/"))
    for index, part in enumerate(parts):
        if part in {"input_output_data", "io"} and index + 1 < len(parts) and parts[index + 1] in {"input", "output"}:
            return Path("/".join(parts[:index + 1])), parts[index + 1:]
    physical = Path(path)
    for index, part in enumerate(physical.parts):
        if part in {"input", "output"}:
            storage = Path(*physical.parts[:index])
            if _plans(storage):
                return storage, physical.parts[index:]
    return None


def _collection(dataset: str, plans: tuple[dict, ...]) -> str | None:
    for plan in reversed(plans):
        if plan["dataset_name"] == dataset and "collection_name" in plan:
            return plan["collection_name"]
    return DEFAULT_COLLECTION if dataset == _DATASET else None


def _stage_path(storage: Path, stage: str, dataset: str, relative: tuple[str, ...], plans: tuple[dict, ...]) -> Path:
    collection = _collection(dataset, plans)
    if stage == "01_raw" and relative[:1] == ("_derived",):
        stage = "02_prepared"
    return storage.joinpath("input", stage, *((collection,) if collection else ()), dataset, *relative)


def canonical_input_path(path: str | Path) -> Path:
    """Return the current input address without changing recorded file IDs."""
    split = _storage_parts(path)
    if split is None:
        return Path(path)
    storage, tail = split
    plans = _effective_plans(storage)
    if len(tail) >= 4 and tail[:2] == ("input", "01_raw") and "_derived" in tail[3:]:
        return canonical_input_path(storage.joinpath("input", "02_prepared", *tail[2:]))
    # Exact recorded sibling moves work for all source file types.
    for plan in reversed(plans):
        if "collection_name" not in plan:
            continue
        for source, target in plan["moves"]:
            old = Path(source).parts
            if tail[:len(old)] == old:
                return storage.joinpath(target, *tail[len(old):])
    if tail[0] == "input":
        if len(tail) < 2:
            return storage.joinpath(*tail)
        if tail[1] in _STAGES:
            if len(tail) >= 3 and _collection(tail[2], plans):
                return _stage_path(storage, tail[1], tail[2], tail[3:], plans)
            return storage.joinpath(*tail)
        if len(tail) == 2 and tail[1] in _SIDECARS:
            return storage / "input/01_raw" / DEFAULT_COLLECTION / tail[1]
        dataset = tail[1]
        nested_stage = len(tail) >= 3 and tail[2] in _STAGES
        stage = tail[2] if nested_stage else "01_raw"
        return _stage_path(storage, stage, dataset, tail[3:] if nested_stage else tail[2:], plans)
    prepared = None
    if tail[:3] == ("output", "01_prepare", "datasets") and len(tail) >= 4:
        prepared = tail[3:]
    elif tail[:2] == ("output", "experiments") and len(tail) >= 3:
        prepared = tail[2:]
    if prepared:
        old_name = prepared[0]
        dataset = LEGACY_PREPARED_DATASETS.get(old_name, old_name)
        for plan in plans:
            if old_name == plan.get("prepared_name"):
                dataset = plan["dataset_name"]
        return _stage_path(storage, "02_prepared", dataset, prepared[1:], plans)
    return Path(path)


def _read_candidates(storage: Path, tail: tuple[str, ...]) -> list[Path]:
    candidates = [storage.joinpath(*tail)]
    plans = _effective_plans(storage)
    for plan in reversed(plans):
        for source, target in plan["moves"]:
            new = Path(target).parts
            if tail[:len(new)] == new:
                candidates.append(storage.joinpath(source, *tail[len(new):]))
    if len(tail) < 3 or tail[0] != "input" or tail[1] not in _STAGES:
        return candidates
    stage = tail[1]
    if stage == "02_prepared" and "_derived" in tail[3:]:
        candidates.append(storage.joinpath("input", "01_raw", *tail[2:]))
    if tail[2] == DEFAULT_COLLECTION and len(tail) == 4 and tail[3] in _SIDECARS:
        candidates.append(storage / "input" / tail[3])
        return candidates
    index = 2
    for dataset in (_DATASET, *(plan["dataset_name"] for plan in plans)):
        collection = _collection(dataset, plans)
        if collection and tail[2:4] == (collection, dataset):
            index = 3
            break
    dataset, relative = tail[index], tail[index + 1:]
    if stage == "02_prepared" and relative[:1] == ("_derived",):
        candidates.extend((
            storage.joinpath("input", "01_raw", *tail[2:]),
            storage.joinpath("input", dataset, "01_raw", *relative),
            storage.joinpath("input", dataset, *relative),
        ))
    candidates.extend((
        storage.joinpath("input", dataset, stage, *relative),
        storage.joinpath("input", stage, dataset, *relative),
    ))
    if stage == "01_raw":
        candidates.append(storage.joinpath("input", dataset, *relative))
    else:
        names = [dataset]
        names.extend(old for old, new in LEGACY_PREPARED_DATASETS.items() if new == dataset)
        names.extend(plan["prepared_name"] for plan in plans if plan["dataset_name"] == dataset and "prepared_name" in plan)
        for name in names:
            candidates.extend((
                storage.joinpath("output/01_prepare/datasets", name, *relative),
                storage.joinpath("output/experiments", name, *relative),
            ))
    return list(dict.fromkeys(candidates))


def resolve_input_path(path: str | Path) -> Path:
    """Find physical inputs across migrations while preserving saved strings."""
    original = Path(path)
    if original.exists():
        return original
    split = _storage_parts(path)
    if split is None or not (split[1][0] == "input" or split[1][:2] == ("output", "experiments") or split[1][:3] == ("output", "01_prepare", "datasets")):
        return original
    current = _storage_parts(canonical_input_path(path))
    if current is None:
        return original
    candidates = _read_candidates(*current)
    if split[0].name in {"input_output_data", "io"}:
        local = repository_root() / "input_output_data"
        candidates.extend((local.joinpath(*split[1]), *_read_candidates(local, current[1])))
    return next((candidate for candidate in candidates if candidate.exists()), original)


def dataset_root(path: str | Path) -> Path:
    """Return the canonical raw dataset root from either stage's root."""
    root = canonical_input_path(Path(path).expanduser())
    split = _storage_parts(root)
    if split and len(split[1]) >= 3 and split[1][1] in _STAGES:
        return split[0].joinpath("input", "01_raw", *split[1][2:])
    if root.name in _STAGES:
        return root.parent
    # Explicit stage roots may also live outside the standard storage mount.
    if "02_prepared" in root.parts:
        index = len(root.parts) - 1 - root.parts[::-1].index("02_prepared")
        return Path(*root.parts[:index], "01_raw", *root.parts[index + 1:])
    return root


def raw_directory(path: str | Path) -> Path:
    """Resolve raw sources, including older flat or dataset-first trees."""
    resolved = resolve_input_path(dataset_root(path))
    raw = resolved / "01_raw"
    return raw if raw.is_dir() else resolved


def prepared_directory(path: str | Path) -> Path:
    """Choose the prepared stage while retaining collection and dataset names."""
    root = dataset_root(path)
    split = _storage_parts(root)
    if split and len(split[1]) >= 3 and split[1][1] == "01_raw":
        return split[0].joinpath("input", "02_prepared", *split[1][2:])
    if "01_raw" in root.parts:
        index = len(root.parts) - 1 - root.parts[::-1].index("01_raw")
        return Path(*root.parts[:index], "02_prepared", *root.parts[index + 1:])
    return root / "02_prepared"
