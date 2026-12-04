"""Numbered workflow output locations and read compatibility for saved runs.

Recorded paths remain part of run identity. Resolve them only at file I/O; do
not rewrite manifest rows, checkpoint hashes or historical metadata.
"""

from __future__ import annotations

from pathlib import Path

from contracts.dataset_paths import canonical_input_path, resolve_input_path
from contracts.paths import repository_root

DEFAULT_OUTPUT_ROOT = Path("input_output_data/output")
_DIRECTORIES = {
    "transcripts": "01_infer/transcripts",
    "evaluations": "02_evaluate/evaluations",
    "leaderboards": "02_evaluate/leaderboards",
    "android_emulator": "98_support/android_emulator",
}
_LEGACY = {
    "experiments": "01_prepare/datasets",
    "transcripts": "01_infer/transcripts",
    "evaluations": "02_evaluate/evaluations",
    "leaderboards": "02_evaluate/leaderboards",
    "figures": "02_evaluate/figures",
    "02_infer": "01_infer",
    "03_evaluate": "02_evaluate",
    "configuration_corrected": "90_checks/configuration_comparisons",
    "smoke_tests": "90_checks/saved_smoke_tests",
    "android_emulator": "98_support/android_emulator",
    "installers": "98_support/installers",
    "model_downloads": "98_support/downloads",
    "logs": "98_support/logs",
    "run_queues": "98_support/queues",
    "tmp": "98_support/temporary",
    "Z_ignored": "99_archive/legacy",
}
_STAGES = {"01_prepare", "01_infer", "02_infer", "02_evaluate", "03_evaluate", "90_checks", "98_support"}


def output_directory(
    kind: str, output_root: str | Path = DEFAULT_OUTPUT_ROOT, *, smoke_test: bool = False
) -> Path:
    """Return a workflow directory below the caller's overall output root."""
    root = Path(output_root)
    if smoke_test:
        root = root / "90_checks" / "smoke_tests"
    return root / _DIRECTORIES[kind]


def _output_parts(path: str | Path) -> tuple[Path, tuple[str, ...], bool] | None:
    # Normalize separators to recognize provenance written on either host or
    # Docker. Only the two supported data mounts may be rebased to this checkout.
    raw = str(path).replace("\\", "/")
    parts = tuple(raw.split("/"))
    for index in range(len(parts) - 1):
        if (parts[index], parts[index + 1]) in {
            ("input_output_data", "output"), ("io", "output")
        }:
            return Path("/".join(parts[:index + 2])), parts[index + 2:], True
    # Custom output roots are supported too, without interpreting arbitrary
    # folders called transcripts/evaluations as checkout data.
    physical = Path(path)
    for index, part in enumerate(physical.parts):
        if part in _LEGACY or part in _STAGES:
            scope = Path(*physical.parts[:index])
            if scope.name == "output" or any((scope / stage).is_dir() for stage in _STAGES):
                return scope, physical.parts[index:], False
    return None


def _history_parts(path: str | Path) -> tuple[Path, tuple[str, ...], bool] | None:
    """Recognize explicitly requested history, outside normal workflow paths."""
    parts = tuple(str(path).replace("\\", "/").split("/"))
    for index in range(len(parts) - 2):
        if parts[index:index + 3] == ("dev", "custom", "history"):
            prefix = "/".join(parts[:index]) or ("/" if index and not parts[0] else ".")
            return Path(prefix) / "input_output_data", parts[index + 3:], True
    for index in range(len(parts) - 1):
        if parts[index] not in {"input_output_data", "io"}:
            continue
        storage = Path("/".join(parts[:index + 1]))
        if parts[index + 1] in {"archive", "history"}:
            return storage, parts[index + 2:], True
        if index + 2 < len(parts) and parts[index + 1] == "output":
            if parts[index + 2] == "99_archive":
                return storage, parts[index + 3:], True
            if parts[index + 2] == "Z_ignored":
                return storage, ("legacy", *parts[index + 3:]), True
    # Custom storage roots named output use their owning repository's dev tree.
    for index in range(len(parts) - 1):
        prefix = "/".join(parts[:index]) or ("/" if index and not parts[0] else ".")
        storage = Path(prefix)
        if parts[index] == "output" and parts[index + 1] in {"99_archive", "Z_ignored"}:
            tail = parts[index + 2:]
            if parts[index + 1] == "Z_ignored":
                tail = ("legacy", *tail)
            return storage, tail, False
        if parts[index] == "history" and (storage / "output").is_dir():
            return storage, parts[index + 1:], False
    return None


def _history_candidates(storage: Path, tail: tuple[str, ...]) -> tuple[Path, ...]:
    candidates = (
        storage.parent.joinpath("dev", "custom", "history", *tail),
        storage.joinpath("history", *tail),
        storage.joinpath("output", "99_archive", *tail),
        storage.joinpath("archive", *tail),
    )
    if tail[:1] == ("legacy",):
        candidates += (storage.joinpath("output", "Z_ignored", *tail[1:]),)
    return candidates


def canonical_output_path(path: str | Path) -> Path:
    """Map a known old output location, even when its leaf does not exist yet."""
    prepared = canonical_input_path(path)
    if prepared != Path(path):
        return prepared
    history = _history_parts(path)
    if history is not None:
        return history[0].parent.joinpath("dev", "custom", "history", *history[1])
    split = _output_parts(path)
    if split is None:
        return Path(path)
    root, tail, _ = split
    if tail and tail[0] in _LEGACY:
        return root / _LEGACY[tail[0]] / Path(*tail[1:])
    if len(tail) == 1 and tail[0].endswith(".log"):
        return root / _LEGACY["logs"] / tail[0]
    return root.joinpath(*tail)


def resolve_output_path(path: str | Path) -> Path:
    """Prefer a literal existing path, then a relocated path in the same scope."""
    original = Path(path)
    if original.exists():
        return original
    input_path = resolve_input_path(path)
    if input_path.exists():
        return input_path
    canonical = canonical_output_path(path)
    if canonical.exists():
        return canonical
    history = _history_parts(path)
    if history is not None:
        storage, tail, rebase = history
        scopes = (storage, repository_root() / "input_output_data") if rebase else (storage,)
        for scope in scopes:
            for candidate in _history_candidates(scope, tail):
                if candidate.exists():
                    return candidate
    intermediate = None
    old = _output_parts(path)
    previous = {
        "transcripts": "02_infer/transcripts",
        "evaluations": "03_evaluate/evaluations",
        "leaderboards": "03_evaluate/leaderboards",
        "figures": "03_evaluate/figures",
    }
    if old is not None and old[1] and old[1][0] in previous:
        intermediate = old[0] / previous[old[1][0]] / Path(*old[1][1:])
        if intermediate.exists():
            return intermediate
    for candidate in (original, canonical, intermediate):
        if candidate is None:
            continue
        split = _output_parts(candidate)
        if split is not None and split[2]:
            local = repository_root() / DEFAULT_OUTPUT_ROOT / Path(*split[1])
            if local.exists():
                return local
    return original


def _stage_scope(root: Path, leaf: str) -> tuple[Path, bool] | None:
    if root.name != leaf:
        return None
    stages = {"01_infer", "02_infer"} if leaf == "transcripts" else {"02_evaluate", "03_evaluate"}
    if root.parent.name in stages:
        return root.parent.parent, True
    return root.parent, False


def evaluation_run_from_transcript(path: str | Path) -> Path | None:
    """Derive a new evaluation destination from an old or numbered run file."""
    source = resolve_output_path(path)
    if source.name not in {"transcriptions.jsonl", "run_metadata.json"}:
        return None
    run = source.parent
    scope = _stage_scope(run.parent, "transcripts")
    if scope is None:
        return None
    return output_directory("evaluations", scope[0]) / run.name


def evaluation_run_from_manifest(path: str | Path) -> Path | None:
    """Keep an existing evaluation manifest in its owning run directory."""
    source = resolve_output_path(path)
    if source.parent.name == "manifests" and source.parent.parent.parent.name == "evaluations":
        return source.parent.parent
    return None


def transcript_metadata_candidates(evaluations_root: str | Path, run_id: str) -> tuple[Path, ...]:
    """Find inference metadata across the separate inference/evaluation stages."""
    root = resolve_output_path(evaluations_root)
    scope = _stage_scope(root, "evaluations")
    if scope is None:
        return (root.parent / "transcripts" / run_id / "run_metadata.json",)
    base, numbered = scope
    old = base / "transcripts" / run_id / "run_metadata.json"
    previous = base / "02_infer" / "transcripts" / run_id / "run_metadata.json"
    new = output_directory("transcripts", base) / run_id / "run_metadata.json"
    ordered = (new, previous, old) if numbered else (old, new, previous)
    return tuple(dict.fromkeys(resolve_output_path(candidate) for candidate in ordered))


def evaluation_roots(path: str | Path) -> tuple[Path, ...]:
    """Scan exact old/new benchmark roots without descending into saved checks."""
    root = Path(path)
    scope = _stage_scope(root, "evaluations")
    if scope is None:
        return (resolve_output_path(root),)
    base, numbered = scope
    # Arbitrary explicit roots remain exact. A numbered root is unambiguous;
    # a legacy root needs a recognized data scope or an existing new sibling.
    new = output_directory("evaluations", base)
    if not numbered and _output_parts(root) is None and not new.is_dir():
        return (root,)
    old = base / "evaluations"
    previous = base / "03_evaluate" / "evaluations"
    ordered = (root, new, previous, old)
    return tuple(dict.fromkeys(resolve_output_path(candidate) for candidate in ordered))
