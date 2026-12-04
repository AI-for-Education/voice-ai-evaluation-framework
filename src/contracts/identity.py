"""Dependency-light identities shared by preparation, inference and evaluation."""
from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from contracts.output_paths import resolve_output_path
from contracts.paths import repository_root


def sha256_file(path: str | Path) -> str:
    """Return a lowercase SHA-256 digest while reading the file in bounded chunks."""
    digest = hashlib.sha256()
    with resolve_output_path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_identity(path: str | Path) -> dict[str, Any]:
    recorded = Path(path)
    resolved = resolve_output_path(path)
    identity: dict[str, Any] = {"path": str(recorded), "exists": resolved.is_file()}
    if resolved.is_file():
        identity.update(
            size_bytes=resolved.stat().st_size,
            sha256=sha256_file(resolved),
        )
    return identity


def canonical_json_sha256(value: Any) -> str:
    encoded = json.dumps(
        json_safe(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _find_repository_root(start: Path) -> Path:
    resolved = start.resolve()
    for candidate in (resolved, *resolved.parents):
        if (candidate / ".git").exists():
            return candidate
    return resolved


def _source_tree_identity(root: Path) -> dict[str, Any]:
    candidates: set[Path] = set()
    for name in (
        "docker-compose.yml",
        "pyproject.toml",
    ):
        candidate = root / name
        if candidate.is_file():
            candidates.add(candidate)
    for pattern in ("*.py", "*.sh"):
        candidates.update(path for path in root.glob(pattern) if path.is_file())

    docker_root = root / "docker"
    if docker_root.is_dir():
        candidates.update(path for path in docker_root.rglob("*") if path.is_file())

    for source_root in (root / "src", root / "scripts"):
        if not source_root.is_dir():
            continue
        for path in source_root.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(source_root)
            if any(part in {"__pycache__", "models", "tmp", "_legacy"} for part in relative.parts):
                continue
            if path.suffix.lower() in {".json", ".py", ".sh", ".yaml", ".yml", ".kt", ".sha256"}:
                candidates.add(path)

    files: dict[str, str] = {}
    for candidate in sorted(candidates):
        try:
            files[candidate.relative_to(root).as_posix()] = sha256_file(candidate)
        except OSError:
            continue
    return {
        "file_count": len(files),
        "sha256": canonical_json_sha256(files),
        "files": files,
    }


def _git_files_identity(root: Path) -> dict[str, Any]:
    marker = root / ".git"
    git_directory = marker
    try:
        if marker.is_file():
            marker_value = marker.read_text(encoding="utf-8").strip()
            prefix, separator, value = marker_value.partition(":")
            if separator and prefix.lower() == "gitdir":
                git_directory = (root / value.strip()).resolve()
        head_value = (git_directory / "HEAD").read_text(encoding="utf-8").strip()
    except OSError as exc:
        return {
            "available": False,
            "root": str(root),
            "source": "git_files_fallback",
            "error": str(exc),
        }

    branch: str | None = None
    commit: str | None = None
    if head_value.startswith("ref: "):
        reference = head_value.removeprefix("ref: ").strip()
        if reference.startswith("refs/heads/"):
            branch = reference.removeprefix("refs/heads/")
        reference_path = git_directory / reference
        try:
            commit = reference_path.read_text(encoding="utf-8").strip()
        except OSError:
            packed_refs = git_directory / "packed-refs"
            try:
                for raw_line in packed_refs.read_text(encoding="utf-8").splitlines():
                    if raw_line.startswith(("#", "^")):
                        continue
                    candidate_commit, separator, candidate_ref = raw_line.partition(" ")
                    if separator and candidate_ref == reference:
                        commit = candidate_commit
                        break
            except OSError:
                pass
    else:
        commit = head_value

    return {
        "available": bool(commit),
        "root": str(root),
        "commit": commit,
        "branch": branch,
        "dirty": None,
        "status_porcelain": None,
        "source": "git_files_fallback",
        "dirty_state_note": "Git executable unavailable; source_tree identifies exact inference code.",
    }


def git_identity(start: str | Path | None = None) -> dict[str, Any]:
    command_root = _find_repository_root(Path(start) if start is not None else repository_root())

    def run(*arguments: str) -> str:
        return subprocess.run(
            [
                "git",
                "-c",
                f"safe.directory={command_root}",
                "-C",
                str(command_root),
                *arguments,
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    source_tree = _source_tree_identity(command_root)
    try:
        root = run("rev-parse", "--show-toplevel")
        commit = run("rev-parse", "HEAD")
        branch_value = run("rev-parse", "--abbrev-ref", "HEAD")
        status = run("status", "--porcelain", "--untracked-files=normal")
    except (OSError, subprocess.CalledProcessError) as exc:
        fallback = _git_files_identity(command_root)
        fallback["git_command_error"] = str(exc)
        fallback["source_tree"] = source_tree
        return fallback
    return {
        "available": True,
        "root": root,
        "commit": commit,
        "branch": None if branch_value == "HEAD" else branch_value,
        "dirty": bool(status),
        "status_porcelain": status.splitlines(),
        "source": "git_command",
        "source_tree": source_tree,
    }


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return json_safe(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        try:
            return json_safe(to_dict())
        except Exception:  # noqa: BLE001 - Third-party metadata serializers are best-effort.
            return {}
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(value):
            return json_safe(OmegaConf.to_container(value, resolve=True))
    except (ImportError, TypeError, ValueError):
        pass
    if hasattr(value, "__dict__"):
        return json_safe(vars(value))
    return str(value)
