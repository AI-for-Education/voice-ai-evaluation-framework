#!/usr/bin/env python3
"""Prepare and verify three ASR source fingerprints; never launch or upload.

Preparation needs PyYAML (already a SkyRun dependency). VM verification uses only
the Python standard library. This initial version supports one NeMo .nemo bundle.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

ROOTS = ("src", "scripts/skyrun/run_cloud_nemo.py", "pyproject.toml", "docker-compose.yml")
SKIP_DIRS = {".git", ".venv", "venv", "env", "__pycache__", ".pytest_cache",
             ".ruff_cache", ".cache", "node_modules", "input_output_data", "dev", "tmp"}
ALLOWED_SUFFIXES = {".py", ".json", ".yaml", ".yml", ".md", ".sha256", ".kt", ".toml", ".txt"}
MAX_FILE = 16 * 1024 * 1024
MAX_CODE = 64 * 1024 * 1024
MAX_FILES = 5000
SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def safe_name(value: str) -> str:
    require(isinstance(value, str) and bool(value), "Empty/non-string archive path")
    require(not any(ord(c) < 32 for c in value) and "\\" not in value and ":" not in value,
            "Unsafe archive path characters")
    path = PurePosixPath(value)
    require(not path.is_absolute() and all(p not in ("", ".", "..") for p in value.split("/")),
            "Unsafe archive path")
    return value


def uri(value: str) -> str:
    require(isinstance(value, str) and bool(re.fullmatch(r"gs://[a-z0-9][a-z0-9._-]*/[^\s?#]+", value)),
            "Expected an explicit gs:// object/prefix without query or generation suffix")
    return value


def fingerprint(path: Path) -> dict:
    """Hash a stable, regular file in bounded memory, refusing symbolic links."""
    before = path.lstat()
    require(stat.S_ISREG(before.st_mode), f"Not a regular file: {path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        opened = os.fstat(stream.fileno())
        require((before.st_dev, before.st_ino) == (opened.st_dev, opened.st_ino), "Source changed before hashing")
        digest = hashlib.sha256()
        size = 0
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
        after = os.fstat(stream.fileno())
    require((opened.st_size, opened.st_mtime_ns, opened.st_ctime_ns) ==
            (after.st_size, after.st_mtime_ns, after.st_ctime_ns) and size == after.st_size,
            f"Source changed while hashing: {path}")
    require(path.lstat() == after, f"Source replaced while hashing: {path}")
    return {"sha256": digest.hexdigest(), "bytes": size}


def selected_files(repo: Path) -> list[Path]:
    """Explicit runtime allowlist; includes current dirty/untracked source bytes."""
    found = []
    for root in ROOTS:
        start = repo / root
        require(start.exists(), f"Missing required runtime path: {root}")
        pending = [start]
        while pending:
            path = pending.pop()
            lower = path.name.lower()
            if path.name in SKIP_DIRS or lower.startswith((".", "service_account")) or "credential" in lower or "secret" in lower:
                continue
            require(not path.is_symlink(), f"Code symlinks are not allowed: {path}")
            if path.is_dir():
                pending.extend(sorted(path.iterdir(), reverse=True))
                continue
            require(path.is_file(), f"Special code file rejected: {path}")
            if lower in {"token.json", "tokens.json", "id_rsa", "id_ed25519"}:
                continue
            if path.suffix.lower() not in ALLOWED_SUFFIXES:
                continue
            require(path.stat().st_size <= MAX_FILE, f"Oversized runtime file: {path}")
            found.append(path)
    found.sort(key=lambda p: p.relative_to(repo).as_posix())
    require(len(found) <= MAX_FILES and sum(p.stat().st_size for p in found) <= MAX_CODE,
            "Runtime snapshot exceeds safety limits")
    require(any(p.relative_to(repo).as_posix() == ROOTS[1] for p in found), "Native runner excluded")
    return found


def file_state(files: list[Path]) -> dict:
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ctime_ns) for p in files}


def package_code(repo: Path, destination: Path) -> list[str]:
    files = selected_files(repo)
    initial = file_state(files)
    names = []
    with tarfile.open(destination, "x", format=tarfile.PAX_FORMAT) as archive:
        for path in files:
            name = safe_name(path.relative_to(repo).as_posix())
            before = path.lstat()
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
            with os.fdopen(os.open(path, flags), "rb") as source:
                opened = os.fstat(source.fileno())
                require(stat.S_ISREG(opened.st_mode) and (before.st_dev, before.st_ino) ==
                        (opened.st_dev, opened.st_ino), "Code source changed before packaging")
                info = tarfile.TarInfo(name)
                info.size = opened.st_size
                info.mode = 0o755 if opened.st_mode & 0o111 else 0o644
                info.mtime = 0
                archive.addfile(info, source)
                after = os.fstat(source.fileno())
            require((opened.st_size, opened.st_mtime_ns, opened.st_ctime_ns) ==
                    (after.st_size, after.st_mtime_ns, after.st_ctime_ns), "Code changed during packaging")
            names.append(name)
    require(file_state(selected_files(repo)) == initial, "Code tree changed during packaging; prepare again")
    return names


def write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def read_manifest(path: Path) -> dict:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "Duplicate manifest key")
            result[key] = value
        return result
    require(path.stat().st_size <= 2 * 1024 * 1024, "Manifest too large")
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    require(isinstance(data, dict) and type(data.get("schema_version")) is int and data["schema_version"] == 1,
            "Unsupported source manifest schema")
    sources = data.get("sources")
    require(isinstance(sources, dict) and set(sources) == {"image", "model", "code"}, "Expected exactly three sources")
    for label, source in sources.items():
        require(isinstance(source, dict), f"Malformed {label} source")
        require(isinstance(source.get("sha256"), str) and bool(SHA_RE.fullmatch(source["sha256"])), "Invalid SHA-256")
        require(type(source.get("bytes")) is int and source["bytes"] > 0, "Invalid source size")
    image, model, code = (sources[k] for k in ("image", "model", "code"))
    uri(image.get("uri"))
    uri(model.get("uri"))
    require(isinstance(image.get("tag"), str) and bool(image["tag"]) and not any(c.isspace() for c in image["tag"]), "Invalid image tag")
    require(model.get("filename") == "model_exp41_avg.nemo" and model["uri"].endswith("/" + model["filename"]), "Only the current single-file NeMo bundle is supported")
    require(code.get("archive") == "code.tar", "Unexpected code archive name")
    names = code.get("files")
    require(isinstance(names, list) and 0 < len(names) <= MAX_FILES and type(code.get("file_count")) is int and code["file_count"] == len(names), "Invalid code file inventory")
    for name in names:
        safe_name(name)
    require(len(set(names)) == len(names) and ROOTS[1] in names, "Duplicate code paths or missing runner")
    require(isinstance(data.get("run"), dict), "Missing run configuration")
    uri(data["run"].get("input_uri"))
    require(isinstance(data["run"].get("asr_command"), str) and bool(data["run"]["asr_command"]), "Missing ASR command")
    return data


def extract_code(archive_path: Path, destination: Path, expected_names: list[str]) -> None:
    """Extract regular files only into a fresh private directory; never extractall."""
    require(not destination.exists(), "Code extraction destination must be new")
    with tarfile.open(archive_path, "r:") as archive:
        members = []
        seen = set()
        total = 0
        for member in archive:
            name = safe_name(member.name)
            require(member.isfile() and not member.issparse(), "Non-regular archive entry rejected")
            require(name not in seen, "Duplicate archive destination")
            require(0 <= member.size <= MAX_FILE, "Oversized archive member")
            total += member.size
            require(total <= MAX_CODE and len(members) < MAX_FILES, "Code archive exceeds safety limits")
            seen.add(name)
            members.append(member)
        require(seen == set(expected_names), "Code inventory does not match manifest")
        destination.mkdir(mode=0o700)
        for member in members:
            target = destination.joinpath(*PurePosixPath(member.name).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)
            target.chmod(0o755 if member.mode & 0o111 else 0o644)


def verify(args) -> dict:
    report = {"schema_version": 1, "status": "failed", "sources": {}}
    try:
        manifest = read_manifest(args.manifest)
        image, model, code = (manifest["sources"][k] for k in ("image", "model", "code"))
        require((image["uri"], image["tag"], model["uri"], model["filename"], manifest["run"]["input_uri"], manifest["run"]["asr_command"]) ==
                (args.image_uri, args.image_tag, args.model_uri, args.model_file, args.input_uri, args.asr_command),
                "Manifest and YAML settings differ; prepare again")
        for label, path in (("image", args.image_archive), ("model", args.model), ("code", args.code_archive)):
            actual = fingerprint(path)
            expected = manifest["sources"][label]
            matched = actual["sha256"] == expected["sha256"] and actual["bytes"] == expected["bytes"]
            report["sources"][label] = {"expected_sha256": expected["sha256"], "actual_sha256": actual["sha256"],
                                        "expected_bytes": expected["bytes"], "actual_bytes": actual["bytes"], "matched": matched}
            require(matched, f"{label} SHA-256/size mismatch; execution stopped")
        extract_code(args.code_archive, args.extract_to, code["files"])
        report["status"] = "passed"
        report["code_files"] = code["file_count"]
        return report
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        write_json(args.report, report)


def prepare(args) -> Path:
    try:
        import yaml
    except ImportError as exc:
        raise ValueError("Preparation needs PyYAML: run with SkyRun's .venv/bin/python") from exc
    template = args.template.read_text(encoding="utf-8")
    spec = yaml.safe_load(template)
    require(isinstance(spec, dict) and isinstance(spec.get("envs"), dict), "Invalid template")
    env = spec["envs"]
    for key in ("IMAGE_ARCHIVE_URI", "IMAGE_TAG", "MODEL_URI", "MODEL_FILE", "INPUT_URI", "ASR_COMMAND"):
        require(isinstance(env.get(key), str) and bool(env[key]), f"Missing template setting: {key}")
    require(env["MODEL_FILE"] == "model_exp41_avg.nemo", "Only the current single-file NeMo bundle is supported")
    image_uri = uri(env["IMAGE_ARCHIVE_URI"])
    model_uri = uri(env["MODEL_URI"].rstrip("/") + "/" + env["MODEL_FILE"])
    uri(env["INPUT_URI"])
    repo = args.repo.resolve()
    require(repo.is_dir(), "Repository directory missing")
    output = args.output.resolve()
    require(not output.is_relative_to(repo), "Prepared output must be outside the repository")
    output.mkdir(parents=True, exist_ok=False)
    workdir = output / "workdir"
    workdir.mkdir()
    names = package_code(repo, workdir / "code.tar")
    print(f"Packaged {len(names)} runtime-code files (no Git HEAD substitution).", flush=True)
    print("Hashing the existing image archive; no export/upload/load is performed...", flush=True)
    image_hash = fingerprint(args.image_archive)
    print("Hashing the existing NeMo bundle...", flush=True)
    model_hash = fingerprint(args.model)
    code_hash = fingerprint(workdir / "code.tar")
    manifest = {
        "schema_version": 1, "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
        "sources": {
            "image": {"uri": image_uri, "tag": env["IMAGE_TAG"], **image_hash},
            "model": {"uri": model_uri, "filename": env["MODEL_FILE"], **model_hash},
            "code": {"archive": "code.tar", "files": names, "file_count": len(names), **code_hash},
        },
        "run": {"input_uri": env["INPUT_URI"], "asr_command": env["ASR_COMMAND"]},
        "packaging": {"roots": list(ROOTS), "excluded_dirs": sorted(SKIP_DIRS),
                      "allowed_suffixes": sorted(ALLOWED_SUFFIXES), "symlinks": "rejected"},
    }
    write_json(workdir / "source-manifest.json", manifest)
    read_manifest(workdir / "source-manifest.json")
    shutil.copyfile(Path(__file__).resolve(), workdir / "asr_source_bundle.py")
    # The manifest and verifier travel as trusted launcher files, outside code.tar.
    # Keep the tutorial comments: replace only the one top-level workdir scalar.
    new_text, count = re.subn(r"(?m)^workdir:.*$", lambda _: "workdir: " + json.dumps(str(workdir)), template)
    require(count == 1, "Template must have exactly one workdir scalar")
    require(yaml.safe_load(new_text)["workdir"] == str(workdir), "Prepared YAML workdir mismatch")
    job = output / "asr.prepared.yaml"
    with job.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(new_text)
    print(f"Prepared locally: {job}\nReview source-manifest.json and code inventory before any launch.", flush=True)
    return job


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare", help="Package code and record three hashes; local files only")
    for flag in ("template", "repo", "image-archive", "model", "output"):
        prep.add_argument("--" + flag, required=True, type=Path)
    check = sub.add_parser("verify", help="Verify all sources, then safely extract code; no Docker/model execution")
    for flag in ("manifest", "image-archive", "model", "code-archive", "extract-to", "report"):
        check.add_argument("--" + flag, required=True, type=Path)
    for flag in ("image-uri", "image-tag", "model-uri", "model-file", "input-uri", "asr-command"):
        check.add_argument("--" + flag, required=True)
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            prepare(args)
        else:
            result = verify(args)
            print(json.dumps({"status": result["status"], "code_files": result["code_files"]}))
    except (ValueError, OSError, tarfile.TarError, KeyError, TypeError) as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
