"""Validate duration evidence and scope actual WAV lengths without inference.

The register documents decisions; it does not enforce or change runtime settings.
Only a separately named manifest copy can have stale duration labels corrected.
"""
from __future__ import annotations

# Support direct invocation as well as an editable installation.
if __package__ in {None, ""}:
    import sys
    from pathlib import Path
    for _checkout in Path(__file__).resolve().parents:
        if (_checkout / "src").is_dir() and (_checkout / "docker-compose.yml").is_file():
            sys.path[:0] = [str(_checkout / "src"), str(_checkout)]
            break


import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import soundfile as sf
import yaml

from contracts.output_paths import resolve_output_path
from contracts.paths import repository_root

ROOT = repository_root()
DEFAULT_REGISTER = ROOT / "src/inference/evidence/audio_duration_requirements.yaml"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def text_sha256(path: Path) -> str:
    """Hash UTF-8 evidence with normalized newlines across Windows/Linux checkouts."""
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def duration_controls(profile: dict) -> dict:
    decoding = profile.get("decoding") or {}
    return {
        "audio": profile.get("audio"),
        "pipeline_chunk_length_s": decoding.get("pipeline_chunk_length_s"),
        "long_form": decoding.get("long_form"),
    }


def validate_register(register: dict, root: Path = ROOT) -> dict:
    if register.get("schema_version") != 1 or register.get("mode") != "scope_only_not_runtime_enforcement":
        raise ValueError("Unsupported duration register schema or mode")
    profiles = {}
    for path in sorted((root / "src/inference/runtimes").glob("*/profiles/*.yaml")):
        profile = yaml.safe_load(path.read_text(encoding="utf-8"))
        setup_id = profile["inference_setup_id"]
        if setup_id in profiles:
            raise ValueError(f"Duplicate inference setup: {setup_id}")
        profiles[setup_id] = (path, profile)
    recorded = register["profiles"]
    missing, extra = set(profiles) - set(recorded), set(recorded) - set(profiles)
    if missing or extra:
        raise ValueError(f"Duration register coverage differs: missing={sorted(missing)}, extra={sorted(extra)}")
    sources, policies = register["sources"], register["policies"]
    for key, policy in policies.items():
        official = policy["official"]
        refs = official["source_ids"]
        if not refs or set(refs) - set(sources):
            raise ValueError(f"Missing primary source for {key}")
        for bound in (official["minimum_seconds"], official["maximum_seconds"]):
            if bound is not None and (isinstance(bound, bool) or not math.isfinite(bound) or bound <= 0):
                raise ValueError(f"Invalid duration bound in {key}")
        if official["maximum_seconds"] is None and official["maximum_kind"] != "not_published":
            raise ValueError(f"Unspecified maximum has an established-limit label: {key}")
        if official["maximum_boundary"] not in (None, "inclusive", "exclusive"):
            raise ValueError(f"Unknown maximum boundary in {key}")
        technical = policy.get("technical_frontend_lower_bound")
        if technical:
            if technical["kind"] not in ("derived_feature_floor_not_accuracy_minimum", "derived_frontend_floor_not_accuracy_minimum"):
                raise ValueError(f"Technical floor mislabeled in {key}")
            if set(technical["source_ids"]) - set(sources):
                raise ValueError(f"Missing technical-floor source in {key}")
        for evidence in policy.get("implementation_evidence", []):
            path = root / evidence["path"]
            if not path.is_file() or text_sha256(path) != evidence["sha256"]:
                raise ValueError(f"Duration implementation changed since review: {evidence['path']}; refresh {key}")
    for key, source in sources.items():
        if not source["url"].startswith("https://"):
            raise ValueError(f"Source must link to the reviewed primary material: {key}")
    for setup_id, (path, profile) in profiles.items():
        entry = recorded[setup_id]
        if entry["policy"] not in policies:
            raise ValueError(f"Unknown policy for {setup_id}")
        if entry["path"] != path.relative_to(root).as_posix():
            raise ValueError(f"Profile path moved: {setup_id}")
        if entry["profile_sha256"] != text_sha256(path):
            raise ValueError(f"Profile changed since duration review: {setup_id}; refresh evidence before adopting a new run")
        if entry["recorded_duration_controls"] != duration_controls(profile):
            raise ValueError(f"Duration settings drifted: {setup_id}")
        if entry.get("route_source_id") and entry["route_source_id"] not in sources:
            raise ValueError(f"Missing exact API route source: {setup_id}")
    return {setup_id: profile for setup_id, (_, profile) in profiles.items()}


def read_audio_headers(manifest: Path, root: Path, tolerance: float) -> tuple[list[dict], list[dict]]:
    records, originals = [], []
    seen = set()
    for line_number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        audio_key = row["audio_filepath"]
        if audio_key in seen:
            raise ValueError(f"Duplicate audio_filepath on manifest line {line_number}: {audio_key}")
        seen.add(audio_key)
        audio_path = Path(audio_key)
        if not audio_path.is_absolute():
            audio_path = root / audio_path
        header = sf.info(str(resolve_output_path(audio_path)))
        if header.samplerate <= 0 or header.frames <= 0:
            raise ValueError(f"Empty or invalid WAV: {audio_key}")
        actual = header.frames / header.samplerate
        reported = row.get("duration")
        mismatch = reported is None or abs(float(reported) - actual) > tolerance
        records.append({
            "audio_filepath": audio_key, "manifest_line": line_number,
            "reported_duration_seconds": reported, "actual_duration_seconds": actual,
            "sample_frames": header.frames, "sample_rate_hz": header.samplerate,
            "channels": header.channels, "subtype": header.subtype,
            "duration_label_requires_correction": mismatch,
        })
        originals.append(row)
    if not records:
        raise ValueError("Manifest contains no audio records")
    return records, originals


def chunk_scope(records: list[dict], seconds: float, target_sr: int = 16000) -> dict:
    """Match zero-overlap adapters' integer-sample slicing, including ceil resampling."""
    chunk_samples = int(seconds * target_sr)
    if chunk_samples < 1:
        raise ValueError("Chunk must contain at least one sample")
    candidates = []
    for row in records:
        source_frames, source_sr = row["sample_frames"], row["sample_rate_hz"]
        samples = (source_frames * target_sr + source_sr - 1) // source_sr
        if samples <= chunk_samples:
            continue
        chunks = (samples + chunk_samples - 1) // chunk_samples
        final_samples = samples - (chunks - 1) * chunk_samples
        candidates.append({"audio_filepath": row["audio_filepath"], "chunks": chunks, "last_chunk_seconds": final_samples / target_sr})
    return {
        "source_files_requiring_multiple_calls": len(candidates),
        "total_chunks_for_those_files": sum(row["chunks"] for row in candidates),
        "last_chunks_under_half_second": sum(row["last_chunk_seconds"] < 0.5 for row in candidates),
        "last_chunks_under_one_second": sum(row["last_chunk_seconds"] < 1 for row in candidates),
        "shortest_last_chunk_seconds": min((row["last_chunk_seconds"] for row in candidates), default=None),
        "candidates": candidates,
        "interpretation": "Review candidates, not demonstrated failures or automatic reruns; final pieces retain their original speech.",
    }


def scope_policy(policy: dict, controls: dict, records: list[dict]) -> dict:
    official = policy["official"]
    durations = [row["actual_duration_seconds"] for row in records]
    maximum, minimum = official["maximum_seconds"], official["minimum_seconds"]
    def exceeds(duration: float) -> bool:
        if maximum is None:
            return False
        return duration >= maximum if official["maximum_boundary"] == "exclusive" else duration > maximum

    technical = policy.get("technical_frontend_lower_bound")
    result = {
        "official_minimum_seconds": minimum,
        "official_maximum_seconds": maximum,
        "maximum_kind": official["maximum_kind"],
        "original_files_above_single_call_window_or_guidance": sum(exceeds(d) for d in durations) if maximum is not None else None,
        "original_files_below_published_minimum": sum(d < minimum for d in durations) if minimum is not None else None,
        "original_files_below_derived_feature_floor": sum(d < technical["seconds"] for d in durations) if technical else None,
        "decision_status": policy["preparation_decision"]["status"],
        "checks_before_rerun": policy["preparation_decision"]["checks_before_rerun"],
        "automatic_rerun_order": False,
    }
    audio = controls.get("audio")
    if audio and audio["long_audio_strategy"] == "sequential_chunks":
        if audio["overlap_seconds"] != 0:
            raise ValueError("Scope calculator needs an explicit rule for overlapping external chunks")
        if audio["maximum_seconds"] != audio["chunk_seconds"]:
            raise ValueError("Scope calculator needs a separate threshold/chunk rule")
        result["existing_project_chunking"] = chunk_scope(records, audio["chunk_seconds"])
    elif controls.get("pipeline_chunk_length_s") is not None:
        threshold = controls["pipeline_chunk_length_s"]
        result["owner_pipeline"] = {"chunk_seconds": threshold, "files_longer_than_one_window": sum(d > threshold for d in durations), "small_tail_calculation": "Not naive modulo: framework stride, overlapping context and text assembly own the windows."}
    elif controls.get("long_form"):
        result["native_long_form"] = {"threshold_seconds": controls["long_form"]["threshold_seconds"], "files_routed_long_form": sum(d > controls["long_form"]["threshold_seconds"] for d in durations), "external_audio_preparation": "none"}
    return result


def write_scope(register: dict, register_path: Path, manifest: Path, output: Path, root: Path = ROOT) -> dict:
    output = output.resolve()
    corrected = output / "ref_manifest.actual_durations.jsonl"
    if corrected == manifest.resolve():
        raise ValueError("Corrected copy must not overwrite the source manifest")
    rows, originals = read_audio_headers(manifest, root, register["manifest_duration_tolerance_seconds"])
    durations = [row["actual_duration_seconds"] for row in rows]
    results = {}
    for setup_id, entry in register["profiles"].items():
        policy = register["policies"][entry["policy"]]
        results[setup_id] = {"policy": entry["policy"], **scope_policy(policy, entry["recorded_duration_controls"], rows)}
    result = {
        "schema_version": 1, "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "scope_only_no_audio_changed_no_inference", "register_path": str(register_path),
        "register_sha256": sha256(register_path), "source_manifest": str(manifest), "source_manifest_sha256": sha256(manifest),
        "audio_items": len(rows), "profile_count": len(results),
        "minimum_actual_seconds": min(durations), "maximum_actual_seconds": max(durations),
        "counts_below_seconds": {str(t): sum(d < t for d in durations) for t in (0.025, 0.1, 0.25, 0.5, 1, 2)},
        "counts_above_seconds": {str(t): sum(d > t for d in durations) for t in (25, 30, 40)},
        "audio_formats": dict(Counter(f'{row["sample_rate_hz"]}Hz/{row["channels"]}ch/{row["subtype"]}' for row in rows)),
        "duration_label_mismatches": [row for row in rows if row["duration_label_requires_correction"]],
        "profiles": results,
    }
    output.mkdir(parents=True, exist_ok=True)
    with corrected.open("w", encoding="utf-8", newline="\n") as stream:
        for original, header in zip(originals, rows):
            copy = dict(original)
            if header["duration_label_requires_correction"]:
                copy["duration"] = header["actual_duration_seconds"]
            stream.write(json.dumps(copy, ensure_ascii=False) + "\n")
    result["corrected_manifest_copy"] = {"path": str(corrected), "sha256": sha256(corrected), "changed_duration_labels": len(result["duration_label_mismatches"]), "adopted_for_inference": False, "audio_and_reference_text_changed": False}
    (output / "duration_scope.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "audio_headers.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    with (output / "profile_duration_scope.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["inference_setup_id", "policy", "official_minimum_seconds", "official_maximum_seconds", "maximum_kind", "original_files_above_single_call_window_or_guidance", "original_files_below_derived_feature_floor", "decision_status"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for setup_id, value in results.items():
            writer.writerow({"inference_setup_id": setup_id, **{key: value.get(key) for key in fields[1:]}})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", type=Path, default=DEFAULT_REGISTER)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    register = yaml.safe_load(args.register.read_text(encoding="utf-8"))
    profiles = validate_register(register)
    print(f"Duration register validated: {len(profiles)} profiles, {len(register['policies'])} policies")
    if bool(args.manifest) != bool(args.output_dir):
        parser.error("--manifest and --output-dir must be supplied together")
    if args.manifest:
        report = write_scope(register, args.register, args.manifest, args.output_dir)
        print(json.dumps({key: report[key] for key in ("audio_items", "minimum_actual_seconds", "maximum_actual_seconds", "counts_below_seconds", "counts_above_seconds", "corrected_manifest_copy")}, indent=2))


if __name__ == "__main__":
    main()
