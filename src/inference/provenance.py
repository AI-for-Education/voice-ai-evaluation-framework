"""Inference model, generation, execution and audio provenance."""
from __future__ import annotations

import json
import os
import wave
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from contracts.identity import (
    canonical_json_sha256,
    file_identity,
    git_identity,  # noqa: F401 - Preserve the existing public re-export.
    json_safe,
    sha256_file,
)
from contracts.output_paths import evaluation_run_from_transcript, resolve_output_path
from contracts.registry import (
    PIPELINE_PROVENANCE_SCHEMA_VERSION,
    _mapping,
    contract_registry_identity,
    infer_contract_references,
    not_applicable,
    not_available,
    resolve_contract_references,
)

# Only these reviewed profile-evidence sources changed in the structural
# migration. Model, decoding, audio and provider configuration are never aliased.
_LEGACY_PARAMETER_EVIDENCE_SOURCES = {
    "repo:src/inference/runtimes/multimodal/README.md": "repo:inference/multimodal/README.md",
    "repo:src/inference/runtimes/multimodal/profiles/gemma-4-E2B-sw.yaml": "repo:inference/multimodal/profiles/gemma-4-E2B-sw.yaml",
    "repo:src/inference/runtimes/multimodal/profiles/gemma-4-E4B-sw.yaml": "repo:inference/multimodal/profiles/gemma-4-E4B-sw.yaml",
    "repo:src/inference/runtimes/omnilingual/README.md": "repo:inference/omnilingual/README.md",
    "repo:src/inference/runtimes/onnxruntime/README.md": "repo:inference/onnxruntime/README.md",
    "repo:src/inference/runtimes/torch/backend.py": "repo:inference/torch/backend.py",
    "repo:src/inference/runtimes/transformers/README.md": "repo:inference/transformers/README.md",
}


def legacy_evidence_profile_sha256(profile: Mapping[str, Any]) -> str | None:
    """Identify the pre-migration equivalent differing only in evidence paths.

    This is a closed one-time migration, not general path normalization or
    configuration compatibility. The current profile remains unchanged.
    """
    legacy_profile = deepcopy(dict(profile))
    changed = False
    evidence = legacy_profile.get("parameter_evidence")
    if isinstance(evidence, list):
        for item in evidence:
            if not isinstance(item, dict):
                continue
            source = item.get("source")
            if isinstance(source, str) and source in _LEGACY_PARAMETER_EVIDENCE_SOURCES:
                item["source"] = _LEGACY_PARAMETER_EVIDENCE_SOURCES[source]
                changed = True
    return canonical_json_sha256(legacy_profile) if changed else None


_PACKAGE_DISTRIBUTIONS = {
    "accelerate": "accelerate",
    "fairseq2": "fairseq2",
    "flash_attn": "flash-attn",
    "huggingface_hub": "huggingface-hub",
    "kenlm": "kenlm",
    "kaldi_native_fbank": "kaldi-native-fbank",
    "librosa": "librosa",
    "nemo_toolkit": "nemo-toolkit",
    "numpy": "numpy",
    "omegaconf": "omegaconf",
    "onnx": "onnx",
    "onnx_asr": "onnx-asr",
    "onnxruntime": "onnxruntime",
    "omnilingual_asr": "omnilingual-asr",
    "requests": "requests",
    "peft": "peft",
    "pyctcdecode": "pyctcdecode",
    "qwen_omni_utils": "qwen-omni-utils",
    "safetensors": "safetensors",
    "sherpa_onnx": "sherpa-onnx",
    "soundfile": "soundfile",
    "torch": "torch",
    "torchaudio": "torchaudio",
    "transformers": "transformers",
    "yaml": "PyYAML",
}


_HUGGING_FACE_SOURCES = {
    "sherpa-onnx-ort-zipformer-streaming-robust-sw-v4": (
        "bookbot/sherpa-onnx-ort-zipformer-streaming-robust-sw-v4",
        "311c41c8770242c02478d4569fcf5e0cd00c1218",
    ),
    "sherpa-onnx-zipformer-streaming-robust-sw-v4": (
        "bookbot/sherpa-onnx-zipformer-streaming-robust-sw-v4",
        "0e52da6c03294fd983f3a8621b32ac6a71b4787d",
    ),
    "zipformer-streaming-robust-sw-v4": (
        "bookbot/zipformer-streaming-robust-sw-v4",
        "f27bc1620ac08c6a4bc6a1cf6072d592e7b09a49",
    ),
    "gemma-4-E2B-it": (
        "google/gemma-4-E2B-it",
        "3e22461f65e89153144f8adb70e3b8c2cc9845a7",
    ),
    "gemma-4-E4B-it": (
        "google/gemma-4-E4B-it",
        "ee0ef6023621cff504d758262d4e04895a5af4a2",
    ),
    "hubert-large-ls960-ft": (
        "facebook/hubert-large-ls960-ft",
        "ece5fabbf034c1073acae96d5401b25be96709d8",
    ),
    "mms-1b-all": (
        "facebook/mms-1b-all",
        "3d33597edbdaaba14a8e858e2c8caa76e3cec0cd",
    ),
    "paza-Phi-4-multimodal-instruct": (
        "microsoft/paza-Phi-4-multimodal-instruct",
        "1e78f4f84fd8a92f132295a32e5cb71b5321dcab",
    ),
    "paza-whisper-large-v3-turbo": (
        "microsoft/paza-whisper-large-v3-turbo",
        "8a0bd24795b298b2f3678fcd8129c0a1c2b4ee22",
    ),
    "sauti-asr": (
        "msingiai/sauti-asr",
        "84af696e0f2f797cee942960a0cf3a6661276004",
    ),
    "Qwen2.5-Omni-7B": (
        "Qwen/Qwen2.5-Omni-7B",
        "ae9e1690543ffd5c0221dc27f79834d0294cba00",
    ),
    "w2v-bert-2.0-swahili-asr": (
        "badrex/w2v-bert-2.0-swahili-asr",
        "10e85418ae5978a084c06de2c47448acb1a4e0c8",
    ),
    "wav2vec2-xlsr-53-espeak-cv-ft": (
        "facebook/wav2vec2-xlsr-53-espeak-cv-ft",
        "2c733782da5604684829819a5eb744c193fe9398",
    ),
    "wav2vec2-xls-r-300m-swahili-cv-fleurs-alffa-alphabets-phonemes-bookbot": (
        "bookbot/wav2vec2-xls-r-300m-swahili-cv-fleurs-alffa-alphabets-phonemes-bookbot",
        "b83c1c4f1da4eef4a3a7b8c8c32d7d1a91bc0011",
    ),
    "wav2vec2-xls-r-300m-swahili-cv-fleurs-alffa-word-lm": (
        "bookbot/wav2vec2-xls-r-300m-swahili-cv-fleurs-alffa-word-lm",
        "f71831f7a9ad8d0ab1fa16ff071985472a191007",
    ),
    "whisper-large": (
        "openai/whisper-large",
        "4ef9b41f0d4fe232daafdb5f76bb1dd8b23e01d7",
    ),
    "whisper-large-v2": (
        "openai/whisper-large-v2",
        "ae4642769ce2ad8fc292556ccea8e901f1530655",
    ),
}


_CONFIG_IDENTITY_FILES = (
    "alphabet.json",
    "chat_template.jinja",
    "config.json",
    "generation_config.json",
    "language_model/attrs.json",
    "preprocessor_config.json",
    "processor_config.json",
    "required_operators.config",
    "tokenizer_config.json",
    "tokens.txt",
    "vocab.json",
)


_LOCAL_ARTIFACT_SUFFIXES = {
    ".bin",
    ".int8",
    ".model",
    ".nemo",
    ".onnx",
    ".ort",
    ".pt",
    ".safetensors",
}


def _read_download_manifests(model_path: Path, artifact: str) -> dict[str, Any]:
    parent = model_path.parent
    source_path = parent / f".{artifact}.download-source.tsv"
    sizes_path = parent / f".{artifact}.download-sizes.tsv"
    completion_path = parent / f".{artifact}.download-complete"
    payload: dict[str, Any] = {"completion_marker": completion_path.is_file()}

    if source_path.is_file():
        source_values: dict[str, str] = {}
        for raw_line in source_path.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines():
            key, separator, value = raw_line.partition("\t")
            if separator:
                source_values[key] = value
        payload["source"] = {
            **file_identity(source_path),
            "values": source_values,
        }

    if sizes_path.is_file():
        file_count = 0
        total_size_bytes = 0
        malformed_lines = 0
        for raw_line in sizes_path.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines():
            size, separator, _relative_path = raw_line.partition("\t")
            if not separator or not size.isdigit():
                malformed_lines += 1
                continue
            file_count += 1
            total_size_bytes += int(size)
        payload["sizes"] = {
            **file_identity(sizes_path),
            "file_count": file_count,
            "total_size_bytes": total_size_bytes,
            "malformed_lines": malformed_lines,
        }
    return payload


def _read_hugging_face_identity(model_path: Path) -> dict[str, Any]:
    metadata_root = model_path / ".cache" / "huggingface" / "download"
    revisions: set[str] = set()
    records: dict[str, Any] = {}
    if metadata_root.is_dir():
        for metadata_path in metadata_root.rglob("*.metadata"):
            try:
                lines = metadata_path.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines()
            except OSError:
                continue
            if not lines:
                continue
            revision = lines[0].strip().lower()
            if len(revision) == 40 and all(
                character in "0123456789abcdef" for character in revision
            ):
                revisions.add(revision)
            relative_name = metadata_path.relative_to(metadata_root).as_posix()
            relative_name = relative_name.removesuffix(".metadata")
            record: dict[str, Any] = {"revision": revision}
            if len(lines) > 1:
                record["etag"] = lines[1].strip().strip('"')
            downloaded_file = model_path / relative_name
            if downloaded_file.is_file():
                record["size_bytes"] = downloaded_file.stat().st_size
            records[relative_name] = record
    return {
        "metadata_files": len(records),
        "revisions": sorted(revisions),
        "consistent_revision": next(iter(revisions)) if len(revisions) == 1 else None,
        "etag_manifest_sha256": canonical_json_sha256(records),
        "files": records,
    }


def model_artifact_identity(
    model_path: str | Path,
    *,
    artifact: str,
    selected_files: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Describe the selected local model without re-hashing covered Hub weights."""
    path = Path(model_path)
    identity: dict[str, Any] = {
        "artifact": artifact,
        "path": str(path),
        "exists": path.exists(),
        "kind": "file"
        if path.is_file()
        else "directory"
        if path.is_dir()
        else "missing",
    }
    source = _HUGGING_FACE_SOURCES.get(artifact)
    if source is not None:
        identity["intended_source"] = {
            "repository": source[0],
            "revision": source[1],
        }

    download_manifests = _read_download_manifests(path, artifact)
    if (
        download_manifests["completion_marker"]
        or "source" in download_manifests
        or "sizes" in download_manifests
    ):
        identity["download_manifests"] = download_manifests

    if path.is_file():
        identity.update(
            size_bytes=path.stat().st_size,
            sha256=sha256_file(path),
        )
        return identity
    if not path.is_dir():
        return identity

    local_hf = _read_hugging_face_identity(path)
    if local_hf["metadata_files"]:
        identity["local_hugging_face_metadata"] = local_hf

    configuration_files: dict[str, Any] = {}
    for relative_name in _CONFIG_IDENTITY_FILES:
        candidate = path / relative_name
        if candidate.is_file():
            configuration_files[relative_name] = {
                "size_bytes": candidate.stat().st_size,
                "sha256": sha256_file(candidate),
            }
    if configuration_files:
        identity["configuration_files"] = configuration_files

    # A Hub ETag identifies files represented in the local download metadata.
    # Hash only executable artifacts that are not represented there. This keeps
    # complete Hub snapshots cheap while binding partial snapshots and local
    # exports to the actual files used by inference.
    hub_files = set(local_hf["files"])
    artifact_files: dict[str, Any] = {}
    if selected_files is None:
        candidates = sorted(item for item in path.rglob("*") if item.is_file())
    else:
        normalized_selected_files: list[str] = []
        candidates = []
        for raw_relative_name in selected_files:
            relative = Path(raw_relative_name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(
                    "Selected artifact files must be relative to the model directory: "
                    f"{raw_relative_name}"
                )
            normalized_name = relative.as_posix()
            normalized_selected_files.append(normalized_name)
            candidate = path / relative
            if candidate.is_file():
                candidates.append(candidate)
        identity["selected_files"] = normalized_selected_files

    for candidate in candidates:
        relative = candidate.relative_to(path)
        relative_name = relative.as_posix()
        if any(part in {".cache", ".git"} for part in relative.parts):
            continue
        if relative_name in _CONFIG_IDENTITY_FILES:
            continue
        if (
            selected_files is None
            and candidate.suffix.lower() not in _LOCAL_ARTIFACT_SUFFIXES
        ):
            continue
        if relative_name in hub_files:
            continue
        artifact_files[relative_name] = {
            "size_bytes": candidate.stat().st_size,
            "sha256": sha256_file(candidate),
        }
    if artifact_files:
        identity["artifact_files"] = artifact_files
        identity["artifact_manifest_sha256"] = canonical_json_sha256(artifact_files)
    return identity


def package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for output_name, distribution in _PACKAGE_DISTRIBUTIONS.items():
        try:
            versions[output_name] = importlib_metadata.version(distribution)
        except importlib_metadata.PackageNotFoundError:
            continue
    return versions


def generation_provenance(
    generation_config: Any,
    *,
    requested_kwargs: Mapping[str, Any],
    call_kwargs: Mapping[str, Any],
    conditional_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    defaults = json_safe(generation_config)
    if not isinstance(defaults, dict):
        defaults = {}
    actual_call_kwargs = json_safe(dict(call_kwargs))
    effective = dict(defaults)
    effective.update(actual_call_kwargs)
    return {
        "model_generation_config": defaults,
        "requested_profile_kwargs": json_safe(dict(requested_kwargs)),
        "actual_call_kwargs": actual_call_kwargs,
        "effective_generation_config": effective,
        "conditional_call_overrides": json_safe(dict(conditional_overrides or {})),
    }


def execution_environment_from_environment(
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Read the launcher, container, and image identity for this process."""
    values = os.environ if environ is None else environ
    keys = {
        "orchestrator": "PIPELINE_LAUNCH_ORCHESTRATOR",
        "launcher": "PIPELINE_LAUNCHER",
        "compose_service": "PIPELINE_COMPOSE_SERVICE",
        "image_reference": "PIPELINE_IMAGE_REFERENCE",
        "image_id": "PIPELINE_IMAGE_ID",
        "repo_digests": "PIPELINE_IMAGE_REPO_DIGESTS_JSON",
    }
    observed = {
        field: values.get(environment_key, "").strip()
        for field, environment_key in keys.items()
    }
    if not any(observed.values()):
        return not_available(
            "The process was not started by a launcher that records container identity"
        )

    def value_or_missing(field: str, reason: str) -> Any:
        return observed[field] or not_available(reason)

    raw_repo_digests = observed["repo_digests"]
    repo_digests: Any
    if not raw_repo_digests:
        repo_digests = not_available(
            "The local image has no recorded repository digest"
        )
    else:
        try:
            parsed = json.loads(raw_repo_digests)
        except json.JSONDecodeError:
            repo_digests = not_available(
                "The launcher supplied malformed image repository-digest JSON"
            )
        else:
            repo_digests = (
                parsed
                if isinstance(parsed, list)
                and parsed
                and all(isinstance(item, str) for item in parsed)
                else not_available(
                    "The launcher did not supply a non-empty image repository-digest list"
                )
            )

    return {
        "status": "observed",
        "orchestrator": value_or_missing(
            "orchestrator", "The launch orchestrator was not recorded"
        ),
        "launcher": value_or_missing(
            "launcher", "The repository launcher was not recorded"
        ),
        "compose_service": value_or_missing(
            "compose_service", "The Compose service was not recorded"
        ),
        "image": {
            "reference": value_or_missing(
                "image_reference", "The container image reference was not recorded"
            ),
            "id": value_or_missing(
                "image_id", "The local container image ID was not available"
            ),
            "repo_digests": repo_digests,
        },
    }


def summarize_wav_headers(audio_paths: Iterable[str]) -> dict[str, Any]:
    """Inspect WAV headers only; no samples are decoded or sent to a model."""
    rates: Counter[int] = Counter()
    channels: Counter[int] = Counter()
    widths: Counter[int] = Counter()
    compression: Counter[str] = Counter()
    inspected = 0
    errors = 0
    for raw_path in audio_paths:
        try:
            with wave.open(str(resolve_output_path(raw_path)), "rb") as wav:
                rates[int(wav.getframerate())] += 1
                channels[int(wav.getnchannels())] += 1
                widths[int(wav.getsampwidth())] += 1
                compression[str(wav.getcomptype())] += 1
                inspected += 1
        except (OSError, EOFError, wave.Error):
            errors += 1
    if inspected == 0:
        return not_available("No readable WAV headers were available")
    return {
        "status": "observed",
        "files_inspected": inspected,
        "inspection_errors": errors,
        "sample_rate_hz_counts": {str(k): v for k, v in sorted(rates.items())},
        "channel_counts": {str(k): v for k, v in sorted(channels.items())},
        "sample_width_byte_counts": {str(k): v for k, v in sorted(widths.items())},
        "compression_type_counts": dict(sorted(compression.items())),
    }


def _first(metadata: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if metadata.get(key) is not None:
            return metadata[key]
    return not_available("The inference adapter did not record this effective value")


def _frontend_configuration_identity(
    model_artifact_identity: Mapping[str, Any] | None,
    adapter_metadata: Mapping[str, Any],
) -> Any:
    identity = _mapping(model_artifact_identity)
    configuration_files = identity.get("configuration_files")
    if configuration_files:
        return configuration_files
    if adapter_metadata.get("frontend_reference_revision") is not None:
        return {
            "implementation": adapter_metadata.get("frontend"),
            "reference_revision": adapter_metadata["frontend_reference_revision"],
        }
    if adapter_metadata.get("onnx_asr_version") is not None:
        return {
            "implementation": "onnx-asr",
            "version": adapter_metadata["onnx_asr_version"],
            "source": "execution_stack_package",
        }
    if identity.get("kind") == "file" and identity.get("sha256"):
        return {
            "status": "contained_in_artifact",
            "artifact_sha256": identity["sha256"],
            "configuration_path": "model_config.yaml",
        }
    artifact_files = identity.get("artifact_files")
    if artifact_files:
        return {
            "status": "identified_by_artifact_manifest",
            "artifact_manifest_sha256": identity.get("artifact_manifest_sha256"),
            "files": artifact_files,
        }
    return not_available(
        "No processor/frontend configuration identity was recoverable"
    )


def _resampling_observation(
    input_audio_summary: Mapping[str, Any] | None,
    target_sample_rate: Any,
) -> Any:
    summary = _mapping(input_audio_summary)
    counts = summary.get("sample_rate_hz_counts")
    if not isinstance(counts, dict) or not isinstance(target_sample_rate, int):
        return not_available(
            "Input sample-rate counts or the effective target rate were unavailable"
        )
    required = 0
    unchanged = 0
    for raw_rate, raw_count in counts.items():
        try:
            rate = int(raw_rate)
            count = int(raw_count)
        except (TypeError, ValueError):
            continue
        if rate == target_sample_rate:
            unchanged += count
        else:
            required += count
    return {
        "target_sample_rate_hz": target_sample_rate,
        "files_requiring_resampling": required,
        "files_already_at_target_rate": unchanged,
    }


def _chunking_effective(
    profile: Mapping[str, Any],
    adapter_metadata: Mapping[str, Any],
) -> Any:
    if adapter_metadata.get("chunking") is not None:
        return {
            "configuration": adapter_metadata["chunking"],
            "statistics": adapter_metadata.get(
                "chunking_stats",
                not_available("Chunk statistics were not recorded"),
            ),
        }
    if adapter_metadata.get("long_audio") is not None:
        return {
            "configuration": adapter_metadata["long_audio"],
            "statistics": {
                key: adapter_metadata[key]
                for key in ("files_seen", "long_audio_files", "chunks_generated")
                if key in adapter_metadata
            },
        }
    decoding = _mapping(profile.get("decoding"))
    if decoding.get("long_form") is not None:
        return {
            "configuration": decoding["long_form"],
            "statistics": not_available(
                "Historical chunk statistics were not recorded"
            ),
        }
    if profile.get("audio") is not None:
        return {
            "configuration": profile["audio"],
            "statistics": not_available(
                "Historical chunk statistics were not recorded"
            ),
        }
    return {"configuration": "none"}


def build_pipeline_provenance(
    *,
    profile: Mapping[str, Any],
    adapter_metadata: Mapping[str, Any],
    execution_stack: Mapping[str, Any],
    model_artifact_identity: Mapping[str, Any] | None,
    profile_link: Mapping[str, Any] | None,
    run_metadata_path: str | Path,
    transcriptions_path: str | Path,
    input_audio_summary: Mapping[str, Any] | None,
    recording_mode: str,
    published_transcriptions_path: str | Path | None = None,
    limitations: Iterable[str] = (),
) -> dict[str, Any]:
    references = infer_contract_references(profile)
    resolved = resolve_contract_references(references)
    adapter_payload = dict(adapter_metadata)
    execution_stack_payload = dict(execution_stack)
    transcript_path = Path(transcriptions_path)
    published_transcript_path = Path(
        published_transcriptions_path or transcriptions_path
    )
    run_path = Path(run_metadata_path)
    profile_output_units = profile.get("output_units", "orthographic")
    inference_library = profile.get("inference_library")
    valid_views = (
        ["ipa"] if profile_output_units == "phoneme" else ["orthographic", "ipa"]
    )
    processor_config_identity = _frontend_configuration_identity(
        model_artifact_identity,
        adapter_payload,
    )
    selected_frontend = {
        "processor_class": _first(adapter_payload, "processor_class", "frontend"),
        "feature_configuration_identity": processor_config_identity,
        "target_sample_rate_hz": _first(
            adapter_payload, "sampling_rate", "sample_rate", "target_sample_rate"
        ),
    }
    decoder_strategy = _first(
        adapter_payload,
        "effective_decoder_type",
        "decoding_strategy",
        "strategy",
        "decoder_type",
    )
    if (
        isinstance(decoder_strategy, dict)
        and decoder_strategy.get("status") == "not_available"
    ):
        profile_strategy = _mapping(profile.get("decoding")).get("strategy")
        if isinstance(profile_strategy, str):
            decoder_strategy = {
                "value": profile_strategy,
                "source": "embedded_profile_selected_by_completed_run",
            }
    decoder_observed = {
        "profile": _mapping(profile.get("decoding")),
        "effective_strategy": decoder_strategy,
        "adapter_call": _first(
            adapter_payload,
            "effective_decoding_config",
            "generation",
            "recognizer_call",
            "decoder_call",
        ),
    }
    links = {
        "profile": (
            dict(profile_link)
            if profile_link
            else not_available(
                "The source profile path or identity was not recorded"
            )
        ),
        "contract_registry": contract_registry_identity(),
        "run_metadata": {"path": str(run_path), "relation": "self"},
        "transcriptions": {
            **file_identity(transcript_path),
            "path": str(published_transcript_path),
        },
        "expected_evaluation_root": str(
            evaluation_run_from_transcript(run_path) or run_path.parent / "evaluations"
        ),
    }
    audio_preparation = {
        "contract": resolved["audio_preparation"],
        "input_audio": (
            dict(input_audio_summary)
            if input_audio_summary
            else not_available("Input audio headers were not recorded or recoverable")
        ),
        "effective_target_sample_rate_hz": selected_frontend[
            "target_sample_rate_hz"
        ],
        "observed_resampling_need": _resampling_observation(
            input_audio_summary,
            selected_frontend["target_sample_rate_hz"],
        ),
    }
    model_artifact = {
        "contract": resolved["model_artifact"],
        "identity": (
            dict(model_artifact_identity)
            if model_artifact_identity
            else not_available("The selected model-artifact identity was not recorded")
        ),
    }
    input_processing = {
        "contract": resolved["input_processing"],
        "observed": selected_frontend,
    }
    chunking = {
        "contract": resolved["chunking"],
        "observed": _chunking_effective(profile, adapter_payload),
    }
    execution_stack_observed = {
        "runner": {
            "argv": execution_stack_payload.get(
                "argv", not_available("Invocation arguments were not recorded")
            ),
            "adapter": adapter_payload.get(
                "adapter", not_available("Inference adapter was not recorded")
            ),
            "batch_size": execution_stack_payload.get(
                "batch_size", not_available("Batch size was not recorded")
            ),
        },
        "inference_library": {
            "name": inference_library
            or not_available("Inference library was not recorded"),
            "packages": execution_stack_payload.get(
                "packages", not_available("Package versions were not recorded")
            ),
        },
        "inference_engine": {
            "name": _mapping(resolved["execution_stack"]).get(
                "inference_engine",
                not_available("Inference engine was not recorded"),
            ),
            "provider": adapter_payload.get(
                "provider",
                (
                    not_applicable(
                        "This inference adapter records a device rather than an execution provider"
                    )
                    if inference_library in {
                        "transformers",
                        "multimodal",
                        "nemo",
                        "torch",
                    }
                    else not_available("Execution provider was not recorded")
                ),
            ),
            "versions": {
                key: value
                for key, value in adapter_payload.items()
                if "version" in key and value is not None
            }
            or not_available("Engine or adapter versions were not recorded"),
        },
        "environment": {
            "launch": execution_stack_payload.get(
                "launch_context",
                not_available("Container launch identity was not recorded"),
            ),
            "python": execution_stack_payload.get(
                "python", not_available("Python version was not recorded")
            ),
            "platform": execution_stack_payload.get(
                "platform", not_available("Operating platform was not recorded")
            ),
        },
        "hardware": {
            "device": adapter_payload.get(
                "device", not_available("Device was not recorded")
            ),
            "requested_torch_dtype": adapter_payload.get(
                "requested_torch_dtype",
                _mapping(profile.get("loader")).get(
                    "torch_dtype", not_available("Requested dtype was not recorded")
                ),
            ),
            "effective_torch_dtype": adapter_payload.get(
                "effective_torch_dtype",
                (
                    not_applicable("This setup does not execute a PyTorch model")
                    if inference_library in {"onnxruntime", "sherpa_onnx"}
                    else not_available("Effective dtype was not recorded")
                ),
            ),
            "attention_implementation": adapter_payload.get(
                "attention_implementation",
                (
                    not_applicable(
                        "This setup has no Transformers attention implementation"
                    )
                    if inference_library
                    in {"nemo", "onnxruntime", "sherpa_onnx", "torch"}
                    else not_available(
                        "Effective attention implementation was not recorded"
                    )
                ),
            ),
            "threads_or_workers": {
                key: adapter_payload[key]
                for key in (
                    "num_threads",
                    "num_workers",
                    "decoder_workers",
                    "batch_size_required",
                )
                if key in adapter_payload
            }
            or not_available("Thread or worker controls were not recorded"),
        },
    }
    if adapter_payload.get("execution_platform") == "android_emulator":
        execution_stack_observed["environment"]["android_device"] = adapter_payload.get("android_device")
        execution_stack_observed["environment"]["android_execution"] = adapter_payload.get("android_execution")
        execution_stack_observed["environment"]["host_role"] = "ADB orchestration and output collection only"
    execution_stack = {
        "contract": resolved["execution_stack"],
        "observed": execution_stack_observed,
    }
    evaluation = {
        "contract": resolved["evaluation"],
        "handoff": {
            "hypothesis_field": "pred_text",
            "text_postprocessing": "none",
            "model_output_units": profile_output_units,
            "model_output_notation": profile.get(
                "output_notation",
                not_applicable("Orthographic output has no separate notation field"),
            ),
            "compatible_scoring_views": valid_views,
        },
    }
    return {
        "schema_version": PIPELINE_PROVENANCE_SCHEMA_VERSION,
        "recording": {
            "mode": recording_mode,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "limitations": list(limitations),
        },
        "contract": {
            "references": references
            or not_available(
                "The embedded inference profile is not recognized by the contract registry"
            ),
            "resolved": resolved,
            "references_sha256": (
                canonical_json_sha256(references) if references else None
            ),
            "observation_policy": resolved["observation_policy"],
        },
        "model_artifact": model_artifact,
        "inference_setup": {
            "audio_preparation": audio_preparation,
            "input_processing": input_processing,
            "chunking": chunking,
            "decoding": decoder_observed,
        },
        "execution_stack": execution_stack,
        "evaluation": evaluation,
        "links": links,
    }
