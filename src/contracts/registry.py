"""Pipeline contract lookup and historical embedded-profile normalization."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from contracts.identity import (
    canonical_json_sha256,  # noqa: F401 - Preserve the existing public re-export.
    file_identity,
)

PIPELINE_PROVENANCE_SCHEMA_VERSION = 2
PIPELINE_CONTRACT_REFERENCE_KEYS = (
    "audio_preparation",
    "model_artifact",
    "input_processing",
    "execution_stack",
    "chunking",
    "evaluation",
    "observation_policy",
)


CONTRACT_REGISTRY_PATH = Path(__file__).with_name("pipeline_contracts.json")


def not_available(reason: str) -> dict[str, str]:
    """Return the one machine-readable representation of unavailable history."""
    return {"status": "not_available", "reason": reason}


def not_applicable(reason: str) -> dict[str, str]:
    """Represent a field that does not apply, rather than an unknown value."""
    return {"status": "not_applicable", "reason": reason}


def load_contract_registry(path: str | Path = CONTRACT_REGISTRY_PATH) -> dict[str, Any]:
    registry_path = Path(path)
    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 2:
        raise ValueError(f"Unsupported pipeline contract registry: {registry_path}")
    return payload


def contract_registry_identity(
    path: str | Path = CONTRACT_REGISTRY_PATH,
) -> dict[str, Any]:
    identity = file_identity(path)
    identity["schema_version"] = 2
    return identity


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def inference_profile_from_run_metadata(
    run_metadata: Mapping[str, Any],
) -> dict[str, Any]:
    """Read current or historical embedded profiles into current field names."""
    raw = run_metadata.get("inference_profile")
    if not isinstance(raw, Mapping):
        raw = run_metadata.get("profile")
    profile = _mapping(raw)
    if "inference_setup_id" not in profile and isinstance(profile.get("id"), str):
        profile["inference_setup_id"] = profile["id"]
    if "inference_library" not in profile and isinstance(
        profile.get("framework"), str
    ):
        profile["inference_library"] = profile["framework"]
    return profile


def _contract_refs(value: Any) -> dict[str, Any] | None:
    raw = _mapping(value)
    if raw.get("schema_version") != 2:
        return None
    if any(not isinstance(raw.get(key), str) for key in PIPELINE_CONTRACT_REFERENCE_KEYS):
        return None
    return {
        "schema_version": 2,
        **{key: raw[key] for key in PIPELINE_CONTRACT_REFERENCE_KEYS},
    }


def infer_contract_references(profile: Mapping[str, Any]) -> dict[str, Any] | None:
    """Read schema-v2 contract references from an inference profile."""
    return _contract_refs(profile.get("pipeline_contract"))


def resolve_contract_references(
    references: Mapping[str, Any] | None,
    *,
    registry: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if references is None:
        missing = not_available("No supported pipeline contract could be recovered")
        return {
            "audio_preparation": missing,
            "model_artifact": missing,
            "input_processing": missing,
            "execution_stack": missing,
            "chunking": missing,
            "evaluation": missing,
            "observation_policy": missing,
        }
    registry_payload = dict(registry or load_contract_registry())
    inference_registry = _mapping(registry_payload.get("inference"))

    def lookup(section: Mapping[str, Any], key: Any, label: str) -> Any:
        if isinstance(key, str) and key in section:
            return section[key]
        return not_available(f"Unknown {label} contract reference: {key!r}")

    return {
        "audio_preparation": lookup(
            _mapping(registry_payload.get("audio_preparation")),
            references.get("audio_preparation"),
            "audio_preparation",
        ),
        "model_artifact": lookup(
            _mapping(inference_registry.get("model_artifacts")),
            references.get("model_artifact"),
            "model_artifact",
        ),
        "input_processing": lookup(
            _mapping(inference_registry.get("input_processing")),
            references.get("input_processing"),
            "input_processing",
        ),
        "execution_stack": lookup(
            _mapping(inference_registry.get("execution_stacks")),
            references.get("execution_stack"),
            "execution_stack",
        ),
        "chunking": lookup(
            _mapping(inference_registry.get("chunking")),
            references.get("chunking"),
            "chunking",
        ),
        "evaluation": lookup(
            _mapping(registry_payload.get("evaluation")),
            references.get("evaluation"),
            "evaluation",
        ),
        "observation_policy": lookup(
            _mapping(registry_payload.get("observation_policies")),
            references.get("observation_policy"),
            "observation_policy",
        ),
    }
