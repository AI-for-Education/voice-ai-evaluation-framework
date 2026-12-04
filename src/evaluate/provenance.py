"""Evaluation provenance and immutable source-run linkage."""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from contracts.identity import canonical_json_sha256, file_identity
from contracts.output_paths import (
    evaluation_run_from_manifest,
    resolve_output_path,
    transcript_metadata_candidates,
)
from contracts.registry import (
    PIPELINE_PROVENANCE_SCHEMA_VERSION,
    _mapping,
    infer_contract_references,
    inference_profile_from_run_metadata,
    not_applicable,
    not_available,
    resolve_contract_references,
)


def evaluation_source_run_metadata_path(manifest_in: str | Path) -> Path | None:
    run_dir = evaluation_run_from_manifest(resolve_output_path(manifest_in))
    if run_dir is None:
        return None
    candidates = transcript_metadata_candidates(run_dir.parent, run_dir.name)
    return next((path for path in candidates if path.is_file()), candidates[0])


def _mutable_reference_index_link(path: str | Path) -> dict[str, Any]:
    """Link a shared mutable index without treating its current bytes as identity."""
    index_path = Path(path)
    return {
        "path": str(index_path),
        "exists": resolve_output_path(index_path).is_file(),
        "identity_scope": "mutable_shared_index",
        "content_hash_recorded": False,
    }


def build_evaluation_provenance(
    *,
    base: str | Path,
    manifest_in: str | Path,
    requested_representation: str,
    scoring_units: str,
    namespace: str,
    reference_metadata_path: str | Path | None = None,
    reference_view_path: str | Path | None = None,
    aligned_manifest_path: str | Path | None = None,
    g2p_system: Mapping[str, Any] | None = None,
    hypothesis_route: str = "native orthographic",
    hypothesis_route_evidence: Sequence[str] = (),
    recording_mode: str = "evaluation_time",
    limitations: Iterable[str] = (),
    run_metadata_override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    base_path = Path(base)
    run_metadata_path = evaluation_source_run_metadata_path(manifest_in)
    run_metadata: dict[str, Any] = dict(run_metadata_override or {})
    if (
        not run_metadata
        and run_metadata_path is not None
        and run_metadata_path.is_file()
    ):
        try:
            loaded = json.loads(run_metadata_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                run_metadata = loaded
        except (OSError, json.JSONDecodeError):
            pass
    run_pipeline = _mapping(run_metadata.get("pipeline_provenance"))
    run_evaluation_stage = _mapping(run_pipeline.get("evaluation"))
    profile = inference_profile_from_run_metadata(run_metadata)
    source_run_link: Any
    if run_metadata_path is not None and run_metadata_path.is_file():
        source_run_link = file_identity(run_metadata_path)
    else:
        source_run_link = not_available("No standard source run metadata was found")
    profile_link = _mapping(_mapping(run_pipeline.get("links")).get("profile"))
    if not profile_link:
        recorded_profile = run_metadata.get("inference_profile")
        if not isinstance(recorded_profile, dict):
            recorded_profile = run_metadata.get("profile")
        if isinstance(recorded_profile, dict):
            profile_link = {
                "embedded_profile_sha256": canonical_json_sha256(recorded_profile),
                "recorded_path": run_metadata.get(
                    "inference_profile_path",
                    not_available("The source profile path was not recorded"),
                ),
                "recorded_identity": run_metadata.get(
                    "inference_profile_identity",
                    not_available(
                        "The source profile file identity was not recorded"
                    ),
                ),
            }
        else:
            profile_link = not_available(
                "The source run has no recoverable profile link"
            )
    reference_link: Any = not_available(
        "Reference-view metadata path was not recorded for this evaluation"
    )
    if reference_metadata_path is not None:
        reference_link = _mutable_reference_index_link(reference_metadata_path)
    reference_view_link: Any = not_available(
        "No exact G2P reference view applies to this evaluation"
    )
    if reference_view_path is not None:
        reference_view_link = file_identity(reference_view_path)
    aligned_manifest_link: Any = not_available(
        "No aligned IPA manifest applies to this evaluation"
    )
    if aligned_manifest_path is not None:
        aligned_manifest_link = file_identity(aligned_manifest_path)
    source_manifest_link = file_identity(manifest_in)
    if g2p_system is not None:
        reference_identity: dict[str, Any] = {
            "kind": "exact_g2p_reference_view",
            "system_id": g2p_system.get(
                "system_id", not_available("G2P system ID was not recorded")
            ),
            "g2p_identity_sha256": g2p_system.get(
                "identity_sha256",
                not_available("G2P identity hash was not recorded"),
            ),
            "inventory": g2p_system.get(
                "inventory", not_available("G2P inventory was not recorded")
            ),
            "reference_view": reference_view_link,
        }
    else:
        reference_identity = {
            "kind": "evaluation_source_manifest",
            "source_manifest": source_manifest_link,
        }
    return {
        "schema_version": PIPELINE_PROVENANCE_SCHEMA_VERSION,
        "recording": {
            "mode": recording_mode,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "limitations": list(limitations),
        },
        "stage": "evaluation",
        "contract": run_evaluation_stage.get(
            "contract",
            resolve_contract_references(infer_contract_references(profile))["evaluation"],
        ),
        "effective": {
            "requested_scoring_representation": requested_representation,
            "effective_scoring_units": scoring_units,
            "output_namespace": namespace,
            "hypothesis_field": "pred_text",
            "text_postprocessing": (
                hypothesis_route if g2p_system is not None else "none"
            ),
            "representation_compatible": True,
            "reference_integrity_enforced": True,
            "hypothesis_route": hypothesis_route,
            **(
                {
                    "hypothesis_route_evidence": list(
                        hypothesis_route_evidence
                    )
                }
                if hypothesis_route_evidence
                else {}
            ),
            "reference_identity": reference_identity,
            "g2p_system": (
                dict(g2p_system)
                if g2p_system is not None
                else not_applicable("Orthographic scoring does not use G2P")
            ),
        },
        "links": {
            "source_manifest": source_manifest_link,
            "source_run_metadata": source_run_link,
            "source_profile": profile_link,
            "reference_view_metadata": reference_link,
            "reference_view": reference_view_link,
            "aligned_ipa_manifest": aligned_manifest_link,
            "detailed_scores": file_identity(base_path / "egra_eval_detailed.csv"),
            "summary": file_identity(base_path / "egra_eval_summary.txt"),
        },
    }
