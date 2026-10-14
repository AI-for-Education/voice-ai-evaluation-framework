"""Shared eligibility policy for every leaderboard export and renderer."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


REQUIRED_ELIGIBILITY_POLICY = {
    "completed_evaluations_only": True,
    "representation_compatible_only": True,
    "smoke_tests_excluded": True,
}


# Representative configurations for paper tables. Only these three model
# families have omitted variants; every other model/configuration stays eligible.
CONFIGURATION_SELECTION = {
    "source": "Representative configuration policy",
    "unlisted_models": "keep",
    "representatives_by_setup_prefix": {
        "swahili-exp41-ctc": [
            "swahili-exp41-ctc",
            "swahili-exp41-ctc-published-int8-desktop-frontend",
            "swahili-exp41-ctc-published-int8-android-frontend",
        ],
        "zipformer-streaming-robust-sw-v4": [
            "zipformer-streaming-robust-sw-v4",
            "zipformer-streaming-robust-sw-v4-modified-beam4",
            "zipformer-streaming-robust-sw-v4-torchscript",
        ],
        "paza-whisper-large-v3-turbo-sw": [
            "paza-whisper-large-v3-turbo-sw",
        ],
    },
}


def is_representative_configuration(inference_setup_id: str) -> bool:
    """Keep the paper's selected variants and models outside those families."""
    for prefix, representatives in CONFIGURATION_SELECTION[
        "representatives_by_setup_prefix"
    ].items():
        if inference_setup_id == prefix or inference_setup_id.startswith(prefix + "-"):
            return inference_setup_id in representatives
    return True


def has_required_eligibility_policy(metadata: Mapping[str, Any]) -> bool:
    """Return whether metadata guarantees every required leaderboard rule."""
    policy = metadata.get("eligibility_policy")
    return isinstance(policy, Mapping) and all(
        policy.get(key) is value
        for key, value in REQUIRED_ELIGIBILITY_POLICY.items()
    )
