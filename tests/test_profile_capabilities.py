from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from inference.profile import ProfileError, parse_profile


def test_openrouter_generate_rejects_local_generation_kwargs() -> None:
    path = (
        Path(__file__).resolve().parents[1]
        / "src/inference/runtimes/openrouter/profiles/google-gemini-3.1-flash-lite-sw.yaml"
    )
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert parse_profile(raw).decoding.strategy == "generate"

    changed = copy.deepcopy(raw)
    changed["decoding"]["generation_kwargs"] = {"do_sample": False}
    with pytest.raises(ProfileError) as raised:
        parse_profile(changed)
    assert str(raised.value) == (
        "decoding.generation_kwargs is only valid for generative adapters"
    )
