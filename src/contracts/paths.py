"""Resolve checkout storage independently of package installation locations."""

from __future__ import annotations

import os
from pathlib import Path


def repository_root(explicit: str | os.PathLike[str] | None = None) -> Path:
    """Return an explicitly configured root or discover the source checkout.

    An explicit argument takes precedence over VOICE_EVAL_REPOSITORY_ROOT.
    Container roots need only be directories; discovered roots must contain
    repository markers, so an installed package never guesses a data location.
    """
    configured = explicit if explicit is not None else os.environ.get(
        "VOICE_EVAL_REPOSITORY_ROOT"
    )
    if configured is not None:
        root = Path(configured).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"Repository root is not a directory: {root}")
        return root
    for anchor in (Path(__file__).resolve().parent, Path.cwd().resolve()):
        for candidate in (anchor, *anchor.parents):
            if (candidate / 'pyproject.toml').is_file() and (
                candidate / 'scripts'
            ).is_dir() and (candidate / 'docker-compose.yml').is_file():
                return candidate
    raise RuntimeError(
        'Cannot locate repository storage. Set VOICE_EVAL_REPOSITORY_ROOT '
        'or pass an explicit repository root.'
    )


def inference_storage_root() -> Path:
    """Return the ignored local model/cache store, separate from source code."""
    return repository_root() / 'input_output_data' / 'inference_models'


