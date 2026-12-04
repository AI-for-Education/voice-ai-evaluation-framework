"""Keep test scratch under dev/ and away from private input data."""

import os
from pathlib import Path

import pytest


def pytest_configure(config):
    root = Path(__file__).resolve().parents[1]
    basetemp = config.getoption("basetemp")
    temp_root = os.environ.get("PYTEST_DEBUG_TEMPROOT")
    temporary = Path(
        basetemp if basetemp is not None else temp_root or root / "dev/tmp/pytest"
    ).resolve()
    private = (root / "input_output_data").resolve()
    if temporary.is_relative_to(private) or (
        basetemp is not None and private.is_relative_to(temporary)
    ):
        raise pytest.UsageError(
            "pytest temporary storage must not overlap input_output_data; use "
            "dev/tmp/<task>/ for synthetic fixtures."
        )
    if basetemp is None and not temp_root:
        temporary.mkdir(parents=True, exist_ok=True)
        os.environ["PYTEST_DEBUG_TEMPROOT"] = str(temporary)
