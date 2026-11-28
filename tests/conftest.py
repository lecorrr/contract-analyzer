import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
INTEGRATION = ROOT / "tests" / "integration"


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if INTEGRATION in item.path.parents:
            item.add_marker(pytest.mark.integration)


def required_env(name: str) -> str:
    """A service URL for integration tests: skipped on a laptop without it, fatal in CI."""
    value = os.environ.get(name, "")
    if value:
        return value
    if os.environ.get("CI"):
        pytest.fail(f"{name} is not set in the pipeline")
    pytest.skip(f"set {name} to run the integration tests")
