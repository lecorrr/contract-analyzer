import tomllib

import pytest

from contract_analyzer import cli
from tests.conftest import ROOT


@pytest.mark.parametrize("value", ["-1", "12.345", "NaN", "abc"])
def test_an_invalid_budget_is_refused_before_touching_the_database(value: str) -> None:
    with pytest.raises(SystemExit):
        cli.main(["create-tenant", "Acme", "--monthly-budget", value])


@pytest.mark.parametrize("port", ["0", "70000", "http"])
def test_an_invalid_port_is_refused(port: str) -> None:
    with pytest.raises(SystemExit):
        cli.main(["api", "--port", port])


def test_the_version_printed_is_the_one_in_pyproject(capsys: pytest.CaptureFixture[str]) -> None:
    # The CLI reads the installed metadata, so a stale install would print an older version.
    project = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]

    with pytest.raises(SystemExit):
        cli.main(["--version"])

    assert capsys.readouterr().out.strip() == project["version"]
