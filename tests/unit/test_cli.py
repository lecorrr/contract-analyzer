import pytest

from contract_analyzer import cli


@pytest.mark.parametrize("value", ["-1", "12.345", "NaN", "abc"])
def test_an_invalid_budget_is_refused_before_touching_the_database(value: str) -> None:
    with pytest.raises(SystemExit):
        cli.main(["create-tenant", "Acme", "--monthly-budget", value])


@pytest.mark.parametrize("port", ["0", "70000", "http"])
def test_an_invalid_port_is_refused(port: str) -> None:
    with pytest.raises(SystemExit):
        cli.main(["api", "--port", port])


def test_version_is_printed(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["--version"])

    assert capsys.readouterr().out.strip() == "0.1.0"
