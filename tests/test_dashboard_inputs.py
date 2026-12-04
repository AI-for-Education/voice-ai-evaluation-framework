
import pytest

from evaluate.views.dashboard_inputs import choose_csv_source


@pytest.mark.parametrize("destination", [None, "", " \t"])
def test_url_input_requires_an_explicit_destination_before_downloading(tmp_path, monkeypatch, destination):
    monkeypatch.chdir(tmp_path)
    environment = {"EGRA_CSV_URL": "https://example.invalid/synthetic.csv"}
    if destination is not None:
        environment["EGRA_CSV_LOCAL"] = destination

    with pytest.raises(ValueError, match="explicit EGRA_CSV_LOCAL"):
        choose_csv_source(
            default="egra_eval_detailed.csv", environment=environment,
            download=lambda *_: pytest.fail("missing destination must prevent network access"),
        )

    assert not list(tmp_path.iterdir())


def test_url_input_downloads_only_to_the_supplied_destination(tmp_path):
    destination = str(tmp_path / "input_output_data/output/custom evaluation.csv")
    calls = []

    source = choose_csv_source(
        default="unused.csv",
        environment={"EGRA_CSV_URL": "https://example.invalid/synthetic.csv", "EGRA_CSV_LOCAL": destination},
        download=lambda *arguments: calls.append(arguments),
    )

    assert source == destination
    assert calls == [("https://example.invalid/synthetic.csv", destination)]


def test_existing_relocated_csv_is_reused_without_downloading(tmp_path):
    output = tmp_path / "input_output_data/output"
    recorded = output / "evaluations/run/orthographic/egra_eval_detailed.csv"
    physical = output / "02_evaluate/evaluations/run/orthographic/egra_eval_detailed.csv"
    physical.parent.mkdir(parents=True)
    physical.write_text("synthetic,value\n", encoding="utf-8")
    original = physical.read_bytes()

    source = choose_csv_source(
        default="unused.csv",
        environment={"EGRA_CSV_URL": "https://example.invalid/synthetic.csv", "EGRA_CSV_LOCAL": str(recorded)},
        download=lambda *_: pytest.fail("an existing CSV must not be downloaded again"),
    )

    assert source == str(recorded)
    assert physical.read_bytes() == original


@pytest.mark.parametrize("environment,expected", [
    ({}, "selected.csv"),
    ({"EGRA_CSV_LOCAL": "ignored-without-url.csv"}, "selected.csv"),
    ({"EGRA_CSV_PATH": "local.csv", "EGRA_CSV_URL": "https://example.invalid/synthetic.csv"}, "local.csv"),
])
def test_local_and_default_selection_never_downloads(environment, expected):
    assert choose_csv_source(
        default="selected.csv", environment=environment,
        download=lambda *_: pytest.fail("local CSV selection must not access the network"),
    ) == expected
