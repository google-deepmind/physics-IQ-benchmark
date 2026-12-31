"""A run may only contribute once to an aggregate score."""

import sys

import pytest

from physiq import aggregate_runs_from_csvs as aggregate


@pytest.mark.parametrize("hard_link", [False, True])
def test_repeated_input_is_not_an_independent_run(
    default_csv, tmp_path, monkeypatch, capsys, hard_link
):
    alias = default_csv
    if hard_link:
        alias = tmp_path / "alias.csv"
        alias.hardlink_to(default_csv)
    other = tmp_path / "other.csv"
    other.write_bytes(default_csv.read_bytes())
    report = tmp_path / "summary.csv"
    # Isolate file identity from the full benchmark coverage check.
    monkeypatch.setattr(aggregate, "valid_report_input", lambda path: True)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "aggregate",
            str(default_csv),
            str(other),
            str(alias),
            "--save-csv",
            str(report),
        ],
    )

    with pytest.raises(SystemExit) as exc:
        aggregate.main()

    assert exc.value.code == 2
    message = capsys.readouterr().err
    assert "same input CSV" in message
    assert str(default_csv) in message and str(alias) in message
    assert not report.exists()


def test_equal_scores_from_distinct_run_files_are_allowed(
    default_csv, tmp_path, monkeypatch
):
    other = tmp_path / "other.csv"
    other.write_bytes(default_csv.read_bytes())
    monkeypatch.setattr(aggregate, "valid_report_input", lambda path: True)
    monkeypatch.setattr(sys, "argv", ["aggregate", str(default_csv), str(other)])

    pivot = aggregate.main()

    assert pivot.loc["std", aggregate.VERIFIED_SCORE_KEY] == 0
