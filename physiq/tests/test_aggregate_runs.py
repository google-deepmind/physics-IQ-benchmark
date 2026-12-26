"""Keep per-run inputs separate from the aggregate reports."""

import sys

import pandas as pd
import pytest

from physiq import aggregate_runs_from_csvs as aggregate


@pytest.mark.parametrize("flag", ["--save-csv", "--save-latex"])
def test_output_cannot_replace_input(default_csv, flag, monkeypatch):
    original = default_csv.read_bytes()
    monkeypatch.chdir(default_csv.parent)
    monkeypatch.setattr(aggregate, "valid_report_input", lambda path: True)
    monkeypatch.setattr(
        sys, "argv", ["aggregate", str(default_csv), flag, default_csv.name]
    )

    with pytest.raises(SystemExit) as exc:
        aggregate.main()

    assert exc.value.code == 2
    assert default_csv.read_bytes() == original


def test_outputs_must_be_distinct_before_writing(default_csv, tmp_path, monkeypatch):
    output = tmp_path / "combined"
    monkeypatch.setattr(aggregate, "valid_report_input", lambda path: True)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "aggregate",
            str(default_csv),
            "--save-csv",
            str(output),
            "--save-latex",
            str(output),
        ],
    )

    with pytest.raises(SystemExit) as exc:
        aggregate.main()

    assert exc.value.code == 2
    assert not output.exists()


def test_distinct_output_preserves_input(default_csv, tmp_path, monkeypatch):
    original = default_csv.read_bytes()
    output = tmp_path / "reports" / "combined.csv"
    monkeypatch.setattr(aggregate, "valid_report_input", lambda path: True)
    monkeypatch.setattr(
        sys, "argv", ["aggregate", str(default_csv), "--save-csv", str(output)]
    )

    aggregate.main()

    assert default_csv.read_bytes() == original
    assert len(pd.read_csv(output)) == 1
