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


def test_output_cannot_replace_hard_link_to_input(default_csv, tmp_path, monkeypatch):
    original = default_csv.read_bytes()
    alias = tmp_path / "alias.csv"
    alias.hardlink_to(default_csv)
    monkeypatch.setattr(aggregate, "valid_report_input", lambda path: True)
    monkeypatch.setattr(
        sys, "argv", ["aggregate", str(default_csv), "--save-csv", str(alias)]
    )

    with pytest.raises(SystemExit, match="2"):
        aggregate.main()

    assert alias.samefile(default_csv)
    assert default_csv.read_bytes() == original


def test_new_outputs_follow_filesystem_case_rules(default_csv, tmp_path, monkeypatch):
    probe = tmp_path / "CaseProbe"
    probe.touch()
    case_sensitive = not (tmp_path / "caseprobe").exists()
    probe.unlink()
    csv = tmp_path / "reports" / "report"
    latex = tmp_path / "reports" / "Report"
    monkeypatch.setattr(aggregate, "valid_report_input", lambda path: True)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "aggregate",
            str(default_csv),
            "--save-latex",
            str(latex),
            "--save-csv",
            str(csv),
        ],
    )

    if case_sensitive:
        aggregate.main()
        assert not csv.samefile(latex)
        assert len(pd.read_csv(csv)) == 1
    else:
        with pytest.raises(SystemExit, match="2"):
            aggregate.main()
        assert not csv.exists()
        assert not latex.exists()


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
