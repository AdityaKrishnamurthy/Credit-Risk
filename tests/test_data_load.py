"""Tests for loading Home Credit CSV fixtures into DuckDB."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from src.data.load import load_all_tables, main


def _write_synthetic_home_credit_csvs(raw_dir: Path) -> dict[str, int]:
    """Create minimal synthetic CSVs matching the Home Credit table schemas."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    fixtures: dict[str, str] = {
        "application_train.csv": (
            "SK_ID_CURR,TARGET,AMT_INCOME_TOTAL,AMT_CREDIT\n"
            "100001,0,150000.0,300000.0\n"
            "100002,1,90000.0,200000.0\n"
        ),
        "application_test.csv": (
            "SK_ID_CURR,AMT_INCOME_TOTAL,AMT_CREDIT\n"
            "200001,120000.0,250000.0\n"
        ),
        "bureau.csv": (
            "SK_ID_CURR,SK_ID_BUREAU,CREDIT_ACTIVE,AMT_CREDIT_SUM\n"
            "100001,5001,Active,100000.0\n"
            "100001,5002,Closed,50000.0\n"
            "100002,5003,Active,80000.0\n"
        ),
        "bureau_balance.csv": (
            "SK_ID_BUREAU,MONTHS_BALANCE,STATUS\n"
            "5001,-1,0\n"
            "5001,-2,1\n"
        ),
        "previous_application.csv": (
            "SK_ID_PREV,SK_ID_CURR,NAME_CONTRACT_STATUS,AMT_APPLICATION\n"
            "9001,100001,Approved,40000.0\n"
            "9002,100002,Refused,60000.0\n"
        ),
        "POS_CASH_balance.csv": (
            "SK_ID_PREV,SK_ID_CURR,MONTHS_BALANCE,SK_DPD\n"
            "9001,100001,-1,0\n"
        ),
        "installments_payments.csv": (
            "SK_ID_PREV,SK_ID_CURR,NUM_INSTALMENT_NUMBER,AMT_PAYMENT\n"
            "9001,100001,1,4000.0\n"
        ),
        "credit_card_balance.csv": (
            "SK_ID_PREV,SK_ID_CURR,MONTHS_BALANCE,AMT_BALANCE\n"
            "9002,100002,-1,1500.0\n"
        ),
    }

    expected_counts: dict[str, int] = {}
    for filename, content in fixtures.items():
        (raw_dir / filename).write_text(content, encoding="utf-8")
        expected_counts[filename.removesuffix(".csv").lower()] = len(content.splitlines()) - 1

    # Also verify Windows-1252 bytes (present in HomeCredit_columns_description.csv) load cleanly.
    (raw_dir / "HomeCredit_columns_description.csv").write_bytes(
        b"Table,Row,Description\napplication_train,TARGET,Client\x92s default flag \xe9\n"
    )
    expected_counts["homecredit_columns_description"] = 1
    return expected_counts


def test_load_all_tables_creates_duckdb_with_expected_row_counts(tmp_path: Path) -> None:
    """Load synthetic 9-table Home Credit fixture into DuckDB and verify row counts."""
    raw_dir = tmp_path / "raw"
    db_path = tmp_path / "home_credit.duckdb"
    expected_counts = _write_synthetic_home_credit_csvs(raw_dir)

    counts = load_all_tables(raw_dir=raw_dir, db_path=db_path)
    assert counts == expected_counts
    assert len(counts) == 9
    assert db_path.is_file()

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
        assert tables == set(expected_counts)
    finally:
        con.close()


def test_load_all_tables_is_idempotent(tmp_path: Path) -> None:
    """Re-running the loader replaces tables cleanly without duplicating rows."""
    raw_dir = tmp_path / "raw"
    db_path = tmp_path / "home_credit.duckdb"
    expected_counts = _write_synthetic_home_credit_csvs(raw_dir)

    first = load_all_tables(raw_dir=raw_dir, db_path=db_path)
    second = load_all_tables(raw_dir=raw_dir, db_path=db_path)
    assert first == expected_counts
    assert second == expected_counts


def test_load_missing_directory_returns_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI exits with status 1 when raw CSV directory is missing."""
    code = main(
        ["--raw-dir", str(tmp_path / "missing"), "--db-path", str(tmp_path / "out.duckdb")]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "does not exist" in captured.err
