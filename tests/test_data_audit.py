"""Tests for the DuckDB data quality audit module."""

from __future__ import annotations

from pathlib import Path

import duckdb

from src.data.audit import generate_audit_report


def test_generate_audit_report_on_synthetic_db(tmp_path: Path) -> None:
    """Verify row counts, key uniqueness, sentinels, and missingness in generated report."""
    db_path = tmp_path / "synthetic.duckdb"
    report_path = tmp_path / "audit.md"

    con = duckdb.connect(str(db_path))
    try:
        con.execute(
            """
            CREATE TABLE application_train AS
            SELECT 1 AS SK_ID_CURR, 0 AS TARGET, 365243 AS DAYS_EMPLOYED,
                   100000.0 AS AMT_INCOME_TOTAL, 'F' AS CODE_GENDER, 1 AS CONST_COL
            UNION ALL
            SELECT 2, 1, -500, NULL, 'XNA', 1
            """
        )
        con.execute(
            """
            CREATE TABLE bureau AS
            SELECT 1 AS SK_ID_CURR, 10 AS SK_ID_BUREAU, 5 AS CREDIT_DAY_OVERDUE
            """
        )
    finally:
        con.close()

    report = generate_audit_report(db_path=db_path, report_path=report_path)
    assert report_path.is_file()
    assert "`application_train` | 2 |" in report
    assert "DAYS_EMPLOYED = 365243" in report
    assert "`CONST_COL`" in report
    assert "50.00%" in report
