"""Audit data quality, key uniqueness, join coverage, missingness, and sentinels."""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb

DEFAULT_DB_PATH = Path("data/home_credit.duckdb")
DEFAULT_REPORT_PATH = Path("docs/data_audit.md")

CORE_TABLES = [
    "application_train",
    "application_test",
    "bureau",
    "bureau_balance",
    "previous_application",
    "pos_cash_balance",
    "installments_payments",
    "credit_card_balance",
]

PRIMARY_KEYS: dict[str, list[str]] = {
    "application_train": ["SK_ID_CURR"],
    "application_test": ["SK_ID_CURR"],
    "bureau": ["SK_ID_BUREAU"],
    "bureau_balance": ["SK_ID_BUREAU", "MONTHS_BALANCE"],
    "previous_application": ["SK_ID_PREV"],
    "pos_cash_balance": ["SK_ID_PREV", "MONTHS_BALANCE"],
    "credit_card_balance": ["SK_ID_PREV", "MONTHS_BALANCE"],
}


def _existing_tables(con: duckdb.DuckDBPyConnection) -> set[str]:
    return {row[0] for row in con.execute("SHOW TABLES").fetchall()}


def _table_columns(con: duckdb.DuckDBPyConnection, table: str) -> list[tuple[str, str]]:
    return [(row[0], row[1]) for row in con.execute(f'DESCRIBE "{table}"').fetchall()]


def audit_row_counts_and_duplicates(
    con: duckdb.DuckDBPyConnection, tables: list[str]
) -> list[dict[str, int | str]]:
    """Compute row count and exact duplicate row count for each table."""
    results: list[dict[str, int | str]] = []
    for table in tables:
        total = int(con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
        distinct_rows = int(
            con.execute(f'SELECT COUNT(*) FROM (SELECT DISTINCT * FROM "{table}")').fetchone()[0]
        )
        results.append(
            {
                "table": table,
                "rows": total,
                "columns": len(_table_columns(con, table)),
                "exact_duplicates": total - distinct_rows,
            }
        )
    return results


def audit_key_uniqueness(
    con: duckdb.DuckDBPyConnection, existing: set[str]
) -> list[dict[str, int | str | bool]]:
    """Check uniqueness of primary/composite keys across tables."""
    results: list[dict[str, int | str | bool]] = []
    for table, cols in PRIMARY_KEYS.items():
        if table not in existing:
            continue
        col_list = ", ".join(f'"{c}"' for c in cols)
        total = int(con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
        distinct_keys = int(
            con.execute(
                f'SELECT COUNT(*) FROM (SELECT DISTINCT {col_list} FROM "{table}")'
            ).fetchone()[0]
        )
        results.append(
            {
                "table": table,
                "key": ", ".join(cols),
                "total_rows": total,
                "distinct_keys": distinct_keys,
                "is_unique": total == distinct_keys,
            }
        )
    return results


def audit_join_coverage(
    con: duckdb.DuckDBPyConnection, existing: set[str]
) -> list[dict[str, int | float | str]]:
    """Compute share of parent keys that match at least one child record."""
    checks = [
        ("application_train", "SK_ID_CURR", "bureau", "SK_ID_CURR"),
        ("bureau", "SK_ID_BUREAU", "bureau_balance", "SK_ID_BUREAU"),
        ("application_train", "SK_ID_CURR", "previous_application", "SK_ID_CURR"),
        ("application_train", "SK_ID_CURR", "pos_cash_balance", "SK_ID_CURR"),
        ("application_train", "SK_ID_CURR", "installments_payments", "SK_ID_CURR"),
        ("application_train", "SK_ID_CURR", "credit_card_balance", "SK_ID_CURR"),
    ]
    results: list[dict[str, int | float | str]] = []
    for parent, pkey, child, ckey in checks:
        if parent not in existing or child not in existing:
            continue
        row = con.execute(
            f"""
            SELECT
                COUNT(DISTINCT p."{pkey}") AS parent_keys,
                COUNT(DISTINCT CASE WHEN c."{ckey}" IS NOT NULL THEN p."{pkey}" END) AS matched_keys
            FROM "{parent}" p
            LEFT JOIN (SELECT DISTINCT "{ckey}" FROM "{child}") c
                ON p."{pkey}" = c."{ckey}"
            """
        ).fetchone()
        parent_keys = int(row[0])
        matched_keys = int(row[1])
        pct = (100.0 * matched_keys / parent_keys) if parent_keys else 0.0
        results.append(
            {
                "parent": parent,
                "child": child,
                "key": pkey,
                "parent_keys": parent_keys,
                "matched_keys": matched_keys,
                "coverage_pct": round(pct, 2),
            }
        )
    return results


def audit_missingness_and_constants(
    con: duckdb.DuckDBPyConnection, tables: list[str]
) -> tuple[dict[str, list[tuple[str, float]]], list[tuple[str, str, int]]]:
    """Compute missingness % per column and identify constant columns."""
    missing_by_table: dict[str, list[tuple[str, float]]] = {}
    constants: list[tuple[str, str, int]] = []

    for table in tables:
        cols = [name for name, _ in _table_columns(con, table)]
        total = int(con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
        if total == 0:
            missing_by_table[table] = []
            continue

        null_exprs = ", ".join(
            f'SUM(CASE WHEN "{c}" IS NULL THEN 1 ELSE 0 END) AS "{c}__nulls"' for c in cols
        )
        distinct_exprs = ", ".join(f'COUNT(DISTINCT "{c}") AS "{c}__dist"' for c in cols)
        null_counts = con.execute(f'SELECT {null_exprs} FROM "{table}"').fetchone()
        distinct_counts = con.execute(f'SELECT {distinct_exprs} FROM "{table}"').fetchone()

        table_missing: list[tuple[str, float]] = []
        for idx, col in enumerate(cols):
            miss_pct = round(100.0 * int(null_counts[idx]) / total, 2)
            if miss_pct > 0:
                table_missing.append((col, miss_pct))
            n_dist = int(distinct_counts[idx])
            if n_dist <= 1:
                constants.append((table, col, n_dist))

        table_missing.sort(key=lambda item: item[1], reverse=True)
        missing_by_table[table] = table_missing

    return missing_by_table, constants


def audit_suspicious_values(
    con: duckdb.DuckDBPyConnection, existing: set[str]
) -> list[dict[str, int | float | str]]:
    """Count known sentinel values and domain anomalies across tables."""
    checks: list[tuple[str, str, str]] = [
        (
            "application_train",
            "DAYS_EMPLOYED = 365243 (sentinel for pensioner/unemployed)",
            "SELECT COUNT(*) FROM application_train WHERE DAYS_EMPLOYED = 365243",
        ),
        (
            "application_test",
            "DAYS_EMPLOYED = 365243 (sentinel)",
            "SELECT COUNT(*) FROM application_test WHERE DAYS_EMPLOYED = 365243",
        ),
        (
            "application_train",
            "CODE_GENDER = 'XNA'",
            "SELECT COUNT(*) FROM application_train WHERE CODE_GENDER = 'XNA'",
        ),
        (
            "application_train",
            "AMT_INCOME_TOTAL <= 0",
            "SELECT COUNT(*) FROM application_train WHERE AMT_INCOME_TOTAL <= 0",
        ),
        (
            "application_train",
            "OBS_30_CNT_SOCIAL_CIRCLE > 30",
            "SELECT COUNT(*) FROM application_train WHERE OBS_30_CNT_SOCIAL_CIRCLE > 30",
        ),
        (
            "bureau",
            "DAYS_CREDIT > 0 (future bureau record)",
            "SELECT COUNT(*) FROM bureau WHERE DAYS_CREDIT > 0",
        ),
        (
            "bureau",
            "AMT_CREDIT_SUM_DEBT < 0 (negative reported debt)",
            "SELECT COUNT(*) FROM bureau WHERE AMT_CREDIT_SUM_DEBT < 0",
        ),
        (
            "bureau",
            "CREDIT_DAY_OVERDUE > 0",
            "SELECT COUNT(*) FROM bureau WHERE CREDIT_DAY_OVERDUE > 0",
        ),
        (
            "previous_application",
            "DAYS_FIRST_DRAWING = 365243 (sentinel)",
            "SELECT COUNT(*) FROM previous_application WHERE DAYS_FIRST_DRAWING = 365243",
        ),
        (
            "previous_application",
            "DAYS_TERMINATION = 365243 (sentinel)",
            "SELECT COUNT(*) FROM previous_application WHERE DAYS_TERMINATION = 365243",
        ),
        (
            "installments_payments",
            "AMT_PAYMENT = 0",
            "SELECT COUNT(*) FROM installments_payments WHERE AMT_PAYMENT = 0",
        ),
    ]

    findings: list[dict[str, int | float | str]] = []
    for table, check_name, sql in checks:
        if table not in existing:
            continue
        try:
            total = int(con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
            count = int(con.execute(sql).fetchone()[0])
        except duckdb.BinderException:
            continue
        pct = round(100.0 * count / total, 4) if total else 0.0
        findings.append({"table": table, "check": check_name, "count": count, "pct": pct})
    return findings


def generate_audit_report(
    db_path: Path = DEFAULT_DB_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> str:
    """Run all data audit checks against db_path and write markdown report."""
    if not db_path.is_file():
        raise FileNotFoundError(
            f"DuckDB database not found at '{db_path}'. Run 'uv run python tasks.py data' first."
        )

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        existing = _existing_tables(con)
        tables = [t for t in CORE_TABLES if t in existing]
        row_stats = audit_row_counts_and_duplicates(con, tables)
        key_stats = audit_key_uniqueness(con, existing)
        coverage_stats = audit_join_coverage(con, existing)
        missing_by_table, constants = audit_missingness_and_constants(con, tables)
        anomalies = audit_suspicious_values(con, existing)
    finally:
        con.close()

    lines: list[str] = [
        "# Data Quality & Table Relationship Audit",
        "",
        f"Source database: `{db_path.as_posix()}`",
        "",
        "## 1. Row Counts & Exact Duplicates",
        "",
        "| Table | Rows | Columns | Exact Duplicates |",
        "|---|---:|---:|---:|",
    ]
    for item in row_stats:
        lines.append(
            f"| `{item['table']}` | {item['rows']:,} | {item['columns']} | "
            f"{item['exact_duplicates']:,} |"
        )

    lines.extend(
        [
            "",
            "## 2. Key Uniqueness",
            "",
            "| Table | Key | Total Rows | Distinct Keys | Unique? |",
            "|---|---|---:|---:|---|",
        ]
    )
    for item in key_stats:
        status = "Yes" if item["is_unique"] else "No"
        lines.append(
            f"| `{item['table']}` | `{item['key']}` | {item['total_rows']:,} | "
            f"{item['distinct_keys']:,} | {status} |"
        )

    lines.extend(
        [
            "",
            "## 3. Join Coverage",
            "",
            "| Parent | Child | Key | Parent Keys | Matched Keys | Coverage (%) |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for item in coverage_stats:
        lines.append(
            f"| `{item['parent']}` | `{item['child']}` | `{item['key']}` | "
            f"{item['parent_keys']:,} | {item['matched_keys']:,} | {item['coverage_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 4. Suspicious & Sentinel Values",
            "",
            "| Table | Check | Count | Share (%) |",
            "|---|---|---:|---:|",
        ]
    )
    for item in anomalies:
        lines.append(
            f"| `{item['table']}` | {item['check']} | {item['count']:,} | {item['pct']:.4f}% |"
        )

    lines.extend(["", "## 5. Constant Columns (`COUNT(DISTINCT col) <= 1`)", ""])
    if constants:
        lines.extend(["| Table | Column | Distinct Non-Null Values |", "|---|---|---:|"])
        for table, col, n_dist in constants:
            lines.append(f"| `{table}` | `{col}` | {n_dist} |")
    else:
        lines.append("None found across audited tables.")

    lines.extend(["", "## 6. Missingness Summary (Columns with >0% Missing, Top 15 per Table)", ""])
    for table in tables:
        miss_list = missing_by_table.get(table, [])
        above_50 = sum(1 for _, pct in miss_list if pct > 50.0)
        lines.append(
            f"### `{table}` ({len(miss_list)} columns with missing values; {above_50} above 50%)"
        )
        lines.append("")
        if not miss_list:
            lines.append("No missing values.")
            lines.append("")
            continue
        lines.extend(["| Column | Missing (%) |", "|---|---:|"])
        for col, pct in miss_list[:15]:
            lines.append(f"| `{col}` | {pct:.2f}% |")
        lines.append("")

    report = "\n".join(lines)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for running the DuckDB data quality audit."""
    parser = argparse.ArgumentParser(description="Audit Home Credit DuckDB tables.")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args(argv)

    generate_audit_report(db_path=args.db_path, report_path=args.report_path)
    print(f"Wrote data audit report to {args.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
