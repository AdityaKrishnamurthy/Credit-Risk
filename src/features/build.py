"""Execute DuckDB SQL feature pipeline and export applicant-level Parquet dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb

DEFAULT_DB_PATH = Path("data/home_credit.duckdb")
DEFAULT_SQL_DIR = Path("sql")
DEFAULT_OUTPUT_PATH = Path("data/processed/features.parquet")

HISTORY_PREFIXES: dict[str, tuple[str, ...]] = {
    "bureau": ("bur_", "bb_", "has_bureau_", "bur_to_app_"),
    "previous": ("prev_", "has_prev_"),
    "installments": ("inst_", "has_installments_"),
    "pos_cc": ("pos_", "cc_", "has_pos_", "has_cc_", "total_debt_to_income"),
}


def classify_feature_family(column: str) -> str:
    """Map a feature column name to its ablation family ('application' or history table)."""
    for family, prefixes in HISTORY_PREFIXES.items():
        if column.startswith(prefixes):
            return family
    return "application"


def build_features(
    db_path: Path = DEFAULT_DB_PATH,
    sql_dir: Path = DEFAULT_SQL_DIR,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> tuple[int, int]:
    """Run all SQL scripts in order, assert grain uniqueness, and write Parquet.

    Returns (row_count, feature_count) where feature_count excludes SK_ID_CURR and TARGET.
    """
    if not db_path.is_file():
        raise FileNotFoundError(
            f"DuckDB database not found at '{db_path}'. Run 'uv run python tasks.py data' first."
        )

    sql_files = sorted(sql_dir.glob("*.sql"))
    if not sql_files:
        raise FileNotFoundError(f"No .sql files found in '{sql_dir}'.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        for sql_file in sql_files:
            con.execute(sql_file.read_text(encoding="utf-8"))

        app_count = int(con.execute("SELECT COUNT(*) FROM application_train").fetchone()[0])
        row_count, distinct_count = con.execute(
            "SELECT COUNT(*), COUNT(DISTINCT SK_ID_CURR) FROM assembled_features"
        ).fetchone()
        row_count = int(row_count)
        distinct_count = int(distinct_count)

        if row_count != app_count or distinct_count != row_count:
            raise AssertionError(
                f"Feature grain violation: applications={app_count}, "
                f"assembled_rows={row_count}, distinct_ids={distinct_count}."
            )

        cols = [r[0] for r in con.execute("DESCRIBE assembled_features").fetchall()]
        feature_cols = [c for c in cols if c not in {"SK_ID_CURR", "TARGET"}]

        con.execute(
            "COPY assembled_features TO ? (FORMAT PARQUET, COMPRESSION ZSTD)",
            [str(output_path)],
        )
    finally:
        con.close()

    return row_count, len(feature_cols)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for building data/processed/features.parquet via DuckDB SQL."""
    parser = argparse.ArgumentParser(description="Build SQL feature table in Parquet format.")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--sql-dir", type=Path, default=DEFAULT_SQL_DIR)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args(argv)

    rows, n_features = build_features(
        db_path=args.db_path,
        sql_dir=args.sql_dir,
        output_path=args.output_path,
    )
    print(f"Wrote {rows:,} rows and {n_features} features to {args.output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
