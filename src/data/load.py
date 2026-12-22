"""Load raw Home Credit CSV files into a local DuckDB analytical database."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import duckdb

DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_DB_PATH = Path("data/home_credit.duckdb")
_VALID_IDENT = re.compile(r"^[a-z_][a-z0-9_]*$")


def normalize_table_name(csv_path: Path) -> str:
    """Derive a safe lowercase SQL table identifier from a CSV filename."""
    name = re.sub(r"[^a-z0-9_]+", "_", csv_path.stem.lower()).strip("_")
    if not name or not _VALID_IDENT.match(name):
        raise ValueError(f"Cannot derive valid SQL table name from '{csv_path.name}'")
    return name


def load_csv_to_table(
    con: duckdb.DuckDBPyConnection,
    csv_path: Path,
    table_name: str,
) -> int:
    """Load one CSV file into DuckDB, falling back to latin-1 encoding if needed."""
    if not _VALID_IDENT.match(table_name):
        raise ValueError(f"Unsafe SQL identifier: {table_name!r}")

    path_str = str(csv_path)
    last_exc: Exception | None = None
    for encoding in (None, "cp1252", "latin-1"):
        try:
            if encoding is None:
                con.execute(
                    f'CREATE OR REPLACE TABLE "{table_name}" AS SELECT * FROM read_csv_auto(?)',
                    [path_str],
                )
            else:
                con.execute(
                    f'CREATE OR REPLACE TABLE "{table_name}" AS '
                    "SELECT * FROM read_csv_auto(?, encoding=?)",
                    [path_str, encoding],
                )
            last_exc = None
            break
        except duckdb.InvalidInputException as exc:
            last_exc = exc

    if last_exc is not None:
        raise last_exc

    row = con.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()
    return int(row[0]) if row is not None else 0


def load_all_tables(
    raw_dir: Path = DEFAULT_RAW_DIR,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, int]:
    """Load every CSV file in raw_dir into db_path and return {table: row_count}."""
    if not raw_dir.is_dir():
        raise FileNotFoundError(
            f"Raw data directory '{raw_dir}' does not exist. "
            "Run 'uv run python -m src.data.download' first."
        )

    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in '{raw_dir}'. "
            "Run 'uv run python -m src.data.download' first."
        )

    db_path.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    con = duckdb.connect(str(db_path))
    try:
        for csv_path in csv_files:
            table_name = normalize_table_name(csv_path)
            counts[table_name] = load_csv_to_table(con, csv_path, table_name)
    finally:
        con.close()

    return counts


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint to populate DuckDB from raw CSVs and print row counts."""
    parser = argparse.ArgumentParser(description="Load raw Home Credit CSVs into DuckDB.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    args = parser.parse_args(argv)

    try:
        counts = load_all_tables(raw_dir=args.raw_dir, db_path=args.db_path)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Loaded {len(counts)} tables into {args.db_path}:")
    for table_name, row_count in counts.items():
        print(f"  {table_name:<35} {row_count:>10,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
