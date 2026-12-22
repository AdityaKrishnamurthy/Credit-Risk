"""Create and enforce the stratified 80/20 hold-out test split."""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_SEED = 42
TEST_SIZE = 0.20
DEFAULT_DB_PATH = Path("data/home_credit.duckdb")
DEFAULT_TEST_IDS_PATH = Path("data/splits/test_ids.csv")


def create_holdout_split(
    db_path: Path = DEFAULT_DB_PATH,
    test_ids_path: Path = DEFAULT_TEST_IDS_PATH,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
    force: bool = False,
) -> tuple[int, int, float, float]:
    """Create a deterministic stratified hold-out split and save test SK_ID_CURR values.

    Returns (n_train, n_test, train_default_rate, test_default_rate).
    """
    if test_ids_path.exists() and not force:
        raise FileExistsError(
            f"Hold-out split already exists at '{test_ids_path}'. "
            "Refusing to overwrite locked test IDs without force=True."
        )
    if not db_path.is_file():
        raise FileNotFoundError(f"DuckDB database not found at '{db_path}'.")

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        df = con.execute(
            "SELECT SK_ID_CURR, TARGET FROM application_train ORDER BY SK_ID_CURR"
        ).fetch_df()
    finally:
        con.close()

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df["TARGET"],
        random_state=random_state,
    )

    test_ids_path.parent.mkdir(parents=True, exist_ok=True)
    test_df[["SK_ID_CURR"]].sort_values("SK_ID_CURR").to_csv(test_ids_path, index=False)

    return (
        len(train_df),
        len(test_df),
        float(train_df["TARGET"].mean()),
        float(test_df["TARGET"].mean()),
    )


def load_test_ids(test_ids_path: Path = DEFAULT_TEST_IDS_PATH) -> set[int]:
    """Load the locked hold-out test SK_ID_CURR set."""
    if not test_ids_path.is_file():
        raise FileNotFoundError(
            f"Hold-out test IDs not found at '{test_ids_path}'. "
            "Run 'uv run python -m src.data.split' first."
        )
    df = pd.read_csv(test_ids_path)
    return set(df["SK_ID_CURR"].astype(int).tolist())


def assert_no_test_ids(
    df: pd.DataFrame,
    id_col: str = "SK_ID_CURR",
    test_ids_path: Path = DEFAULT_TEST_IDS_PATH,
) -> None:
    """Assert that zero hold-out test IDs appear in df."""
    if id_col not in df.columns:
        raise KeyError(f"Column '{id_col}' not found in dataframe.")
    test_ids = load_test_ids(test_ids_path)
    overlap = set(df[id_col].astype(int).tolist()) & test_ids
    if overlap:
        raise AssertionError(
            f"Data leakage detected: {len(overlap)} hold-out test IDs found in training data."
        )


def filter_train_split(
    df: pd.DataFrame,
    id_col: str = "SK_ID_CURR",
    test_ids_path: Path = DEFAULT_TEST_IDS_PATH,
) -> pd.DataFrame:
    """Return only non-test rows from df and assert zero overlap with test_ids."""
    test_ids = load_test_ids(test_ids_path)
    train_df = df[~df[id_col].astype(int).isin(test_ids)].copy()
    assert_no_test_ids(train_df, id_col=id_col, test_ids_path=test_ids_path)
    return train_df


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint to generate data/splits/test_ids.csv once."""
    parser = argparse.ArgumentParser(description="Create stratified 80/20 hold-out test split.")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--test-ids-path", type=Path, default=DEFAULT_TEST_IDS_PATH)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    n_train, n_test, train_rate, test_rate = create_holdout_split(
        db_path=args.db_path,
        test_ids_path=args.test_ids_path,
        force=args.force,
    )
    print(
        f"Saved {n_test:,} hold-out test IDs to {args.test_ids_path} "
        f"(train={n_train:,}, train_target={train_rate:.4%}, test_target={test_rate:.4%})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
