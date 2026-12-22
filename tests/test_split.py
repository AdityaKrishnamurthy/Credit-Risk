"""Tests for stratified hold-out split creation and leakage assertions."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import pytest

from src.data.split import (
    assert_no_test_ids,
    create_holdout_split,
    filter_train_split,
    load_test_ids,
)


def _create_synthetic_applications(db_path: Path, n_rows: int = 100) -> None:
    con = duckdb.connect(str(db_path))
    try:
        rows = [(1000 + i, 1 if i % 10 == 0 else 0) for i in range(n_rows)]
        df = pd.DataFrame(rows, columns=["SK_ID_CURR", "TARGET"])
        con.register("df_view", df)
        con.execute("CREATE TABLE application_train AS SELECT * FROM df_view")
    finally:
        con.close()


def test_stratified_split_preserves_rate_and_blocks_overwrite(tmp_path: Path) -> None:
    """Hold-out split matches 20% target size, stratifies TARGET, and refuses overwrite."""
    db_path = tmp_path / "db.duckdb"
    test_ids_path = tmp_path / "splits" / "test_ids.csv"
    _create_synthetic_applications(db_path, n_rows=100)

    n_train, n_test, train_rate, test_rate = create_holdout_split(
        db_path=db_path, test_ids_path=test_ids_path
    )
    assert n_train == 80
    assert n_test == 20
    assert train_rate == pytest.approx(0.10)
    assert test_rate == pytest.approx(0.10)
    assert len(load_test_ids(test_ids_path)) == 20

    with pytest.raises(FileExistsError):
        create_holdout_split(db_path=db_path, test_ids_path=test_ids_path)


def test_assert_no_test_ids_catches_leakage(tmp_path: Path) -> None:
    """Verify assert_no_test_ids passes on train rows and raises if any test ID leaks."""
    db_path = tmp_path / "db.duckdb"
    test_ids_path = tmp_path / "test_ids.csv"
    _create_synthetic_applications(db_path, n_rows=100)
    create_holdout_split(db_path=db_path, test_ids_path=test_ids_path)

    full_df = pd.DataFrame({"SK_ID_CURR": [1000 + i for i in range(100)]})
    train_df = filter_train_split(full_df, test_ids_path=test_ids_path)
    assert len(train_df) == 80
    assert_no_test_ids(train_df, test_ids_path=test_ids_path)

    leaked_id = next(iter(load_test_ids(test_ids_path)))
    leaked_df = pd.concat([train_df, pd.DataFrame({"SK_ID_CURR": [leaked_id]})], ignore_index=True)
    with pytest.raises(AssertionError, match="Data leakage detected"):
        assert_no_test_ids(leaked_df, test_ids_path=test_ids_path)
