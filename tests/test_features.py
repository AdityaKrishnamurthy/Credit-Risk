"""Tests for DuckDB SQL feature engineering pipeline, grain, and leakage."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.features.build import build_features

SQL_DIR = Path(__file__).resolve().parent.parent / "sql"


def _build_synthetic_db(db_path: Path, targets: tuple[int, int] = (0, 1)) -> None:
    """Create a 7-table synthetic DuckDB fixture with known hand-computable values."""
    con = duckdb.connect(str(db_path))
    try:
        app_df = pd.DataFrame(
            {
                "SK_ID_CURR": [1, 2],
                "TARGET": list(targets),
                "NAME_CONTRACT_TYPE": ["Cash loans", "Revolving loans"],
                "CODE_GENDER": ["F", "M"],
                "AMT_INCOME_TOTAL": [100000.0, 200000.0],
                "AMT_CREDIT": [300000.0, 400000.0],
                "AMT_ANNUITY": [15000.0, 20000.0],
                "AMT_GOODS_PRICE": [250000.0, 400000.0],
                "CNT_CHILDREN": [1, 0],
                "CNT_FAM_MEMBERS": [3.0, 2.0],
                "DAYS_BIRTH": [-14610, -10957],
                "DAYS_EMPLOYED": [365243, -1000],
                "DAYS_REGISTRATION": [-2000.0, -500.0],
                "DAYS_ID_PUBLISH": [-1500, -400],
                "DAYS_LAST_PHONE_CHANGE": [-300.0, -100.0],
                "OWN_CAR_AGE": [np.nan, 5.0],
                "EXT_SOURCE_1": [0.4, np.nan],
                "EXT_SOURCE_2": [0.6, 0.5],
                "EXT_SOURCE_3": [np.nan, 0.7],
                "APARTMENTS_AVG": [np.nan, 0.1],
                "FLAG_MOBIL": [1, 1],
                "FLAG_EMP_PHONE": [0, 1],
                "FLAG_WORK_PHONE": [0, 0],
                "FLAG_CONT_MOBILE": [1, 1],
                "FLAG_PHONE": [1, 0],
                "FLAG_EMAIL": [0, 1],
                **{f"FLAG_DOCUMENT_{i}": [1 if i == 3 else 0, 0] for i in range(2, 22)},
                "REG_REGION_NOT_LIVE_REGION": [0, 0],
                "REG_REGION_NOT_WORK_REGION": [0, 1],
                "LIVE_REGION_NOT_WORK_REGION": [0, 1],
                "REG_CITY_NOT_LIVE_CITY": [1, 0],
                "REG_CITY_NOT_WORK_CITY": [0, 0],
                "LIVE_CITY_NOT_WORK_CITY": [0, 0],
            }
        )
        con.register("app_v", app_df)
        con.execute("CREATE TABLE application_train AS SELECT * FROM app_v")

        bureau_df = pd.DataFrame(
            {
                "SK_ID_CURR": [1, 1],
                "SK_ID_BUREAU": [10, 11],
                "CREDIT_ACTIVE": ["Active", "Closed"],
                "CREDIT_TYPE": ["Consumer credit", "Credit card"],
                "DAYS_CREDIT": [-100, -400],
                "CREDIT_DAY_OVERDUE": [5, 0],
                "DAYS_CREDIT_ENDDATE": [200.0, -50.0],
                "CNT_CREDIT_PROLONG": [0, 1],
                "AMT_CREDIT_SUM": [50000.0, 20000.0],
                "AMT_CREDIT_SUM_DEBT": [25000.0, 0.0],
                "AMT_CREDIT_SUM_OVERDUE": [100.0, 0.0],
                "AMT_CREDIT_MAX_OVERDUE": [500.0, 0.0],
            }
        )
        con.register("bur_v", bureau_df)
        con.execute("CREATE TABLE bureau AS SELECT * FROM bur_v")

        # 14 months for SK_ID_BUREAU=10: last 12 months (-1..-12) have 3 DPD months (25% DPD)
        bb_rows = [
            (10, -m, "1" if m in (1, 2, 3, 13, 14) else "0") for m in range(1, 15)
        ]
        bb_df = pd.DataFrame(bb_rows, columns=["SK_ID_BUREAU", "MONTHS_BALANCE", "STATUS"])
        con.register("bb_v", bb_df)
        con.execute("CREATE TABLE bureau_balance AS SELECT * FROM bb_v")

        prev_df = pd.DataFrame(
            {
                "SK_ID_CURR": [1, 1],
                "SK_ID_PREV": [100, 101],
                "NAME_CONTRACT_TYPE": ["Cash loans", "Consumer loans"],
                "NAME_CONTRACT_STATUS": ["Refused", "Approved"],
                "AMT_APPLICATION": [50000.0, 20000.0],
                "AMT_CREDIT": [50000.0, 25000.0],
                "AMT_ANNUITY": [5000.0, 2500.0],
                "CNT_PAYMENT": [12.0, 10.0],
                "DAYS_DECISION": [-30, -300],
            }
        )
        con.register("prev_v", prev_df)
        con.execute("CREATE TABLE previous_application AS SELECT * FROM prev_v")

        # 14 installments for SK_ID_CURR=1: 3 of last 12 are late -> 0.25; oldest 2 also late
        inst_rows = []
        for idx in range(1, 15):
            due_day = -idx * 30  # -30 is most recent, -420 is oldest
            late = idx in (1, 2, 3, 13, 14)
            entry_day = due_day + 5 if late else due_day - 2
            inst_rows.append((101, 1, idx, due_day, entry_day, 1000.0, 1000.0))
        inst_df = pd.DataFrame(
            inst_rows,
            columns=[
                "SK_ID_PREV",
                "SK_ID_CURR",
                "NUM_INSTALMENT_NUMBER",
                "DAYS_INSTALMENT",
                "DAYS_ENTRY_PAYMENT",
                "AMT_INSTALMENT",
                "AMT_PAYMENT",
            ],
        )
        con.register("inst_v", inst_df)
        con.execute("CREATE TABLE installments_payments AS SELECT * FROM inst_v")

        pos_df = pd.DataFrame(
            {
                "SK_ID_CURR": [1, 1],
                "SK_ID_PREV": [101, 102],
                "MONTHS_BALANCE": [-1, -2],
                "NAME_CONTRACT_STATUS": ["Completed", "Active"],
                "SK_DPD": [0, 3],
                "SK_DPD_DEF": [0, 0],
            }
        )
        con.register("pos_v", pos_df)
        con.execute("CREATE TABLE pos_cash_balance AS SELECT * FROM pos_v")

        # Rising utilisation: (-3, 0.2), (-2, 0.4), (-1, 0.6) -> exact slope = 0.2
        cc_df = pd.DataFrame(
            {
                "SK_ID_CURR": [1, 1, 1],
                "SK_ID_PREV": [200, 200, 200],
                "MONTHS_BALANCE": [-3, -2, -1],
                "AMT_BALANCE": [200.0, 400.0, 600.0],
                "AMT_CREDIT_LIMIT_ACTUAL": [1000.0, 1000.0, 1000.0],
                "AMT_DRAWINGS_ATM_CURRENT": [0.0, 100.0, 0.0],
                "CNT_DRAWINGS_CURRENT": [0, 1, 0],
                "AMT_PAYMENT_TOTAL_CURRENT": [100.0, 100.0, 100.0],
                "AMT_INST_MIN_REGULARITY": [50.0, 50.0, 50.0],
                "SK_DPD": [0, 0, 0],
            }
        )
        con.register("cc_v", cc_df)
        con.execute("CREATE TABLE credit_card_balance AS SELECT * FROM cc_v")
    finally:
        con.close()


def test_feature_pipeline_grain_and_hand_computed_values(tmp_path: Path) -> None:
    """Verify grain uniqueness, left-join behavior, and hand-computed window features."""
    db_path = tmp_path / "synth.duckdb"
    out_path = tmp_path / "features.parquet"
    _build_synthetic_db(db_path)

    rows, n_features = build_features(db_path=db_path, sql_dir=SQL_DIR, output_path=out_path)
    assert rows == 2
    assert n_features >= 100

    df = pd.read_parquet(out_path).sort_values("SK_ID_CURR").reset_index(drop=True)
    assert len(df) == 2
    assert df["SK_ID_CURR"].nunique() == 2

    row1 = df.iloc[0]
    row2 = df.iloc[1]

    # Hand-computed feature 1: DAYS_EMPLOYED sentinel cleaned + flagged
    assert row1["flag_days_employed_sentinel"] == 1
    assert pd.isna(row1["days_employed_clean"])
    assert row2["flag_days_employed_sentinel"] == 0
    assert row2["days_employed_clean"] == pytest.approx(-1000.0)

    # Hand-computed feature 2: last-12 installments late ratio (3/12 = 0.25 vs 5/14 overall)
    assert row1["inst_late_ratio"] == pytest.approx(5.0 / 14.0)
    assert row1["inst_last12_late_ratio"] == pytest.approx(0.25)

    # Hand-computed feature 3: credit card utilisation slope over months = 0.2
    assert row1["cc_util_trend"] == pytest.approx(0.2)
    assert row1["cc_util_last"] == pytest.approx(0.6)

    # Hand-computed feature 4: bureau balance 12m DPD share (3/12 = 0.25) & prev recency
    assert row1["bb_dpd_share_12m_mean"] == pytest.approx(0.25)
    assert row1["prev_last_app_refused"] == 1
    assert row1["prev_days_since_last_app"] == 30

    # Applicant 2 has no child history -> preserved by LEFT JOIN with missing-history flags = 0
    assert row2["has_bureau_history"] == 0
    assert row2["has_cc_history"] == 0
    assert pd.isna(row2["bur_loan_count"])


def test_no_feature_depends_on_target(tmp_path: Path) -> None:
    """Confirm flipping TARGET leaves every engineered feature column unchanged."""
    db_a = tmp_path / "a.duckdb"
    db_b = tmp_path / "b.duckdb"
    out_a = tmp_path / "a.parquet"
    out_b = tmp_path / "b.parquet"

    _build_synthetic_db(db_a, targets=(0, 1))
    _build_synthetic_db(db_b, targets=(1, 0))

    build_features(db_path=db_a, sql_dir=SQL_DIR, output_path=out_a)
    build_features(db_path=db_b, sql_dir=SQL_DIR, output_path=out_b)

    df_a = pd.read_parquet(out_a).drop(columns=["TARGET"]).sort_values("SK_ID_CURR")
    df_b = pd.read_parquet(out_b).drop(columns=["TARGET"]).sort_values("SK_ID_CURR")
    pd.testing.assert_frame_equal(df_a, df_b)
