"""Unit test cho các bước tiền xử lý trên dữ liệu nhỏ dựng tay."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import preprocessing as P  # noqa: E402
from config import FEATURE_COLS, ID_COL, PreprocessConfig  # noqa: E402
from eda import purchases_additive_check  # noqa: E402


def _frame(n: int = 6) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    df = pd.DataFrame(rng.uniform(1, 100, size=(n, len(FEATURE_COLS))),
                      columns=FEATURE_COLS)
    df["PURCHASES"] = df["ONEOFF_PURCHASES"] + df["INSTALLMENTS_PURCHASES"]
    df.insert(0, ID_COL, [f"C{i}" for i in range(n)])
    return df


def test_missing_minpay_zero_when_payments_zero_else_median() -> None:
    df = _frame()
    df.loc[0, ["MINIMUM_PAYMENTS", "PAYMENTS"]] = [np.nan, 0.0]
    df.loc[1, "MINIMUM_PAYMENTS"] = np.nan
    median = df["MINIMUM_PAYMENTS"].median()
    out = P.handle_missing(df, PreprocessConfig()).data
    assert out.loc[0, "MINIMUM_PAYMENTS"] == 0.0
    assert out.loc[1, "MINIMUM_PAYMENTS"] == pytest.approx(median)


def test_missing_credit_limit_drops_row() -> None:
    df = _frame()
    df.loc[2, "CREDIT_LIMIT"] = np.nan
    res = P.handle_missing(df, PreprocessConfig())
    assert len(res.data) == len(df) - 1
    assert res.log["credit_limit"]["cust_id"] == ["C2"]


def test_outliers_flagged_not_removed() -> None:
    df = _frame(20)
    df.loc[0, "BALANCE"] = 1e6
    flags, _ = P.flag_outliers(df, ["BALANCE"], 1.5)
    assert bool(flags.loc[0, "BALANCE"]) and len(flags) == len(df)


def test_drop_purchases_when_additive() -> None:
    df = _frame()
    ratio = purchases_additive_check(df, 0.01)["ratio"]
    cols, _ = P.select_features(df, ratio, PreprocessConfig())
    assert "PURCHASES" not in cols and len(cols) == 16


def test_log1p_rejects_negative() -> None:
    with pytest.raises(ValueError):
        P.log1p_transform(pd.DataFrame({"a": [-1.0, 2.0]}), ["a"])


def test_scalers() -> None:
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [5.0, 5.0, 5.0]})
    z, _ = P.zscore(df)
    mm, _ = P.minmax(df)
    assert z["a"].mean() == pytest.approx(0) and z["a"].std(ddof=0) == pytest.approx(1)
    assert mm["a"].min() == 0 and mm["a"].max() == 1
    assert (z["b"] == 0).all() and (mm["b"] == 0).all()
