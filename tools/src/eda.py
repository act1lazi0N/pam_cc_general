"""Thống kê khám phá trên dữ liệu gốc (mục 2.2 của báo cáo)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from config import ID_COL


def describe(df: pd.DataFrame, cols: list[str]) -> dict[str, dict[str, float]]:
    """Trung bình, trung vị, độ lệch chuẩn (ddof=1), min, max, độ lệch, số ô thiếu.

    Thống kê bỏ qua ô thiếu, tính trên dữ liệu chưa điền.
    """
    result: dict[str, dict[str, float]] = {}
    for col in cols:
        s = df[col]
        result[col] = {
            "mean": float(s.mean()),
            "median": float(s.median()),
            "std": float(s.std(ddof=1)),
            "min": float(s.min()),
            "max": float(s.max()),
            "skew": float(s.skew()),
            "n_missing": int(s.isna().sum()),
        }
    return result


def iqr_bounds(s: pd.Series, k: float) -> tuple[float, float]:
    """Ngưỡng dưới, trên của quy tắc IQR: [Q1 - k*IQR, Q3 + k*IQR]."""
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr)


def iqr_outlier_counts(
    df: pd.DataFrame, cols: list[str], k: float
) -> dict[str, dict[str, float]]:
    """Đếm ngoại lệ theo IQR cho từng cột, bỏ qua ô thiếu."""
    result: dict[str, dict[str, float]] = {}
    for col in cols:
        s = df[col].dropna()
        low, high = iqr_bounds(s, k)
        n_low = int((s < low).sum())
        n_high = int((s > high).sum())
        result[col] = {
            "lower": low,
            "upper": high,
            "n_below": n_low,
            "n_above": n_high,
            "n_outliers": n_low + n_high,
            "pct": round(100 * (n_low + n_high) / len(s), 2),
        }
    return result


def purchases_additive_check(df: pd.DataFrame, tol: float) -> dict[str, Any]:
    """Kiểm tra PURCHASES = ONEOFF_PURCHASES + INSTALLMENTS_PURCHASES."""
    diff = (
        df["PURCHASES"] - df["ONEOFF_PURCHASES"] - df["INSTALLMENTS_PURCHASES"]
    ).abs()
    ok = diff <= tol
    return {
        "tol": tol,
        "rows": int(ok.sum()),
        "total": int(len(df)),
        "ratio": float(ok.mean()),
        "max_abs_diff": float(diff.max()),
    }


def missing_profile(df: pd.DataFrame) -> dict[str, Any]:
    """Số ô thiếu mọi cột và quan hệ giữa MINIMUM_PAYMENTS thiếu với PAYMENTS = 0."""
    minpay_na = df["MINIMUM_PAYMENTS"].isna()
    pay_zero = df["PAYMENTS"] == 0
    return {
        "missing": {c: int(n) for c, n in df.isna().sum().items()},
        "minpay_missing_with_payments_zero": int((minpay_na & pay_zero).sum()),
        "payments_zero_total": int(pay_zero.sum()),
        "dup_cust_id": int(df[ID_COL].duplicated().sum()),
        "dup_rows": int(df.duplicated().sum()),
    }


def spearman(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Ma trận tương quan Spearman, bỏ ô thiếu theo từng cặp."""
    return df[cols].corr(method="spearman")


def strongest_pairs(corr: pd.DataFrame, top: int = 10) -> list[dict[str, Any]]:
    """Các cặp biến có |rho| lớn nhất, dùng cho câu nhận xét Hình 2.2."""
    mask = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    pairs = corr.where(mask).stack().sort_values(key=np.abs, ascending=False)
    return [
        {"a": a, "b": b, "rho": round(float(v), 3)}
        for (a, b), v in pairs.head(top).items()
    ]
