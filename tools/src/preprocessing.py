"""Tiền xử lý theo mục 2.3 của báo cáo.

Thứ tự: xử lý thiếu -> bỏ CUST_ID (giữ bảng tra cứu) -> đánh dấu ngoại lệ IQR
-> chọn đặc trưng -> log(1 + x) -> chuẩn hóa (Z-score hoặc Min-Max).
Không xóa ngoại lệ: chúng là đối tượng của thực nghiệm độ bền ở chương III.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from config import FEATURE_COLS, ID_COL, PreprocessConfig
from eda import iqr_bounds


@dataclass
class ImputeResult:
    """Dữ liệu sau xử lý thiếu và nhật ký các quyết định."""

    data: pd.DataFrame
    log: dict[str, Any]


def handle_missing(df: pd.DataFrame, cfg: PreprocessConfig) -> ImputeResult:
    """Xử lý thiếu cho CREDIT_LIMIT và MINIMUM_PAYMENTS.

    - CREDIT_LIMIT: thiếu ít dòng (<= cfg.max_rows_drop_credit_limit) thì loại
      dòng, ngược lại điền trung vị.
    - MINIMUM_PAYMENTS: dòng thiếu có PAYMENTS = 0 điền 0 (không phát sinh
      thanh toán); các dòng thiếu còn lại điền trung vị của giá trị quan sát.
    """
    out = df.copy()
    log: dict[str, Any] = {"n_rows_in": int(len(out))}

    cl_na = out["CREDIT_LIMIT"].isna()
    if cl_na.sum() <= cfg.max_rows_drop_credit_limit:
        log["credit_limit"] = {
            "action": "drop_rows",
            "n": int(cl_na.sum()),
            "cust_id": out.loc[cl_na, ID_COL].tolist(),
        }
        out = out.loc[~cl_na].reset_index(drop=True)
    else:
        median = float(out["CREDIT_LIMIT"].median())
        out["CREDIT_LIMIT"] = out["CREDIT_LIMIT"].fillna(median)
        log["credit_limit"] = {"action": "fill_median", "n": int(cl_na.sum()),
                               "value": median}

    mp_na = out["MINIMUM_PAYMENTS"].isna()
    zero_mask = mp_na & (out["PAYMENTS"] == 0)
    median_mp = float(out["MINIMUM_PAYMENTS"].median())
    out.loc[zero_mask, "MINIMUM_PAYMENTS"] = 0.0
    rest_mask = out["MINIMUM_PAYMENTS"].isna()
    out.loc[rest_mask, "MINIMUM_PAYMENTS"] = median_mp
    log["minimum_payments"] = {
        "n_missing": int(mp_na.sum()),
        "n_fill_zero_payments_zero": int(zero_mask.sum()),
        "n_fill_median": int(rest_mask.sum()),
        "median_value": median_mp,
    }
    log["n_rows_out"] = int(len(out))
    if out[FEATURE_COLS].isna().any().any():
        raise ValueError("Vẫn còn ô thiếu sau bước xử lý thiếu.")
    return ImputeResult(out, log)


def flag_outliers(
    df: pd.DataFrame, cols: list[str], k: float
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Đánh dấu ngoại lệ IQR theo từng cột, không xóa dòng nào.

    Returns:
        Bảng cờ bool (một cột mỗi biến và cột ANY_OUTLIER) cùng ngưỡng đã dùng.
    """
    flags = pd.DataFrame(index=df.index)
    bounds: dict[str, dict[str, float]] = {}
    for col in cols:
        low, high = iqr_bounds(df[col], k)
        flags[col] = (df[col] < low) | (df[col] > high)
        bounds[col] = {"lower": low, "upper": high, "n": int(flags[col].sum())}
    flags["ANY_OUTLIER"] = flags[cols].any(axis=1)
    return flags, bounds


def select_features(
    df: pd.DataFrame, additive_ratio: float, cfg: PreprocessConfig
) -> tuple[list[str], str]:
    """Bỏ PURCHASES khi quan hệ cộng đúng trên phần lớn dữ liệu (mục 2.3.3)."""
    if additive_ratio >= cfg.additive_drop_ratio:
        cols = [c for c in FEATURE_COLS if c != "PURCHASES"]
        reason = (f"PURCHASES = ONEOFF + INSTALLMENTS đúng trên "
                  f"{additive_ratio:.4f} số dòng >= {cfg.additive_drop_ratio}")
    else:
        cols = list(FEATURE_COLS)
        reason = "Quan hệ cộng không đủ mạnh, giữ đủ 17 biến"
    return cols, reason


def log1p_transform(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Áp dụng log(1 + x) cho các cột chỉ định; báo lỗi nếu có giá trị âm."""
    out = df.copy()
    for col in cols:
        if (out[col] < 0).any():
            raise ValueError(f"Cột {col} có giá trị âm, không dùng được log1p.")
        out[col] = np.log1p(out[col])
    return out


def zscore(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Chuẩn hóa Z-score với độ lệch chuẩn tổng thể (ddof=0, như StandardScaler)."""
    mean = df.mean()
    std = df.std(ddof=0).replace(0, 1.0)
    params = {c: {"mean": float(mean[c]), "std": float(std[c])} for c in df}
    return (df - mean) / std, params


def minmax(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Chuẩn hóa Min-Max về [0, 1]; dùng với Manhattan để ra khoảng cách Gower."""
    lo, hi = df.min(), df.max()
    span = (hi - lo).replace(0, 1.0)
    params = {c: {"min": float(lo[c]), "max": float(hi[c])} for c in df}
    return (df - lo) / span, params
