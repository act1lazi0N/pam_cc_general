"""Tầng preprocessing: xử lý thiếu, log(1 + x), chuẩn hóa, ma trận khoảng cách.

Các bước dùng lại hàm của `tools/src/preprocessing.py`, nên với cấu hình mặc
định ứng dụng cho đúng ma trận đặc trưng `X_log_zscore.csv` của mục 2.3.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from .paths import SEED, tools_config
import preprocessing as tools_prep  # noqa: E402  (nạp qua paths)

MISSING_RULES: dict[str, str] = {
    "cc_general": "Quy tắc mục 2.3.1 (CC GENERAL)",
    "median": "Điền trung vị từng biến",
    "drop": "Loại dòng có giá trị thiếu",
}
SCALERS: dict[str, str] = {"zscore": "Z-score", "minmax": "Min-Max", "none": "Không chuẩn hóa"}
METRICS: dict[str, str] = {"manhattan": "Manhattan", "euclidean": "Euclid",
                           "gower": "Gower (Min-Max + Manhattan / p)"}
CC_REQUIRED: tuple[str, ...] = ("CREDIT_LIMIT", "MINIMUM_PAYMENTS", "PAYMENTS")
# Cảnh báo khi ma trận D đầy đủ vượt ngưỡng này (MiB).
MEMORY_WARN_MIB: float = 500.0


@dataclass
class PrepConfig:
    """Tham số tiền xử lý do người dùng chọn ở trang Tiền xử lý."""

    features: list[str]
    missing: str = "cc_general"
    log_cols: list[str] = field(default_factory=list)
    scaling: str = "zscore"
    metric: str = "manhattan"
    sample_n: int | None = None
    seed: int = SEED

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PrepResult:
    """Dữ liệu sau tiền xử lý, các dòng của mọi thành phần khớp nhau theo vị trí.

    Attributes:
        raw: giá trị gốc sau xử lý thiếu (trước log, chuẩn hóa), dùng cho hồ sơ cụm.
        X: ma trận đặc trưng đã biến đổi, đầu vào của ma trận khoảng cách.
        ids: mã định danh để tra cứu medoid; không đưa vào tính toán.
        log: nhật ký các quyết định.
    """

    raw: pd.DataFrame
    X: pd.DataFrame
    ids: pd.Series
    log: dict[str, Any]


def default_config(df: pd.DataFrame) -> PrepConfig:
    """Cấu hình của mục 2.3 nếu là CC GENERAL, ngược lại mọi cột số với Z-score."""
    if set(tools_config.FEATURE_COLS).issubset(df.columns):
        feats = [c for c in tools_config.FEATURE_COLS if c != "PURCHASES"]
        logs = [c for c in tools_config.MONEY_COLS + tools_config.COUNT_COLS if c in feats]
        return PrepConfig(features=feats, missing="cc_general", log_cols=logs)
    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    return PrepConfig(features=num, missing="median")


def _impute(df: pd.DataFrame, id_col: str, cfg: PrepConfig) -> tuple[pd.DataFrame, dict]:
    if cfg.missing == "cc_general":
        missing_cols = [c for c in CC_REQUIRED if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Quy tắc CC GENERAL cần các cột {missing_cols}.")
        if id_col != tools_config.ID_COL:
            df = df.rename(columns={id_col: tools_config.ID_COL})
        res = tools_prep.handle_missing(df, tools_prep.PreprocessConfig())
        out = res.data.rename(columns={tools_config.ID_COL: id_col})
        return out, res.log
    if cfg.missing == "median":
        out = df.copy()
        med = out[cfg.features].median()
        n = int(out[cfg.features].isna().sum().sum())
        out[cfg.features] = out[cfg.features].fillna(med)
        return out, {"action": "fill_median", "n_cells": n}
    if cfg.missing == "drop":
        mask = df[cfg.features].isna().any(axis=1)
        return df.loc[~mask].reset_index(drop=True), {"action": "drop_rows", "n": int(mask.sum())}
    raise ValueError(f"Cách xử lý thiếu không hợp lệ: {cfg.missing}")


def preprocess(df: pd.DataFrame, id_col: str | None, cfg: PrepConfig) -> PrepResult:
    """Chạy tiền xử lý theo cấu hình.

    Chuẩn hóa tính trên toàn bộ dữ liệu rồi mới lấy mẫu, để mẫu con trùng với
    các dòng tương ứng của dữ liệu đầy đủ (như mẫu con 2.000 dòng ở mục 3.1).

    Raises:
        ValueError: không chọn biến, biến không phải số, hoặc tham số sai.
    """
    if not cfg.features:
        raise ValueError("Chưa chọn biến nào để phân cụm.")
    if id_col is not None and id_col in cfg.features:
        raise ValueError("Không được đưa cột định danh vào đặc trưng phân cụm.")
    bad = [c for c in cfg.features if not pd.api.types.is_numeric_dtype(df[c])]
    if bad:
        raise ValueError(f"Các biến không phải số: {bad}. Hãy bỏ chọn chúng.")

    work = df.copy()
    if id_col is None:
        id_col = "_row_id"
        work[id_col] = [f"R{i}" for i in range(len(work))]
    work, miss_log = _impute(work, id_col, cfg)
    work = work.reset_index(drop=True)

    feats = work[cfg.features].astype(float)
    logs = [c for c in cfg.log_cols if c in cfg.features]
    transformed = tools_prep.log1p_transform(feats, logs) if logs else feats
    scaling = "minmax" if cfg.metric == "gower" else cfg.scaling
    if scaling == "zscore":
        X, params = tools_prep.zscore(transformed)
    elif scaling == "minmax":
        X, params = tools_prep.minmax(transformed)
    else:
        X, params = transformed, {}

    idx = np.arange(len(work))
    if cfg.sample_n is not None and cfg.sample_n < len(work):
        rng = np.random.default_rng(cfg.seed)
        idx = np.sort(rng.choice(len(work), size=cfg.sample_n, replace=False))
    log = {"missing": miss_log, "log_cols": logs, "scaling": scaling,
           "scaling_params": params, "n_rows": int(len(idx)),
           "n_rows_before_sample": int(len(work)), "sample_rows": idx.tolist()
           if len(idx) < len(work) else None}
    return PrepResult(raw=work.loc[idx, cfg.features].reset_index(drop=True),
                      X=X.iloc[idx].reset_index(drop=True),
                      ids=work.loc[idx, id_col].reset_index(drop=True).astype(str),
                      log=log)


def memory_mib(n: int) -> float:
    """Bộ nhớ của ma trận D đầy đủ n × n kiểu float64 (MiB)."""
    return n * n * 8 / 2 ** 20


def distance_matrix(X: pd.DataFrame | np.ndarray, metric: str) -> np.ndarray:
    """Ma trận bất tương đồng đầy đủ, O(n²) bộ nhớ.

    Gower với toàn biến số bằng trung bình |x - y| trên các biến đã đưa về
    [0, 1], tức Manhattan trên dữ liệu Min-Max chia cho số biến p.
    """
    A = np.asarray(X, dtype=np.float64)
    if metric == "manhattan":
        return cdist(A, A, metric="cityblock")
    if metric == "euclidean":
        return cdist(A, A, metric="euclidean")
    if metric == "gower":
        return cdist(A, A, metric="cityblock") / A.shape[1]
    raise ValueError(f"Độ đo không hợp lệ: {metric}")
