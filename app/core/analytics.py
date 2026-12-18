"""Tầng analytics: hồ sơ cụm, tra cứu medoid, lọc chủ thẻ theo cụm.

Hồ sơ dùng giá trị gốc sau xử lý thiếu, không dùng giá trị đã log và chuẩn hóa,
để đọc được theo đơn vị của dữ liệu.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def cluster_name(c: int, k: int) -> str:
    """Tên hiển thị khớp báo cáo: "Cụm 1", "Cụm 2" với k = 2; "A", "B"... với k khác."""
    return f"Cụm {c + 1}" if k == 2 else chr(ord("A") + c)


def profile(raw: pd.DataFrame, labels: np.ndarray, stat: str = "median") -> pd.DataFrame:
    """Bảng hồ sơ: mỗi dòng một cụm và một dòng toàn bộ; cột n, pct và stat của từng biến."""
    k = len(np.unique(labels))
    g = raw.assign(_c=labels).groupby("_c")
    body = g.agg(stat)
    body.insert(0, "pct", (100 * g.size() / len(raw)).round(2))
    body.insert(0, "n", g.size())
    body.index = [cluster_name(int(c), k) for c in body.index]
    total = raw.agg(stat).to_frame().T
    total.insert(0, "pct", 100.0)
    total.insert(0, "n", len(raw))
    total.index = ["Toàn bộ"]
    return pd.concat([body, total])


def relative_profile(raw: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Trung bình mỗi cụm của biến đã chuẩn hóa theo toàn bộ dữ liệu (đơn vị độ lệch chuẩn).

    Dùng để vẽ biểu đồ hồ sơ: giá trị dương nghĩa là cụm cao hơn mức chung.
    """
    k = len(np.unique(labels))
    z = (raw - raw.mean()) / raw.std(ddof=0).replace(0, 1.0)
    out = z.assign(_c=labels).groupby("_c").mean()
    out.index = [cluster_name(int(c), k) for c in out.index]
    return out


def medoid_records(raw: pd.DataFrame, ids: pd.Series, medoids: np.ndarray) -> pd.DataFrame:
    """Bản ghi gốc của các medoid, kèm mã định danh để tra cứu."""
    k = len(medoids)
    rec = raw.iloc[medoids].copy()
    rec.insert(0, "ID", ids.iloc[medoids].to_numpy())
    rec.insert(0, "cluster", [cluster_name(i, k) for i in range(k)])
    return rec.reset_index(drop=True)


def customers(raw: pd.DataFrame, ids: pd.Series, labels: np.ndarray,
              cluster: int | None = None, query: str = "") -> pd.DataFrame:
    """Danh sách chủ thẻ kèm cụm; lọc theo cụm và theo mã chứa chuỗi `query`."""
    k = len(np.unique(labels))
    out = raw.copy()
    out.insert(0, "cluster", [cluster_name(int(c), k) for c in labels])
    out.insert(0, "ID", ids.to_numpy())
    mask = np.ones(len(out), dtype=bool)
    if cluster is not None:
        mask &= labels == cluster
    if query:
        mask &= out["ID"].str.contains(query, case=False, regex=False).to_numpy()
    return out.loc[mask]
