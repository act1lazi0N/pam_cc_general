"""Tầng data: đọc tệp, kiểm tra cấu trúc, thống kê mô tả."""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .paths import DEFAULT_RAW_CSV

ID_CANDIDATES: tuple[str, ...] = ("CUST_ID", "ID", "id", "customer_id")


def read_table(content: bytes, file_name: str) -> pd.DataFrame:
    """Đọc CSV hoặc Excel từ nội dung byte của tệp tải lên.

    Raises:
        ValueError: đuôi tệp không hỗ trợ hoặc tệp rỗng.
    """
    suffix = Path(file_name).suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(io.BytesIO(content))
    elif suffix in (".xlsx", ".xls"):
        df = pd.read_excel(io.BytesIO(content))
    else:
        raise ValueError(f"Chỉ hỗ trợ CSV hoặc Excel, nhận tệp {file_name}.")
    if df.empty:
        raise ValueError("Tệp không có dòng dữ liệu nào.")
    return df


def load_default() -> pd.DataFrame:
    """Đọc CC GENERAL.csv của thư mục tools (8.950 dòng, 18 cột)."""
    if not DEFAULT_RAW_CSV.is_file():
        raise FileNotFoundError(f"Không tìm thấy {DEFAULT_RAW_CSV}.")
    return pd.read_csv(DEFAULT_RAW_CSV)


def guess_id_col(df: pd.DataFrame) -> str | None:
    """Cột định danh: ưu tiên tên quen thuộc, sau đó cột chữ có giá trị duy nhất."""
    for name in ID_CANDIDATES:
        if name in df.columns:
            return name
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]) and df[col].is_unique:
            return col
    return None


def numeric_columns(df: pd.DataFrame, id_col: str | None) -> list[str]:
    """Các cột số có thể dùng làm đặc trưng (không bao giờ gồm cột định danh)."""
    return [c for c in df.columns
            if c != id_col and pd.api.types.is_numeric_dtype(df[c])]


@dataclass
class DataSummary:
    """Tóm tắt cấu trúc và chất lượng dữ liệu."""

    n_rows: int
    n_cols: int
    n_duplicates: int
    n_duplicate_ids: int
    describe: pd.DataFrame
    missing: pd.DataFrame
    non_numeric: list[str]


def summarize(df: pd.DataFrame, id_col: str | None) -> DataSummary:
    """Thống kê mô tả từng biến số, giá trị thiếu và bản ghi trùng.

    Bản ghi trùng xét trên mọi cột trừ cột định danh, vì hai chủ thẻ khác mã
    nhưng cùng mọi giá trị vẫn là trùng về mặt dữ liệu.
    """
    feats = [c for c in df.columns if c != id_col]
    num = numeric_columns(df, id_col)
    desc = df[num].describe().T
    desc["skew"] = df[num].skew()
    miss = df.isna().sum()
    missing = (pd.DataFrame({"n_missing": miss, "pct": (100 * miss / len(df)).round(2)})
               .query("n_missing > 0").sort_values("n_missing", ascending=False))
    return DataSummary(
        n_rows=len(df), n_cols=df.shape[1],
        n_duplicates=int(df.duplicated(subset=feats).sum()),
        n_duplicate_ids=int(df[id_col].duplicated().sum()) if id_col else 0,
        describe=desc, missing=missing,
        non_numeric=[c for c in df.columns if c not in num and c != id_col],
    )
