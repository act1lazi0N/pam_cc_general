"""Đọc và kiểm tra cấu trúc tệp CC GENERAL.csv."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from config import EXPECTED_COLS, ID_COL


class SchemaError(ValueError):
    """Tệp CSV không khớp cấu trúc dự kiến của CC GENERAL."""


def file_sha256(path: Path) -> str:
    """Trả về SHA-256 của tệp, dùng để ghi lại phiên bản dữ liệu."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_raw(path: Path) -> pd.DataFrame:
    """Đọc CSV gốc và kiểm tra tên cột, kiểu dữ liệu.

    Args:
        path: đường dẫn tới CC GENERAL.csv.

    Returns:
        DataFrame gốc, chưa biến đổi.

    Raises:
        FileNotFoundError: không tìm thấy tệp.
        SchemaError: thiếu hoặc thừa cột, hoặc cột đặc trưng không phải số.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu: {path}")
    df = pd.read_csv(path)
    missing = [c for c in EXPECTED_COLS if c not in df.columns]
    extra = [c for c in df.columns if c not in EXPECTED_COLS]
    if missing or extra:
        raise SchemaError(f"Sai cấu trúc cột. Thiếu: {missing}; thừa: {extra}")
    non_numeric = [
        c for c in EXPECTED_COLS
        if c != ID_COL and not pd.api.types.is_numeric_dtype(df[c])
    ]
    if non_numeric:
        raise SchemaError(f"Cột không phải số: {non_numeric}")
    return df
