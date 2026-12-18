"""Cấu hình chung cho pipeline dữ liệu CC GENERAL.

Mọi tham số nghiệp vụ (nhóm biến, ngưỡng IQR, seed) đặt ở đây để các
module khác không hardcode. Đường dẫn tính tương đối theo thư mục `tools/`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

TOOLS_DIR: Path = Path(__file__).resolve().parent.parent
RAW_CSV: Path = TOOLS_DIR / "data" / "raw" / "CC GENERAL.csv"
# Kết quả (minh chứng, số liệu, hình) ghi vào final exam/assets, tách khỏi code.
ASSETS_DIR: Path = TOOLS_DIR.parent / "assets"
DATA_DIR: Path = ASSETS_DIR / "data"
PROCESSED_DIR: Path = DATA_DIR / "processed"
FIGURE_DIR: Path = ASSETS_DIR / "images"

SEED: int = 42
ID_COL: str = "CUST_ID"

MONEY_COLS: list[str] = [
    "BALANCE", "PURCHASES", "ONEOFF_PURCHASES", "INSTALLMENTS_PURCHASES",
    "CASH_ADVANCE", "CREDIT_LIMIT", "PAYMENTS", "MINIMUM_PAYMENTS",
]
RATE_COLS: list[str] = [
    "BALANCE_FREQUENCY", "PURCHASES_FREQUENCY", "ONEOFF_PURCHASES_FREQUENCY",
    "PURCHASES_INSTALLMENTS_FREQUENCY", "CASH_ADVANCE_FREQUENCY",
    "PRC_FULL_PAYMENT",
]
COUNT_COLS: list[str] = ["CASH_ADVANCE_TRX", "PURCHASES_TRX", "TENURE"]
FEATURE_COLS: list[str] = [
    "BALANCE", "BALANCE_FREQUENCY", "PURCHASES", "ONEOFF_PURCHASES",
    "INSTALLMENTS_PURCHASES", "CASH_ADVANCE", "PURCHASES_FREQUENCY",
    "ONEOFF_PURCHASES_FREQUENCY", "PURCHASES_INSTALLMENTS_FREQUENCY",
    "CASH_ADVANCE_FREQUENCY", "CASH_ADVANCE_TRX", "PURCHASES_TRX",
    "CREDIT_LIMIT", "PAYMENTS", "MINIMUM_PAYMENTS", "PRC_FULL_PAYMENT",
    "TENURE",
]
EXPECTED_COLS: list[str] = [ID_COL] + FEATURE_COLS

# Biến trong Bảng 2.2 của báo cáo, giữ đúng thứ tự trong báo cáo.
TABLE_2_2_COLS: list[str] = [
    "BALANCE", "PURCHASES", "CASH_ADVANCE", "CREDIT_LIMIT", "PAYMENTS",
    "MINIMUM_PAYMENTS", "PRC_FULL_PAYMENT", "TENURE",
]


@dataclass(frozen=True)
class PreprocessConfig:
    """Tham số tiền xử lý theo mục 2.3 của báo cáo.

    Attributes:
        iqr_k: hệ số k của quy tắc IQR, ngưỡng [Q1 - k*IQR, Q3 + k*IQR].
        additive_tol: sai số tuyệt đối khi kiểm tra
            PURCHASES = ONEOFF_PURCHASES + INSTALLMENTS_PURCHASES.
        additive_drop_ratio: tỷ lệ dòng thỏa quan hệ cộng tối thiểu để bỏ
            PURCHASES (mục 2.3.3: "đúng trên phần lớn dữ liệu").
        max_rows_drop_credit_limit: nếu CREDIT_LIMIT thiếu không quá số dòng
            này thì loại dòng, ngược lại điền trung vị (mục 2.3.1).
        log_cols: biến áp dụng log(1 + x): tám biến số tiền và ba biến đếm.
    """

    iqr_k: float = 1.5
    additive_tol: float = 0.01
    additive_drop_ratio: float = 0.95
    max_rows_drop_credit_limit: int = 10
    log_cols: tuple[str, ...] = field(
        default_factory=lambda: tuple(MONEY_COLS + COUNT_COLS)
    )
