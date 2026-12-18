"""Trạng thái phiên Streamlit dùng chung giữa các trang.

Khi một bước phía trước thay đổi (dữ liệu, tiền xử lý), mọi kết quả phía sau
bị xóa để không hiển thị kết quả lệch cấu hình.
"""
from __future__ import annotations

from typing import Any

import streamlit as st

STAGES: dict[str, list[str]] = {
    "data": ["raw_df", "source_name", "id_col"],
    "prep": ["prep", "prep_cfg", "D"],
    "pam": ["result"],
    "eval": ["k_table", "k_table_impl", "alg_table"],
}
ORDER = ["data", "prep", "pam", "eval"]


def get(key: str, default: Any = None) -> Any:
    return st.session_state.get(key, default)


def reset_from(stage: str) -> None:
    """Xóa trạng thái của `stage` và mọi giai đoạn sau nó."""
    for s in ORDER[ORDER.index(stage):]:
        for key in STAGES[s]:
            st.session_state.pop(key, None)


DEMOS: dict[str, tuple[int | None, str]] = {
    # mẫu con 2.000 dòng như mục 3.1, bản tự cài đặt để thấy BUILD và SWAP
    "scratch": (2000, "scratch"),
    # toàn bộ 8.949 dòng với hàm pam của gói kmedoids, như mục 3.7
    "full": (None, "kmedoids.pam"),
}


def run_demo(name: str, k: int = 2) -> None:
    """Nạp CC GENERAL với cấu hình mục 2.3 và chạy PAM k = 2 (k* của mục 3.2).

    Gọi qua tham số URL `?demo=scratch` hoặc `?demo=full`, hoặc nút ở trang 1.
    """
    from core import clustering as cl
    from core import data as dt
    from core import prep as pp

    sample_n, impl = DEMOS[name]
    df = dt.load_default()
    reset_from("data")
    id_col = dt.guess_id_col(df)
    cfg = pp.default_config(df)
    cfg.sample_n = sample_n
    res = pp.preprocess(df, id_col, cfg)
    D = pp.distance_matrix(res.X, cfg.metric)
    st.session_state.update(raw_df=df, source_name="CC GENERAL.csv", id_col=id_col,
                            prep=res, prep_cfg=cfg, D=D,
                            result=cl.run_pam(D, k, impl, seed=cfg.seed))


def require(*keys: str, hint: str) -> bool:
    """Hiện hướng dẫn và trả False nếu thiếu bước trước."""
    if all(k in st.session_state for k in keys):
        return True
    st.info(hint)
    return False
