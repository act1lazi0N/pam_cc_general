"""Ứng dụng minh họa PAM phân cụm khách hàng ngân hàng (Nhóm 3), theo mục 2.6.

Chạy từ thư mục `final exam/app`:
    python -m streamlit run streamlit_app.py

Bảy trang ứng với bảy khối của Hình 2.5.
"""
from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="PAM phân cụm khách hàng - Nhóm 3", layout="wide")

pages = {
    "Quy trình": [
        st.Page("app_pages/p1_data.py", title="1. Dữ liệu", icon=":material/table:", default=True),
        st.Page("app_pages/p2_prep.py", title="2. Tiền xử lý", icon=":material/tune:"),
        st.Page("app_pages/p3_pam.py", title="3. Chạy PAM", icon=":material/hub:"),
    ],
    "Kết quả": [
        st.Page("app_pages/p4_eval.py", title="4. Đánh giá", icon=":material/rule:"),
        st.Page("app_pages/p5_viz.py", title="5. Trực quan hóa", icon=":material/scatter_plot:"),
        st.Page("app_pages/p6_customers.py", title="6. Phân tích khách hàng",
                icon=":material/groups:"),
        st.Page("app_pages/p7_export.py", title="7. Xuất kết quả", icon=":material/download:"),
    ],
}
import ui_state as S  # noqa: E402

demo = st.query_params.get("demo")
if demo in S.DEMOS and S.get("demo_done") != demo:
    with st.spinner("Đang chạy ví dụ mẫu trên CC GENERAL..."):
        S.run_demo(demo)
    st.session_state.demo_done = demo

st.navigation(pages).run()
