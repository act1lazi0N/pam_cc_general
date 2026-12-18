"""Trang 1: nhập và kiểm tra dữ liệu."""
import streamlit as st

import ui_state as S
from core import data as dt

st.title("Quản lý dữ liệu")
st.caption("Nhập tệp CSV hoặc Excel, hoặc dùng bộ CC GENERAL (Kaggle, CC0) đã có trong thư mục tools.")

c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
with c1:
    up = st.file_uploader("Tệp dữ liệu", type=["csv", "xlsx", "xls"])
with c2:
    use_default = st.button("Dùng CC GENERAL", type="primary", width="stretch")

try:
    if up is not None and up.name != S.get("source_name"):
        df = dt.read_table(up.getvalue(), up.name)
        S.reset_from("data")
        st.session_state.update(raw_df=df, source_name=up.name, id_col=dt.guess_id_col(df))
    elif use_default:
        df = dt.load_default()
        S.reset_from("data")
        st.session_state.update(raw_df=df, source_name="CC GENERAL.csv", id_col=dt.guess_id_col(df))
except (ValueError, FileNotFoundError) as e:
    st.error(str(e))

with st.expander("Chạy nhanh ví dụ mẫu (CC GENERAL, cấu hình mục 2.3, k = 2)"):
    d1, d2 = st.columns(2)
    if d1.button("Mẫu con 2.000 dòng, PAM tự cài đặt", width="stretch"):
        with st.spinner("Đang chạy..."):
            S.run_demo("scratch")
        st.success("Xong. Xem kết quả ở trang 3 và 6.")
    if d2.button("Toàn bộ 8.949 dòng, gói kmedoids", width="stretch"):
        with st.spinner("Đang chạy..."):
            S.run_demo("full")
        st.success("Xong. Xem kết quả ở trang 3 và 6.")

if S.require("raw_df", hint="Chưa có dữ liệu. Tải tệp lên hoặc bấm Dùng CC GENERAL."):
    df = S.get("raw_df")
    cols = [None] + list(df.columns)
    id_col = st.selectbox("Cột định danh (chỉ để tra cứu, không đưa vào phân cụm)", cols,
                          index=cols.index(S.get("id_col")), format_func=lambda c: c or "(không có)")
    if id_col != S.get("id_col"):
        S.reset_from("prep")
        st.session_state.id_col = id_col
    summ = dt.summarize(df, id_col)
    m = st.columns(4)
    m[0].metric("Số dòng", f"{summ.n_rows:,}".replace(",", "."))
    m[1].metric("Số cột", summ.n_cols)
    m[2].metric("Bản ghi trùng", summ.n_duplicates)
    m[3].metric("Ô thiếu", int(summ.missing["n_missing"].sum()) if len(summ.missing) else 0)
    if summ.non_numeric:
        st.warning(f"Cột không phải số, sẽ không dùng làm đặc trưng: {summ.non_numeric}")
    t1, t2, t3 = st.tabs(["Dữ liệu", "Thống kê mô tả", "Giá trị thiếu"])
    t1.dataframe(df.head(500), height=360)
    t2.dataframe(summ.describe.round(3))
    if len(summ.missing):
        t3.dataframe(summ.missing)
    else:
        t3.success("Không có giá trị thiếu.")
