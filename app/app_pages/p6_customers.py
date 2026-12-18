"""Trang 6: phân tích khách hàng theo cụm."""
import streamlit as st

import ui_state as S
from core import analytics as an
from core import export as ex
from core import figures as fg

st.title("Phân tích khách hàng theo cụm")

if S.require("result", hint="Hãy chạy PAM ở trang 3 trước."):
    res, r = S.get("prep"), S.get("result")
    st.caption("Giá trị gốc sau xử lý thiếu, trước log và chuẩn hóa. "
               "Nhãn cụm mô tả hành vi dùng thẻ, không phải đánh giá rủi ro tín dụng.")

    stat = st.radio("Thống kê", ["median", "mean"], horizontal=True,
                    format_func={"median": "Trung vị", "mean": "Trung bình"}.get)
    prof = an.profile(res.raw, r.labels, stat)
    st.subheader("Hồ sơ cụm")
    st.dataframe(prof.round(2))

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Khách hàng đại diện (medoid)")
        st.dataframe(an.medoid_records(res.raw, res.ids, r.medoids).round(2), hide_index=True)
    with right:
        st.subheader("Khác biệt so với mức chung")
        st.pyplot(fg.profile_chart(an.relative_profile(res.raw, r.labels)))

    st.subheader("Tra cứu chủ thẻ theo cụm")
    c1, c2 = st.columns([1, 2])
    options = [None] + list(range(r.k))
    pick = c1.selectbox("Cụm", options,
                        format_func=lambda c: "Tất cả" if c is None else an.cluster_name(c, r.k))
    query = c2.text_input("Mã chủ thẻ chứa")
    view = an.customers(res.raw, res.ids, r.labels, pick, query)
    st.write(f"{len(view):,} chủ thẻ".replace(",", "."))
    st.dataframe(view.round(2), hide_index=True, height=320)
    d1, d2 = st.columns(2)
    d1.download_button("Tải danh sách (CSV)", ex.csv_bytes(view), "chu_the_theo_cum.csv",
                       mime="text/csv", width="stretch")
    meta = ex.run_metadata({"prep": S.get("prep_cfg").as_dict(), "impl": r.impl, "k": r.k})
    d2.download_button("Tải hồ sơ và danh sách (Excel)",
                       ex.excel_bytes({"ho_so_cum": prof.reset_index(names="cluster"),
                                       "chu_the": view}, meta),
                       "phan_tich_khach_hang.xlsx", width="stretch")
