"""Trang 5: trực quan hóa dữ liệu và kết quả phân cụm."""
import streamlit as st

import ui_state as S
from core import analytics as an
from core import figures as fg

st.title("Trực quan hóa")

if S.require("prep", hint="Hãy chạy tiền xử lý ở trang 2 trước."):
    res, r = S.get("prep"), S.get("result")
    tabs = st.tabs(["Histogram", "Tương quan", "Khuỷu tay", "Silhouette", "Kích thước cụm",
                    "Hồ sơ cụm", "PCA hai chiều"])
    with tabs[0]:
        cols = st.multiselect("Biến", list(res.raw.columns), default=list(res.raw.columns)[:8])
        if cols:
            st.pyplot(fg.histograms(res.raw, cols))
    with tabs[1]:
        st.pyplot(fg.corr_heatmap(res.raw))
    with tabs[2]:
        if S.get("k_table") is not None:
            st.pyplot(fg.elbow(S.get("k_table"), r.k if r else None))
        else:
            st.info("Chạy so sánh k ở trang 4 để có đồ thị khuỷu tay.")
    if r is None:
        for t in tabs[3:]:
            t.info("Hãy chạy PAM ở trang 3 trước.")
    else:
        tabs[3].pyplot(fg.silhouette_plot(S.get("D"), r.labels))
        tabs[4].pyplot(fg.size_bars(r.labels))
        tabs[5].pyplot(fg.profile_chart(an.relative_profile(res.raw, r.labels)))
        with tabs[6]:
            fig, var = fg.pca_scatter(res.X.to_numpy(), r.labels, r.medoids)
            st.pyplot(fig)
            st.caption(f"Hai thành phần chính giữ {var[0] + var[1]:.1f}% phương sai. "
                       "Hình chỉ dùng để quan sát: phân cụm chạy trên toàn bộ "
                       f"{res.X.shape[1]} đặc trưng, không chạy trên hai thành phần này.")
