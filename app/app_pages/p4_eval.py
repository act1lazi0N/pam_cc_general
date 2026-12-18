"""Trang 4: chỉ số đánh giá, so sánh k và so sánh thuật toán."""
import numpy as np
import streamlit as st

import ui_state as S
from core import clustering as cl
from core import evaluation as ev
from core.fmt import vn

st.title("Đánh giá mô hình")

if S.require("result", hint="Hãy chạy PAM ở trang 3 trước."):
    res, r, D = S.get("prep"), S.get("result"), S.get("D")
    X = res.X.to_numpy()
    met = ev.internal_metrics(D, X, r.labels)
    c = st.columns(4)
    c[0].metric("Silhouette (trên D)", vn(met['silhouette'], 3))
    c[1].metric("Davies-Bouldin", vn(met['davies_bouldin'], 3))
    c[2].metric("Calinski-Harabasz", vn(met['calinski_harabasz'], 1))
    c[3].metric("J", vn(r.loss, 1))
    st.caption(ev.FEATURE_SPACE_NOTE)
    st.dataframe(ev.cluster_sizes(r.labels), hide_index=True)

    st.subheader("So sánh các giá trị k")
    c1, c2 = st.columns([1, 2])
    lo, hi = c1.slider("Khoảng k", 2, 10, (2, 10))
    impls = ["kmedoids.pam", "kmedoids.fasterpam"]
    k_impl = c2.selectbox("Bản dùng để so sánh k", impls, index=0 if len(X) <= 3000 else 1,
                          format_func=cl.IMPLEMENTATIONS.get)
    if len(X) > 3000 and k_impl == "kmedoids.pam":
        st.warning("PAM gốc trên toàn bộ dữ liệu với k đến 10 có thể mất nhiều phút.")
    if st.button("Chạy so sánh k"):
        with st.spinner("Đang chạy PAM cho từng k..."):
            st.session_state.k_table = ev.compare_k(D, X, list(range(lo, hi + 1)), impl=k_impl,
                                                    seed=S.get("prep_cfg").seed)
            st.session_state.k_table_impl = k_impl
    if S.get("k_table") is not None:
        st.dataframe(S.get("k_table").round(4), hide_index=True)
        st.caption(f"Chạy bằng: {cl.IMPLEMENTATIONS[S.get('k_table_impl', 'kmedoids.pam')]}.")

    st.subheader("So sánh thuật toán")
    agg = st.checkbox("Gồm phân cụm phân cấp Ward (chậm và tốn bộ nhớ với n lớn)", value=len(X) <= 5000)
    if st.button("Chạy so sánh với K-Means và phân cấp"):
        with st.spinner("Đang chạy các thuật toán đối chứng..."):
            st.session_state.alg_table = ev.compare_algorithms(
                D, X, r.k, r.labels, r.seconds, seed=S.get("prep_cfg").seed, include_agglomerative=agg)
    if S.get("alg_table") is not None:
        st.dataframe(S.get("alg_table").round(4).replace({np.nan: None}), hide_index=True)
        st.caption("ARI so với PAM: 1 là trùng hoàn toàn, gần 0 là ngẫu nhiên. "
                   "Đỉnh bộ nhớ đo bằng tracemalloc, chỉ tính bộ nhớ Python và NumPy cấp phát.")
