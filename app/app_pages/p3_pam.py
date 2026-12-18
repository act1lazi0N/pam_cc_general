"""Trang 3: cấu hình và chạy PAM, theo dõi BUILD và SWAP."""
import pandas as pd
import streamlit as st

import ui_state as S
from core import analytics as an
from core import clustering as cl
from core import figures as fg
from core import prep as pp
from core.fmt import vn

st.title("Cấu hình và chạy PAM")

if S.require("prep", hint="Hãy chạy tiền xử lý ở trang 2 trước."):
    res, cfg = S.get("prep"), S.get("prep_cfg")
    n = len(res.X)
    impl_keys = list(cl.IMPLEMENTATIONS)
    c1, c2, c3 = st.columns([1, 2, 1], vertical_alignment="bottom")
    k = c1.number_input("Số cụm k", min_value=2, max_value=min(20, n - 1), value=2, step=1)
    default_impl = "scratch" if n <= cl.SCRATCH_MAX_N else "kmedoids.pam"
    impl = c2.selectbox("Phiên bản cài đặt", impl_keys, index=impl_keys.index(default_impl),
                        format_func=cl.IMPLEMENTATIONS.get)
    run = c3.button("Chạy PAM", type="primary", width="stretch")
    st.caption(f"Dữ liệu: {n:,} dòng × {res.X.shape[1]} biến · độ đo {pp.METRICS[cfg.metric]} · "
               f"ma trận D khoảng {pp.memory_mib(n):,.0f} MiB".replace(",", "."))

    if run:
        try:
            if S.get("D") is None:
                with st.spinner("Đang tính ma trận khoảng cách..."):
                    st.session_state.D = pp.distance_matrix(res.X, cfg.metric)
            with st.spinner("Đang chạy PAM..."):
                st.session_state.result = cl.run_pam(st.session_state.D, int(k), impl, seed=cfg.seed)
            S.reset_from("eval")
        except (ValueError, MemoryError) as e:
            st.error(str(e))

    r = S.get("result")
    if r is not None:
        m = st.columns(4)
        m[0].metric("Hàm mục tiêu J", vn(r.loss, 1))
        m[1].metric("Số lần hoán đổi", r.n_swap if r.n_swap is not None else "-")
        m[2].metric("Thời gian chạy", f"{vn(r.seconds)} s")
        m[3].metric("k", r.k)
        st.caption(cl.IMPLEMENTATIONS[r.impl])

        left, right = st.columns([3, 2])
        with left:
            st.subheader("Medoid")
            rec = an.medoid_records(res.raw, res.ids, r.medoids)
            sizes = pd.Series(r.labels).value_counts().sort_index()
            rec.insert(2, "n", sizes.to_numpy())
            st.dataframe(rec.round(2), hide_index=True)
        with right:
            st.subheader("Quá trình BUILD và SWAP")
            if r.history:
                build_ids = ", ".join(res.ids.iloc[r.build_medoids])
                st.write(f"Sau BUILD: {{{build_ids}}}, J = {vn(r.history[0])}")
                st.pyplot(fg.swap_history(r.history))
                hist = pd.DataFrame({"bước": ["BUILD"] + [f"SWAP {i}" for i in range(1, len(r.history))],
                                     "J": r.history})
                st.dataframe(hist, hide_index=True)
                st.write("Dừng vì không còn cặp hoán đổi làm J giảm." if r.converged
                         else "Dừng vì đạt số vòng tối đa.")
            else:
                st.info("Bản thư viện không trả về các bước trung gian; "
                        "chọn bản tự cài đặt (n ≤ 3.000) để xem lịch sử J.")
