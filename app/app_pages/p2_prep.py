"""Trang 2: cấu hình tiền xử lý và độ đo khoảng cách."""
import streamlit as st

import ui_state as S
from core import data as dt
from core import prep as pp

st.title("Tiền xử lý dữ liệu")

if S.require("raw_df", hint="Hãy nhập dữ liệu ở trang 1 trước."):
    df = S.get("raw_df")
    id_col = S.get("id_col")
    num = dt.numeric_columns(df, id_col)
    base = S.get("prep_cfg") or pp.default_config(df)

    with st.form("prep_form"):
        feats = st.multiselect("Biến dùng để phân cụm", num, default=[c for c in base.features if c in num])
        c1, c2 = st.columns(2)
        miss_keys = list(pp.MISSING_RULES)
        missing = c1.selectbox("Xử lý giá trị thiếu", miss_keys, index=miss_keys.index(base.missing),
                               format_func=pp.MISSING_RULES.get)
        metric_keys = list(pp.METRICS)
        metric = c2.selectbox("Độ đo khoảng cách", metric_keys, index=metric_keys.index(base.metric),
                              format_func=pp.METRICS.get)
        log_cols = st.multiselect("Biến áp dụng log(1 + x)", num, default=[c for c in base.log_cols if c in num])
        c3, c4 = st.columns(2)
        sc_keys = list(pp.SCALERS)
        scaling = c3.selectbox("Chuẩn hóa (Gower luôn dùng Min-Max)", sc_keys,
                               index=sc_keys.index(base.scaling), format_func=pp.SCALERS.get)
        sample = c4.number_input("Lấy mẫu con n dòng (0 = toàn bộ)", min_value=0, step=500,
                                 value=base.sample_n or 0)
        seed = c4.number_input("Seed", value=base.seed, step=1)
        submitted = st.form_submit_button("Áp dụng tiền xử lý", type="primary")

    if submitted:
        cfg = pp.PrepConfig(features=feats, missing=missing, log_cols=log_cols, scaling=scaling,
                            metric=metric, sample_n=int(sample) or None, seed=int(seed))
        try:
            res = pp.preprocess(df, id_col, cfg)
            S.reset_from("prep")
            st.session_state.update(prep=res, prep_cfg=cfg)
        except ValueError as e:
            st.error(str(e))

    res = S.get("prep")
    if res is not None:
        n, p = res.X.shape
        mib = pp.memory_mib(n)
        st.success(f"Ma trận đặc trưng: {n:,} dòng × {p} biến.".replace(",", "."))
        mib_txt = f"{mib:,.0f}".replace(",", ".")
        st.write(f"Ma trận khoảng cách đầy đủ sẽ chiếm khoảng **{mib_txt} MiB** "
                 f"(n² × 8 byte, bộ nhớ O(n²)).")
        if mib > pp.MEMORY_WARN_MIB:
            st.warning("Ma trận D lớn. Nếu máy thiếu RAM, hãy lấy mẫu con (ví dụ 2.000 dòng như mục 3.1).")
        st.json(res.log["missing"], expanded=False)
        st.dataframe(res.X.head(200).round(4), height=300)
