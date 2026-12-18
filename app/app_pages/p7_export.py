"""Trang 7: xuất nhãn cụm, bảng đánh giá, biểu đồ và siêu dữ liệu tái lập."""
import json

import pandas as pd
import streamlit as st

import ui_state as S
from core import analytics as an
from core import evaluation as ev
from core import export as ex
from core import figures as fg

st.title("Xuất kết quả")

if S.require("result", hint="Hãy chạy PAM ở trang 3 trước."):
    res, r, cfg, D = S.get("prep"), S.get("result"), S.get("prep_cfg"), S.get("D")
    labels = pd.DataFrame({"ID": res.ids, "cluster": r.labels,
                           "cluster_name": [an.cluster_name(int(c), r.k) for c in r.labels]})
    metrics = pd.DataFrame([{"k": r.k, "impl": r.impl, "J": r.loss, "seconds": r.seconds,
                             **ev.internal_metrics(D, res.X.to_numpy(), r.labels)}])
    meta = ex.run_metadata({"source": S.get("source_name"), "prep": cfg.as_dict(),
                            "impl": r.impl, "k": r.k, "medoid_ids": res.ids.iloc[r.medoids].tolist()})
    sheets = {"nhan_cum": labels, "danh_gia": metrics,
              "ho_so_cum": an.profile(res.raw, r.labels).reset_index(names="cluster"),
              "medoid": an.medoid_records(res.raw, res.ids, r.medoids)}
    for key, name in (("k_table", "so_sanh_k"), ("alg_table", "so_sanh_thuat_toan")):
        if S.get(key) is not None:
            sheets[name] = S.get(key)

    st.subheader("Bảng")
    c = st.columns(3)
    c[0].download_button("Nhãn cụm (CSV)", ex.csv_bytes(labels), "nhan_cum.csv", mime="text/csv", width="stretch")
    c[1].download_button("Bảng đánh giá (CSV)", ex.csv_bytes(pd.concat([metrics] + (
        [S.get("k_table")] if S.get("k_table") is not None else []), ignore_index=True)),
        "danh_gia.csv", mime="text/csv", width="stretch")
    c[2].download_button("Toàn bộ kết quả (Excel)", ex.excel_bytes(sheets, meta), "ket_qua_pam.xlsx",
                         width="stretch")

    st.subheader("Biểu đồ (PNG, 200 dpi)")
    figs = {"silhouette.png": fg.silhouette_plot(D, r.labels), "kich_thuoc_cum.png": fg.size_bars(r.labels),
            "ho_so_cum.png": fg.profile_chart(an.relative_profile(res.raw, r.labels)),
            "pca.png": fg.pca_scatter(res.X.to_numpy(), r.labels, r.medoids)[0]}
    if r.history:
        figs["lich_su_J.png"] = fg.swap_history(r.history)
    if S.get("k_table") is not None:
        figs["khuyu_tay.png"] = fg.elbow(S.get("k_table"), r.k)
    cols = st.columns(3)
    for i, (name, fig) in enumerate(figs.items()):
        cols[i % 3].download_button(name, ex.png_bytes(fig), name, mime="image/png", width="stretch")

    st.subheader("Siêu dữ liệu tái lập")
    st.json(meta, expanded=False)
    st.download_button("run_metadata.json", json.dumps(meta, ensure_ascii=False, indent=2, default=str),
                       "run_metadata.json", mime="application/json")
