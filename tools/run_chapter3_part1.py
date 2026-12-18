"""Thực nghiệm nửa đầu Chương III (mục 3.1–3.4), theo assets/YEU_CAU_SO_LIEU_CHUONG3.md.

Cách chạy (từ thư mục tools, sau run_data_pipeline.py):
    python run_chapter3_part1.py

Bộ nhớ: giữ đồng thời tối đa ba ma trận khoảng cách 8.949 × 8.949 float64,
mỗi ma trận khoảng 611 MiB.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import kmedoids
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_samples,
                             silhouette_score)

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS / "src"))

import config as C  # noqa: E402
import figures_ch3 as F  # noqa: E402
from collect_env import main as collect_env  # noqa: E402
from pam import pam as pam_scratch  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("ch3")

K_RANGE = list(range(2, 11))
MAX_ITER = 100
SUBSAMPLE_N = 2000
SIL_TOL = 0.02
MIN_PCT = 5.0
DBSCAN_MIN_SAMPLES = 32
TOL_J = 1e-6

ENV = json.loads((C.DATA_DIR / "env.json").read_text(encoding="utf-8")) \
    if (C.DATA_DIR / "env.json").exists() else {}


# ---------------------------------------------------------------- tiện ích
def write_meta(name: str, params: dict[str, Any], extra: dict[str, Any] | None = None) -> None:
    """Ghi <name>.meta.json cạnh file kết quả."""
    meta = {
        "file": name,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": C.SEED,
        "params": params,
        "env": ENV,
        "script": "tools/run_chapter3_part1.py",
    }
    if extra:
        meta.update(extra)
    stem = name.rsplit(".", 1)[0]
    (C.DATA_DIR / f"{stem}.meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, default=float), encoding="utf-8")


def distance(X: np.ndarray, metric: str) -> tuple[np.ndarray, float]:
    """Ma trận khoảng cách đầy đủ và thời gian tính (giây)."""
    t = time.perf_counter()
    D = cdist(X, X, metric=metric)
    return D, time.perf_counter() - t


def run_lib_pam(D: np.ndarray, k: int) -> tuple[Any, float]:
    t = time.perf_counter()
    r = kmedoids.pam(D, k, max_iter=MAX_ITER, init="build")
    return r, time.perf_counter() - t


def size_stats(labels: np.ndarray) -> dict[str, Any]:
    """Kích thước cụm (bỏ nhãn nhiễu -1), phần trăm tính trên toàn bộ n điểm."""
    n = len(labels)
    vals, counts = np.unique(labels[labels >= 0], return_counts=True)
    order = np.argsort(vals)
    counts = counts[order]
    return {
        "sizes": counts.tolist(),
        "sizes_pct": [round(100 * c / n, 2) for c in counts],
        "min_size": int(counts.min()), "min_pct": round(100 * counts.min() / n, 2),
        "max_size": int(counts.max()), "max_pct": round(100 * counts.max() / n, 2),
    }


def join(xs: list[Any]) -> str:
    return ";".join(str(x) for x in xs)


def knee_index(curve: np.ndarray) -> int:
    """Điểm gãy: điểm xa nhất tới đoạn thẳng nối hai đầu đường cong đã chuẩn hóa."""
    x = np.linspace(0, 1, len(curve))
    y = (curve - curve.min()) / (curve.max() - curve.min())
    # Khoảng cách tới đường y = x (nối (0,0) và (1,1)).
    return int(np.argmax(x - y))


# ---------------------------------------------------------------- 3.1
def section_3_1(X: np.ndarray, rows: np.ndarray) -> pd.DataFrame:
    rng = np.random.default_rng(C.SEED)
    idx = np.sort(rng.choice(len(X), size=SUBSAMPLE_N, replace=False))
    pd.DataFrame({"row_idx": idx}).to_csv(C.DATA_DIR / "subsample_2000_idx.csv", index=False)
    write_meta("subsample_2000_idx.csv", {"n": SUBSAMPLE_N, "replace": False,
                                          "source": "processed/X_log_zscore.csv",
                                          "rng": "numpy.random.default_rng(42).choice"})
    D, tD = distance(X[idx], "cityblock")
    log.info("3.1: D mẫu con %s, %.2fs", D.shape, tD)

    rows_out, hist = [], []
    for k in K_RANGE:
        t = time.perf_counter()
        s = pam_scratch(D, k, max_iter=MAX_ITER)
        ts = time.perf_counter() - t
        lib, tl = run_lib_pam(D, k)
        ms = sorted(idx[s.medoids].tolist())
        ml = sorted(idx[np.asarray(lib.medoids)].tolist())
        same = ms == ml and abs(s.loss - lib.loss) <= TOL_J
        rows_out.append({
            "k": k, "same_medoids": same, "J_scratch": s.loss, "J_pam": float(lib.loss),
            "n_swap_scratch": s.n_swap, "n_swap_pam": int(lib.n_swap),
            "time_scratch_s": round(ts, 4), "time_pam_s": round(tl, 4),
            "medoids_scratch": join(ms), "medoids_pam": join(ml),
        })
        hist += [{"k": k, "iter": i, "J": j} for i, j in enumerate(s.history)]
        log.info("3.1 k=%d same=%s J=%.4f/%.4f t=%.2fs/%.2fs", k, same, s.loss,
                 lib.loss, ts, tl)
    tab = pd.DataFrame(rows_out)
    tab.to_csv(C.DATA_DIR / "bang_3_1.csv", index=False)
    pd.DataFrame(hist).to_csv(C.DATA_DIR / "swap_history.csv", index=False)
    params = {"metric": "manhattan", "k": K_RANGE, "max_iter": MAX_ITER,
              "init": "BUILD", "n": SUBSAMPLE_N, "match_rule": f"cùng tập medoid và |ΔJ| <= {TOL_J}",
              "medoids_are": "chỉ số dòng trong processed/X_log_zscore.csv"}
    write_meta("bang_3_1.csv", params, {"time_D_subsample_s": tD,
                                        "all_match": bool(tab["same_medoids"].all())})
    write_meta("swap_history.csv", params)
    return pd.DataFrame(hist)


# ---------------------------------------------------------------- 3.2
def section_3_2(X: np.ndarray, cust: np.ndarray, D: np.ndarray, tD: float
                ) -> tuple[int, dict[int, Any]]:
    rows_out, results = [], {}
    labels_df = pd.DataFrame({"CUST_ID": cust})
    med_rows = []
    for k in K_RANGE:
        r, t = run_lib_pam(D, k)
        lab = np.asarray(r.labels)
        sil = float(silhouette_score(D, lab, metric="precomputed"))
        st = size_stats(lab)
        results[k] = r
        rows_out.append({"k": k, "J": float(r.loss), "silhouette": round(sil, 6),
                         "sizes": join(st["sizes"]), "min_size": st["min_size"],
                         "min_pct": st["min_pct"], "max_size": st["max_size"],
                         "max_pct": st["max_pct"], "n_iter": int(r.n_iter),
                         "n_swap": int(r.n_swap), "time_s": round(t, 3)})
        labels_df[f"k{k}"] = lab
        for c, m in enumerate(np.asarray(r.medoids)):
            med_rows.append({"k": k, "cluster": c, "row_idx": int(m), "CUST_ID": cust[m]})
        log.info("3.2 k=%d J=%.2f sil=%.4f min=%.2f%% t=%.1fs", k, r.loss, sil,
                 st["min_pct"], t)
    tab = pd.DataFrame(rows_out)
    best = tab["silhouette"].max()
    ok = tab[(tab["silhouette"] >= best - SIL_TOL) & (tab["min_pct"] >= MIN_PCT)]
    cand = ok.sort_values("silhouette", ascending=False).head(3)
    chosen = int(cand.iloc[0]["k"]) if len(cand) else int(tab.loc[tab["silhouette"].idxmax(), "k"])
    tab["candidate"] = tab["k"].isin(cand["k"])
    tab["chosen"] = tab["k"] == chosen
    tab.to_csv(C.DATA_DIR / "bang_3_2.csv", index=False)
    labels_df.to_csv(C.DATA_DIR / "labels_k.csv", index=False)
    pd.DataFrame(med_rows).to_csv(C.DATA_DIR / "medoids_k.csv", index=False)
    params = {"algorithm": "kmedoids.pam", "metric": "manhattan",
              "data": "processed/X_log_zscore.csv", "n": int(len(X)), "k": K_RANGE,
              "max_iter": MAX_ITER, "init": "build",
              "silhouette": "sklearn silhouette_score(D, labels, metric='precomputed')",
              "rule": f"Silhouette >= max - {SIL_TOL} và cụm nhỏ nhất >= {MIN_PCT}%; "
                      "nhiều hơn 3 k thỏa thì lấy 3 k Silhouette cao nhất; k chọn = "
                      "k thỏa có Silhouette cao nhất (Kyle xác nhận 17/12/2026)"}
    extra = {"candidates": cand["k"].tolist(), "chosen_k": chosen,
             "no_candidate": bool(len(cand) == 0), "time_D_s": tD}
    for name in ("bang_3_2.csv", "labels_k.csv", "medoids_k.csv"):
        write_meta(name, params, extra)

    F.k_curves(tab, chosen, C.FIGURE_DIR / "hinh_3_2.png")
    samples = {}
    for k in cand["k"].tolist():
        lab = np.asarray(results[k].labels)
        samples[int(k)] = (lab, silhouette_samples(D, lab, metric="precomputed"))
    if samples:
        F.silhouette_bars(samples, C.FIGURE_DIR / "hinh_3_3.png")
    return chosen, results


# ---------------------------------------------------------------- 3.3
def section_3_3(Xz: np.ndarray, Xmm: np.ndarray, Xnolog: np.ndarray, cust: np.ndarray,
                D_man: np.ndarray, man_res: Any, k: int, flags: pd.Series
                ) -> tuple[Any, np.ndarray, float, float]:
    man_lab = np.asarray(man_res.labels)
    man_med = set(cust[np.asarray(man_res.medoids)])
    rows_out = []

    def add(config: str, D: np.ndarray, res: Any) -> None:
        lab = np.asarray(res.labels)
        meds = cust[np.asarray(res.medoids)]
        st = size_stats(lab)
        rows_out.append({
            "config": config,
            "silhouette_own_metric": round(float(silhouette_score(D, lab, metric="precomputed")), 6),
            "n_medoids_shared_with_manhattan": len(man_med & set(meds)),
            "ari_vs_manhattan": round(float(adjusted_rand_score(man_lab, lab)), 6),
            "min_pct": st["min_pct"], "max_pct": st["max_pct"],
            "medoids_CUST_ID": join(meds.tolist()),
        })

    add("manhattan_log_zscore", D_man, man_res)
    D_eu, t_eu = distance(Xz, "euclidean")
    eu_res, t_eu_pam = run_lib_pam(D_eu, k)
    add("euclid_log_zscore", D_eu, eu_res)
    D_g, _ = distance(Xmm, "cityblock")
    D_g /= Xmm.shape[1]
    g_res, _ = run_lib_pam(D_g, k)
    add("gower_log_minmax", D_g, g_res)
    del D_g
    pd.DataFrame(rows_out).to_csv(C.DATA_DIR / "bang_3_3.csv", index=False)
    write_meta("bang_3_3.csv", {
        "k": k, "algorithm": "kmedoids.pam", "max_iter": MAX_ITER, "init": "build",
        "configs": {"manhattan_log_zscore": "Manhattan trên X_log_zscore",
                    "euclid_log_zscore": "Euclid trên X_log_zscore",
                    "gower_log_minmax": f"Manhattan trên X_log_minmax chia {Xmm.shape[1]}"},
        "silhouette": "tính trên chính ma trận D của từng cấu hình"})
    log.info("3.3 xong bảng độ đo")

    # Log và không log
    D_nl, _ = distance(Xnolog, "cityblock")
    nl_res, _ = run_lib_pam(D_nl, k)
    rows4 = []
    for version, D, res in (("log", D_man, man_res), ("nolog", D_nl, nl_res)):
        lab = np.asarray(res.labels)
        st = size_stats(lab)
        meds = np.asarray(res.medoids)
        rows4.append({"version": version,
                      "silhouette": round(float(silhouette_score(D, lab, metric="precomputed")), 6),
                      "sizes_pct": join(st["sizes_pct"]), "min_size": st["min_size"],
                      "n_medoids_flagged_iqr": int(flags.iloc[meds].sum()),
                      "medoids_CUST_ID": join(cust[meds].tolist())})
    ari = float(adjusted_rand_score(man_lab, np.asarray(nl_res.labels)))
    t4 = pd.DataFrame(rows4)
    t4["ari_log_vs_nolog"] = round(ari, 6)
    t4.to_csv(C.DATA_DIR / "bang_3_4.csv", index=False)
    write_meta("bang_3_4.csv", {
        "k": k, "metric": "manhattan", "data": ["X_log_zscore", "X_nolog_zscore"],
        "iqr_flag": "outlier_flags.csv cột ANY_OUTLIER (cờ ở ít nhất một trong 17 biến, k = 1,5)",
        "silhouette": "trên D Manhattan của từng phiên bản"}, {"ari_log_vs_nolog": ari})
    del D_nl
    log.info("3.3 xong log/nolog, ARI = %.4f", ari)
    return eu_res, D_eu, t_eu, t_eu_pam


# ---------------------------------------------------------------- 3.4
def section_3_4(X: np.ndarray, D_man: np.ndarray, man_res: Any, man_time: float,
                D_eu: np.ndarray, eu_res: Any, eu_time: float, k: int,
                t_D_man: float, t_D_eu: float) -> None:
    rows_out, panels = [], {}

    def add(alg: str, metric: str, lab: np.ndarray, D: np.ndarray, t: float,
            extra: dict[str, Any] | None = None) -> None:
        keep = lab >= 0
        n_cl = len(np.unique(lab[keep]))
        row = {"algorithm": alg, "metric": metric, "n_clusters": n_cl}
        if n_cl >= 2:
            Dk = D[np.ix_(keep, keep)] if not keep.all() else D
            row["silhouette"] = round(float(silhouette_score(Dk, lab[keep], metric="precomputed")), 6)
            row["davies_bouldin"] = round(float(davies_bouldin_score(X[keep], lab[keep])), 6)
            row["calinski_harabasz"] = round(float(calinski_harabasz_score(X[keep], lab[keep])), 3)
        else:
            row["silhouette"] = row["davies_bouldin"] = row["calinski_harabasz"] = np.nan
        st = size_stats(lab) if n_cl else {"min_pct": np.nan, "max_pct": np.nan}
        row.update({"time_s": round(t, 3), "min_pct": st["min_pct"], "max_pct": st["max_pct"]})
        row.update(extra or {})
        rows_out.append(row)
        log.info("3.4 %s/%s: %s", alg, metric, row)

    add("kmedoids.pam", "euclid", np.asarray(eu_res.labels), D_eu, eu_time)
    t = time.perf_counter()
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=C.SEED).fit(X)
    add("KMeans", "euclid", km.labels_, D_eu, time.perf_counter() - t)
    t = time.perf_counter()
    ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(X)
    add("Agglomerative ward", "euclid", ward.labels_, D_eu, time.perf_counter() - t)
    ari_eu_km = float(adjusted_rand_score(np.asarray(eu_res.labels), km.labels_))

    man_lab = np.asarray(man_res.labels)
    add("kmedoids.pam", "manhattan", man_lab, D_man, man_time)
    t = time.perf_counter()
    avg = AgglomerativeClustering(n_clusters=k, linkage="average", metric="precomputed").fit(D_man)
    add("Agglomerative average", "manhattan", avg.labels_, D_man, time.perf_counter() - t)

    # DBSCAN: khoảng cách tới láng giềng thứ min_samples (tính cả chính điểm đó,
    # như quy ước đếm của DBSCAN trong scikit-learn).
    kd = np.partition(D_man, DBSCAN_MIN_SAMPLES - 1, axis=1)[:, DBSCAN_MIN_SAMPLES - 1]
    curve = np.sort(kd)
    knee = knee_index(curve)
    eps = float(curve[knee])
    t = time.perf_counter()
    db = DBSCAN(eps=eps, min_samples=DBSCAN_MIN_SAMPLES, metric="precomputed").fit(D_man)
    tdb = time.perf_counter() - t
    noise_pct = round(100 * float((db.labels_ < 0).mean()), 2)
    add("DBSCAN", "manhattan", db.labels_, D_man, tdb, {"eps": round(eps, 6), "noise_pct": noise_pct})
    F.kdist(curve, knee, eps, DBSCAN_MIN_SAMPLES, C.FIGURE_DIR / "dbscan_kdist.png")

    tab = pd.DataFrame(rows_out)
    tab.to_csv(C.DATA_DIR / "bang_3_5.csv", index=False)
    write_meta("bang_3_5.csv", {
        "k": k, "data": "processed/X_log_zscore.csv",
        "kmeans": "k-means++, n_init=10, random_state=42",
        "agglomerative": "ward (Euclid trên X); average (metric precomputed trên D Manhattan)",
        "dbscan": {"metric": "precomputed trên D Manhattan", "min_samples": DBSCAN_MIN_SAMPLES,
                   "eps_rule": "điểm gãy đồ thị khoảng cách tới láng giềng thứ 32 (tính cả "
                               "chính điểm), điểm xa nhất tới đường nối hai đầu đường cong chuẩn hóa",
                   "metrics_on": "chỉ điểm không nhiễu",
                   "assumption": "DBSCAN dùng Manhattan: Kyle xác nhận 17/12/2026"},
        "silhouette": "trên D theo độ đo của từng dòng",
        "davies_bouldin_calinski_harabasz": "trên X_log_zscore, Euclid",
        "time_s": "không gồm thời gian tính D"},
        {"time_D_s": t_D_man, "time_D_euclid_s": t_D_eu,
         "ari_pam_euclid_vs_kmeans": ari_eu_km, "dbscan_eps": eps,
         "dbscan_noise_pct": noise_pct})

    pca = PCA(n_components=2, random_state=C.SEED)
    Z = pca.fit_transform(X)
    var = tuple(float(v) * 100 for v in pca.explained_variance_ratio_)
    panels = [("PAM, Manhattan", man_lab), (f"K-Means, Euclid", km.labels_),
              ("Agglomerative average, Manhattan", avg.labels_),
              (f"DBSCAN, Manhattan (nhiễu {str(noise_pct).replace('.', ',')}%)", db.labels_)]
    F.pca_panels(Z, var, panels, C.FIGURE_DIR / "hinh_3_4.png")
    write_meta("hinh_3_4.png", {"pca": "sklearn PCA 2 thành phần trên X_log_zscore, chỉ để vẽ"},
               {"explained_variance_pct": var})


# ---------------------------------------------------------------- main
def main() -> None:
    global ENV
    np.random.seed(C.SEED)
    collect_env()
    ENV = json.loads((C.DATA_DIR / "env.json").read_text(encoding="utf-8"))
    for d in (C.DATA_DIR, C.FIGURE_DIR):
        d.mkdir(parents=True, exist_ok=True)

    P = C.PROCESSED_DIR
    Xz = pd.read_csv(P / "X_log_zscore.csv", index_col="row")
    Xmm = pd.read_csv(P / "X_log_minmax.csv", index_col="row")
    Xnl = pd.read_csv(P / "X_nolog_zscore.csv", index_col="row")
    cust = pd.read_csv(P / "cust_id_lookup.csv", index_col="row")["CUST_ID"].to_numpy()
    flags = pd.read_csv(P / "outlier_flags.csv", index_col="row")["ANY_OUTLIER"].astype(bool)
    X = Xz.to_numpy()
    log.info("Đọc X_log_zscore %s", X.shape)

    hist = section_3_1(X, np.arange(len(X)))

    D_man, t_D = distance(X, "cityblock")
    log.info("D Manhattan %s, %.2fs, %.0f MiB", D_man.shape, t_D, D_man.nbytes / 2 ** 20)
    chosen, results = section_3_2(X, cust, D_man, t_D)
    log.info("k được chọn: %d", chosen)
    F.swap_history(hist, chosen, C.FIGURE_DIR / "hinh_3_1.png")
    write_meta("hinh_3_1.png", {"k": chosen, "source": "swap_history.csv (mẫu con 2.000 dòng)"})

    man_res = results[chosen]
    _, man_time = run_lib_pam(D_man, chosen)  # đo lại thời gian riêng cho bảng 3.5
    eu_res, D_eu, t_D_eu, eu_time = section_3_3(
        X, Xmm.to_numpy(), Xnl.to_numpy(), cust, D_man, man_res, chosen, flags)
    section_3_4(X, D_man, man_res, man_time, D_eu, eu_res, eu_time, chosen, t_D, t_D_eu)
    log.info("Hoàn tất.")


if __name__ == "__main__":
    main()
