"""Thực nghiệm nửa sau Chương III: TN4 (3.5.1), TN5 (3.5.2), TN6 (3.6), phân khúc (3.7).

Theo assets/YEU_CAU_SO_LIEU_CHUONG3.md mục 5–8. Cần chạy run_chapter3_part1.py
trước để có k* (bang_3_2.meta.json) và labels_k.csv.

Cách chạy (từ thư mục tools):
    python run_chapter3_part2.py [tn4] [tn5] [tn6] [profile]   # bỏ trống = chạy hết
"""
from __future__ import annotations

import itertools
import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import kmedoids
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS / "src"))

import config as C  # noqa: E402
import figures_ch3 as F  # noqa: E402
import preprocessing as P  # noqa: E402
from eda import iqr_bounds  # noqa: E402
from loading import load_raw  # noqa: E402
from run_chapter3_part1 import ENV, write_meta  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("ch3b")

MAX_ITER = 100
TN4_RATES = [0.01, 0.02, 0.05]
TN4_SEEDS = [42, 43, 44, 45, 46]
TN4_FACTOR = 10
TN4_MONEY = ["BALANCE", "ONEOFF_PURCHASES", "INSTALLMENTS_PURCHASES", "CASH_ADVANCE",
             "CREDIT_LIMIT", "PAYMENTS", "MINIMUM_PAYMENTS"]
TN5_SEEDS = list(range(42, 52))
TN5_FRAC = 0.8
TN6_N = [500, 1000, 2000, 4000, 8949]
TN6_K = [2, 4, 6, 8, 10]
TN6_P = [4, 8, 12, 16]
TN6_IMPLS = ["scratch", "pam", "fasterpam", "kmeans"]
TN6_REPEAT = 3
TN6_TIMEOUT_S = 30 * 60
PROFILE_COLS = ["BALANCE", "ONEOFF_PURCHASES", "INSTALLMENTS_PURCHASES", "CASH_ADVANCE",
                "PURCHASES_FREQUENCY", "CASH_ADVANCE_FREQUENCY", "CREDIT_LIMIT",
                "PAYMENTS", "PRC_FULL_PAYMENT", "TENURE"]
BOX_COLS = ["BALANCE", "ONEOFF_PURCHASES", "INSTALLMENTS_PURCHASES", "CASH_ADVANCE",
            "CREDIT_LIMIT", "PAYMENTS"]
ALG_NAMES = {"pam_manhattan": "PAM Manhattan", "pam_euclid": "PAM Euclid",
             "kmeans": "K-Means"}


def chosen_k() -> int:
    meta = json.loads((C.DATA_DIR / "bang_3_2.meta.json").read_text(encoding="utf-8"))
    return int(meta["chosen_k"])


def imputed_raw() -> pd.DataFrame:
    """Dữ liệu sau xử lý thiếu (8.949 dòng), trước log và chuẩn hóa."""
    return P.handle_missing(load_raw(C.RAW_CSV), P.PreprocessConfig()).data.reset_index(drop=True)


def cluster(X: np.ndarray, k: int, alg: str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Trả về nhãn, tọa độ tâm (Z-score) và chỉ số medoid (None với K-Means)."""
    if alg == "kmeans":
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=C.SEED).fit(X)
        return km.labels_, km.cluster_centers_, None
    D = cdist(X, X, metric="cityblock" if alg == "pam_manhattan" else "euclidean")
    r = kmedoids.pam(D, k, max_iter=MAX_ITER, init="build")
    del D
    med = np.asarray(r.medoids)
    return np.asarray(r.labels), X[med], med


# ---------------------------------------------------------------- TN4
def tn4(k: int, raw: pd.DataFrame) -> None:
    feats = pd.read_csv(C.PROCESSED_DIR / "X_nolog_zscore.csv", index_col="row").columns.tolist()
    report = json.loads((C.DATA_DIR / "preprocess_report.json").read_text(encoding="utf-8"))
    sp = report["scaling_params"]["nolog_zscore"]
    mean = np.array([sp[c]["mean"] for c in feats])
    std = np.array([sp[c]["std"] for c in feats])
    base = raw[feats].to_numpy()
    X0 = (base - mean) / std
    n0 = len(X0)
    bounds = {c: iqr_bounds(raw[c], 1.5) for c in feats}

    ref = {alg: cluster(X0, k, alg) for alg in ALG_NAMES}
    log.info("TN4: mốc r = 0 xong")
    rows, beyond = [], {}
    for rate, seed in itertools.product(TN4_RATES, TN4_SEEDS):
        m = round(rate * n0)
        rng = np.random.default_rng(seed)
        pick = rng.choice(n0, size=m, replace=False)
        syn = raw.loc[pick, feats].copy()
        syn[TN4_MONEY] = syn[TN4_MONEY] * TN4_FACTOR
        out = np.zeros(m, dtype=bool)
        for c in feats:
            lo, hi = bounds[c]
            out |= ((syn[c] < lo) | (syn[c] > hi)).to_numpy()
        beyond.setdefault(rate, []).append(float(out.mean()))
        X1 = np.vstack([X0, (syn.to_numpy() - mean) / std])
        for alg in ALG_NAMES:
            lab0, cen0, _ = ref[alg]
            lab1, cen1, med1 = cluster(X1, k, alg)
            dist = cdist(cen0, cen1, metric="euclidean")
            delta = float(dist.min(axis=1).mean())
            ari = float(adjusted_rand_score(lab0, lab1[:n0]))
            n_syn = int((med1 >= n0).sum()) if med1 is not None else None
            rows.append({"rate": rate, "seed": seed, "algorithm": ALG_NAMES[alg],
                         "delta": delta, "ari": ari, "n_synthetic_medoids": n_syn})
            log.info("TN4 r=%.2f seed=%d %s delta=%.4f ari=%.4f", rate, seed, alg, delta, ari)
    raw_tab = pd.DataFrame(rows)
    for alg in ALG_NAMES.values():
        raw_tab = pd.concat([pd.DataFrame([{"rate": 0.0, "seed": None, "algorithm": alg,
                                            "delta": 0.0, "ari": 1.0,
                                            "n_synthetic_medoids": 0 if alg != "K-Means" else None}]),
                             raw_tab], ignore_index=True)
    raw_tab.to_csv(C.DATA_DIR / "tn4_raw.csv", index=False)
    agg = (raw_tab.groupby(["rate", "algorithm"], sort=False)
           .agg(delta_mean=("delta", "mean"), delta_std=("delta", "std"),
                ari_mean=("ari", "mean"), ari_std=("ari", "std"),
                n_synthetic_medoids_mean=("n_synthetic_medoids", "mean"))
           .reset_index().fillna({"delta_std": 0.0, "ari_std": 0.0}))
    agg.to_csv(C.DATA_DIR / "bang_3_6.csv", index=False)
    params = {"k": k, "data": "processed/X_nolog_zscore.csv, tham số Z-score gốc giữ nguyên",
              "rates": TN4_RATES, "seeds": TN4_SEEDS, "factor": TN4_FACTOR,
              "money_cols_scaled": TN4_MONEY,
              "algorithms": {"PAM Manhattan": "kmedoids.pam, Manhattan, BUILD",
                             "PAM Euclid": "kmedoids.pam, Euclid, BUILD",
                             "K-Means": "k-means++, n_init=10, random_state=42"},
              "delta": "trung bình trên k tâm gốc của khoảng cách Euclid (Z-score) tới tâm "
                       "gần nhất sau khi thêm; công thức (3.1)",
              "ari": "trên 8.949 chủ thẻ gốc", "std": "ddof=1 qua 5 seed"}
    pct = {str(r): round(100 * float(np.mean(v)), 2) for r, v in beyond.items()}
    meta = {"pct_synthetic_beyond_iqr": pct,
            "iqr_rule": "k = 1,5, ngưỡng tính trên dữ liệu gốc sau xử lý thiếu, 16 đặc trưng"}
    write_meta("tn4_raw.csv", params, meta)
    write_meta("bang_3_6.csv", params, meta)
    (C.DATA_DIR / "tn4_meta.json").write_text(
        json.dumps({"params": params, **meta, "env": ENV}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    F.delta_by_rate(agg, C.FIGURE_DIR / "hinh_3_5.png")


# ---------------------------------------------------------------- TN5
def tn5(k: int) -> None:
    X = pd.read_csv(C.PROCESSED_DIR / "X_log_zscore.csv", index_col="row").to_numpy()
    n = len(X)
    m = round(TN5_FRAC * n)
    samples: dict[int, np.ndarray] = {}
    labels: dict[tuple[str, int], np.ndarray] = {}
    for seed in TN5_SEEDS:
        idx = np.sort(np.random.default_rng(seed).choice(n, size=m, replace=False))
        samples[seed] = idx
        for alg in ALG_NAMES:
            labels[(alg, seed)] = cluster(X[idx], k, alg)[0]
        log.info("TN5 mẫu seed %d xong", seed)
    rows = []
    for alg in ALG_NAMES:
        for a, b in itertools.combinations(TN5_SEEDS, 2):
            common, ia, ib = np.intersect1d(samples[a], samples[b], return_indices=True)
            ari = float(adjusted_rand_score(labels[(alg, a)][ia], labels[(alg, b)][ib]))
            rows.append({"algorithm": ALG_NAMES[alg], "seed_a": a, "seed_b": b,
                         "n_common": len(common), "ari": ari})
    pairs = pd.DataFrame(rows)
    pairs.to_csv(C.DATA_DIR / "tn5_pairs.csv", index=False)
    tab = (pairs.groupby("algorithm", sort=False)["ari"]
           .agg(ari_mean="mean", ari_std="std", ari_min="min", ari_max="max").reset_index())
    tab.to_csv(C.DATA_DIR / "bang_3_7.csv", index=False)
    params = {"k": k, "data": "processed/X_log_zscore.csv", "n_samples": len(TN5_SEEDS),
              "sample_size": m, "seeds": TN5_SEEDS, "replace": False,
              "ari": "trên các dòng (CUST_ID) có trong cả hai mẫu", "std": "ddof=1"}
    write_meta("tn5_pairs.csv", params)
    write_meta("bang_3_7.csv", params)


# ---------------------------------------------------------------- TN6
def _run_worker(impl: str, n: int, k: int, p: int) -> dict[str, Any]:
    """Chạy TN6_REPEAT lần, mỗi lần một tiến trình; trả về trung vị thời gian."""
    runs = []
    for _ in range(TN6_REPEAT):
        try:
            out = subprocess.run([sys.executable, str(TOOLS / "tn6_worker.py"), impl,
                                  str(n), str(k), str(p)], capture_output=True, text=True,
                                 timeout=TN6_TIMEOUT_S, check=False)
            line = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else ""
            res = json.loads(line) if line.startswith("{") else \
                {"time_s": None, "peak_mem_mb": None, "n_swap": None,
                 "status": "oom" if "MemoryError" in out.stderr else "error"}
        except subprocess.TimeoutExpired:
            res = {"time_s": None, "peak_mem_mb": None, "n_swap": None, "status": "timeout"}
        runs.append(res)
        if res["status"] != "ok":
            break
    ok = [r for r in runs if r["status"] == "ok"]
    if len(ok) < len(runs) or not ok:
        return {"time_s": None, "peak_mem_mb": None, "n_swap": None,
                "status": runs[-1]["status"], "n_runs": len(runs)}
    return {"time_s": float(np.median([r["time_s"] for r in ok])),
            "peak_mem_mb": float(np.median([r["peak_mem_mb"] for r in ok])),
            "n_swap": ok[0]["n_swap"], "status": "ok", "n_runs": len(ok)}


def tn6(k: int) -> None:
    rows = []
    for n, impl in itertools.product(TN6_N, TN6_IMPLS):
        r = _run_worker(impl, n, k, 16)
        rows.append({"impl": impl, "n": n, **r})
        log.info("TN6 n=%d %s %s", n, impl, r)
    tab = pd.DataFrame(rows)
    tab.to_csv(C.DATA_DIR / "bang_3_8.csv", index=False)
    slopes = {}
    for impl, g in tab[tab["status"] == "ok"].groupby("impl"):
        if len(g) >= 2:
            slopes[impl] = round(float(np.polyfit(np.log(g["n"]), np.log(g["time_s"]), 1)[0]), 3)
    F.time_by_n(tab, C.FIGURE_DIR / "hinh_3_6.png")

    rows9 = []
    for kk, impl in itertools.product(TN6_K, TN6_IMPLS):
        r = _run_worker(impl, 2000, kk, 16)
        rows9.append({"factor": "k", "value": kk, "impl": impl, "time_s": r["time_s"],
                      "status": r["status"]})
        log.info("TN6 k=%d %s %s", kk, impl, r)
    for p, impl in itertools.product(TN6_P, TN6_IMPLS):
        r = _run_worker(impl, 2000, k, p)
        rows9.append({"factor": "p", "value": p, "impl": impl, "time_s": r["time_s"],
                      "status": r["status"]})
        log.info("TN6 p=%d %s %s", p, impl, r)
    pd.DataFrame(rows9).to_csv(C.DATA_DIR / "bang_3_9.csv", index=False)
    params = {"k": k, "impls": {"scratch": "PAM tự cài đặt (tools/src/pam.py)",
                                "pam": "kmedoids.pam, BUILD",
                                "fasterpam": "kmedoids.fasterpam, init BUILD, random_state 42 (FasterPAM, không phải PAM)",
                                "kmeans": "sklearn KMeans k-means++, n_init 10"},
              "time": "trung vị 3 lần, mỗi lần một tiến trình; 3 bản k-medoids gồm thời gian tính D Manhattan",
              "memory": "psutil peak_wset, MB = 1e6 byte", "timeout_s": TN6_TIMEOUT_S,
              "n": TN6_N, "k_values": TN6_K, "p_values": TN6_P,
              "sampling": "n = 2.000 dùng subsample_2000_idx.csv; n khác dùng default_rng(42).choice",
              "p_columns": "p cột đầu của X_log_zscore.csv"}
    write_meta("bang_3_8.csv", params, {"loglog_slope": slopes})
    write_meta("bang_3_9.csv", params)
    (C.DATA_DIR / "tn6_meta.json").write_text(
        json.dumps({"params": params, "loglog_slope": slopes, "env": ENV},
                   ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------- 3.7
def cluster_names(k: int) -> dict[int, str]:
    """Nhãn hiển thị: "Cụm 1", "Cụm 2" cho k = 2; "A", "B", ... cho k khác."""
    if k == 2:
        return {0: "Cụm 1", 1: "Cụm 2"}
    return {i: chr(ord("A") + i) for i in range(k)}


def profile(k: int, raw: pd.DataFrame, suffix: str = "") -> None:
    """Hồ sơ cụm; suffix (vd. \"_k4\") để ghi bản cho k khác k* vào file riêng."""
    lab_df = pd.read_csv(C.DATA_DIR / "labels_k.csv")
    lab = lab_df[f"k{k}"].to_numpy()
    if not (lab_df["CUST_ID"].to_numpy() == raw[C.ID_COL].to_numpy()).all():
        raise ValueError("Thứ tự CUST_ID của labels_k.csv lệch với dữ liệu gốc.")
    pd.DataFrame({"CUST_ID": lab_df["CUST_ID"], "cluster": lab}).to_csv(
        C.DATA_DIR / f"labels_main{suffix}.csv", index=False)
    n = len(raw)
    rows = []
    for c in sorted(np.unique(lab)):
        g = raw[lab == c]
        rows.append({"cluster": str(c), "label": cluster_names(k)[int(c)], "n": len(g), "pct": round(100 * len(g) / n, 2),
                     **{col: float(g[col].median()) for col in PROFILE_COLS}})
    rows.append({"cluster": "Toàn bộ", "label": "Toàn bộ", "n": n, "pct": 100.0,
                 **{col: float(raw[col].median()) for col in PROFILE_COLS}})
    pd.DataFrame(rows).to_csv(C.DATA_DIR / f"bang_3_10{suffix}.csv", index=False)

    feats = pd.read_csv(C.PROCESSED_DIR / "X_log_zscore.csv", index_col="row", nrows=1).columns
    full = raw[feats].assign(cluster=lab).groupby("cluster").agg(["mean", "median"])
    full.columns = [f"{a}_{b}" for a, b in full.columns]
    full.to_csv(C.DATA_DIR / f"profile_mean_full{suffix}.csv")

    med = pd.read_csv(C.DATA_DIR / "medoids_k.csv")
    med = med[med["k"] == k]
    rows11 = [{"cluster": int(r.cluster), "label": cluster_names(k)[int(r.cluster)], "CUST_ID": r.CUST_ID,
               **{col: float(raw.loc[int(r.row_idx), col]) for col in PROFILE_COLS}}
              for r in med.itertuples()]
    pd.DataFrame(rows11).to_csv(C.DATA_DIR / f"bang_3_11{suffix}.csv", index=False)
    params = {"k": k, "config": "kmedoids.pam, log(1 + x), Z-score, Manhattan, 8.949 dòng",
              "values": "giá trị gốc sau xử lý thiếu (mục 2.3.1), trước log và chuẩn hóa",
              "labels_source": f"labels_k.csv cột k{k}"}
    for name in ("bang_3_10", "profile_mean_full", "bang_3_11", "labels_main"):
        write_meta(f"{name}{suffix}.csv", params)
    fig = "hinh_3_8.png" if suffix == "_k4" else "hinh_3_7.png"
    F.cluster_boxplots(raw, lab, BOX_COLS, C.FIGURE_DIR / fig, names=cluster_names(k))


def main() -> None:
    steps = set(sys.argv[1:]) or {"tn4", "tn5", "tn6", "profile"}
    k = chosen_k()
    log.info("k* = %d, bước: %s", k, sorted(steps))
    raw = imputed_raw()
    if "profile" in steps:
        profile(k, raw)
        log.info("3.7 xong")
    if "profile_k4" in steps:
        profile(4, raw, suffix="_k4")
        log.info("3.7 (k = 4) xong")
    if "tn4" in steps:
        tn4(k, raw)
        log.info("TN4 xong")
    if "tn5" in steps:
        tn5(k)
        log.info("TN5 xong")
    if "tn6" in steps:
        tn6(k)
        log.info("TN6 xong")


if __name__ == "__main__":
    main()
