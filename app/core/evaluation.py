"""Tầng evaluation: chỉ số đánh giá, so sánh k và thuật toán, đo thời gian và bộ nhớ."""
from __future__ import annotations

import time
import tracemalloc
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)

from .clustering import run_agglomerative, run_kmeans, run_pam

FEATURE_SPACE_NOTE = ("Davies-Bouldin và Calinski-Harabasz tính trên ma trận đặc trưng "
                      "theo khoảng cách Euclid, nên chỉ so sánh được giữa các cách chia "
                      "trên cùng một ma trận đặc trưng; Silhouette tính trên chính D.")


def objective(D: np.ndarray, labels: np.ndarray, medoids: np.ndarray) -> float:
    """J = tổng khoảng cách từ mỗi điểm tới medoid của cụm nó."""
    return float(D[np.arange(len(labels)), medoids[labels]].sum())


def internal_metrics(D: np.ndarray, X: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Silhouette trên D (precomputed), DB và CH trên ma trận đặc trưng X."""
    if len(np.unique(labels)) < 2:
        return {"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    return {
        "silhouette": float(silhouette_score(D, labels, metric="precomputed")),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
    }


def cluster_sizes(labels: np.ndarray) -> pd.DataFrame:
    """Số lượng và tỷ lệ chủ thẻ mỗi cụm."""
    vals, counts = np.unique(labels, return_counts=True)
    return pd.DataFrame({"cluster": vals, "n": counts,
                         "pct": np.round(100 * counts / len(labels), 2)})


def measured(fn: Callable[[], np.ndarray]) -> tuple[np.ndarray, float, float]:
    """Chạy fn, trả về kết quả, thời gian (giây) và đỉnh bộ nhớ Python cấp phát (MiB)."""
    tracemalloc.start()
    t = time.perf_counter()
    try:
        out = fn()
    finally:
        seconds = time.perf_counter() - t
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    return out, seconds, peak / 2 ** 20


def compare_k(D: np.ndarray, X: np.ndarray, ks: list[int], impl: str = "kmedoids.pam",
              seed: int = 42) -> pd.DataFrame:
    """Chạy PAM với từng k; trả bảng J, ba chỉ số và cụm nhỏ nhất."""
    rows = []
    for k in ks:
        r = run_pam(D, k, impl, seed=seed)
        sizes = cluster_sizes(r.labels)
        rows.append({"k": k, "J": r.loss, **internal_metrics(D, X, r.labels),
                     "min_pct": float(sizes["pct"].min()), "seconds": r.seconds})
    return pd.DataFrame(rows)


def compare_algorithms(D: np.ndarray, X: np.ndarray, k: int, pam_labels: np.ndarray,
                       pam_seconds: float, seed: int = 42,
                       include_agglomerative: bool = True) -> pd.DataFrame:
    """So sánh PAM với K-Means và phân cụm phân cấp Ward trên cùng X và cùng k.

    ARI đo mức trùng khớp giữa cách chia của từng thuật toán và PAM.
    """
    rows = [{"algorithm": "PAM", "seconds": pam_seconds, "peak_mib": np.nan,
             **internal_metrics(D, X, pam_labels), "ari_vs_pam": 1.0}]
    runs: list[tuple[str, Callable[[], np.ndarray]]] = [
        ("K-Means", lambda: run_kmeans(X, k, seed))]
    if include_agglomerative:
        runs.append(("Phân cấp (Ward)", lambda: run_agglomerative(X, k)))
    for name, fn in runs:
        labels, sec, peak = measured(fn)
        rows.append({"algorithm": name, "seconds": sec, "peak_mib": peak,
                     **internal_metrics(D, X, labels),
                     "ari_vs_pam": float(adjusted_rand_score(pam_labels, labels))})
    return pd.DataFrame(rows)
