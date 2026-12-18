"""Một lần đo hiệu năng TN6, chạy trong tiến trình riêng.

Cách gọi: python tn6_worker.py <impl> <n> <k> <p>
In ra một dòng JSON: time_s, peak_mem_mb, n_swap, status.
Thời gian của ba bản k-medoids gồm thời gian tính D Manhattan; K-Means không cần D.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS / "src"))

import config as C  # noqa: E402

IMPLS = ("scratch", "pam", "fasterpam", "kmeans")


def sample_rows(n: int) -> np.ndarray:
    """Chỉ số dòng mẫu con: n = 2.000 dùng đúng mẫu mục 3.1, n đầy đủ dùng mọi dòng."""
    total = 8949
    if n >= total:
        return np.arange(total)
    if n == 2000:
        return pd.read_csv(C.DATA_DIR / "subsample_2000_idx.csv")["row_idx"].to_numpy()
    rng = np.random.default_rng(C.SEED)
    return np.sort(rng.choice(total, size=n, replace=False))


def main() -> None:
    impl, n, k, p = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    if impl not in IMPLS:
        raise SystemExit(f"impl phải thuộc {IMPLS}")
    X = pd.read_csv(C.PROCESSED_DIR / "X_log_zscore.csv", index_col="row").to_numpy()
    X = np.ascontiguousarray(X[sample_rows(n)][:, :p])
    # Nạp thư viện trước khi bấm giờ: thời gian đo không gồm chi phí import.
    import kmedoids
    from scipy.spatial.distance import cdist
    from sklearn.cluster import KMeans

    from pam import pam
    n_swap = None
    status = "ok"
    try:
        t = time.perf_counter()
        if impl == "kmeans":
            KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=C.SEED).fit(X)
        else:
            D = cdist(X, X, metric="cityblock")
            if impl == "scratch":
                n_swap = pam(D, k, max_iter=100).n_swap
            else:
                if impl == "pam":
                    r = kmedoids.pam(D, k, max_iter=100, init="build")
                else:
                    r = kmedoids.fasterpam(D, k, max_iter=100, init="build",
                                           random_state=C.SEED)
                n_swap = int(r.n_swap)
        elapsed = time.perf_counter() - t
    except MemoryError:
        elapsed, status = None, "oom"
    mem = psutil.Process().memory_info()
    peak = getattr(mem, "peak_wset", None) or getattr(mem, "rss")
    print(json.dumps({"time_s": elapsed, "peak_mem_mb": round(peak / 1e6, 1),
                      "n_swap": n_swap, "status": status}))


if __name__ == "__main__":
    main()
