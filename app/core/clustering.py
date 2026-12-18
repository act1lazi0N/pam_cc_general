"""Tầng clustering: PAM tự cài đặt, lớp bọc gói kmedoids và thuật toán đối chứng.

Mọi hàm PAM nhận cùng một giao diện (D, k) và trả về `ClusterResult`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import kmedoids
import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans

from . import paths  # noqa: F401  (đưa tools/src vào sys.path)
from pam import pam as pam_scratch  # noqa: E402

IMPLEMENTATIONS: dict[str, str] = {
    "scratch": "PAM tự cài đặt (tools/src/pam.py)",
    "kmedoids.pam": "Gói kmedoids, hàm pam (PAM gốc)",
    "kmedoids.fasterpam": "Gói kmedoids, hàm fasterpam (FasterPAM, không phải PAM gốc)",
}
# Bản tự cài đặt chậm hơn nhiều so với gói; giới hạn n để giao diện không treo.
SCRATCH_MAX_N: int = 3000


@dataclass
class ClusterResult:
    """Kết quả một lần chạy PAM.

    Attributes:
        labels: nhãn cụm 0..k-1 của từng dòng.
        medoids: vị trí dòng của medoid, theo thứ tự nhãn cụm.
        loss: hàm mục tiêu J.
        history: J sau BUILD và sau mỗi lần SWAP (chỉ có với bản tự cài đặt).
        build_medoids: medoid sau BUILD (chỉ có với bản tự cài đặt).
    """

    impl: str
    k: int
    labels: np.ndarray
    medoids: np.ndarray
    loss: float
    seconds: float
    n_swap: int | None = None
    n_iter: int | None = None
    converged: bool | None = None
    history: list[float] = field(default_factory=list)
    build_medoids: np.ndarray | None = None


def run_pam(D: np.ndarray, k: int, impl: str, max_iter: int = 100,
            seed: int = 42) -> ClusterResult:
    """Chạy PAM với một trong các bản ở `IMPLEMENTATIONS`."""
    n = D.shape[0]
    if not 2 <= k < n:
        raise ValueError(f"k phải nằm trong [2, {n - 1}].")
    t = time.perf_counter()
    if impl == "scratch":
        if n > SCRATCH_MAX_N:
            raise ValueError(f"Bản tự cài đặt chỉ chạy với n ≤ {SCRATCH_MAX_N}; "
                             f"hãy lấy mẫu con ở trang Tiền xử lý hoặc chọn bản thư viện.")
        r = pam_scratch(D, k, max_iter=max_iter)
        return ClusterResult(impl, k, np.asarray(r.labels), np.asarray(r.medoids), r.loss,
                             time.perf_counter() - t, n_swap=r.n_swap,
                             converged=r.converged, history=list(r.history),
                             build_medoids=np.asarray(r.build_medoids))
    if impl == "kmedoids.pam":
        r = kmedoids.pam(D, k, max_iter=max_iter, init="build")
    elif impl == "kmedoids.fasterpam":
        r = kmedoids.fasterpam(D, k, max_iter=max_iter, init="random", random_state=seed)
    else:
        raise ValueError(f"Cách cài đặt không hợp lệ: {impl}")
    return ClusterResult(impl, k, np.asarray(r.labels), np.asarray(r.medoids), float(r.loss),
                         time.perf_counter() - t, n_swap=int(r.n_swap), n_iter=int(r.n_iter))


def run_kmeans(X: np.ndarray, k: int, seed: int = 42) -> np.ndarray:
    """K-Means với k-means++ và 10 lần khởi tạo, như mục 3.4."""
    return KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=seed).fit_predict(X)


def run_agglomerative(X: np.ndarray, k: int, linkage: str = "ward") -> np.ndarray:
    """Phân cụm phân cấp gộp trên không gian đặc trưng."""
    return AgglomerativeClustering(n_clusters=k, linkage=linkage).fit_predict(X)
