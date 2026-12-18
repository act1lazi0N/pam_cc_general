"""PAM (Partitioning Around Medoids) tự cài đặt theo Thuật toán 2.1 của báo cáo.

Chỉ dùng NumPy, không dùng thư viện phân cụm. Pha SWAP là best-improvement:
xét mọi cặp (m, o) rồi mới thực hiện cặp có ΔJ âm nhỏ nhất, như PAM gốc của
Kaufman và Rousseeuw. Mỗi điểm giữ khoảng cách tới medoid gần nhất và gần thứ
hai, nên ΔJ của một cặp chỉ cần một lượt duyệt n điểm.

Bộ nhớ: nhận ma trận D đầy đủ n × n, tức O(n²); n = 2.000 tốn khoảng 31 MiB
với float64, n = 8.949 tốn khoảng 611 MiB.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PAMResult:
    """Kết quả PAM.

    Attributes:
        medoids: chỉ số dòng của medoid, theo thứ tự được chọn/hoán đổi.
        labels: nhãn cụm của mỗi điểm, là vị trí của medoid gần nhất trong `medoids`.
        loss: giá trị hàm mục tiêu J cuối cùng.
        history: J sau BUILD (phần tử 0) và sau mỗi vòng SWAP có hoán đổi.
        build_medoids: tập medoid sau BUILD.
        n_swap: số lần hoán đổi đã thực hiện.
        converged: True nếu dừng vì không còn cặp làm J giảm.
    """

    medoids: np.ndarray
    labels: np.ndarray
    loss: float
    history: list[float] = field(default_factory=list)
    build_medoids: np.ndarray | None = None
    n_swap: int = 0
    converged: bool = True


def _validate(D: np.ndarray, k: int) -> np.ndarray:
    D = np.asarray(D, dtype=np.float64)
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError("D phải là ma trận vuông n × n.")
    if not 1 <= k < D.shape[0]:
        raise ValueError(f"k phải nằm trong [1, n - 1], nhận k = {k}.")
    if np.isnan(D).any() or (D < 0).any():
        raise ValueError("D không được chứa NaN hoặc giá trị âm.")
    return D


def build(D: np.ndarray, k: int) -> np.ndarray:
    """Pha BUILD (dòng 1–7 của Thuật toán 2.1); hòa thì chọn chỉ số nhỏ nhất."""
    D = _validate(D, k)
    n = D.shape[0]
    medoids = [int(np.argmin(D.sum(axis=1)))]
    dmin = D[medoids[0]].copy()
    in_m = np.zeros(n, dtype=bool)
    in_m[medoids[0]] = True
    while len(medoids) < k:
        gain = np.maximum(dmin[None, :] - D, 0.0).sum(axis=1)
        gain[in_m] = -np.inf
        o = int(np.argmax(gain))
        medoids.append(o)
        in_m[o] = True
        dmin = np.minimum(dmin, D[o])
    return np.array(medoids, dtype=np.int64)


def _nearest_two(D: np.ndarray, medoids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vị trí medoid gần nhất, khoảng cách gần nhất và gần thứ hai của mỗi điểm."""
    dm = D[medoids]                              # k × n
    order = np.argsort(dm, axis=0, kind="stable")
    nearest = order[0]
    cols = np.arange(D.shape[0])
    d1 = dm[nearest, cols]
    d2 = dm[order[1], cols] if len(medoids) > 1 else np.full(D.shape[0], np.inf)
    return nearest, d1, d2


def swap_deltas(D: np.ndarray, medoids: np.ndarray) -> np.ndarray:
    """ΔJ của mọi cặp (m, o): mảng k × n, cột của các medoid đặt bằng +inf.

    Hàng i ứng với medoid medoids[i] bị thay, cột o là điểm thay vào.
    """
    D = np.asarray(D, dtype=np.float64)
    medoids = np.asarray(medoids)
    nearest, d1, d2 = _nearest_two(D, medoids)
    J = d1.sum()
    deltas = np.empty((len(medoids), D.shape[0]))
    for i in range(len(medoids)):
        # Điểm đang thuộc medoid i mất medoid đó, rơi về medoid gần thứ hai.
        base = np.where(nearest == i, d2, d1)          # n
        deltas[i] = np.minimum(D, base[None, :]).sum(axis=1) - J
    deltas[:, medoids] = np.inf
    return deltas


def pam(D: np.ndarray, k: int, max_iter: int = 100) -> PAMResult:
    """Chạy PAM gồm BUILD rồi SWAP best-improvement.

    Args:
        D: ma trận bất tương đồng n × n, đối xứng, không âm.
        k: số cụm.
        max_iter: số vòng SWAP tối đa.

    Returns:
        PAMResult với medoid, nhãn, J và lịch sử J.
    """
    D = _validate(D, k)
    medoids = build(D, k)
    build_medoids = medoids.copy()
    J = float(D[medoids].min(axis=0).sum())
    history = [J]
    n_swap = 0
    converged = False
    for _ in range(max_iter):
        deltas = swap_deltas(D, medoids)
        i, o = np.unravel_index(int(np.argmin(deltas)), deltas.shape)
        best = float(deltas[i, o])
        # Ngưỡng nhỏ để tránh hoán đổi vì sai số dấu phẩy động.
        if best >= -1e-10 * max(1.0, abs(J)):
            converged = True
            break
        medoids = medoids.copy()
        medoids[i] = o
        J = float(D[medoids].min(axis=0).sum())
        history.append(J)
        n_swap += 1
    labels = np.argmin(D[medoids], axis=0)
    return PAMResult(medoids=medoids, labels=labels, loss=J, history=history,
                     build_medoids=build_medoids, n_swap=n_swap, converged=converged)
