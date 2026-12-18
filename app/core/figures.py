"""Biểu đồ matplotlib của ứng dụng; mỗi hàm trả về một Figure, không hiển thị."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import silhouette_samples  # noqa: E402

from .analytics import cluster_name  # noqa: E402

PALETTE = ["#2a6fdb", "#e0732c", "#2f9e6e", "#c23b6b", "#7a5cc2", "#b38b00",
           "#3b9fc2", "#8c6d46", "#6b7280", "#d14b3a"]


def _colors(k: int) -> list[str]:
    return [PALETTE[i % len(PALETTE)] for i in range(k)]


def histograms(raw: pd.DataFrame, cols: list[str], bins: int = 40) -> Figure:
    n = len(cols)
    ncol = min(4, n)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.4 * nrow), squeeze=False)
    for ax, c in zip(axes.flat, cols):
        ax.hist(raw[c].dropna(), bins=bins, color=PALETTE[0], alpha=0.85)
        ax.set_title(c, fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def corr_heatmap(raw: pd.DataFrame) -> Figure:
    corr = raw.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman")
    fig.tight_layout()
    return fig


def elbow(tab: pd.DataFrame, chosen: int | None = None) -> Figure:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4))
    a1.plot(tab["k"], tab["J"], "o-", color=PALETTE[0])
    a1.set(xlabel="k", ylabel="J", title="Hàm mục tiêu J theo k")
    a2.plot(tab["k"], tab["silhouette"], "o-", color=PALETTE[1])
    a2.set(xlabel="k", ylabel="Silhouette", title="Silhouette theo k")
    for ax in (a1, a2):
        ax.grid(alpha=0.3)
        if chosen is not None:
            ax.axvline(chosen, color="grey", ls="--", lw=1)
    fig.tight_layout()
    return fig


def silhouette_plot(D: np.ndarray, labels: np.ndarray) -> Figure:
    s = silhouette_samples(D, labels, metric="precomputed")
    k = len(np.unique(labels))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    y = 0
    for c, col in zip(range(k), _colors(k)):
        v = np.sort(s[labels == c])
        ax.fill_betweenx(np.arange(y, y + len(v)), 0, v, color=col, alpha=0.8,
                         label=cluster_name(c, k))
        y += len(v) + 20
    ax.axvline(s.mean(), color="black", ls="--", lw=1, label=f"Trung bình {s.mean():.3f}")
    ax.set(xlabel="Hệ số Silhouette", yticks=[])
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    return fig


def size_bars(labels: np.ndarray) -> Figure:
    vals, counts = np.unique(labels, return_counts=True)
    k = len(vals)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    bars = ax.bar([cluster_name(int(v), k) for v in vals], counts, color=_colors(k))
    for b, c in zip(bars, counts):
        ax.annotate(f"{c} ({100 * c / len(labels):.1f}%)", (b.get_x() + b.get_width() / 2,
                    b.get_height()), ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Số chủ thẻ")
    fig.tight_layout()
    return fig


def pca_scatter(X: np.ndarray, labels: np.ndarray, medoids: np.ndarray | None,
                seed: int = 42) -> tuple[Figure, tuple[float, float]]:
    """Chiếu PCA hai chiều chỉ để quan sát; phân cụm không chạy trên hai thành phần này."""
    pca = PCA(n_components=2, random_state=seed)
    Z = pca.fit_transform(X)
    var = tuple(float(v) * 100 for v in pca.explained_variance_ratio_)
    k = len(np.unique(labels))
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    for c, col in zip(range(k), _colors(k)):
        m = labels == c
        ax.scatter(Z[m, 0], Z[m, 1], s=5, alpha=0.4, color=col, label=cluster_name(c, k))
    if medoids is not None:
        ax.scatter(Z[medoids, 0], Z[medoids, 1], s=160, marker="*", color="black",
                   edgecolor="white", label="Medoid")
    ax.set(xlabel=f"PC1 ({var[0]:.1f}%)", ylabel=f"PC2 ({var[1]:.1f}%)")
    ax.legend(fontsize=8, markerscale=2)
    fig.tight_layout()
    return fig, var


def swap_history(history: list[float]) -> Figure:
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(range(len(history)), history, "o-", color=PALETTE[0])
    ax.set_xticks(range(len(history)), ["BUILD"] + [f"SWAP {i}" for i in range(1, len(history))],
                  fontsize=8, rotation=30)
    ax.set_ylabel("J")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def profile_chart(rel: pd.DataFrame) -> Figure:
    """Trung bình chuẩn hóa của từng biến theo cụm (đơn vị độ lệch chuẩn)."""
    k = len(rel)
    cols = list(rel.columns)
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(cols) + 1.2))
    h = 0.8 / k
    y = np.arange(len(cols))
    for i, (name, row) in enumerate(rel.iterrows()):
        ax.barh(y + i * h - 0.4 + h / 2, row.to_numpy(), height=h, color=_colors(k)[i], label=name)
    ax.set_yticks(y, cols, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Chênh lệch so với trung bình chung (đơn vị độ lệch chuẩn)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig
