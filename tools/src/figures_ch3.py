"""Hình 3.1–3.4 và đồ thị k-distance cho nửa đầu Chương III."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from figures import DPI, WIDTH_IN, CM, _vn, plt

PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3",
           "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD"]
IMPL_LABELS = {"scratch": "PAM tự cài đặt", "pam": "kmedoids.pam",
               "fasterpam": "FasterPAM (kmedoids)", "kmeans": "K-Means (sklearn)"}
_fmt = plt.FuncFormatter(lambda v, _: _vn(v))


def swap_history(hist: pd.DataFrame, k: int, path: Path) -> None:
    """Hình 3.1: J theo vòng SWAP (vòng 0 là sau BUILD)."""
    h = hist[hist["k"] == k]
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 6.5 * CM))
    ax.plot(h["iter"], h["J"], marker="o", color=PALETTE[0], linewidth=1.3)
    ax.set_xlabel("Vòng SWAP (0 = sau BUILD)")
    ax.set_ylabel("Hàm mục tiêu J")
    ax.set_xticks(h["iter"])
    ax.yaxis.set_major_formatter(_fmt)
    ax.grid(axis="y", linewidth=0.3, alpha=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def k_curves(tab: pd.DataFrame, chosen: int, path: Path) -> None:
    """Hình 3.2: J theo k và Silhouette theo k."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDTH_IN, 6 * CM))
    a1.plot(tab["k"], tab["J"], marker="o", color=PALETTE[0], linewidth=1.2)
    a1.set_xlabel("Số cụm k")
    a1.set_ylabel("J")
    a2.plot(tab["k"], tab["silhouette"], marker="o", color=PALETTE[1], linewidth=1.2)
    a2.set_xlabel("Số cụm k")
    a2.set_ylabel("Silhouette")
    for ax in (a1, a2):
        ax.set_xticks(tab["k"])
        ax.yaxis.set_major_formatter(_fmt)
        ax.axvline(chosen, color="#999999", linestyle="--", linewidth=0.8)
        ax.grid(axis="y", linewidth=0.3, alpha=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def silhouette_bars(samples: dict[int, tuple[np.ndarray, np.ndarray]],
                    path: Path) -> None:
    """Hình 3.3: biểu đồ Silhouette cho tối đa 3 giá trị k.

    samples[k] = (nhãn, silhouette từng điểm).
    """
    ks = list(samples)
    fig, axes = plt.subplots(1, len(ks), figsize=(WIDTH_IN, 8 * CM), sharex=True,
                             squeeze=False)
    for ax, k in zip(axes[0], ks):
        labels, s = samples[k]
        y = 0
        for c in range(k):
            vals = np.sort(s[labels == c])
            ax.fill_betweenx(np.arange(y, y + len(vals)), 0, vals,
                             color=PALETTE[c % 10], linewidth=0)
            ax.text(-0.05, y + len(vals) / 2, str(c), fontsize=7.5,
                    ha="right", va="center")
            y += len(vals) + 40
        mean = float(s.mean())
        ax.axvline(mean, color="#C44E52", linestyle="--", linewidth=0.9)
        ax.set_title(f"k = {k}, Silhouette = {_vn(round(mean, 3))}", fontsize=9)
        ax.set_yticks([])
        ax.set_xlabel("Hệ số Silhouette")
        ax.xaxis.set_major_formatter(_fmt)
        ax.set_xlim(-0.6, 1)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def pca_panels(Z: np.ndarray, var_pct: tuple[float, float],
               panels: list[tuple[str, np.ndarray]], path: Path) -> None:
    """Hình 3.4: scatter PCA 2 chiều, mỗi thuật toán một panel. Nhãn -1 là nhiễu."""
    n = len(panels)
    ncols = 2
    nrows = (n + 1) // 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(WIDTH_IN, 6.2 * CM * nrows + 0.6),
                             sharex=True, sharey=True, squeeze=False)
    for ax, (title, labels) in zip(axes.flat, panels):
        noise = labels < 0
        if noise.any():
            ax.scatter(Z[noise, 0], Z[noise, 1], s=1.5, color="#BBBBBB",
                       linewidths=0, label="nhiễu")
        for c in np.unique(labels[~noise]):
            m = labels == c
            ax.scatter(Z[m, 0], Z[m, 1], s=1.5, color=PALETTE[int(c) % 10],
                       linewidths=0)
        ax.set_title(title, fontsize=9)
        ax.xaxis.set_major_formatter(_fmt)
        ax.yaxis.set_major_formatter(_fmt)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel(f"PC1 ({_vn(round(var_pct[0], 1))}%)")
    for ax in axes[:, 0]:
        ax.set_ylabel(f"PC2 ({_vn(round(var_pct[1], 1))}%)")
    fig.text(0.99, 0.005,
             f"PCA chỉ để vẽ; PC1 + PC2 giải thích {_vn(round(sum(var_pct), 1))}% phương sai",
             ha="right", va="bottom", fontsize=8, style="italic")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def kdist(curve: np.ndarray, knee_idx: int, eps: float, k: int, path: Path) -> None:
    """Đồ thị khoảng cách tới láng giềng thứ k, sắp tăng dần, đánh dấu điểm gãy."""
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 6.5 * CM))
    ax.plot(np.arange(len(curve)), curve, color=PALETTE[0], linewidth=1.1)
    ax.axhline(eps, color="#C44E52", linestyle="--", linewidth=0.8)
    ax.plot([knee_idx], [eps], marker="o", color="#C44E52")
    ax.annotate(f"eps = {_vn(round(eps, 3))}", (knee_idx, eps),
                xytext=(-90, 15), textcoords="offset points", fontsize=8.5)
    ax.set_xlabel("Điểm, sắp theo khoảng cách tăng dần")
    ax.set_ylabel(f"Khoảng cách Manhattan tới láng giềng thứ {k}")
    ax.xaxis.set_major_formatter(_fmt)
    ax.yaxis.set_major_formatter(_fmt)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def delta_by_rate(tab: pd.DataFrame, path: Path) -> None:
    """Hình 3.5: δ theo tỷ lệ điểm cực trị, thanh sai số = độ lệch chuẩn qua seed."""
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 7 * CM))
    for i, (alg, g) in enumerate(tab.groupby("algorithm", sort=False)):
        g = g.sort_values("rate")
        ax.errorbar(g["rate"] * 100, g["delta_mean"], yerr=g["delta_std"], marker="o",
                    capsize=3, linewidth=1.2, color=PALETTE[i], label=alg)
    ax.set_xlabel("Tỷ lệ bản ghi cực trị thêm vào (%)")
    ax.set_ylabel("δ (độ dịch tâm, Euclid)")
    ax.set_xticks([0, 1, 2, 5])
    ax.xaxis.set_major_formatter(_fmt)
    ax.yaxis.set_major_formatter(_fmt)
    ax.legend(fontsize=8.5, frameon=False)
    ax.grid(axis="y", linewidth=0.3, alpha=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def time_by_n(tab: pd.DataFrame, path: Path) -> None:
    """Hình 3.6: thời gian theo n, hai trục log."""
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 7.5 * CM))
    for i, (impl, g) in enumerate(tab[tab["status"] == "ok"].groupby("impl", sort=False)):
        g = g.sort_values("n")
        ax.plot(g["n"], g["time_s"], marker="o", linewidth=1.2, color=PALETTE[i],
                label=IMPL_LABELS.get(impl, impl))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Số chủ thẻ n")
    ax.set_ylabel("Thời gian (giây)")
    ax.xaxis.set_major_formatter(_fmt)
    ax.yaxis.set_major_formatter(_fmt)
    ax.legend(fontsize=8.5, frameon=False)
    ax.grid(which="both", linewidth=0.3, alpha=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def cluster_boxplots(raw: pd.DataFrame, labels: np.ndarray, cols: list[str],
                     path: Path, names: dict[int, str] | None = None) -> None:
    """Hình 3.7: box plot theo cụm, trục y là log(1 + x)."""
    ks = np.unique(labels)
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH_IN, 10 * CM))
    for ax, col in zip(axes.flat, cols):
        data = [np.log1p(raw.loc[labels == c, col].to_numpy()) for c in ks]
        bp = ax.boxplot(data, widths=0.6, patch_artist=True, showfliers=True,
                        flierprops={"markersize": 1.5, "alpha": 0.4})
        for patch, c in zip(bp["boxes"], ks):
            patch.set_facecolor(PALETTE[int(c) % 10])
            patch.set_alpha(0.75)
        ax.set_xticks(range(1, len(ks) + 1), [(names or {}).get(int(c), str(c)) for c in ks])
        ax.set_title(col, fontsize=8.5)
        ax.yaxis.set_major_formatter(_fmt)
        ax.tick_params(labelsize=8)
    for ax in axes[1]:
        ax.set_xlabel("Cụm")
    for ax in axes[:, 0]:
        ax.set_ylabel("log(1 + x)")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
