"""Vẽ Hình 2.1–2.3 cho báo cáo.

Hình được thiết kế cho bề rộng in 15 cm: kích thước figure 15 cm, chữ nhỏ nhất
9 pt, xuất 300 dpi.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

CM = 1 / 2.54
WIDTH_IN = 15 * CM
DPI = 300

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 10,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _vn(x: float) -> str:
    """Định dạng số kiểu Việt Nam cho nhãn trục: 12.000; 0,5."""
    if abs(x) >= 1000:
        return f"{x:,.0f}".replace(",", ".")
    s = f"{x:g}"
    return s.replace(".", ",")


def money_histograms(df: pd.DataFrame, cols: list[str], path: Path) -> None:
    """Hình 2.1: mỗi biến số tiền một cặp histogram, gốc (trái) và log(1 + x) (phải)."""
    n = len(cols)
    nrows = (n + 1) // 2
    fig, axes = plt.subplots(nrows, 4, figsize=(WIDTH_IN, 3.0 * CM * nrows + 1.2))
    for i, col in enumerate(cols):
        r, c = divmod(i, 2)
        raw = df[col].dropna()
        ax_raw, ax_log = axes[r, 2 * c], axes[r, 2 * c + 1]
        ax_raw.hist(raw, bins=40, color="#4C72B0", edgecolor="white", linewidth=0.3)
        ax_log.hist(np.log1p(raw), bins=40, color="#DD8452", edgecolor="white",
                    linewidth=0.3)
        ax_raw.set_title(col, fontsize=8, loc="left")
        ax_log.set_title("log(1 + x)", fontsize=8, loc="right")
        for ax in (ax_raw, ax_log):
            ax.tick_params(labelsize=7.5)
            ax.xaxis.set_major_locator(plt.MaxNLocator(3))
            ax.yaxis.set_major_locator(plt.MaxNLocator(3))
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: _vn(v)))
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: _vn(v)))
    for ax in axes[:, 0]:
        ax.set_ylabel("Số chủ thẻ", fontsize=8)
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def spearman_heatmap(corr: pd.DataFrame, path: Path) -> None:
    """Hình 2.2: heatmap tam giác dưới của ma trận Spearman."""
    mask = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(WIDTH_IN, WIDTH_IN * 0.9))
    # Chỉ ghi số ở ô |rho| >= 0,7 để chữ đọc được khi in rộng 15 cm.
    annot = corr.map(lambda v: f"{v:.2f}".replace(".", ",") if abs(v) >= 0.7 else "")
    sns.heatmap(corr, mask=mask, cmap="RdBu_r", vmin=-1, vmax=1, center=0,
                annot=annot, fmt="", annot_kws={"size": 6.5},
                linewidths=0.3, linecolor="white", square=True,
                cbar_kws={"shrink": 0.7, "label": "Hệ số Spearman"}, ax=ax)
    cbar = ax.collections[0].colorbar
    cbar.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: _vn(v)))
    cbar.ax.tick_params(labelsize=8)
    ax.tick_params(labelsize=7.5)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=60, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def pipeline_flow(steps: list[tuple[str, str]], path: Path) -> None:
    """Hình 2.3: sơ đồ luồng tiền xử lý, hai cột hình chữ U để vừa khổ 15 cm."""
    n = len(steps)
    half = (n + 1) // 2
    box_w, box_h, gap_y = 5.6, 1.15, 0.55
    col_x = [0.4, 7.6]
    height = half * box_h + (half - 1) * gap_y + 0.6
    fig, ax = plt.subplots(figsize=(WIDTH_IN, WIDTH_IN * height / 13.6))
    ax.set_xlim(0, 13.6)
    ax.set_ylim(0, height)
    ax.axis("off")
    centers: list[tuple[float, float]] = []
    for i, (title, detail) in enumerate(steps):
        col = 0 if i < half else 1
        row = i if i < half else (n - 1 - i)
        x = col_x[col]
        y = height - 0.3 - box_h - row * (box_h + gap_y)
        ax.add_patch(FancyBboxPatch((x, y), box_w, box_h,
                                    boxstyle="round,pad=0.02,rounding_size=0.15",
                                    facecolor="#EAF0F8", edgecolor="#2F4B7C",
                                    linewidth=1.0))
        ax.text(x + box_w / 2, y + box_h * 0.64, f"{i + 1}. {title}",
                ha="center", va="center", fontsize=10, fontweight="bold")
        ax.text(x + box_w / 2, y + box_h * 0.27, detail,
                ha="center", va="center", fontsize=8.5, color="#333333")
        centers.append((x + box_w / 2, y + box_h / 2))
    for i in range(n - 1):
        (x0, y0), (x1, y1) = centers[i], centers[i + 1]
        if i == half - 1:
            start, end = (x0 + box_w / 2, y0), (x1 - box_w / 2, y1)
        elif i < half - 1:
            start, end = (x0, y0 - box_h / 2), (x1, y1 + box_h / 2)
        else:
            start, end = (x0, y0 + box_h / 2), (x1, y1 - box_h / 2)
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>",
                                     mutation_scale=12, color="#2F4B7C",
                                     linewidth=1.1))
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
