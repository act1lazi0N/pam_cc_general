"""Xuất kết quả: CSV, Excel, PNG và siêu dữ liệu tái lập."""
from __future__ import annotations

import importlib.metadata as md
import io
import json
import platform
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from matplotlib.figure import Figure

PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "kmedoids", "matplotlib", "streamlit"]


def versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {"python": platform.python_version()}
    for p in PACKAGES:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out


def run_metadata(params: dict[str, Any]) -> dict[str, Any]:
    """Seed, tham số và phiên bản thư viện đi kèm mọi kết quả xuất ra."""
    return {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "params": params, "versions": versions()}


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


def excel_bytes(sheets: dict[str, pd.DataFrame], meta: dict[str, Any]) -> bytes:
    """Một tệp Excel nhiều sheet, sheet cuối là siêu dữ liệu dạng JSON từng dòng."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for name, df in sheets.items():
            df.to_excel(w, sheet_name=name[:31], index=False)
        lines = json.dumps(meta, ensure_ascii=False, indent=2, default=str).splitlines()
        pd.DataFrame({"metadata": lines}).to_excel(w, sheet_name="metadata", index=False)
    return buf.getvalue()


def png_bytes(fig: Figure, dpi: int = 200) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    return buf.getvalue()
