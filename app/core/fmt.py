"""Định dạng số kiểu Việt Nam: dấu chấm phân nghìn, dấu phẩy thập phân."""
from __future__ import annotations


def vn(x: float, decimals: int = 2) -> str:
    return f"{x:,.{decimals}f}".replace(",", " ").replace(".", ",").replace(" ", ".")
