"""Ghi thông tin môi trường chạy thực nghiệm (Bảng 2.5) vào ../assets/data/moi_truong.json.

Cách chạy (từ thư mục tools):
    python collect_env.py
"""
from __future__ import annotations

import ctypes
import importlib.metadata as md
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from config import DATA_DIR  # noqa: E402

PACKAGES = ["kmedoids", "scikit-learn", "streamlit", "numpy", "pandas", "scipy",
            "matplotlib", "seaborn"]


def cpu_name() -> str:
    """Tên CPU; trên Windows đọc qua PowerShell CIM, nơi khác dùng platform."""
    if platform.system() == "Windows":
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"],
                capture_output=True, text=True, timeout=30, check=True)
            if out.stdout.strip():
                return out.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor() or "không xác định"


def ram_gb() -> float | None:
    """Tổng RAM vật lý (GB, 1 GB = 1024³ byte)."""
    if platform.system() == "Windows":
        class MemStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        stat = MemStatus()
        stat.dwLength = ctypes.sizeof(MemStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return round(stat.ullTotalPhys / 1024 ** 3, 1)
    if hasattr(os, "sysconf"):
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3, 1)
    return None


def package_version(name: str) -> str | None:
    """Phiên bản gói đã cài, None nếu chưa cài."""
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def main() -> None:
    info = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "os": f"{platform.system()} {platform.release()} (build {platform.version()})",
        "os_edition": platform.win32_edition() if platform.system() == "Windows" else None,
        "cpu": cpu_name(),
        "cpu_logical_cores": os.cpu_count(),
        "ram_gb": ram_gb(),
        "python": platform.python_version(),
        "packages": {p: package_version(p) for p in PACKAGES},
    }
    missing = [p for p, v in info["packages"].items() if v is None]
    info["chua_cai"] = missing
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / "moi_truong.json"
    path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    pk = info["packages"]
    env = {
        "os": f"Windows 11 {info['os_edition'] or ''} (build {platform.version()})".replace("  ", " ")
        if platform.system() == "Windows" else info["os"],
        "cpu": info["cpu"], "cpu_logical_cores": info["cpu_logical_cores"],
        "ram_gb": info["ram_gb"], "python": info["python"],
        "numpy": pk["numpy"], "pandas": pk["pandas"], "scipy": pk["scipy"],
        "sklearn": pk["scikit-learn"], "kmedoids": pk["kmedoids"],
        "matplotlib": pk["matplotlib"], "seaborn": pk["seaborn"],
        "streamlit": pk["streamlit"], "generated_at": info["generated_at"],
    }
    (DATA_DIR / "env.json").write_text(json.dumps(env, ensure_ascii=False, indent=2),
                                       encoding="utf-8")


if __name__ == "__main__":
    main()
