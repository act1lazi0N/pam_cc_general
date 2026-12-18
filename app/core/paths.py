"""Đường dẫn dùng chung và nạp mã của `final exam/tools/src`.

Mọi đường dẫn tính tương đối theo vị trí file, không hardcode ổ đĩa.
"""
from __future__ import annotations

import sys
from pathlib import Path

APP_DIR: Path = Path(__file__).resolve().parent.parent
FINAL_DIR: Path = APP_DIR.parent
TOOLS_SRC: Path = FINAL_DIR / "tools" / "src"

if str(TOOLS_SRC) not in sys.path:
    # tools/src dùng import tuyệt đối kiểu `from config import ...`.
    sys.path.insert(0, str(TOOLS_SRC))

import config as tools_config  # noqa: E402

DEFAULT_RAW_CSV: Path = tools_config.RAW_CSV
ASSETS_DATA_DIR: Path = tools_config.DATA_DIR
SEED: int = tools_config.SEED
