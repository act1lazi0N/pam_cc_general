"""Chạy toàn bộ bước khám phá và tiền xử lý dữ liệu CC GENERAL.

Cách chạy (từ thư mục tools):
    python run_data_pipeline.py

Đầu ra:
    ../assets/data/eda_stats.json          số liệu mục 2.2 (Bảng 2.2, các ô [CẦN SỐ LIỆU])
    ../assets/data/preprocess_report.json  nhật ký quyết định mục 2.3 và tham số chuẩn hóa
    ../assets/data/bang_2_2.csv            Bảng 2.2 định dạng số kiểu Việt Nam
    ../assets/data/spearman_17.csv         ma trận Spearman 17 biến
    ../assets/data/processed/*.csv         ma trận đặc trưng đưa vào PAM
    ../assets/images/hinh_2_1.png ... hinh_2_3.png
"""
from __future__ import annotations

import json
import logging
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import config as C  # noqa: E402
import eda  # noqa: E402
import figures  # noqa: E402
import preprocessing as P  # noqa: E402
from loading import file_sha256, load_raw  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("pipeline")


def vn_number(x: float, decimals: int = 2) -> str:
    """12345.678 -> '12.345,68' theo quy ước F8 của bible."""
    s = f"{x:,.{decimals}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def library_versions() -> dict[str, str]:
    import matplotlib
    import scipy
    import seaborn
    import sklearn
    return {
        "python": platform.python_version(), "pandas": pd.__version__,
        "numpy": np.__version__, "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__,
        "seaborn": seaborn.__version__,
    }


def write_json(obj: dict, path: Path) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("Đã ghi %s", path)


def main() -> None:
    np.random.seed(C.SEED)
    cfg = P.PreprocessConfig()
    for d in (C.DATA_DIR, C.PROCESSED_DIR, C.FIGURE_DIR):
        d.mkdir(parents=True, exist_ok=True)

    raw = load_raw(C.RAW_CSV)
    meta = {
        "source": "Kaggle arjunbhasin2013/ccdata, CC GENERAL.csv (CC0)",
        "sha256": file_sha256(C.RAW_CSV),
        "seed": C.SEED,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": library_versions(),
    }
    log.info("Đọc %d dòng, %d cột", *raw.shape)

    # --- Mục 2.2: thống kê trên dữ liệu gốc ---
    miss = eda.missing_profile(raw)
    additive = eda.purchases_additive_check(raw, cfg.additive_tol)
    corr = eda.spearman(raw, C.FEATURE_COLS)
    eda_stats = {
        "meta": meta,
        "n_rows": int(raw.shape[0]),
        "n_cols": int(raw.shape[1]),
        "columns": list(raw.columns),
        "missing": {k: miss["missing"][k] for k in ("CREDIT_LIMIT", "MINIMUM_PAYMENTS")},
        "missing_all_columns": miss["missing"],
        "dup_cust_id": miss["dup_cust_id"],
        "dup_rows": miss["dup_rows"],
        "describe": eda.describe(raw, C.TABLE_2_2_COLS),
        "describe_all_17": eda.describe(raw, C.FEATURE_COLS),
        "purchases_sum_ok": additive,
        "minpay_missing_with_payments_zero": miss["minpay_missing_with_payments_zero"],
        "payments_zero_total": miss["payments_zero_total"],
        "iqr_outliers": eda.iqr_outlier_counts(raw, C.MONEY_COLS, cfg.iqr_k),
        "iqr_k": cfg.iqr_k,
        "spearman_top_pairs": eda.strongest_pairs(corr, top=10),
    }
    write_json(eda_stats, C.DATA_DIR / "eda_stats.json")
    corr.round(4).to_csv(C.DATA_DIR / "spearman_17.csv")

    table = pd.DataFrame([
        {
            "Biến": col,
            "Trung bình": vn_number(s["mean"]),
            "Trung vị": vn_number(s["median"]),
            "Độ lệch chuẩn": vn_number(s["std"]),
            "Nhỏ nhất": vn_number(s["min"]),
            "Lớn nhất": vn_number(s["max"]),
            "Số ô thiếu": vn_number(s["n_missing"], 0),
        }
        for col, s in eda_stats["describe"].items()
    ])
    table.to_csv(C.DATA_DIR / "bang_2_2.csv", index=False, encoding="utf-8-sig")

    # --- Mục 2.3: tiền xử lý ---
    imputed = P.handle_missing(raw, cfg)
    df = imputed.data
    lookup = df[[C.ID_COL]].copy()
    lookup.index.name = "row"
    lookup.to_csv(C.PROCESSED_DIR / "cust_id_lookup.csv")

    flags, bounds = P.flag_outliers(df, C.FEATURE_COLS, cfg.iqr_k)
    flags.insert(0, C.ID_COL, df[C.ID_COL])
    flags.to_csv(C.PROCESSED_DIR / "outlier_flags.csv", index_label="row")

    features, reason = P.select_features(df, additive["ratio"], cfg)
    X = df[features]
    log_cols = [c for c in cfg.log_cols if c in features]
    X_log = P.log1p_transform(X, log_cols)

    scaling: dict[str, dict] = {}
    variants = {"log": X_log, "nolog": X}
    for name, data in variants.items():
        z, zp = P.zscore(data)
        mm, mp = P.minmax(data)
        z.to_csv(C.PROCESSED_DIR / f"X_{name}_zscore.csv", index_label="row")
        mm.to_csv(C.PROCESSED_DIR / f"X_{name}_minmax.csv", index_label="row")
        scaling[f"{name}_zscore"] = zp
        scaling[f"{name}_minmax"] = mp

    report = {
        "meta": meta,
        "config": {
            "iqr_k": cfg.iqr_k, "additive_tol": cfg.additive_tol,
            "additive_drop_ratio": cfg.additive_drop_ratio,
            "max_rows_drop_credit_limit": cfg.max_rows_drop_credit_limit,
        },
        "missing_handling": imputed.log,
        "outliers_after_imputation": {
            "per_column": bounds,
            "rows_with_any_outlier": int(flags["ANY_OUTLIER"].sum()),
            "pct_rows_with_any_outlier": round(100 * flags["ANY_OUTLIER"].mean(), 2),
        },
        "feature_selection": {"features": features, "n_features": len(features),
                              "reason": reason},
        "log1p_columns": log_cols,
        "scaling_params": scaling,
        "outputs": {
            "main": "processed/X_log_zscore.csv (cấu hình chính, dùng Euclid/Manhattan)",
            "gower": "processed/X_log_minmax.csv (Manhattan trên Min-Max = Gower toàn biến số)",
            "no_log": "processed/X_nolog_*.csv (thực nghiệm có/không log ở chương III)",
            "row_order": "Cùng thứ tự dòng với processed/cust_id_lookup.csv",
        },
        "distance_matrix_note": (
            f"Ma trận đầy đủ {len(df)} x {len(df)} float64 tốn khoảng "
            f"{len(df) ** 2 * 8 / 1024 ** 2:.0f} MB; tính ở bước PAM, không lưu ở đây."
        ),
    }
    write_json(report, C.DATA_DIR / "preprocess_report.json")

    # --- Hình ---
    figures.money_histograms(raw, C.MONEY_COLS, C.FIGURE_DIR / "hinh_2_1.png")
    figures.spearman_heatmap(corr, C.FIGURE_DIR / "hinh_2_2.png")
    n_in = vn_number(len(raw), 0)
    n_out = vn_number(len(df), 0)
    steps = [
        ("Đọc CSV", f"{n_in} dòng × 18 cột"),
        ("Kiểm tra cấu trúc, trùng lặp", "tên cột, kiểu số, trùng CUST_ID"),
        ("Xử lý giá trị thiếu", f"điền 0 hoặc trung vị, còn {n_out} dòng"),
        ("Bỏ CUST_ID", f"giữ bảng tra cứu; còn {len(features)} đặc trưng"),
        ("Đánh dấu ngoại lệ (IQR)", "k = 1,5; chỉ đánh dấu, không xóa"),
        ("log(1 + x)", f"{len(log_cols) - 3} biến số tiền, 3 biến đếm"),
        ("Chuẩn hóa", "Z-score (chính), Min-Max (Gower)"),
        ("Ma trận khoảng cách", f"{n_out} × {n_out}, đưa vào PAM"),
    ]
    figures.pipeline_flow(steps, C.FIGURE_DIR / "hinh_2_3.png")
    log.info("Đã ghi 3 hình vào %s", C.FIGURE_DIR)


if __name__ == "__main__":
    main()
