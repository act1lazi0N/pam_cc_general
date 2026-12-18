# app: ứng dụng minh họa PAM (mục 2.6, mục 3.8)

Bảy trang ứng với bảy khối của Hình 2.5. Tầng xử lý ở `core/` không nhập Streamlit và dùng lại `tools/src/pam.py`, `tools/src/preprocessing.py`.

## Chạy

```
python -m pip install --user streamlit     # 1.68.0 khi chụp hình
python -m streamlit run streamlit_app.py   # chạy từ thư mục app
python -m pytest tests -q                  # 5 kiểm thử
```

Ví dụ mẫu chạy ngay khi mở (CC GENERAL, cấu hình mục 2.3, Manhattan, k = 2):

- `http://localhost:8501/p3_pam?demo=scratch`: mẫu con 2.000 dòng (seed 42, cùng mẫu với mục 3.1), PAM tự cài đặt. Dùng cho Hình 3.9.
- `http://localhost:8501/p6_customers?demo=full`: toàn bộ 8.949 dòng, `kmedoids.pam`. Dùng cho Hình 3.10.

Kiểm thử `test_default_k2_matches_labels_main` xác nhận cấu hình mặc định cho đúng `assets/data/processed/X_log_zscore.csv` và `assets/data/labels_main.csv`.

## Ghi chú

- Ma trận D đầy đủ tốn n² × 8 byte (8.949 dòng khoảng 611 MiB); trang 2 cảnh báo khi vượt 500 MiB.
- Bản tự cài đặt giới hạn n ≤ 3.000 (`core/clustering.py`, `SCRATCH_MAX_N`).
- Hình 3.9, 3.10 chụp bằng Chrome headless qua DevTools Protocol, cỡ 1440 px, hệ số 2.
