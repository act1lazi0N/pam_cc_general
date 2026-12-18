# tools: xử lý dữ liệu CC GENERAL

Code khám phá và tiền xử lý dữ liệu cho mục 2.2–2.3 của báo cáo. Kết quả không nằm ở đây mà ghi sang `../assets/`.

## Dữ liệu

`data/raw/CC GENERAL.csv` tải từ Kaggle `arjunbhasin2013/ccdata` (CC0) ngày 17/12/2026:

```
curl -L -o ccdata.zip https://www.kaggle.com/api/v1/datasets/download/arjunbhasin2013/ccdata
```

SHA-256: `29eea6389837c40fd760c927b5782563edeff55a37824598489716bdb3563be1`. Script ghi lại mã này vào `eda_stats.json` mỗi lần chạy.

## Chạy

```
pip install -r requirements.txt
python run_data_pipeline.py
python -m pytest tests -q
```

## Quyết định tiền xử lý (theo mục 2.3)

| Bước | Quyết định | Căn cứ trên dữ liệu |
|---|---|---|
| CREDIT_LIMIT thiếu | Loại 1 dòng (C15349) | Chỉ thiếu 1 ô |
| MINIMUM_PAYMENTS thiếu | 240 dòng có PAYMENTS = 0 điền 0; 73 dòng còn lại điền trung vị | 313 ô thiếu, mọi dòng PAYMENTS = 0 đều thiếu MINIMUM_PAYMENTS |
| Ngoại lệ | Đánh dấu IQR, k = 1,5, không xóa | `outlier_flags.csv` |
| PURCHASES | Bỏ, còn 16 đặc trưng | 8.931/8.950 dòng thỏa quan hệ cộng (tol 0,01) |
| log(1 + x) | 7 biến số tiền còn lại và 3 biến đếm | Lệch phải mạnh |
| Chuẩn hóa | Z-score (chính), Min-Max (Gower) | Tính trên toàn bộ dữ liệu, ddof = 0 |

Mọi ngưỡng nằm trong `src/config.py`. Seed 42.
