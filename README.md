# pam_cc_general

Ứng dụng PAM (Partitioning Around Medoids) phân cụm khách hàng thẻ tín dụng trên bộ dữ liệu CC GENERAL. Đề tài "Ứng dụng thuật toán PAM phân cụm khách hàng ngân hàng", Nhóm 3.

## Cấu trúc

- `app/`: ứng dụng Streamlit bảy trang (dữ liệu, tiền xử lý, PAM, đánh giá, trực quan hóa, khách hàng, xuất kết quả). Xem `app/README.md`.
- `tools/`: tiền xử lý, PAM tự cài đặt (`tools/src/pam.py`), các script thực nghiệm. Xem `tools/README.md`.
- `tools/data/raw/CC GENERAL.csv`: dữ liệu gốc từ Kaggle `arjunbhasin2013/ccdata`, giấy phép CC0.

## Cài đặt và chạy

```
python -m venv .venv
.venv\Scripts\activate          # Windows; Linux/macOS: source .venv/bin/activate
pip install -r tools/requirements.txt
cd app
python -m streamlit run streamlit_app.py
```

## Tái lập số liệu

Các file kết quả ghi vào thư mục `assets/` cạnh `app/` và `tools/` (không đưa lên repo). Tạo lại bằng:

```
cd tools
python run_data_pipeline.py
python run_chapter3_part1.py
python run_chapter3_part2.py
```

Kiểm thử `app/tests` so khớp với `assets/data`, nên cần chạy các lệnh trên trước. Kiểm thử `tools/tests` chạy độc lập: `python -m pytest tools/tests -q`.
