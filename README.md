# Evaluating the Robustness of Information Retrieval Models under Noisy Vietnamese Queries

Đồ án CS419: đo mức suy giảm chất lượng truy xuất văn bản pháp luật khi câu truy vấn tiếng Việt bị gõ sai, viết tắt, bỏ dấu hoặc lỗi hỗn hợp.

| Đường dẫn | Nội dung |
|---|---|
| [data/](data/README.md) | Dữ liệu Zalo Legal, bộ nhiễu **NoiseV2**, Cranfield |
| `src/` | Pipeline hiện tại, chạy theo thứ tự số bên dưới |
| `out/` | Kết quả do `src/` sinh ra, không có trên Git |
| [results/](results/README.md) | Bản chép kết quả đã chạy, để xem mà không cần chạy lại |
| [docs/report_plan.md](docs/report_plan.md) | Chuẩn bị slide và báo cáo: đối chiếu yêu cầu của đề với số liệu |
| [old/](old/README.md) | Toàn bộ code, cấu hình, tài liệu và kết quả trước đây, giữ nguyên nội dung |

## Chạy pipeline

```bash
uv sync --locked
uv run python src/00_prepare_data.py   # tải Zalo Legal, tách test/validation
uv run python src/00_make_noise.py     # sinh NoiseV2
uv run python src/01_normalize.py
uv run python src/02_terms.py
uv run python src/03_index.py
uv run python src/04_models.py         # khoảng 32 phút
uv run python src/05_evaluate.py
uv run python src/06_cranfield.py
uv run python src/07_cases.py         # ví dụ và ca tốt / ca xấu cho báo cáo
```

| Bước | Làm gì | Ra |
|---|---|---|
| 00 | Chuẩn bị dữ liệu và sinh nhiễu, xem [data/](data/README.md) | `data/zalo_legal/` |
| 01 | Chuẩn hóa: NFC, chữ thường, gộp khoảng trắng | `out/01_normalized/` |
| 02 | Tách term: từ (PyVi, bỏ 5 stopword), tiếng, từ (VnCoreNLP, cần Java) và char n-gram 3–5; bước 03–05 dùng PyVi, tiếng và char (VnCoreNLP so riêng ở [experiment/](experiment/README.md)); vocabulary lọc 2 ≤ DF ≤ 0,95N trên corpus | `out/02_terms/` |
| 03 | Lập chỉ mục: TF (cho BM25), TF-IDF chuẩn hóa (cho VSM, LSI), IDF | `out/03_index/` |
| 04 | Chọn hyperparameter BM25 (k1, b) và LSI (số chiều) chỉ trên validation sạch, rồi xếp hạng test sạch và 8 bộ nhiễu bằng 9 mô hình (word/tiếng/char × VSM/BM25/LSI). Nhánh tiếng được thêm sau khi đã xem điểm test của word và char | `out/04_tune/`, `out/04_rankings/` |
| 05 | Chấm test một lần: MRR@10, nDCG@10, MAP, P, R, F1; độ tụt khi nhiễu và so từng cặp word/char, word/tiếng, tiếng/char, kèm CI 95% bootstrap | `out/05_*.csv` |
| 06 | Kiểm chứng trên Cranfield (tiếng Anh, câu hỏi sạch): word tách theo khoảng trắng + Porter stemming, char như trên; tham số mặc định chốt trước | `out/06_cranfield/` |
| 07 | Trích ví dụ thật (tách term, điểm BM25/VSM từng term, danh sách thẻ) và ca tốt / ca xấu theo quy tắc cố định (chỉ word và char) | `out/07_cases.md` |

Bước 04 chậm vì phải thử cả lưới tham số, chủ yếu là SVD của LSI trên char; chỉ chạy lại khi đổi dữ liệu, term hoặc lưới. Muốn đổi cách chấm điểm thì chỉ cần chạy lại 05 (vài giây).

`out/04_tune/*.csv` ghi cột `Recall@100`, cùng nghĩa với cột `R` ở bước 05.

Các điểm số trong `old/` được đo trên bộ nhiễu cũ, không phải NoiseV2.

## Chạy lại code cũ

Chạy từ thư mục `old/`; các lệnh trong tài liệu cũ tính đường dẫn từ đây.

```bash
uv sync --locked
cd old
uv run python -X utf8 -m unittest discover -s tests -q
```

- Code cũ tìm dữ liệu ở `old/data/zalo_legal/`. Thêm `--data-dir ../data/zalo_legal` để dùng dữ liệu chung (`prepare_terms.py` dùng `--input-dir`, `generate_noise.py` dùng `--input` trỏ tới file query).
- Nếu máy đã có thư mục `outputs/` từ trước, chuyển nó thành `old/outputs/`.
- Với lệnh PowerShell cũ, thay `.\.venv\` bằng `..\.venv\`.
