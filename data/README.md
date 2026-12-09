# Dữ liệu: Zalo Legal

Nguồn: [GreenNode/zalo-ai-legal-text-retrieval-vn](https://huggingface.co/datasets/GreenNode/zalo-ai-legal-text-retrieval-vn), revision `12d76d4d04b94ceada970fcfbe7fec20bfa97389`, đã được nhóm chuẩn hóa.

| Đường dẫn trong `zalo_legal/` | Nội dung | Có trên Git |
|---|---|---|
| `NoiseV2/` | **Bộ nhiễu hiện tại**: `test/` (788 query), `val/` (2.408 query) | Không |
| `raw/` | Bản gốc tải từ GreenNode | Không |
| `corpus.jsonl` | 61.425 tài liệu | Không |
| `queries_clean.jsonl`, `qrels_test.tsv` | Test: 788 query, 793 nhãn | Không |
| `queries_val.jsonl`, `qrels_val.tsv` | Validation: 2.408 query, 2.480 nhãn | Không |
| `noise/` | 7 bộ nhiễu cũ, chỉ dùng cho code trong `old/` | Không |

Các file không có trên Git được tạo bằng:

```bash
uv run python src/00_prepare_data.py
```

Script tải bản gốc vào `raw/` (nếu chưa có), kiểm tra SHA-256, rồi:

- đổi `_id` thành `id` trong corpus;
- bỏ 102 dòng query lặp (3.298 dòng còn 3.196 câu);
- tách query theo `qrels/test` (test) và `qrels/train` (validation);
- bỏ khỏi validation 24 câu có cả ở test (đáp án hai bên khác nhau) và câu trùng nội dung với test;
- ghi qrels ra TSV.

GreenNode không có tập train riêng cho đồ án này: không mô hình nào học từ query, nên phần `qrels/train` được dùng làm validation để chọn hyperparameter. `queries_train.jsonl`, `qrels_train.tsv`, `train_manifest.json` là tên cũ, chỉ code trong `old/` dùng.

## NoiseV2

`test/` có 8 file, mỗi file 788 dòng, cùng ID và thứ tự với `queries_clean.jsonl`, dùng chung `qrels_test.tsv`. `val/` có 8 file cùng tên, sinh từ `queries_val.jsonl`, dùng chung `qrels_val.tsv`. Bảng dưới là số liệu của `test/`.

| File | Loại lỗi | Câu bị đổi | Số từ bị sai |
|---|---|---:|---:|
| `v2_no_diacritics.jsonl` | Bỏ dấu cả từ | 788 | 20,0% |
| `v2_telex.jsonl` | Lỗi bộ gõ Telex/VNI | 788 | 20,0% |
| `v2_typo.jsonl` | Nhầm, thiếu, đảo, lặp phím, dính từ | 788 | 20,0% |
| `v2_phonetic.jsonl` | Sai chính tả theo phát âm | 788 | 19,8% |
| `v2_abbrev.jsonl` | Viết tắt | 771 | 20,4% |
| `v2_mixed_low.jsonl` | Hỗn hợp nhẹ | 788 | 10,7% |
| `v2_mixed_medium.jsonl` | Hỗn hợp vừa | 788 | 20,7% |
| `v2_mixed_high.jsonl` | Hỗn hợp nặng | 788 | 40,4% |

Các bộ hỗn hợp trộn lỗi bộ gõ, lỗi phím, phát âm và viết tắt; không có bỏ dấu.

`v2_no_diacritics` bỏ dấu 20% số từ, cùng liều lượng với các bộ đơn khác để so sánh được. Bản cũ bỏ dấu cả câu (83,9% số từ) vẫn còn trong lịch sử git.

Tạo lại cả `NoiseV2/` bằng `uv run python src/00_make_noise.py`, chạy sau `src/00_prepare_data.py`.

Mỗi dòng có dạng `{"id", "text", "errors"}`, trong đó `errors` là danh sách `[vị trí từ, gốc, lỗi, loại]`. Dấu `_` ở cuối phần lỗi nghĩa là từ bị dính vào từ sau.

`xem_mau.csv` đặt câu sạch cạnh 8 bản nhiễu để đọc kiểm tra.


# Dữ liệu: Cranfield

Bộ ngữ liệu chuẩn tiếng Anh: 1.400 tài liệu khí động học, 225 câu hỏi, 1.612 cặp câu hỏi – tài liệu đúng (trung bình 7,2 tài liệu đúng mỗi câu). Dùng ở bước 06 để báo MAP, P, R, F1 trên một bộ chuẩn.

Nguồn: bản XML/TREC tại [oussbenk/cranfield-trec-dataset](https://github.com/oussbenk/cranfield-trec-dataset). `src/06_cranfield.py` tự tải 3 file vào `data/cranfield/raw/` (không có trên Git) và kiểm tra SHA-256.

- qrels đánh số câu hỏi theo thứ tự 1..225, không theo số `<num>` trong file câu hỏi.
- Chỉ nhãn > 0 được tính là đúng.
- Nội dung tài liệu lấy từ `<text>`, vốn đã mở đầu bằng tiêu đề; 2 tài liệu có `<text>` rỗng thì dùng tiêu đề.
