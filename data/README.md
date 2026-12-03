# Dữ liệu: Zalo Legal

Nguồn: [GreenNode/zalo-ai-legal-text-retrieval-vn](https://huggingface.co/datasets/GreenNode/zalo-ai-legal-text-retrieval-vn), revision `12d76d4d04b94ceada970fcfbe7fec20bfa97389`, đã được nhóm chuẩn hóa.

| Đường dẫn trong `zalo_legal/` | Nội dung | Có trên Git |
|---|---|---|
| `NoiseV2/` | **Bộ nhiễu hiện tại**, sinh từ 788 query test | Có |
| `train_manifest.json` | Nguồn và SHA-256 của dữ liệu | Có |
| `corpus.jsonl` | 61.425 tài liệu | Không |
| `queries_train.jsonl`, `qrels_train.tsv` | 2.408 query, 2.480 nhãn train | Không |
| `queries_clean.jsonl`, `qrels_test.tsv` | 788 query, 793 nhãn test | Không |
| `noise/` | 7 bộ nhiễu cũ, chỉ dùng cho code trong `old/` | Không |

Các file không có trên Git: lấy từ [Google Drive của nhóm](https://drive.google.com/drive/folders/1fdZjJ1i7o44f3jNwbZL2okPxKcNfkv7H) rồi đặt vào `data/zalo_legal/`.

## NoiseV2

Mỗi file có 788 dòng, cùng ID và thứ tự với `queries_clean.jsonl`, dùng chung `qrels_test.tsv`.

| File | Loại lỗi | Câu bị đổi | Số từ bị sai |
|---|---|---:|---:|
| `v2_no_diacritics.jsonl` | Bỏ dấu cả câu | 788 | 83,9% |
| `v2_telex.jsonl` | Lỗi bộ gõ Telex/VNI | 788 | 20,0% |
| `v2_typo.jsonl` | Nhầm, thiếu, đảo, lặp phím, dính từ | 788 | 20,0% |
| `v2_phonetic.jsonl` | Sai chính tả theo phát âm | 788 | 19,4% |
| `v2_abbrev.jsonl` | Viết tắt | 771 | 20,4% |
| `v2_mixed_low.jsonl` | Hỗn hợp nhẹ | 788 | 10,8% |
| `v2_mixed_medium.jsonl` | Hỗn hợp vừa | 788 | 20,6% |
| `v2_mixed_high.jsonl` | Hỗn hợp nặng | 788 | 40,4% |

Các bộ hỗn hợp trộn lỗi bộ gõ, lỗi phím, phát âm và viết tắt; không có bỏ dấu cả câu.

Mỗi dòng có dạng `{"id", "text", "errors"}`, trong đó `errors` là danh sách `[vị trí từ, gốc, lỗi, loại]`. Dấu `_` ở cuối phần lỗi nghĩa là từ bị dính vào từ sau.

`xem_mau.csv` đặt câu sạch cạnh 8 bản nhiễu để đọc kiểm tra.

Chưa có NoiseV2 cho tập validation.
