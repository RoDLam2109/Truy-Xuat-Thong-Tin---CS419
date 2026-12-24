# Kết quả đã chạy

Bản chép từ `out/` (không có trên Git), để xem số mà không phải chạy lại pipeline. Chạy lại thì script vẫn ghi vào `out/`; muốn cập nhật thư mục này thì chép sang.

| File | Nội dung |
|---|---|
| `05_results.csv` | Điểm test của 9 mô hình (word, syllable, char × VSM, BM25, LSI), CI và độ tụt |
| `05_per_query.csv` | Điểm từng câu |
| `05_word_vs_char.csv`, `05_word_vs_syllable.csv`, `05_syllable_vs_char.csv` | So độ tụt theo cặp |
| `04_tune/` | Điểm validation của từng tham số; `best.json` là tham số được chọn |
| `06_cranfield/` | Kết quả trên Cranfield (word và char) |
| `07_cases.md` | Ví dụ thật và ca tốt / ca xấu (word và char) |

Thí nghiệm PyVi và VnCoreNLP: xem [experiment/](../experiment/README.md).

Không có ở đây vì quá lớn hoặc sinh lại được: term, chỉ mục và danh sách xếp hạng (`out/02_terms`, `out/03_index`, `out/04_rankings`).
