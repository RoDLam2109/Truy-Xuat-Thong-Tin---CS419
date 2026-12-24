# Thí nghiệm: tách từ bằng PyVi hay VnCoreNLP

**Câu hỏi:** chỉ đổi công cụ tách từ thì kết quả truy xuất có thay đổi không, trên câu sạch và câu bị lỗi?

Thí nghiệm được thêm **sau khi đã xem điểm test** của pipeline chính.

## Thiết lập

- Dữ liệu: Zalo Legal (61.425 điều luật), test 788 câu, 8 bộ nhiễu NoiseV2.
- Giữ giống pipeline chính: chuẩn hóa, 5 stopword, lọc 2 ≤ DF ≤ 0,95N, VSM / BM25 / LSI, cùng lưới tham số.
- Tham số chọn riêng cho từng công cụ trên validation sạch (2.408 câu), rồi chấm trên test.
- So sánh: hiệu nDCG@10 (VnCoreNLP − PyVi) theo cặp câu, CI 95% bootstrap (2.000 lần, seed 42).
- PyVi 0.1.1; py_vncorenlp 0.1.4 (mô hình VnCoreNLP 1.2, chỉ bước tách từ).

## Chạy lại

Cần Java (Arch: `sudo pacman -S jdk-openjdk`).

```bash
uv sync --locked
uv run python src/00_prepare_data.py
uv run python src/00_make_noise.py
uv run python src/01_normalize.py
uv run python src/02_terms.py
uv run python experiment/compare_tokenizers.py
uv run python experiment/check_bm25.py
```

| File | Nội dung |
|---|---|
| `results.csv` | MRR@10, nDCG@10, R, MAP, P, F1 trên test |
| `contrasts.csv` | Hiệu nDCG@10 và CI 95% |
| `bm25_check.csv` | BM25: hiệu điểm và hiệu độ tụt trên validation và test |
| `stats.json` | Tham số được chọn, thống kê tách từ, thời gian |

## Kết quả

### Tách từ

| | PyVi | VnCoreNLP |
|---|---:|---:|
| Term trước khi lọc DF | 26.143 | 30.490 |
| Term giữ lại | 16.498 | 17.574 |
| Term trung bình mỗi tài liệu (trước lọc DF) | 191,3 | 189,0 |
| Giây tách 2.000 tài liệu (một tiến trình, đo một lần) | 4,4 | 6,6 |

Hai công cụ cho chuỗi term giống hệt nhau ở 14,3% tài liệu và 44,7% câu test sạch.

### Tham số chọn trên validation

| | PyVi | VnCoreNLP |
|---|---|---|
| BM25 | k1 = 0,9, b = 0,75 (0,6735) | k1 = 0,6, b = 0,75 (0,6833) |
| LSI | 2048 chiều (0,4891) | 2048 chiều (0,4907) |

### nDCG@10 trên test

`*` là CI 95% của hiệu không chứa 0.

| Bộ câu hỏi | BM25 PyVi | BM25 VnCoreNLP | Hiệu [CI 95%] | Hiệu VSM | Hiệu LSI |
|---|---:|---:|---|---:|---:|
| Sạch | 0,656 | 0,676 | +0,020 [+0,010; +0,030] * | +0,001 | +0,001 |
| Bỏ dấu | 0,491 | 0,500 | +0,010 [−0,003; +0,023] | −0,003 | −0,001 |
| Telex | 0,493 | 0,498 | +0,005 [−0,007; +0,017] | −0,004 | −0,003 |
| Gõ sai | 0,484 | 0,499 | +0,015 [+0,003; +0,027] * | +0,001 | +0,006 |
| Phát âm | 0,482 | 0,497 | +0,015 [+0,002; +0,028] * | −0,001 | +0,001 |
| Viết tắt | 0,611 | 0,633 | +0,022 [+0,011; +0,032] * | +0,004 | +0,004 |
| Hỗn hợp 10% | 0,593 | 0,612 | +0,019 [+0,008; +0,031] * | +0,000 | +0,002 |
| Hỗn hợp 20% | 0,535 | 0,542 | +0,007 [−0,005; +0,020] | +0,006 | +0,007 |
| Hỗn hợp 40% | 0,367 | 0,369 | +0,003 [−0,010; +0,016] | +0,005 | −0,006 |

Cả 18 phép so của VSM và LSI đều có CI chứa 0.

### Kiểm tra lại BM25: validation và độ tụt

Hiệu = VnCoreNLP − PyVi, nDCG@10. **Độ tụt** = sạch − nhiễu; hiệu độ tụt **dương** nghĩa là VnCoreNLP tụt nhiều hơn. `*` là CI 95% không chứa 0.

| Bộ câu hỏi | Điểm, validation | Điểm, test | Độ tụt, validation | Độ tụt, test |
|---|---:|---:|---:|---:|
| Sạch | +0,010 * | +0,020 * | — | — |
| Bỏ dấu | −0,003 | +0,010 | +0,013 * | +0,010 |
| Telex | −0,007 | +0,005 | +0,017 * | +0,015 * |
| Gõ sai | −0,000 | +0,015 * | +0,010 * | +0,005 |
| Phát âm | −0,005 | +0,015 * | +0,015 * | +0,005 |
| Viết tắt | +0,007 * | +0,022 * | +0,003 | −0,002 |
| Hỗn hợp 10% | +0,009 * | +0,019 * | +0,001 | +0,000 |
| Hỗn hợp 20% | +0,001 | +0,007 | +0,009 * | +0,013 |
| Hỗn hợp 40% | −0,006 | +0,003 | +0,016 * | +0,017 * |

## Kết luận

1. **Câu sạch: VnCoreNLP nhỉnh hơn một ít, chỉ với BM25.** +0,020 trên test và +0,010 trên validation. VSM và LSI không thấy khác biệt trên test.
2. **Câu lỗi nhẹ: còn giữ được chút lợi thế.** Viết tắt và hỗn hợp 10% hơn ở cả hai tập. Lợi thế ở gõ sai và phát âm trên test **không lặp lại** trên validation.
3. **VnCoreNLP không bền hơn, mà tụt nhiều hơn một chút.** Trên validation, 6 trên 8 bộ nhiễu VnCoreNLP tụt nhiều hơn rõ (0,009–0,017); test cùng chiều ở 7 trên 8 bộ nhưng chỉ Telex và hỗn hợp 40% rõ.
4. **Đổi công cụ không giải quyết được vấn đề độ bền.** Ở hỗn hợp 40%, BM25 của cả hai chỉ còn khoảng 0,37 trên test.
5. **Chi phí:** VnCoreNLP chậm hơn khoảng 1,5 lần trong phép đo này và cần Java. Chưa thấy lý do đủ mạnh để thay PyVi trong đề tài đo độ bền này.

## Hạn chế

- **Không tách riêng được tác dụng của cách chia từ.** VnCoreNLP còn tự đổi kiểu đặt dấu (`hòa` → `hoà`, `ủy` → `uỷ`), PyVi thì không, và giữ mã văn bản khác (`100/2019`, `nđ-cp` thay vì `100`, `2019`, `nđ`, `cp`). Một phần chênh lệch có thể đến từ đây; chưa đo.
- Nhiều phép so cùng lúc, chưa hiệu chỉnh so sánh bội. Kết quả có CI sát 0 (như phát âm) nên đọc thận trọng.
- k1 = 0,6 của VnCoreNLP và 2048 chiều LSI nằm ở biên lưới tham số.
- Hiệu độ tụt mới tính cho BM25.
- Không chạy trên Cranfield vì đó là tiếng Anh.
