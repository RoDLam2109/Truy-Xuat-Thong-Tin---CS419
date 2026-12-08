# Chuẩn bị slide và báo cáo

Đối chiếu từng yêu cầu của đề với nội dung, số liệu và file sinh ra số liệu đó. Mọi ví dụ lấy từ dữ liệu thật:
chạy `uv run python src/07_cases.py` để sinh `out/07_cases.md` (ví dụ cho mục 2–4, ca tốt / ca xấu cho mục 5).
Số liệu dưới đây là của lần chạy hiện tại; nếu chạy lại pipeline thì lấy số mới từ các file trong `out/`.

## Đề tài và cách đánh giá

Đo độ bền của 6 hệ truy xuất (2 cách chọn term × 3 mô hình) khi câu hỏi tiếng Việt bị lỗi. Không chọn "mô hình tốt nhất".

- Ngữ liệu tự chọn: Zalo Legal (61.425 điều luật). Test 788 câu, validation 2.408 câu, không trùng nhau.
- 8 bộ nhiễu trên cùng 788 câu test: bỏ dấu, Telex, gõ sai, phát âm, viết tắt (mỗi bộ đổi khoảng 20% số từ), hỗn hợp 10/20/40%.
- Tham số chọn trên validation sạch, đóng băng, rồi chấm test đúng một lần.
- Cranfield: chạy trên câu hỏi sạch để báo MAP, P, R, F1 trên bộ chuẩn.

## Mục 1. Giới thiệu (1đ)

- Bài toán: người dùng gõ câu hỏi pháp luật có lỗi (không dấu, Telex, viết tắt...). Hệ truy xuất tụt bao nhiêu, loại nào bền hơn?
- Đóng góp: bộ nhiễu NoiseV2 có kiểm soát liều lượng; so 2 cách chọn term × 3 mô hình, đo độ tụt theo cặp câu kèm CI 95%.
- Nguồn: `README.md`, `data/README.md`.

## Mục 2. Chọn term (bản 3đ: 2 cách để so sánh)

| | Word | Char n-gram |
|---|---|---|
| Cách tách | PyVi tách từ ghép (`ô_tô`, `đường_cao_tốc`), bỏ 5 stopword (và, là, của, các, những) | n-gram 3–5 ký tự trong từng từ, đệm khoảng trắng hai đầu |
| Vocabulary (2 ≤ DF ≤ 0,95N) | 16.498 term | 111.181 term |
| Lý do chọn | Đơn vị nghĩa của tiếng Việt là từ ghép, khớp cách viết văn bản luật | Một lỗi gõ chỉ làm hỏng vài n-gram, phần còn lại vẫn khớp |

- Lọc DF: term có DF = 1 thường là lỗi gõ hoặc mã hiếm, không bao giờ khớp query; term có trong hơn 95% tài liệu không phân biệt được tài liệu.
- Ví dụ thật: `out/07_cases.md` mục A1. Câu "Lô hàng đóng gói sẵn là gì?" → word `[lô, hàng, đóng_gói, sẵn, gì]`; char 42 n-gram, 35 có trong vocabulary.
- Điểm để thảo luận: từ hỏi "gì" có DF chỉ 69 nên IDF rất cao, trọng số VSM lớn nhất trong câu (0,581) dù không mang nội dung (A3). Đây là lý do có thể mở rộng danh sách stopword cho từ hỏi.
- Bằng chứng từ kết quả: trên câu sạch không cách nào hơn hẳn. Hiệu nDCG@10 word − char trên test, kèm CI 95% bootstrap theo cặp (tính một lần, chưa đưa vào script):
  - BM25 +0,026 [+0,009; +0,042]: word hơn.
  - VSM −0,011 [−0,030; +0,007]: không rõ.
  - LSI −0,027 [−0,048; −0,008]: char hơn.

  Khi có nhiễu thì char tụt ít hơn rõ rệt (mục 5).
- Cranfield: tiếng Anh tách theo khoảng trắng nên không cần công cụ tách từ, nhưng tiếng Anh biến hình nên cần Porter stemming. Stemming tăng MAP phía word khoảng 0,02–0,03 (bảng `word_nostem_*` trong `out/06_cranfield/results.csv`).

## Mục 3. Mô hình và công thức xếp hạng (bản 3.5đ: cần 2, có 3)

Cả ba tính điểm bằng tích vô hướng q · d, chỉ khác cách đặt trọng số (docstring `src/04_models.py`).

| | Biểu diễn | Công thức | Nguồn gốc |
|---|---|---|---|
| VSM | TF-IDF, chuẩn hóa độ dài 1 | cosine(q, d) | Salton và cộng sự 1975 |
| BM25 | TF bão hòa, phạt tài liệu dài | Σ IDF(t)·TF·(k1+1) / (TF + k1·(1−b+b·\|d\|/avgdl)) | Mô hình xác suất BIM → 2-Poisson → BM25 (Robertson & Walker 1994; Robertson & Zaragoza 2009) |
| LSI | TF-IDF nén bằng SVD còn k chiều | cosine trong không gian k chiều | Deerwester và cộng sự 1990 |

- Hyperparameter chọn trên validation sạch (nDCG@10), file `out/04_tune/`:
  - BM25 word k1 = 0,9, b = 0,75 (0,6735); char k1 = 0,9, b = 0,9 (0,6423). So với mặc định 1,2 / 0,75 chỉ tăng 0,002–0,005, nhỏ hơn sai số chuẩn khoảng 0,008: BM25 không nhạy tham số.
  - LSI tăng đều theo số chiều và tiến dần về VSM; chọn số chiều nhỏ nhất mà tăng thêm vẫn > 0,001: word 2048 (0,4891), char 1536 (0,4794). VSM trên validation: word 0,5032, char 0,4821.
- Ví dụ thật: `out/07_cases.md` mục A2 (BM25 từng term: DF, IDF, TF, đóng góp, tổng 29,719) và A3 (VSM cùng cặp, cosine 0,667).
- Vì sao BM25 hơn VSM nhiều trên Zalo mà gần như ngang trên Cranfield: văn bản luật dài ngắn rất chênh (độ lệch chuẩn / trung bình độ dài 1,87, dài nhất gấp 342 lần trung vị; Cranfield 0,53 và 5 lần) và lặp từ nhiều (24,4% ô có TF ≥ 3; Cranfield 9,8%). Đó đúng là hai thứ BM25 xử lý: chuẩn hóa độ dài và TF bão hòa.

## Mục 4. Lập chỉ mục và xử lý câu truy vấn (hiện ở bản 2đ)

- Lập chỉ mục (`src/03_index.py`): đếm TF thành ma trận thưa CSR (hàng = tài liệu), lưu TF cho BM25, TF-IDF chuẩn hóa cho VSM/LSI, IDF để dùng lại cho query.
- Chỉ mục đảo ngược: chuyển vị ma trận thành CSR theo term (`docs.T.tocsr()` trong `src/04_models.py`); mỗi hàng là danh sách thẻ (tài liệu, trọng số) của một term.
- Xử lý query: tách term y hệt tài liệu → vector query → với mỗi term duyệt danh sách thẻ, cộng điểm → lấy 100 tài liệu điểm cao nhất (bằng điểm xếp theo id). Query xử lý theo lô 64 câu.
- LSI dùng vector dày k chiều nên tính điểm với mọi tài liệu (duyệt toàn bộ), không dùng chỉ mục đảo ngược.
- Ví dụ thật: `out/07_cases.md` mục A4. Term `sẵn` có DF 329; tài liệu đáp án có TF 31; 7.110 / 61.425 tài liệu có điểm > 0; top 5 kèm điểm.
- Muốn lên bản 3.5đ phải cài thêm một loại chỉ mục khác để so sánh, ví dụ positional index hoặc IVF/HNSW cho vector LSI. Hiện chưa làm.

## Mục 5. Đánh giá và diễn giải (2đ)

### Độ đo (`src/05_evaluate.py`)

- MRR@10, nDCG@10 (chính), MAP, P, R, F1. P/R/F1 tính trên toàn bộ danh sách trả về (tối đa 100); AP chia cho |R|.
- Độ tụt = điểm sạch − điểm nhiễu, theo cặp câu; tụt % tính trong từng lần bootstrap; CI 95% bằng 2.000 lần bốc lại 788 câu, dùng chung cho mọi mô hình.
- So word với char: hiệu độ tụt cùng mô hình, cùng bộ nhiễu, kèm CI (`out/05_word_vs_char.csv`). Có 24 phép so, nên vài phép có thể "rõ ràng" do ngẫu nhiên.

### Kết quả chính trên Zalo (nDCG@10, `out/05_results.csv`)

| | sạch | tụt % 5 bộ đơn | hỗn hợp 10 → 20 → 40% |
|---|---|---|---|
| word VSM | 0,448 | 5–42% | 14 → 27 → 55% |
| word BM25 | 0,656 | 7–27% | 10 → 19 → 44% |
| word LSI | 0,426 | 3–39% | 12 → 24 → 51% |
| char VSM | 0,460 | 9–15% | 7 → 13 → 24% |
| char BM25 | 0,631 | 4–10% | 4 → 8 → 18% |
| char LSI | 0,454 | 10–16% | 7 → 14 → 25% |

- Char bền hơn word rõ rệt với bỏ dấu, Telex, gõ sai, phát âm và cả 3 mức hỗn hợp (CI của hiệu không chứa 0, cả 3 mô hình). Lỗi càng nặng, khoảng cách càng lớn.
- Ngoại lệ: viết tắt. Word bền bất thường, chỉ tụt 3–7% so với 25–42% ở các bộ đơn khác; char tụt ở mức bình thường như các bộ khác (VSM 10,5% so với 8,5–15,2%). Vì vậy ở VSM và LSI, char tụt nhiều hơn word.
- Hỗn hợp 10/20/40% trình bày thành đường liều–đáp ứng, không phải 3 điều kiện rời.
- Báo cả tụt tuyệt đối và tụt %: bỏ dấu làm word BM25 tụt 0,166 (nhiều hơn VSM 0,130) nhưng chỉ 25% (ít hơn VSM 29%).

### Ca tốt / ca xấu (`out/07_cases.md`, mỗi quy tắc kèm số câu)

- B1, ca tốt cho char: với bộ hỗn hợp 40%, 155 câu mà word BM25 mất đáp án khỏi top 10 còn char BM25 giữ được. Ví dụ "Tòa gia đình có thẩm quyền xét xử..." → "Yòa gia đìnhcó... xư3 ácc..." : word hạng 1 → 67, char hạng 1 → 1.
- B2, viết tắt là bộ duy nhất word bền hơn char. Điểm bất thường nằm ở phía word, không phải char:
  - Char mất 19,9% n-gram, gần bằng bỏ dấu và Telex (18,2%, 18,1%).
  - Word mất ít term nhất: 19,4%, so với khoảng 28–30% ở các bộ khác. Lý do: viết tắt thay cả cụm ("cơ quan" → "cq") nên chỉ làm mất đúng một từ ghép. Lỗi gõ ở một âm tiết cũng làm hỏng cả từ ghép chứa nó, và lỗi dính từ còn kéo theo từ bên cạnh.
  - Term word bị mất là những từ phổ biến, IDF thấp (3,68 so với khoảng 4,45 ở các bộ khác), như "được", "không", "cơ quan", "nhà nước". Mất chúng thì điểm word ít thay đổi.
- B3, ca xấu trên câu sạch: 316 / 788 câu word BM25 đưa tài liệu khác lên hạng 1, đáp án ở hạng 2–10.
  - Có ca sai thật: "xe máy" khớp nhầm "xe máy chuyên dùng".
  - Có ca tài liệu hạng 1 có thể cũng trả lời được (thông tư cũ cùng nội dung với nghị định là đáp án). Đây là dấu hiệu đáp án bị thiếu.
  - Mới xem 5 ca. Nhóm cần đọc khoảng 20 ca trước khi đưa nhận định "đáp án bị thiếu" lên slide.
- B4: 62 câu không mô hình nào đưa đáp án vào top 10; 9 câu không vào cả top 100. Hai nguyên nhân thấy trong ví dụ:
  - lệch từ vựng: hỏi "quán karaoke" nhưng điều luật đáp án không chứa chữ "karaoke";
  - đáp án quá dài: hỏi "quẹt chân chống", điều luật đáp án có cụm "chân chống" nhưng dài 12.417 ký tự, liệt kê hàng chục hành vi, nên phần khớp bị loãng.
- B5: chỉ 3 câu VSM hạng 1 mà LSI rơi khỏi top 10, và không câu nào chứa số hiệu văn bản. Giả thuyết "LSI thua vì câu hỏi có số hiệu" bị bác bỏ.
  - Đo trên câu sạch (word): LSI xếp đáp án thấp hơn VSM ở 28% câu, cao hơn ở 21%, bằng nhau ở 52%.
  - Ở các câu LSI thua, trung vị tụt 6 hạng; 41 câu VSM có đáp án trong top 10 mà LSI thì không.
  - Nghĩa là LSI thua do tụt hạng vừa phải ở nhiều câu (tính một lần, chưa đưa vào script).
- B6, ca tốt: 24 câu cả 6 mô hình đều hạng 1 kể cả ở nhiễu nặng.

### Cranfield (bắt buộc MAP, P, R, F1; `out/06_cranfield/results.csv`)

| | MAP | P | R | F1 |
|---|---|---|---|---|
| word VSM / BM25 / LSI | 0,286 / 0,301 / 0,314 | 0,050–0,052 | 0,74–0,78 | 0,091–0,095 |
| char VSM / BM25 / LSI | 0,270 / 0,265 / 0,295 | 0,047–0,051 | 0,70–0,76 | 0,085–0,093 |

- Tham số chốt trước khi chạy (BM25 1,2 / 0,75; LSI 200 chiều), vì Cranfield không có validation riêng.
- Đã kiểm chứng cài đặt một lần (chưa đưa vào script): điểm BM25 khớp tính tay, VSM khớp cosine của scikit-learn (sai lệch < 10⁻⁵).
- P thấp là đương nhiên: khoảng 7 tài liệu đúng trên 100 tài liệu trả về.
- So sánh trên MAP, CI 95% bootstrap theo cặp trên 225 câu (tính một lần):
  - LSI hơn VSM: word +0,028 [+0,016; +0,041], char +0,025 [+0,014; +0,037].
  - BM25 hơn VSM rất ít: word +0,015 [+0,000; +0,031].
  - LSI và BM25: không phân biệt được (+0,013 [−0,006; +0,030]).
  - Word hơn char: BM25 +0,036 [+0,020; +0,053].
- Thứ hạng mô hình phụ thuộc ngữ liệu:
  - BM25 − VSM là +0,21 nDCG@10 trên Zalo nhưng chỉ khoảng +0,015 MAP trên Cranfield.
  - LSI thua VSM trên Zalo nhưng thắng trên Cranfield.
  - Vì vậy đề tài chỉ kết luận về độ bền, không kết luận mô hình nào tốt nhất.

## Hạn chế (đưa vào báo cáo)

- Zalo có trung bình 1,006 đáp án mỗi câu: P ≤ 0,01 và F1 không phân biệt được mô hình, MAP gần bằng MRR. Vì vậy dùng nDCG@10 và độ tụt làm thước đo chính, còn P/F1 báo trên Cranfield.
- Đáp án có thể bị thiếu (B3) nên điểm tuyệt đối là cận dưới. Độ tụt vẫn tin được vì sạch và nhiễu dùng cùng đáp án, so theo cặp.
- Nhiễu là nhiễu sinh tự động theo quy tắc, không phải lỗi người dùng thật; lỗi có thể vô tình tạo ra một từ có thật.
- LSI có điểm tốt nhất ở số chiều lớn nhất được thử (word); số chiều bị giới hạn để LSI vẫn là biểu diễn nén.
- Tham số tối ưu cho câu sạch; chưa thử chỉnh tham số cho câu nhiễu.

## Tài liệu tham khảo (mỗi mục phải được trích trong báo cáo)

Kiểm tra lại số trang, số tập trước khi nộp.

| # | Tài liệu | Trích ở |
|---|---|---|
| 1 | Manning, C. D., Raghavan, P., Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press. | Chỉ mục đảo ngược, TF-IDF, P/R/F1/MAP, stemming |
| 2 | Salton, G., Wong, A., Yang, C. S. (1975). A vector space model for automatic indexing. *Communications of the ACM*, 18(11), 613–620. | VSM |
| 3 | Robertson, S. E., Walker, S. (1994). Some simple effective approximations to the 2-Poisson model for probabilistic weighted retrieval. *SIGIR '94*. | Nguồn gốc BM25 |
| 4 | Robertson, S., Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. *Foundations and Trends in IR*, 3(4), 333–389. | Công thức BM25, k1, b |
| 5 | Deerwester, S. et al. (1990). Indexing by latent semantic analysis. *JASIS*, 41(6), 391–407. | LSI |
| 6 | Halko, N., Martinsson, P. G., Tropp, J. A. (2011). Finding structure with randomness. *SIAM Review*, 53(2), 217–288. | SVD ngẫu nhiên trong TruncatedSVD |
| 7 | Järvelin, K., Kekäläinen, J. (2002). Cumulated gain-based evaluation of IR techniques. *ACM TOIS*, 20(4), 422–446. | nDCG |
| 8 | McNamee, P., Mayfield, J. (2004). Character n-gram tokenization for European language text retrieval. *Information Retrieval*, 7, 73–97. | Lý do chọn char n-gram |
| 9 | Porter, M. F. (1980). An algorithm for suffix stripping. *Program*, 14(3), 130–137. | Stemming trên Cranfield |
| 10 | Cleverdon, C. (1967). The Cranfield tests on index language devices. *Aslib Proceedings*, 19(6), 173–194. | Cranfield |
| 11 | Efron, B., Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall. | CI bootstrap |
| 12 | Smucker, M. D., Allan, J., Carterette, B. (2007). A comparison of statistical significance tests for information retrieval evaluation. *CIKM '07*. | Bootstrap theo cặp trong đánh giá IR |
| 13 | Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830. | TfidfTransformer, TruncatedSVD |
| 14 | PyVi: Python Vietnamese Toolkit, phiên bản 0.1.1 (PyPI). | Tách từ tiếng Việt |
| 15 | GreenNode, *zalo-ai-legal-text-retrieval-vn* (Hugging Face), dựa trên Zalo AI Challenge 2021 – Legal Text Retrieval. | Ngữ liệu |

## Khung slide gợi ý

1. Bài toán và câu hỏi nghiên cứu; ví dụ một câu sạch cạnh 8 bản nhiễu (`data/zalo_legal/NoiseV2/xem_mau.csv`).
2. Dữ liệu: Zalo Legal, tách test/validation, NoiseV2 (bảng tỉ lệ lỗi trong `data/README.md`).
3. Chọn term: word với char, lý do, ví dụ A1, lọc DF.
4. Mô hình: 3 công thức, nguồn gốc, ví dụ A2/A3, chọn tham số trên validation.
5. Chỉ mục và xử lý query: ví dụ A4.
6. Kết quả: bảng nDCG@10 sạch và nhiễu; đường liều–đáp ứng hỗn hợp; so word với char kèm CI.
7. Ca tốt / ca xấu: B1, B2 (cơ chế viết tắt), B3/B4.
8. Cranfield: MAP/P/R/F1, tác dụng của stemming, vì sao thứ hạng khác Zalo.
9. Hạn chế và hướng tiếp theo.
