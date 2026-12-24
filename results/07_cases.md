# Ví dụ và ca tốt / ca xấu (tự sinh bởi src/07_cases.py)

## A. Ví dụ thật cho mục 2-4

Quy tắc chọn: câu ngắn nhất (theo số từ) mà cả 6 mô hình đều xếp đáp án hạng 1; bằng nhau lấy id nhỏ.

Câu hỏi `22ce1b2536e69a0f5b47aaafca52d4be`: **Lô hàng đóng gói sẵn là gì?**  
Đáp án: `21/2014/tt-bkhcn+3`

### A1. Chọn term

- Word (PyVi, bỏ stopword): ['lô', 'hàng', 'đóng_gói', 'sẵn', 'gì']
  - ngoài vocabulary (bị bỏ): không có
- Char n-gram 3-5: 42 n-gram, 41 khác nhau, 35 có trong vocabulary
  - 10 n-gram đầu: [' lô', 'lô ', ' lô ', ' hà', 'hàn', 'àng', 'ng ', ' hàn', 'hàng', 'àng ']
- Kích thước vocabulary sau lọc 2 <= DF <= 0,95N: word 16,498, char 111,181

### A2. BM25 từng term (word, tham số đã chọn trên validation)

k1 = 0.9, b = 0.75, N = 61,425, độ dài tài liệu đáp án = 534 term, độ dài trung bình = 188.8

| term | DF | IDF | TF trong tài liệu | đóng góp |
|---|---:|---:|---:|---:|
| lô | 553 | 4.709 | 10 | 7.374 |
| hàng | 6,355 | 2.269 | 32 | 4.041 |
| đóng_gói | 397 | 5.040 | 34 | 9.011 |
| sẵn | 329 | 5.228 | 31 | 9.293 |
| gì | 69 | 6.784 | 0 | 0.000 |
| **tổng** | | | | **29.719** |

### A3. VSM cùng cặp (cosine của TF-IDF đã chuẩn hóa)

| term | trọng số query | trọng số tài liệu | tích |
|---|---:|---:|---:|
| lô | 0.427 | 0.164 | 0.070 |
| hàng | 0.244 | 0.300 | 0.073 |
| đóng_gói | 0.451 | 0.589 | 0.266 |
| sẵn | 0.465 | 0.554 | 0.258 |
| gì | 0.581 | 0.000 | 0.000 |
| **cosine** | | | **0.667** |

### A4. Chỉ mục đảo ngược và xử lý query

Danh sách thẻ (postings) của term `sẵn` (đóng góp lớn nhất): DF = 329

- 5 thẻ đầu (tài liệu, TF): (`01/2011/tt-bnv+3`, 1), (`01/2011/tt-bnv+5`, 1), (`01/2011/tt-bnv+15`, 2), (`01/2014/tt-nhnn+5`, 1), (`01/2015/tt-nhnn+6`, 1)
- thẻ của tài liệu đáp án: (`21/2014/tt-bkhcn+3`, 31)

Xử lý query: với mỗi term của query, duyệt danh sách thẻ, cộng đóng góp vào điểm của tài liệu; xong thì lấy 100 tài liệu điểm cao nhất, bằng điểm xếp theo id.

Số tài liệu có điểm > 0: 7,110 / 61,425. Top 5 (word BM25):

| hạng | tài liệu | điểm |
|---:|---|---:|
| 1 | `21/2014/tt-bkhcn+3` (đáp án) | 29.719 |
| 2 | `19/2014/tt-bkhcn+12` | 28.815 |
| 3 | `21/2014/tt-bkhcn+5` | 28.014 |
| 4 | `21/2014/tt-bkhcn+4` | 21.993 |
| 5 | `21/2014/tt-bkhcn+25` | 21.852 |

## B. Ca tốt / ca xấu

### B1. Nhiễu làm word mất đáp án khỏi top 10, char vẫn giữ

Quy tắc: cùng mô hình, word sạch hạng <= 10 và word nhiễu > 10; char nhiễu <= 10.

| mô hình | v2_no_diacritics | v2_telex | v2_typo | v2_phonetic | v2_abbrev | v2_mixed_low | v2_mixed_medium | v2_mixed_high |
|---|---|---|---|---|---|---|---|---|
| vsm | 81 | 92 | 127 | 95 | 13 | 40 | 81 | 156 |
| bm25 | 84 | 71 | 105 | 92 | 17 | 30 | 63 | 155 |
| lsi | 77 | 86 | 121 | 85 | 15 | 43 | 72 | 139 |

Ví dụ (BM25, v2_mixed_high):

**`01191d25556225e3961e0b4a76567c07`** — sạch: Tòa gia đình có thẩm quyền xét xử các vụ án hình sự nào?  
v2_mixed_high: Yòa gia đìnhcó thẩm quyền xét xư3 ácc vụ án hình xự lào?  
lỗi: Tòa→Yòa (typo); đình→đình_ (typo); xử→xư3 (telex); các→ácc (typo); sự→xự (phonetic); nào?→lào? (phonetic); word term mất: ['tòa', 'gia_đình', 'có', 'xét_xử', 'hình_sự', 'nào']  

| mô hình | queries_clean | v2_mixed_high |
|---|---|---|
| word_vsm | 1 | 56 |
| word_bm25 | 1 | 67 |
| word_lsi | 1 | 44 |
| char_vsm | 4 | 1 |
| char_bm25 | 1 | 1 |
| char_lsi | 4 | 1 |

**`06506374409bcab7e71028a6fc6d8106`** — sạch: Bảo vệ bí mật nhà nước ngành văn hóa, thể thao, du lịch trong thông tin liên lạc và thông tin đại chúng được quy định như thế nào?  
v2_mixed_high: Baor vệ bí mât nhaf lước ngành van hóa, thể thao, du lịch trong thôbg tin niên lạc và thông tn đại chúng đc qđ như thế lào?  
lỗi: Bảo→Baor (telex); mật→mât (telex); nhà→nhaf (telex); nước→lước (phonetic); văn→van (telex); thông→thôbg (typo); liên→niên (phonetic); tin→tn (typo); được→đc (abbrev); quy định→qđ (abbrev); nào?→lào? (phonetic); word term mất: ['bảo_vệ', 'bí_mật', 'nhà_nước', 'văn_hóa', 'thông_tin', 'liên_lạc', 'thông_tin', 'được', 'quy_định', 'thế_nào']  

| mô hình | queries_clean | v2_mixed_high |
|---|---|---|
| word_vsm | 13 | - |
| word_bm25 | 1 | 20 |
| word_lsi | 6 | - |
| char_vsm | 5 | 96 |
| char_bm25 | 1 | 1 |
| char_lsi | 4 | 83 |

**`18884ae8002101e38a14606e57641b4c`** — sạch: Thời gian, địa điểm và trình tự thực hiện công khai tài sản chuyên dùng của các đơn vị thuộc Bộ Quốc phòng được quy định như thế nào?  
v2_mixed_high: Thời gian, địađiểm và trìn tự thực hiện coong khai tài san chyên ùdng cuar cát đơn vị thuộc Bộ Quốc phòmg đượt qđ như thế nào?  
lỗi: địa→địa_ (typo); trình→trìn (typo); công→coong (telex); sản→san (telex); chuyên→chyên (typo); dùng→ùdng (typo); của→cuar (telex); các→cát (phonetic); phòng→phòmg (typo); được→đượt (phonetic); quy định→qđ (abbrev); word term mất: ['địa_điểm', 'trình_tự', 'công_khai', 'tài_sản', 'chuyên_dùng', 'quốc_phòng', 'được', 'quy_định']  

| mô hình | queries_clean | v2_mixed_high |
|---|---|---|
| word_vsm | 1 | - |
| word_bm25 | 1 | - |
| word_lsi | 1 | - |
| char_vsm | 1 | 1 |
| char_bm25 | 1 | 1 |
| char_lsi | 1 | 1 |

### B2. Viết tắt: char mất đáp án, word vẫn giữ (ngược với B1)

Quy tắc: char sạch <= 10 và char abbrev > 10; word abbrev <= 10.

| mô hình | v2_no_diacritics | v2_telex | v2_typo | v2_phonetic | v2_abbrev | v2_mixed_low | v2_mixed_medium | v2_mixed_high |
|---|---|---|---|---|---|---|---|---|
| vsm | 17 | 10 | 5 | 8 | 14 | 10 | 13 | 8 |
| bm25 | 11 | 22 | 6 | 13 | 11 | 14 | 18 | 19 |
| lsi | 15 | 14 | 8 | 5 | 15 | 8 | 13 | 11 |

Đo cơ chế: so với câu sạch, mỗi bộ nhiễu làm mất / thêm bao nhiêu term (chỉ tính term có trong vocabulary).

| bộ | char n-gram mất | char n-gram mới | word term mất | word term mới | IDF TB của word term mất |
|---|---:|---:|---:|---:|---:|
| v2_abbrev | 19.9% | 3.8% | 19.4% | 13.4% | 3.68 |
| v2_typo | 16.2% | 3.6% | 30.3% | 18.6% | 4.45 |
| v2_no_diacritics | 18.2% | 14.4% | 28.2% | 29.9% | 4.47 |
| v2_telex | 18.1% | 11.6% | 28.0% | 22.6% | 4.42 |
| v2_phonetic | 15.3% | 9.1% | 27.5% | 21.4% | 4.47 |

Ví dụ (VSM, v2_abbrev):

**`0bb8e8fe1fbf4ef709266c0e93fd249b`** — sạch: Công an xã có thẩm quyền giải quyết khiếu nại đối với hành vi trái pháp luật  liên quan đến thi hành án hình sự hay không?  
v2_abbrev: ca xã có thẩm quyền giải quyết khiếu nại đv hành vi trái pháp luật liên quan đến thi hành án hình sự hay k?  
lỗi: Công an→ca (abbrev); đối với→đv (abbrev); không?→k? (abbrev); word term mất: ['công_an', 'đối_với', 'không']  

| mô hình | queries_clean | v2_abbrev |
|---|---|---|
| word_vsm | 2 | 2 |
| word_bm25 | 1 | 1 |
| word_lsi | 2 | 3 |
| char_vsm | 4 | 13 |
| char_bm25 | 1 | 1 |
| char_lsi | 5 | 18 |

**`9ebdbc7ce150db6176c943053b3776a9`** — sạch: Cơ quan nào có thẩm quyền chỉ định cơ sở khám chữa bệnh tâm thần cho người chấp hành án?  
v2_abbrev: cq nào có thẩm quyền chỉ định cs khám chữa bệnh tâm thần cho người chấp hành án?  
lỗi: Cơ quan→cq (abbrev); cơ sở→cs (abbrev); word term mất: ['cơ_quan', 'cơ_sở']  

| mô hình | queries_clean | v2_abbrev |
|---|---|---|
| word_vsm | 1 | 2 |
| word_bm25 | 6 | 6 |
| word_lsi | 2 | 5 |
| char_vsm | 6 | 24 |
| char_bm25 | 23 | 27 |
| char_lsi | 15 | 43 |

**`55c1356c0b0190aa67c9d02b78487edd`** — sạch: Có được Nhà nước hỗ trợ sửa chữa nhà tình nghĩa không?  
v2_abbrev: Có dc nn hỗ trợ sửa chữa nhà tình nghĩa không?  
lỗi: được→dc (abbrev); Nhà nước→nn (abbrev); word term mất: ['được', 'nhà_nước']  

| mô hình | queries_clean | v2_abbrev |
|---|---|---|
| word_vsm | 1 | 3 |
| word_bm25 | 1 | 2 |
| word_lsi | 1 | 1 |
| char_vsm | 9 | 28 |
| char_bm25 | 6 | 9 |
| char_lsi | 1 | 9 |

### B3. Câu sạch, word BM25 đưa tài liệu khác lên hạng 1 (đáp án ở hạng 2-10)

316 / 788 câu. Tài liệu hạng 1 có thể cũng trả lời được câu hỏi (đáp án bị thiếu) hoặc thật sự sai: **cần người đọc xác nhận**.

**`03b4911c57d7f2b6ab0f1aaac57628f6`** Đi xe máy chuyển hướng không nhường quyền đi trước cho người đi bộ bị phạt bao nhiêu? (đáp án hạng 2)

- hạng 1: `100/2019/nđ-cp+7` **Điều 7. Xử phạt người điều khiển máy kéo, xe máy chuyên dùng (sau đây gọi chung là xe) vi phạm quy tắc giao thông đường bộ** 1. Phạt tiền từ 100.000 đồng đến 200.000 đồng đối với người điều khiển xe thực hiện một trong các hành vi vi phạm sau đây:
a) Không chấp hành hiệu lệnh, chỉ dẫn của biển báo hiệu, vạch kẻ đường, trừ các hành vi vi phạm quy định tại điểm a, điểm b, điểm c, điểm d, điểm đ, điểm e khoản 2; điểm a, điểm…
- đáp án: `100/2019/nđ-cp+6` **Điều 6. Xử phạt người điều khiển xe mô tô, xe gắn máy (kể cả xe máy điện), các loại xe tương tự xe mô tô và các loại xe tương tự xe gắn máy vi phạm quy tắc giao thông đường bộ** 1. Phạt tiền từ 100.000 đồng đến 200.000 đồng đối với người điều khiển xe thực hiện một trong các hành vi vi phạm sau đây:
a) Không chấp hành hiệu lệnh, chỉ dẫn của biển báo hiệu, vạch kẻ đường, trừ các hành vi vi phạm quy định tại điểm c, điểm đ, điểm e, điểm h khoản 2; điểm d, điểm g, điểm i, điểm…

**`04bbfe37cfa4ee0150a5d809972d3fa7`** Tài xế xe khách không đóng cửa lên xuống khi xe đang chạy bị phạt bao nhiêu tiền? (đáp án hạng 2)

- hạng 1: `100/2019/nđ-cp+32` **Điều 32. Xử phạt hành khách đi xe vi phạm quy định về trật tự an toàn giao thông** 1. Phạt tiền từ 50.000 đồng đến 100.000 đồng đối với một trong các hành vi vi phạm sau đây:
a) Không chấp hành hướng dẫn của lái xe, nhân viên phục vụ trên xe về các quy định bảo đảm trật tự, an toàn giao thông;
b) Gây mất trật tự trên xe.
2. Phạt tiền từ 300.000 đồng đến 400.000 đồng đối với một tr…
- đáp án: `100/2019/nđ-cp+23` **Điều 23. Xử phạt người điều khiển xe ô tô chở hành khách, ô tô chở người và các loại xe tương tự xe ô tô chở hành khách, chở người vi phạm quy định về vận tải đường bộ** 1. Phạt tiền từ 100.000 đồng đến 200.000 đồng đối với một trong các hành vi vi phạm sau đây:
a) Không hướng dẫn hành khách đứng, nằm, ngồi đúng vị trí quy định trong xe;
b) Không mặc đồng phục, không đeo thẻ tên của lái xe theo quy định.
2. Phạt tiền từ 400.000 đồng đến 600.000 đồng trên mỗi người v…

**`060043a22a715431fe31079853bf546b`** Đình chỉ hoạt động KCB do sai sót chuyên môn kỹ thuật trong quân đội được quy định như thế nào? (đáp án hạng 2)

- hạng 1: `35/2013/tt-byt+6` **Điều 6. Các trường hợp người hành nghề bị đình chỉ một phần hoặc toàn bộ hoạt động chuyên môn do sai sót chuyên môn kỹ thuật** 1. Người hành nghề vi phạm một trong các quy định tại Khoản 1 Điều 73 Luật khám bệnh, chữa bệnh nhưng chưa gây hậu quả nghiêm trọng đến sức khỏe, tính mạng người bệnh đến mức phải bị thu hồi chứng chỉ hành nghề theo quy định tại Điểm d Khoản 1 Điều 29 của Luật khám bệnh, chữa bệnh thì bị đình chỉ mộ…
- đáp án: `50/2019/nđ-cp+28` **Điều 28. Các trường hợp người hành nghề khám bệnh, chữa bệnh bị đình chỉ hoạt động chuyên môn do sai sót chuyên môn kỹ thuật** 1. Người hành nghề khám bệnh, chữa bệnh thuộc một trong các trường hợp quy định tại khoản 1 Điều 73 Luật khám bệnh, chữa bệnh; hoặc không thực hiện đúng trách nhiệm được quy định tại khoản 2 Điều 5 Nghị định này nhưng chưa gây hậu quả nghiêm trọng đến mức phải bị thu hồi chứng chỉ hành nghề theo quy…

**`06c5f6e00e04dce47b0369e5b7af6881`** Mức phạt đối với hành vi xây dựng chương trình đào tạo các trình độ của giáo dục đại học không đúng quy định là bao nhiêu? (đáp án hạng 2)

- hạng 1: `04/2021/nđ-cp+24` **Điều 24. Vi phạm quy định về sử dụng nhà giáo** 1. Phạt tiền đối với hành vi sử dụng nhà giáo không đủ điều kiện, tiêu chuẩn theo các mức phạt sau:
a) Phạt tiền từ 5.000.000 đồng đến 10.000.000 đồng đối với vi phạm ở cơ sở giáo dục mầm non, cơ sở giáo dục phổ thông, cơ sở giáo dục thường xuyên;
b) Phạt tiền từ 10.000.000 đồng đến 20.000.000 đồng …
- đáp án: `04/2021/nđ-cp+11` **Điều 11. Vi phạm quy định về thời lượng, nội dung, chương trình giáo dục** 1. Phạt tiền từ 1.000.000 đồng đến 3.000.000 đồng đối với hành vi không lập đủ hồ sơ, sổ sách theo quy định hoặc không sử dụng thiết bị dạy học đã được trang bị theo quy định.
2. Phạt cảnh cáo hoặc phạt tiền đối với hành vi không dạy đủ số tiết hoặc khối lượng học tập trong chương trình giáo dục của…

**`0776a18da410a2152443bddf1f2af792`** Cá nhân có hành vi không đăng ký hợp đồng cá nhân tại cơ quan nhà nước có thẩm quyền về làm việc ở nước ngoài được quy định như thế nào? (đáp án hạng 2)

- hạng 1: `28/2020/nđ-cp+42` **Điều 42. Vi phạm quy định về đăng ký hợp đồng, báo cáo việc đưa người lao động đi làm việc ở nước ngoài** 1. Phạt tiền từ 5.000.000 đồng đến 10.000.000 đồng đối với hành vi không báo cáo định kỳ, đột xuất hoặc báo cáo không trung thực về hoạt động đưa người lao động Việt Nam đi làm việc ở nước ngoài theo quy định của pháp luật.
2. Phạt tiền đối với hành vi đưa người lao động Việt Nam đi làm việc ở nước …
- đáp án: `28/2020/nđ-cp+47` **Điều 47. Vi phạm của người lao động đi làm việc ở nước ngoài và một số đối tượng liên quan khác** 1. Phạt tiền từ 2.000.000 đồng đến 5.000.000 đồng đối với người lao động có hành vi không đăng ký hợp đồng cá nhân tại cơ quan nhà nước có thẩm quyền theo quy định.
2. Phạt tiền từ 80.000.000 đồng đến 100.000.000 đồng đối với một trong các hành vi sau đây:
a) Ở lại nước ngoài trái phép sau khi hết h…

### B4. Câu sạch mà cả 6 mô hình đều thất bại

Không mô hình nào đưa đáp án vào top 10: 62 câu; không vào cả top 100: 9 câu.

**`0756ed4bcff506bf99f9fabbd0532727`** Năm 2020, mức phạt cho hành vi quẹt chân chống xuống đường được quy định như thế nào?

- word BM25 hạng 1: `29/2020/tt-btc+3` **Điều 3. Nguyên tắc xác định mức phạt tiền** Nguyên tắc xác định mức phạt tiền cụ thể đối với các hành vi vi phạm hành chính trong lĩnh vực quản lý, sử dụng tài sản công quy định tại Mục 1, Mục 2, Mục 3, Mục 4 Chương II Nghị định số 63/2019/NĐ-CP như sau:
1. Mức phạt tiền cụ thể đối với một hành vi vi phạm hành chính không có tình tiết tăng nặ…
- đáp án: `100/2019/nđ-cp+6` **Điều 6. Xử phạt người điều khiển xe mô tô, xe gắn máy (kể cả xe máy điện), các loại xe tương tự xe mô tô và các loại xe tương tự xe gắn máy vi phạm quy tắc giao thông đường bộ** 1. Phạt tiền từ 100.000 đồng đến 200.000 đồng đối với người điều khiển xe thực hiện một trong các hành vi vi phạm sau đây:
a) Không chấp hành hiệu lệnh, chỉ dẫn của biển báo hiệu, vạch kẻ đường, trừ các hành vi vi phạm quy định tại điểm c, điểm đ, điểm e, điểm h khoản 2; điểm d, điểm g, điểm i, điểm…

**`0cf099d969541a40ebe20325e5f6b5a2`** Hồ sơ thành lập quán karaoke bao gồm những gì?

- word BM25 hạng 1: `77/2013/nđ-cp+10` **Điều 10. Chuyển địa điểm cấm hút thuốc lá trong nhà có nơi dành riêng cho người hút thuốc lá thành địa điểm cấm hút thuốc lá hoàn toàn trong nhà** 1. Bộ Y tế chủ trì, phối hợp với các Bộ, ngành, địa phương có liên quan tổ chức theo dõi thi hành và đánh giá việc thực hiện quy định về địa điểm cấm hút thuốc lá trong nhà có nơi dành riêng cho người hút thuốc lá và đề xuất Chính phủ quy định chuyển thành địa điểm cấm hút thuốc lá hoàn toàn trong n…
- đáp án: `54/2019/nđ-cp+10` **Điều 10. Hồ sơ đề nghị cấp Giấy phép đủ điều kiện kinh doanh** 1. Đơn đề nghị cấp Giấy phép đủ điều kiện kinh doanh (theo Mẫu số 01 tại Phụ lục ban hành kèm theo Nghị định này).
2. Bản sao có chứng thực hoặc bản sao có xuất trình bản chính để đối chiếu Giấy chứng nhận đủ điều kiện về an ninh, trật tự.

**`165bf4f69b7fefb100a2305bc8982dd1`** Từ tháng 7/2020, các trường của  cơ quan nhà nước sẽ thực hiện nhiệm vụ gì?

- word BM25 hạng 1: `69/2017/tt-btc+6` **Điều 6. Chi tiêu mới** Chi tiêu mới là nhu cầu chi ngân sách nhà nước của cơ quan, đơn vị được xem xét tại thời điểm lập kế hoạch tài chính - ngân sách nhà nước 03 năm và áp dụng cho cả thời gian 03 năm kế hoạch để thực hiện các nhiệm vụ, hoạt động, chế độ, chính sách mới theo quy định tại khoản 7 Điều 3 Nghị định số 45/2…
- đáp án: `43/2019/qh14+48` **Điều 48. Trường của cơ quan nhà nước, tổ chức chính trị, tổ chức chính trị - xã hội, lực lượng vũ trang nhân dân** 1. Trường của cơ quan nhà nước, tổ chức chính trị, tổ chức chính trị - xã hội có nhiệm vụ đào tạo, bồi dưỡng cán bộ, công chức, viên chức. Trường của lực lượng vũ trang nhân dân có nhiệm vụ đào tạo, bồi dưỡng sĩ quan, hạ sĩ quan, quân nhân chuyên nghiệp và công nhân quốc phòng; bồi dưỡng cán bộ lãnh…

### B5. Câu sạch: word VSM xếp đáp án hạng 1, word LSI để rơi khỏi top 10

3 / 788 câu. Tỉ lệ câu có chữ số (số hiệu, năm, mức tiền): 0% trong nhóm này, 11% trên toàn bộ.

- `92de66681a3dbcb6e59b5be351faa3b3` Mức phạt khi đỗ xe ô tô ngược với chiều lưu thông của làn đường ? (LSI hạng 58)
- `aa1d906e54eb708c2e90ee572a166178` Khoản tổn thất thực tế của từng loại hàng tồn kho không thu hồi được sau khi xử lý được quy định như thế nào? (LSI hạng 11)
- `b114e715bc6637deea1f3f62c45fd0fc` Các chế độ chính sách dành cho công nhân công an thôi việc? (LSI hạng 17)

### B6. Ca tốt: cả 6 mô hình xếp đáp án hạng 1 ở câu sạch lẫn nhiễu nặng (v2_mixed_high)

24 / 788 câu.

**`022efaa28028fefe4269734c7b7a2cc6`** — sạch: Mức điều chỉnh giá dịch vụ cất cánh, hạ cánh tàu bay đối với hãng hàng không Việt Nam lần đầu tiên tham gia khai thác là bao nhiêu?  
v2_mixed_high: Mứt điều chỉnh giá dv cất cánh, hạ cánh tauf bay đv hãmg hàng không vn làn đầu tiên tham gia khai thát là bo nhiêu?  
lỗi: Mức→Mứt (phonetic); dịch vụ→dv (abbrev); tàu→tauf (telex); đối với→đv (abbrev); hãng→hãmg (typo); Việt Nam→vn (abbrev); lần→làn (telex); thác→thát (phonetic); bao→bo (typo); word term mất: ['mức', 'dịch_vụ', 'tàu_bay', 'đối_với', 'hãng', 'việt', 'nam', 'lần', 'khai_thác', 'bao_nhiêu']  

| mô hình | queries_clean | v2_mixed_high |
|---|---|---|
| word_vsm | 1 | 1 |
| word_bm25 | 1 | 1 |
| word_lsi | 1 | 1 |
| char_vsm | 1 | 1 |
| char_bm25 | 1 | 1 |
| char_lsi | 1 | 1 |

**`22ce1b2536e69a0f5b47aaafca52d4be`** — sạch: Lô hàng đóng gói sẵn là gì?  
v2_mixed_high: Lô hàbg đóng góo sẵn là j?  
lỗi: hàng→hàbg (typo); gói→góo (typo); gì?→j? (abbrev); word term mất: ['hàng', 'đóng_gói', 'gì']  

| mô hình | queries_clean | v2_mixed_high |
|---|---|---|
| word_vsm | 1 | 1 |
| word_bm25 | 1 | 1 |
| word_lsi | 1 | 1 |
| char_vsm | 1 | 1 |
| char_bm25 | 1 | 1 |
| char_lsi | 1 | 1 |

**`24695ba9849ffd12689624de2e8d43a2`** — sạch: Cơ quan cấp giấy tờ xuất nhập cảnh được quyền khai thác các thông tin gì trong cơ sở dữ liệu quốc gia về xuất nhập cảnh?  
v2_mixed_high: Cơ quan cấp dấy tờ xuất nhâp cảnhđc quyền khai thác các tt j trg cơ xở dữ liệu qg về xuất nhập cảnh?  
lỗi: giấy→dấy (phonetic); nhập→nhâp (telex); cảnh→cảnh_ (typo); được→đc (abbrev); thông tin→tt (abbrev); gì→j (abbrev); trong→trg (abbrev); sở→xở (phonetic); quốc gia→qg (abbrev); word term mất: ['giấy_tờ', 'được', 'thông_tin', 'gì', 'trong', 'cơ_sở', 'quốc_gia']  

| mô hình | queries_clean | v2_mixed_high |
|---|---|---|
| word_vsm | 1 | 1 |
| word_bm25 | 1 | 1 |
| word_lsi | 1 | 1 |
| char_vsm | 1 | 1 |
| char_bm25 | 1 | 1 |
| char_lsi | 1 | 1 |

