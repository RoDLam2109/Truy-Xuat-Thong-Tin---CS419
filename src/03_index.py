"""
03 - Lập chỉ mục: đổi corpus thành ma trận (hàng = tài liệu, cột = term).

Vào:  out/01_normalized/corpus.jsonl (nhánh char), out/02_terms/corpus.jsonl (nhánh word, syllable)
      out/02_terms/vocab_{word,syllable,char}.json
Ra:   out/03_index/{word,syllable,char}/
        counts.npz    TF(t, d): số lần term t xuất hiện trong tài liệu d  -> BM25
        tfidf.npz     TF x IDF, mỗi hàng chuẩn hóa về độ dài 1            -> VSM, LSI
        idf.npy       IDF(t) = ln((1 + N) / (1 + DF(t))) + 1, dùng lại cho query
      out/03_index/doc_ids.json   hàng thứ i là tài liệu nào
"""
import importlib
import json
from array import array
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer

terms_step = importlib.import_module("02_terms")
char_terms = terms_step.char_terms
KINDS = ("word", "syllable", "char")  # các cách tách term được lập chỉ mục

ROOT = Path(__file__).resolve().parents[1]
NORMALIZED = ROOT / "out/01_normalized"
TERMS = ROOT / "out/02_terms"
DST = ROOT / "out/03_index"


def load_vocab(kind):
    """term -> số thứ tự cột"""
    vocab = json.loads((TERMS / f"vocab_{kind}.json").read_text(encoding="utf-8"))
    return {term: i for i, term in enumerate(sorted(vocab))}


def load_terms(kind, name):
    """Sinh lần lượt (id, các term) của từng dòng trong file `name`."""
    path = (NORMALIZED if kind == "char" else TERMS) / name
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            yield row["id"], char_terms(row["text"]) if kind == "char" else row[terms_step.FIELDS[kind]]


def count_matrix(docs, vocab):
    """Đếm TF. Ma trận thưa (CSR): chỉ lưu các ô khác 0. Term ngoài vocabulary bị bỏ."""
    values, columns, row_ends = array("f"), array("i"), array("q", [0])
    for terms in docs:
        tf = Counter(vocab[t] for t in terms if t in vocab)
        for column in sorted(tf):
            columns.append(column)
            values.append(tf[column])
        row_ends.append(len(columns))
    return sparse.csr_matrix(
        (np.frombuffer(values, np.float32), np.frombuffer(columns, np.int32),
         np.frombuffer(row_ends, np.int64)),
        shape=(len(row_ends) - 1, len(vocab)))


def main():
    for kind in KINDS:
        ids = []

        def docs():
            for doc_id, terms in load_terms(kind, "corpus.jsonl"):
                ids.append(doc_id)
                yield terms

        counts = count_matrix(docs(), load_vocab(kind))
        transformer = TfidfTransformer()
        tfidf = transformer.fit_transform(counts)
        out = DST / kind
        out.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(out / "counts.npz", counts)
        sparse.save_npz(out / "tfidf.npz", tfidf)
        np.save(out / "idf.npy", transformer.idf_)
        (DST / "doc_ids.json").write_text(json.dumps(ids, ensure_ascii=False), encoding="utf-8")
        print(f"{kind}: {counts.shape[0]} tài liệu x {counts.shape[1]} term, "
              f"{counts.nnz} ô khác 0 ({counts.nnz / np.prod(counts.shape, dtype=float):.2%})", flush=True)


if __name__ == "__main__": 
    # "lạ" không có trong vocabulary nên bị bỏ; tài liệu rỗng vẫn giữ một hàng toàn 0
    demo = count_matrix([["phạt", "xe", "phạt", "lạ"], []], {"phạt": 0, "xe": 1})
    assert demo.toarray().tolist() == [[2, 1], [0, 0]]
    main()

"""
Nhận vào:
- out/02_terms/corpus.jsonl: từ đã tách (nhánh word)
- out/01_normalized/corpus.jsonl: văn bản đã chuẩn hóa, để cắt mảnh ký tự (nhánh char)
- vocab_word.json, vocab_char.json: danh sách term được giữ

Cho ra (trong out/03_index/, word và char mỗi nhánh một bộ):
- counts.npz: mỗi term xuất hiện mấy lần trong mỗi tài liệu
- tfidf.npz: số lần đó nhân với độ hiếm của term (IDF), rồi đưa mỗi hàng về độ dài 1
- idf.npy: độ hiếm của từng term, để dùng lại cho query
- doc_ids.json: hàng thứ i là tài liệu nào (dùng chung cho cả hai nhánh)

chữ + vocabulary  →  đếm TF  →  nhân IDF  →  lưu ma trận

                  vocab_word.json  →  các CỘT
                  ┌───────────────────────┐
                    phạt    xe    ô_tô
corpus    tài liệu 1   2     1      0
.jsonl    tài liệu 2   0     0      3
  ↓          ↑                ↑
các HÀNG     id               Ô = số lần term xuất hiện trong tài liệu

01_normalized/corpus.jsonl   {"id": "...", "text": "xe ô tô của tôi"}          ← câu nguyên vẹn
02_terms/corpus.jsonl        {"id": "...", "words": ["xe", "ô_tô", "tôi"]}     ← đã tách từz

Mỗi ô cho biết một term quan trọng đến đâu trong một tài liệu. Có hai bảng, lưu hai loại số:

- counts.npz lưu TF: số lần term xuất hiện trong tài liệu.
- tfidf.npz lưu TF-IDF: số lần đó nhân với độ hiếm của term, rồi chia cho độ dài của cả hàng.

Ví dụ thật: tài liệu 100/2019/nđ-cp+5

Đây là đáp án đúng của câu "Mức phạt khi quay đầu xe ô tô trên đường cao tốc".

┌───────────────┬─────────────┬───────┬──────────┬────────────────────┐
│     Term      │ TF (counts) │  IDF  │ TF × IDF │ Số lưu trong tfidf │
├───────────────┼─────────────┼───────┼──────────┼────────────────────┤
│ xe            │         169 │ 4.864 │   822.01 │             0.6903 │
├───────────────┼─────────────┼───────┼──────────┼────────────────────┤
│ đường_cao_tốc │           9 │ 7.451 │    67.06 │             0.0563 │
├───────────────┼─────────────┼───────┼──────────┼────────────────────┤
│ quy_định      │          49 │ 1.297 │    63.57 │             0.0534 │
├───────────────┼─────────────┼───────┼──────────┼────────────────────┤
│ phạt          │          11 │ 3.846 │    42.30 │             0.0355 │
├───────────────┼─────────────┼───────┼──────────┼────────────────────┤
│ thuế          │           0 │ 4.143 │        0 │          không lưu │
└───────────────┴─────────────┴───────┴──────────┴────────────────────┘

Cách tính cho xe:

TF × IDF          = 169 × 4.864 = 822.01
độ dài cả hàng    = căn( tổng bình phương mọi TF × IDF trong hàng ) = 1190.79
số lưu            = 822.01 / 1190.79 = 0.6903

Đọc bảng này thế nào

- đường_cao_tốc chỉ xuất hiện 9 lần nhưng nặng hơn quy_định xuất hiện 49 lần, vì nó hiếm hơn nhiều (96 tài liệu so với 45.623).
- xe chiếm điểm áp đảo vì lặp tới 169 lần. Đây là điểm yếu của TF-IDF: lặp càng nhiều thì điểm càng tăng. BM25 khắc phục bằng cách cho điểm tăng chậm dần.
- Chia cho độ dài hàng để tài liệu dài không được lợi chỉ vì có nhiều chữ.
"""