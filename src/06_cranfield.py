"""
06 - Kiểm chứng trên Cranfield: bộ ngữ liệu chuẩn tiếng Anh, 1.400 tài liệu khí động học, 225 câu hỏi,
     trung bình 7,2 tài liệu đúng mỗi câu. Chạy 6 mô hình trên câu hỏi sạch, chấm MAP, P, R, F1.

Dùng lại nguyên các bước của Zalo, chỉ thay bước tách từ (PyVi chỉ dành cho tiếng Việt):
  word  chữ thường -> bỏ ký tự không phải chữ cái -> tách theo khoảng trắng
        -> bỏ stopword tiếng Anh (danh sách ENGLISH_STOP_WORDS của scikit-learn) -> Porter stemming
        Tiếng Anh biến hình (flow, flows, flowing) nên cần stemming; tiếng Việt không biến hình nên không cần.
  char  01.normalize rồi 02.char_terms như Zalo
  word_nostem  như word nhưng không stemming, để thấy stemming đóng góp bao nhiêu
  Lọc DF, TF-IDF, VSM/BM25/LSI, top 100, chấm điểm: dùng lại hàm của 02-05.

Tham số: Cranfield không có tập validation riêng, chỉnh theo 225 câu này là chỉnh trên test.
  Nên chốt trước khi có kết quả nào và không sửa theo kết quả (PARAMS).

Vào:  data/cranfield/raw/ (tự tải nếu chưa có, kiểm tra SHA-256)
Ra:   out/06_cranfield/results.csv     điểm trung bình của 6 mô hình
      out/06_cranfield/per_query.csv   điểm từng câu
"""
import csv
import hashlib
import importlib
import re
import urllib.request
from collections import Counter

import numpy as np
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfTransformer

normalize = importlib.import_module("01_normalize").normalize
terms = importlib.import_module("02_terms")
index = importlib.import_module("03_index")
models = importlib.import_module("04_models")
evaluate = importlib.import_module("05_evaluate")

RAW = index.ROOT / "data/cranfield/raw"
OUT = index.ROOT / "out/06_cranfield"
SOURCE = "https://raw.githubusercontent.com/oussbenk/cranfield-trec-dataset/master/"
SHA256 = {
    "cran.all.1400.xml": "369eb64e59d855b62463832f1338f471cede578571ee7fb33e3592a2a138ff47",
    "cran.qry.xml": "b609a59e980857ba59d098f33433822a5c200bcf6836a320babf2b1a5e7545eb",
    "cranqrel.trec.txt": "98a13b4913d61a02690725aee7ac4f6a1979c13fc9088ad9b4a81be58b1a6f11",
}
# BM25: giá trị mặc định phổ biến. LSI: 1.400 tài liệu nên không dùng được 1536/2048 chiều của Zalo;
# 200 chiều nằm trong khoảng thường dùng 100-300 cho kho cỡ này.
PARAMS = {"vsm": {}, "bm25": {"k1": 1.2, "b": 0.75}, "lsi": {"dim": 200}}
stem = PorterStemmer().stem


def read_raw(name):
    path = RAW / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Tải {name}...")
        urllib.request.urlretrieve(SOURCE + name, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256[name]:
        raise ValueError(f"{path}: SHA-256 không khớp bản gốc, xóa file rồi chạy lại để tải lại")
    return path.read_text(encoding="utf-8")


def load():
    """Trả về (tài liệu id -> nội dung, câu hỏi id -> nội dung, câu hỏi -> tập tài liệu đúng)."""
    docs = {}
    for block in re.findall(r"<doc>(.*?)</doc>", read_raw("cran.all.1400.xml"), re.S):
        field = lambda tag: " ".join(re.search(rf"<{tag}>(.*?)</{tag}>", block, re.S)[1].split())
        title, text = field("title"), field("text")
        docs[field("docno")] = text if text.startswith(title) else f"{title} {text}"  # text thường đã mở đầu bằng title
    # qrels đánh số câu hỏi theo thứ tự 1..225, không theo <num> (nhảy cóc tới 365)
    queries = {str(i): " ".join(q.split()) for i, q in enumerate(
        re.findall(r"<title>(.*?)</title>", read_raw("cran.qry.xml"), re.S), 1)}
    qrels = {}
    for line in read_raw("cranqrel.trec.txt").splitlines():
        qid, _, doc, rel = line.split()
        if int(rel) > 0:  # 0 là "không liên quan"
            qrels.setdefault(qid, set()).add(doc)
    assert len(docs) == 1400 and len(queries) == 225 and qrels.keys() <= queries.keys()
    assert all(d in docs for rel in qrels.values() for d in rel)
    return docs, queries, qrels


def word_terms(text, stemming=True):
    words = [w for w in re.sub(r"[^a-z\s]", " ", text.lower()).split() if w not in ENGLISH_STOP_WORDS]
    return [stem(w) for w in words] if stemming else words


def extract(kind, text):
    if kind == "char":
        return list(terms.char_terms(normalize(text)))
    return word_terms(text, stemming=kind == "word")


def build_index(doc_terms):
    """Như 02 (lọc DF trên corpus) + 03 (đếm TF, TF-IDF), giữ trong bộ nhớ."""
    df = Counter(t for ts in doc_terms for t in set(ts))
    kept = sorted(t for t, d in df.items() if terms.MIN_DF <= d <= terms.MAX_DF * len(doc_terms))
    vocab = {t: i for i, t in enumerate(kept)}
    counts = index.count_matrix(doc_terms, vocab)
    transformer = TfidfTransformer()
    tfidf = transformer.fit_transform(counts).astype(np.float32)
    return {"counts": counts, "tfidf": tfidf, "idf": transformer.idf_.astype(np.float32)}, vocab


def main():
    docs, queries, qrels = load()
    qids = [q for q in queries if q in qrels]  # chỉ chấm câu có đáp án
    doc_ids = list(docs)
    id_order = np.argsort(np.argsort(doc_ids))
    OUT.mkdir(parents=True, exist_ok=True)
    results, per_query = [], []
    for kind in ("word", "char", "word_nostem"):
        idx, vocab = build_index([extract(kind, t) for t in docs.values()])
        query_tf = index.count_matrix([extract(kind, queries[q]) for q in qids], vocab)
        print(f"{kind}: {len(docs)} tài liệu x {len(vocab)} term", flush=True)
        for model, params in PARAMS.items():
            matrix, to_vector = models.build(model, idx, **params)
            ranked = models.rank(matrix, to_vector(query_tf), doc_ids, id_order)
            scores = np.array([evaluate.score(r, qrels[q]) for q, r in zip(qids, ranked)])
            per_query += [[f"{kind}_{model}", q, *v] for q, v in zip(qids, scores.tolist())]
            results.append([f"{kind}_{model}", *scores.mean(axis=0).tolist()])

    for name, header, rows in (("results.csv", ["model", *evaluate.METRICS], results),
                               ("per_query.csv", ["model", "query-id", *evaluate.METRICS], per_query)):
        with (OUT / name).open("w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows([header, *rows])
    print(f"\n{len(qids)} câu hỏi, tham số {PARAMS}")
    print(f"{'model':<17}" + "".join(f"{m:>9}" for m in evaluate.METRICS))
    for model, *values in results:
        print(f"{model:<17}" + "".join(f"{v:>9.4f}" for v in values))


if __name__ == "__main__":
    assert word_terms("Flowing flows, of the WING-tip 25.") == ["flow", "flow", "wing", "tip"]
    assert word_terms("Flowing flows", stemming=False) == ["flowing", "flows"]
    main()
