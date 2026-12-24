"""
04 - Ba mô hình truy xuất: VSM, BM25, LSI. Chọn hyperparameter trên validation sạch, rồi chạy trên test.

Cả ba đều chấm điểm theo một cách: điểm(q, d) = tổng theo từng cột của q[cột] x d[cột].
Chúng chỉ khác nhau ở con số đặt trong vector tài liệu d và vector query q:

           vector tài liệu d                          vector query q
  VSM      TF-IDF, độ dài 1                           TF-IDF, độ dài 1
  BM25     trọng số BM25 (TF bão hòa, trừ bài dài)    1 nếu có term, 0 nếu không
  LSI      TF-IDF nén còn k chiều bằng SVD, độ dài 1  nén bằng đúng SVD đó, độ dài 1

Chọn hyperparameter: chỉ dùng queries_val.jsonl và qrels_val.tsv, không nhìn câu nhiễu hay test.
  BM25 thử mọi cặp k1 x b, LSI thử từng số chiều; mỗi cách tách term chọn riêng, lấy nDCG@10 cao nhất.
  LSI: số chiều lớn hơn chỉ được chọn nếu nDCG@10 tăng hơn MIN_GAIN, vì tốn thời gian tính hơn.
  VSM không có hyperparameter.

Vào:  out/03_index/, query đã tách ở out/01_normalized (char) và out/02_terms (word, syllable),
      data/zalo_legal/qrels_val.tsv
Ra:   out/04_tune/{word,syllable,char}_{bm25,lsi}.csv   điểm validation của từng giá trị thử
      out/04_tune/best.json                     hyperparameter được chọn
      out/04_rankings/{word,syllable,char}_{vsm,bm25,lsi}/<bộ query>.jsonl   test sạch và 8 bộ nhiễu
      mỗi dòng {"id": query, "docs": [tối đa 100 tài liệu, điểm cao đứng trước]}
"""
import csv
import importlib
import json
import time
from pathlib import Path
from statistics import mean

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

index = importlib.import_module("03_index")
evaluate = importlib.import_module("05_evaluate")

OUT = index.ROOT / "out"
VAL = "queries_val.jsonl"
TEST = ["queries_clean.jsonl"] + [f"NoiseV2/test/v2_{name}.jsonl" for name in (
    "no_diacritics", "telex", "typo", "phonetic", "abbrev", "mixed_low", "mixed_medium", "mixed_high")]
GRID = {
    "bm25": [{"k1": k1, "b": b} for k1 in (0.6, 0.9, 1.2, 1.5, 1.8, 2.1) for b in (0.3, 0.45, 0.6, 0.75, 0.9, 1.0)],
    "lsi": [{"dim": dim} for dim in (64, 128, 256, 512, 768, 1024, 1536, 2048)],
}
MIN_GAIN = {"bm25": 0, "lsi": 0.001}
SEED = 42
TOP_K, BATCH = 100, 64


def load_index(kind):
    folder = index.DST / kind
    return {"counts": sparse.load_npz(folder / "counts.npz"),
            "tfidf": sparse.load_npz(folder / "tfidf.npz").astype(np.float32),
            "idf": np.load(folder / "idf.npy").astype(np.float32)}


def bm25_weights(counts, k1, b):
    """IDF(t) x TF x (k1 + 1) / (TF + k1 x (1 - b + b x độ dài d / độ dài trung bình))"""
    n_docs, n_terms = counts.shape
    df = np.bincount(counts.indices, minlength=n_terms).astype(np.float32)
    idf = np.log1p((n_docs - df + 0.5) / (df + 0.5))
    length = np.asarray(counts.sum(axis=1), dtype=np.float32).ravel()
    penalty = np.repeat(k1 * (1 - b + b * length / length.mean()), np.diff(counts.indptr))
    tf = counts.data
    weights = tf * (k1 + 1) / (tf + penalty) * idf[counts.indices]
    return sparse.csr_matrix((weights.astype(np.float32), counts.indices, counts.indptr), counts.shape)


def build(model, idx, k1=None, b=None, dim=None):
    """Trả về (ma trận tài liệu, hàm đổi TF của query thành vector query)."""
    if model == "bm25":
        return bm25_weights(idx["counts"], k1, b), lambda tf: tf.sign()

    def tfidf(tf):
        return normalize(tf.multiply(idx["idf"]).tocsr())

    if model == "vsm":
        return idx["tfidf"], tfidf
    svd = TruncatedSVD(dim, n_iter=3, random_state=SEED)  # chỉ fit trên corpus
    return normalize(svd.fit_transform(idx["tfidf"])), lambda tf: normalize(svd.transform(tfidf(tf)))


def top_k(scores, id_order, k=TOP_K):
    """Hàng của k tài liệu điểm cao nhất, bỏ điểm <= 0. Bằng điểm thì xếp theo ID tài liệu."""
    k = min(k, np.count_nonzero(scores > 0))
    if k == 0:
        return []
    cutoff = np.partition(scores, -k)[-k]
    best = np.flatnonzero(scores >= cutoff)
    return best[np.lexsort((id_order[best], -scores[best]))][:k]


def rank(docs, vectors, doc_ids, id_order):
    """Danh sách tài liệu đã xếp hạng cho từng hàng của `vectors`."""
    inverted = docs.T.tocsr() if sparse.issparse(docs) else docs.T  # hàng = term: chỉ mục đảo ngược
    for start in range(0, vectors.shape[0], BATCH):
        scores = vectors[start:start + BATCH] @ inverted
        if sparse.issparse(scores):
            scores = scores.toarray()
        for row in scores:
            yield [doc_ids[i] for i in top_k(row, id_order)]


def load_queries(kind, name, vocab):
    ids, terms = zip(*((i, list(t)) for i, t in index.load_terms(kind, name)))
    return ids, index.count_matrix(terms, vocab)


def tune(kind, idx, vocab, doc_ids, id_order):
    """Thử từng giá trị trên validation sạch; trả về mô hình đã dựng với giá trị tốt nhất và giá trị đó."""
    ids, tf = load_queries(kind, VAL, vocab)
    qrels = evaluate.read_qrels(index.ROOT / "data/zalo_legal/qrels_val.tsv")
    if set(ids) != qrels.keys():
        raise ValueError("query validation không khớp với qrels_val")
    models, chosen = {}, {}
    for model, grid in GRID.items():
        rows, best = [], None
        for params in grid:
            start = time.time()
            docs, to_vector = build(model, idx, **params)
            ranked = rank(docs, to_vector(tf), doc_ids, id_order)
            metrics = [mean(m) for m in zip(*(evaluate.score(r, qrels[q]) for q, r in zip(ids, ranked)))]
            rows.append({**params, **dict(zip(evaluate.METRICS, metrics))})
            if best is None or rows[-1]["nDCG@10"] > best["nDCG@10"] + MIN_GAIN[model]:  # không hơn thì giữ giá trị trước
                best, models[model] = rows[-1], (docs, to_vector)
            print(f"  {kind} {model} {params}: nDCG@10 {metrics[1]:.4f} ({time.time() - start:.0f}s)", flush=True)
        with (OUT / "04_tune" / f"{kind}_{model}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        chosen[model] = {p: best[p] for p in grid[0]}
        print(f"{kind} {model}: chọn {chosen[model]}, nDCG@10 {best['nDCG@10']:.4f}", flush=True)
    return models, chosen


def main():
    doc_ids = json.loads((index.DST / "doc_ids.json").read_text(encoding="utf-8"))
    id_order = np.argsort(np.argsort(doc_ids))
    (OUT / "04_tune").mkdir(parents=True, exist_ok=True)
    chosen = {}
    for kind in index.KINDS:
        idx, vocab = load_index(kind), index.load_vocab(kind)
        models, chosen[kind] = tune(kind, idx, vocab, doc_ids, id_order)
        models["vsm"] = build("vsm", idx)
        queries = {name: load_queries(kind, name, vocab) for name in TEST}
        for model, (docs, to_vector) in models.items():
            out = OUT / "04_rankings" / f"{kind}_{model}"
            out.mkdir(parents=True, exist_ok=True)
            for name, (ids, tf) in queries.items():
                with (out / Path(name).name).open("w", encoding="utf-8") as f:
                    for qid, ranked in zip(ids, rank(docs, to_vector(tf), doc_ids, id_order)):
                        f.write(json.dumps({"id": qid, "docs": ranked}, ensure_ascii=False) + "\n")
            print(f"{kind} + {model}: xong {len(queries)} bộ query test", flush=True)
    (OUT / "04_tune" / "best.json").write_text(json.dumps(chosen, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    # Hàng 1 và 3 bằng điểm: ID đứng trước (id_order nhỏ hơn) được xếp trước; điểm 0 bị bỏ
    assert list(top_k(np.array([0, 2, 5, 2.0]), np.array([0, 3, 2, 1]), k=2)) == [2, 3]
    # Cùng TF, tài liệu ngắn hơn được trọng số BM25 cao hơn; b = 0 thì độ dài không ảnh hưởng
    demo = sparse.csr_matrix(np.array([[1, 0], [1, 9]], dtype=np.float32))
    assert bm25_weights(demo, 1.2, 0.75)[0, 0] > bm25_weights(demo, 1.2, 0.75)[1, 0]
    assert bm25_weights(demo, 1.2, 0)[0, 0] == bm25_weights(demo, 1.2, 0)[1, 0]
    main()
