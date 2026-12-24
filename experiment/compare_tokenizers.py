"""Thí nghiệm: đổi công cụ tách từ PyVi -> VnCoreNLP thì kết quả truy xuất thay đổi thế nào?

Giữ nguyên mọi thứ của pipeline chính (stopword, lọc DF, TF-IDF, VSM/BM25/LSI, lưới tham số,
chọn tham số trên validation sạch, độ đo), chỉ đổi cách tách từ.

Cần chạy trước (máy có Java): src/00_*, src/01_normalize.py, src/02_terms.py
Chạy:  uv run python experiment/compare_tokenizers.py
Ra:    experiment/results.csv     điểm trên test của từng cách tách x mô hình x bộ query
       experiment/contrasts.csv   VnCoreNLP - PyVi theo nDCG@10, kèm CI 95% bootstrap theo cặp
       experiment/stats.json      tham số được chọn và thống kê tách từ
"""
import csv
import importlib
import json
import random
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfTransformer

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "experiment"
sys.path.insert(0, str(ROOT / "src"))
terms = importlib.import_module("02_terms")
index = importlib.import_module("03_index")
models = importlib.import_module("04_models")
evaluate = importlib.import_module("05_evaluate")

KINDS = {"pyvi": "words", "vncorenlp": "words_vncorenlp"}  # tên -> trường trong out/02_terms
VOCAB = {"pyvi": "word", "vncorenlp": "word_vncorenlp"}


def load_terms(kind, name):
    """Thay cho 03_index.load_terms, vốn chỉ biết word và char."""
    with (terms.DST / name).open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            yield row["id"], row[KINDS[kind]]


def write_csv(name, header, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([header, *([round(v, 4) if isinstance(v, float) else v for v in r] for r in rows)])


def segmentation_stats():
    docs = {kind: [t for _, t in load_terms(kind, "corpus.jsonl")] for kind in KINDS}
    queries = {kind: [t for _, t in load_terms(kind, "queries_clean.jsonl")] for kind in KINDS}
    stats = {}
    for kind in KINDS:
        vocab = json.loads((terms.DST / f"vocab_{VOCAB[kind]}.json").read_text(encoding="utf-8"))
        all_terms = {t for d in docs[kind] for t in d}
        stats[kind] = {"term_truoc_loc": len(all_terms), "term_giu_lai": len(vocab),
                       "term_moi_tai_lieu": sum(map(len, docs[kind])) / len(docs[kind])}
    same = lambda x: sum(a == b for a, b in zip(x["pyvi"], x["vncorenlp"])) / len(x["pyvi"])
    stats["ti_le_tai_lieu_tach_giong_het"] = same(docs)
    stats["ti_le_cau_test_tach_giong_het"] = same(queries)

    # tốc độ đo trong tiến trình riêng: JVM của VnCoreNLP chung tiến trình với SVD gây segfault
    with get_context("spawn").Pool(1) as pool:
        for kind, seconds in pool.apply(time_tokenizers).items():
            stats[kind]["giay_tach_2000_tai_lieu"] = seconds
    return stats


def time_tokenizers():
    """Một tiến trình, cùng 2.000 tài liệu ngẫu nhiên."""
    rows = terms.read(terms.SRC / "corpus.jsonl")
    sample = [r["text"] for r in random.Random(models.SEED).sample(rows, 2000)]
    model = terms.load_vncorenlp()
    terms.word_terms(sample[0])  # nạp mô hình PyVi trước khi bấm giờ
    seconds = {}
    for kind, run in (("pyvi", terms.word_terms), ("vncorenlp", lambda t: terms.vncorenlp_terms(model, t))):
        start = time.time()
        for text in sample:
            run(text)
        seconds[kind] = time.time() - start
    return seconds


def main():
    index.load_terms = load_terms
    models.OUT = ROOT / "out/experiment"  # nơi tune() ghi bảng điểm validation
    (models.OUT / "04_tune").mkdir(parents=True, exist_ok=True)
    HERE.mkdir(exist_ok=True)
    stats = {"tach_tu": segmentation_stats(), "tham_so": {}}
    qrels = evaluate.read_qrels(ROOT / "data/zalo_legal/qrels_test.tsv")
    qids = sorted(qrels)

    scores, results = {}, []  # (cách tách, mô hình, bộ query) -> mảng [câu, chỉ số] theo thứ tự qids
    for kind in KINDS:
        vocab = index.load_vocab(VOCAB[kind])
        ids = []

        def docs():
            for doc_id, t in load_terms(kind, "corpus.jsonl"):
                ids.append(doc_id)
                yield t

        counts = index.count_matrix(docs(), vocab)
        transformer = TfidfTransformer()
        idx = {"counts": counts, "tfidf": transformer.fit_transform(counts).astype(np.float32),
               "idf": transformer.idf_.astype(np.float32)}
        id_order = np.argsort(np.argsort(ids))
        built, stats["tham_so"][kind] = models.tune(kind, idx, vocab, ids, id_order)
        built["vsm"] = models.build("vsm", idx)
        for name in models.TEST:
            name_short = Path(name).stem
            query_ids, tf = models.load_queries(kind, name, vocab)
            for model in ("vsm", "bm25", "lsi"):
                matrix, to_vector = built[model]
                ranked = dict(zip(query_ids, models.rank(matrix, to_vector(tf), ids, id_order)))
                values = np.array([evaluate.score(ranked[q], qrels[q]) for q in qids])
                scores[kind, model, name_short] = values
                results.append([kind, model, name_short, *values.mean(axis=0).tolist()])
        print(f"{kind}: xong test", flush=True)

    write_csv("results.csv", ["tokenizer", "model", "queries", *evaluate.METRICS], results)
    picks = np.random.default_rng(evaluate.SEED).integers(0, len(qids), (evaluate.B, len(qids)))
    contrasts = []
    for model in ("vsm", "bm25", "lsi"):
        for name in evaluate.SETS:
            a, b = (scores[kind, model, name][:, 1] for kind in ("pyvi", "vncorenlp"))
            diff = b - a
            contrasts.append([model, name, float(a.mean()), float(b.mean()), float(diff.mean()),
                              *map(float, evaluate.ci(diff[picks].mean(axis=1)))])
    write_csv("contrasts.csv", ["model", "queries", "pyvi", "vncorenlp", "diff", "diff_lo", "diff_hi"], contrasts)
    (HERE / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # PyVi phải ra đúng số của pipeline chính (out/05_results.csv)
    main_csv = ROOT / "out/05_results.csv"
    if main_csv.exists():
        with main_csv.open(encoding="utf-8") as f:
            expected = {(r["model"], r["queries"]): float(r["nDCG@10"]) for r in csv.DictReader(f)}
        gap = max(abs(scores["pyvi", m, n][:, 1].mean() - expected[f"word_{m}", n])
                  for m in ("vsm", "bm25", "lsi") for n in evaluate.SETS)
        print(f"PyVi so với pipeline chính: lệch nDCG@10 lớn nhất {gap:.5f}")
    for row in contrasts:
        print(f"{row[0]:<5}{row[1]:<18}{row[2]:.4f} {row[3]:.4f} {row[4]:+.4f} [{row[5]:+.4f}, {row[6]:+.4f}]")


if __name__ == "__main__":
    main()
