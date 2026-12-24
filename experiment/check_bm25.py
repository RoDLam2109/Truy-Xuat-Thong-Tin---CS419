"""Kiểm tra lại kết luận BM25 của compare_tokenizers.py (chạy sau nó, dùng tham số trong stats.json).

  - hiệu điểm VnCoreNLP - PyVi trên validation (2.408 câu), xem test có lặp lại không
  - hiệu độ tụt (sạch - nhiễu) giữa hai công cụ, trên cả hai tập: công cụ nào bền hơn
Ra: experiment/bm25_check.csv
"""
import importlib
import json

import numpy as np

import compare_tokenizers as ex

index, models, evaluate = ex.index, ex.models, ex.evaluate
SPLITS = {"val": ("qrels_val.tsv", "queries_val.jsonl", "NoiseV2/val"),
          "test": ("qrels_test.tsv", "queries_clean.jsonl", "NoiseV2/test")}


def main():
    index.load_terms = ex.load_terms
    params = json.loads((ex.HERE / "stats.json").read_text(encoding="utf-8"))["tham_so"]
    ndcg = {}  # (công cụ, tập, bộ) -> mảng điểm từng câu
    for kind in ex.KINDS:
        vocab = index.load_vocab(ex.VOCAB[kind])
        ids, docs = zip(*ex.load_terms(kind, "corpus.jsonl"))
        matrix, to_vector = models.build("bm25", {"counts": index.count_matrix(docs, vocab)}, **params[kind]["bm25"])
        order = np.argsort(np.argsort(ids))
        for split, (qrels_file, clean, noise_dir) in SPLITS.items():
            qrels = evaluate.read_qrels(ex.ROOT / "data/zalo_legal" / qrels_file)
            names = [clean] + [f"{noise_dir}/{n}.jsonl" for n in evaluate.SETS[1:]]
            for set_name, name in zip(evaluate.SETS, names):
                query_ids, tf = models.load_queries(kind, name, vocab)
                ranked = dict(zip(query_ids, models.rank(matrix, to_vector(tf), ids, order)))
                ndcg[kind, split, set_name] = np.array([evaluate.score(ranked[q], qrels[q])[1] for q in sorted(qrels)])

    rows = []
    for split in SPLITS:
        n = len(ndcg["pyvi", split, evaluate.SETS[0]])
        picks = np.random.default_rng(evaluate.SEED).integers(0, n, (evaluate.B, n))
        for name in evaluate.SETS:
            score = ndcg["vncorenlp", split, name] - ndcg["pyvi", split, name]
            drop = {k: ndcg[k, split, evaluate.SETS[0]] - ndcg[k, split, name] for k in ex.KINDS}
            diff = drop["vncorenlp"] - drop["pyvi"]
            rows.append([split, name] + [float(v) for x in (score, diff)
                                         for v in (x.mean(), *evaluate.ci(x[picks].mean(axis=1)))])
    ex.write_csv("bm25_check.csv", ["split", "queries", "score_diff", "score_lo", "score_hi",
                                    "drop_diff", "drop_lo", "drop_hi"], rows)
    for r in rows:
        print(f"{r[0]:<5}{r[1]:<18}điểm {r[2]:+.4f} [{r[3]:+.4f},{r[4]:+.4f}]  tụt {r[5]:+.4f} [{r[6]:+.4f},{r[7]:+.4f}]")


if __name__ == "__main__":
    main()
