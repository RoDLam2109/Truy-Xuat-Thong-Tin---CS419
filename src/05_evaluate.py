"""
05 - Đánh giá: so danh sách tài liệu của bước 04 với đáp án test (qrels_test), chấm một lần.

  MRR@10      1 / hạng của tài liệu đúng đầu tiên, 0 nếu không có trong 10 hạng đầu
  nDCG@10     tài liệu đúng đứng càng cao càng nhiều điểm, xếp hoàn hảo = 1
Tính trên toàn bộ danh sách trả về SR (tối đa 100 tài liệu), R là tập tài liệu đúng:
  P           |SR giao R| / |SR|
  R           |SR giao R| / |R|   (chính là Recall@100)
  F1          2PR / (P + R)
  MAP         AP = tổng P tại mỗi hạng gặp tài liệu đúng / |R|, lấy trung bình trên các query
Mỗi số là trung bình trên 788 câu test. Zalo gần như mỗi câu chỉ 1 tài liệu đúng,
nên P <= 0,01 và MAP gần bằng MRR; P, F1, MAP có ý nghĩa hơn trên Cranfield (bước 06).

Độ tụt khi nhiễu (theo nDCG@10): câu sạch và câu nhiễu cùng id nên so từng cặp.
  tụt     = điểm sạch - điểm nhiễu;  tụt % = tụt / điểm sạch x 100
  CI 95%  bootstrap: bốc lại ngẫu nhiên 788 câu (có lặp) 2.000 lần, lấy phân vị 2,5% và 97,5%.
          Mọi mô hình và bộ query dùng chung các lần bốc, nên so sánh luôn theo cặp câu.
  A vs B (word-char, word-syllable, syllable-char): hiệu (tụt của A - tụt của B) cùng mô hình,
          cùng bộ nhiễu, kèm CI. > 0 và CI không chứa 0 nghĩa là B tụt ít hơn A một cách rõ ràng.

Vào:  out/04_rankings/<mô hình>/<bộ query>.jsonl, data/zalo_legal/qrels_test.tsv
Ra:   out/05_per_query.csv      điểm từng câu của từng mô hình và bộ query
      out/05_results.csv        điểm trung bình, CI, độ tụt
      out/05_word_vs_char.csv, 05_word_vs_syllable.csv, 05_syllable_vs_char.csv   so độ tụt theo cặp
"""
import csv
import json
from collections import defaultdict
from math import log2
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RANKINGS = ROOT / "out/04_rankings"
METRICS = ["MRR@10", "nDCG@10", "R", "MAP", "P", "F1"]  # nDCG@10 phải ở vị trí 1: 04 và main() dùng
MODELS = [f"{kind}_{model}" for kind in ("word", "syllable", "char") for model in ("vsm", "bm25", "lsi")]
PAIRS = [("word", "char"), ("word", "syllable"), ("syllable", "char")]
SETS = ["queries_clean"] + [f"v2_{name}" for name in (
    "no_diacritics", "telex", "typo", "phonetic", "abbrev", "mixed_low", "mixed_medium", "mixed_high")]
B, SEED = 2000, 42


def score(docs, relevant):
    """Điểm của một query theo thứ tự METRICS: docs là danh sách đã xếp hạng, relevant là tập tài liệu đúng."""
    docs = docs[:100]
    ranks = [rank for rank, doc in enumerate(docs, 1) if doc in relevant]
    top10 = [rank for rank in ranks if rank <= 10]
    mrr = 1 / top10[0] if top10 else 0
    dcg = sum(1 / log2(rank + 1) for rank in top10)
    best_dcg = sum(1 / log2(rank + 1) for rank in range(1, min(len(relevant), 10) + 1))
    recall = len(ranks) / len(relevant)
    precision = len(ranks) / len(docs) if docs else 0
    f1 = 2 * precision * recall / (precision + recall) if ranks else 0
    ap = sum(found / rank for found, rank in enumerate(ranks, 1)) / len(relevant)
    return mrr, dcg / best_dcg, recall, ap, precision, f1


def read_qrels(path):
    """query -> tập tài liệu đúng"""
    qrels = defaultdict(set)
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qrels[row["query-id"]].add(row["corpus-id"])
    return qrels


def ci(values):
    return list(np.percentile(values, [2.5, 97.5]))


def write_csv(name, header, rows, digits=4):
    with (ROOT / "out" / name).open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([header, *([round(v, digits) if isinstance(v, float) and digits else v for v in r]
                                           for r in rows)])


def main():
    qrels = read_qrels(ROOT / "data/zalo_legal/qrels_test.tsv")
    qids = sorted(qrels)
    scores, per_query = {}, []  # (mô hình, bộ query) -> mảng [câu, 3 chỉ số] theo thứ tự qids
    for model in MODELS:
        for name in SETS:
            path = RANKINGS / model / f"{name}.jsonl"
            with path.open(encoding="utf-8") as f:
                rankings = {row["id"]: row["docs"] for row in map(json.loads, f)}
            if rankings.keys() != qrels.keys():
                raise ValueError(f"{path}: query không khớp với qrels")
            scores[model, name] = np.array([score(rankings[q], qrels[q]) for q in qids])
            per_query += [[model, name, q, *v] for q, v in zip(qids, scores[model, name].tolist())]
    write_csv("05_per_query.csv", ["model", "queries", "query-id", *METRICS], per_query, digits=None)

    picks = np.random.default_rng(SEED).integers(0, len(qids), (B, len(qids)))
    boot = lambda x: x[picks].mean(axis=1)  # trung bình của từng lần bốc lại
    ndcg = {key: s[:, 1] for key, s in scores.items()}

    results = []
    for model in MODELS:
        clean = ndcg[model, SETS[0]]
        for name in SETS:
            noisy, drop = ndcg[model, name], clean - ndcg[model, name]
            pct = 100 * boot(drop) / boot(clean)
            results.append([model, name, *scores[model, name].mean(axis=0).tolist(), *ci(boot(noisy)),
                            drop.mean(), *ci(boot(drop)), 100 * drop.mean() / clean.mean(), *ci(pct)])
    write_csv("05_results.csv", ["model", "queries", *METRICS, "nDCG_lo", "nDCG_hi",
                                 "drop", "drop_lo", "drop_hi", "drop_%", "drop_%_lo", "drop_%_hi"], results)

    contrasts = {}
    for a, b in PAIRS:
        rows = contrasts[a, b] = []
        for model in ("vsm", "bm25", "lsi"):
            for name in SETS[1:]:
                drops = [ndcg[f"{kind}_{model}", SETS[0]] - ndcg[f"{kind}_{model}", name] for kind in (a, b)]
                diff = drops[0] - drops[1]
                rows.append([model, name, drops[0].mean(), drops[1].mean(), diff.mean(), *ci(boot(diff))])
        write_csv(f"05_{a}_vs_{b}.csv", ["model", "queries", f"drop_{a}", f"drop_{b}", "diff", "diff_lo", "diff_hi"],
                  rows)

    print(f"{'model':<11}{'queries':<17}" + "".join(f"{m:>8}" for m in METRICS) + f"{'tụt':>8}{'tụt %':>8}   CI tụt")
    for model, name, *values in results:
        metrics, (drop, dlo, dhi, pct) = values[:len(METRICS)], values[len(METRICS) + 2:len(METRICS) + 6]
        print(f"{model:<11}{name:<17}" + "".join(f"{v:>8.4f}" for v in metrics)
              + f"{drop:>8.4f}{pct:>7.1f}%   [{dlo:.3f}, {dhi:.3f}]")
    for (a, b), rows in contrasts.items():
        print(f"\n{'model':<6}{'queries':<17}{'tụt ' + a:>14}{'tụt ' + b:>14}{'hiệu':>8}   CI hiệu")
        for model, name, da, db, diff, lo, hi in rows:
            print(f"{model:<6}{name:<17}{da:>14.4f}{db:>14.4f}{diff:>8.4f}   [{lo:.3f}, {hi:.3f}]")


if __name__ == "__main__":
    # Tài liệu đúng ở hạng 2: MRR = 1/2, nDCG = 1/log2(3), tìm được 1 trong 1
    assert score(["a", "b"], {"b"})[:3] == (1 / 2, 1 / log2(3), 1)
    # Hạng 11 nằm ngoài top 10 nhưng vẫn trong top 100
    assert score([str(i) for i in range(1, 12)], {"11"})[:3] == (0, 0, 1)
    # Đúng ở hạng 1 và 3, |R| = 2: AP = (1/1 + 2/3) / 2, P = 2/3, R = 1
    mrr, ndcg, recall, ap, precision, f1 = score(["a", "x", "b"], {"a", "b"})
    assert (recall, precision) == (1, 2 / 3) and abs(ap - (1 + 2 / 3) / 2) < 1e-12 and abs(f1 - 0.8) < 1e-12
    assert score([], {"a"}) == (0, 0, 0, 0, 0, 0)
    main()
