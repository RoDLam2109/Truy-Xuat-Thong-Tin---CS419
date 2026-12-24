"""
07 - Ví dụ thật và ca tốt / ca xấu cho báo cáo, lấy từ kết quả của 02-05.

Mọi ca được chọn theo quy tắc cố định (sắp theo hạng rồi theo id), không chọn tay; mỗi quy tắc ghi kèm
số câu trong 788 câu test thỏa nó. Hạng = vị trí của tài liệu đúng trong top 100, "-" = không có.

Vào:  data/zalo_legal/, out/02_terms/, out/03_index/, out/04_rankings/, out/04_tune/best.json
Ra:   out/07_cases.md
"""
import importlib
import json
import re
from statistics import mean

import numpy as np
from scipy import sparse

normalize = importlib.import_module("01_normalize").normalize
char_terms = importlib.import_module("02_terms").char_terms
index = importlib.import_module("03_index")
models = importlib.import_module("04_models")
evaluate = importlib.import_module("05_evaluate")

ROOT = index.ROOT
DATA = ROOT / "data/zalo_legal"
SHOW = 3  # số ví dụ in ra cho mỗi quy tắc
CLEAN = "queries_clean"
# ví dụ và ca của báo cáo so word với char; nhánh syllable xem ở bảng của bước 05
MODELS = [m for m in evaluate.MODELS if not m.startswith("syllable")]


def jsonl(path):
    with path.open(encoding="utf-8") as f:
        return {row["id"]: row for row in map(json.loads, f)}


def load():
    qrels = evaluate.read_qrels(DATA / "qrels_test.tsv")
    texts = {CLEAN: jsonl(DATA / "queries_clean.jsonl")}
    words = {CLEAN: jsonl(index.TERMS / "queries_clean.jsonl")}
    for name in evaluate.SETS[1:]:
        texts[name] = jsonl(DATA / f"NoiseV2/test/{name}.jsonl")
        words[name] = jsonl(index.TERMS / f"NoiseV2/test/{name}.jsonl")
    ranks = {}
    for model in MODELS:
        for name in evaluate.SETS:
            for qid, row in jsonl(models.OUT / "04_rankings" / model / f"{name}.jsonl").items():
                ranks[model, name, qid] = next((i for i, d in enumerate(row["docs"], 1) if d in qrels[qid]), None)
                ranks[model, name, qid, "top"] = row["docs"][:5]
    return qrels, texts, words, ranks


def top(rank, k):
    return rank is not None and rank <= k


def fmt(rank):
    return "-" if rank is None else str(rank)


def rank_table(ranks, qid, sets):
    lines = ["| mô hình | " + " | ".join(sets) + " |", "|---" * (len(sets) + 1) + "|"]
    for model in MODELS:
        lines.append(f"| {model} | " + " | ".join(fmt(ranks[model, s, qid]) for s in sets) + " |")
    return lines


def doc_text(corpus, doc_id, n=300):
    d = corpus[doc_id]
    text = d["text"] if len(d["text"]) <= n else d["text"][:n] + "…"
    return f"`{doc_id}` **{d['title']}** {text}"


def examples(out, qid, texts, words, qrels, ranks):
    """Mục 2-4: tách term, tính điểm BM25 và VSM từng term, danh sách thẻ trong chỉ mục, xử lý query."""
    best = json.loads((models.OUT / "04_tune/best.json").read_text(encoding="utf-8"))
    vocab_w, vocab_c = index.load_vocab("word"), index.load_vocab("char")
    text, terms = texts[CLEAN][qid]["text"], words[CLEAN][qid]["words"]
    grams = list(char_terms(normalize(text)))
    answer = sorted(qrels[qid])[0]
    out += ["## A. Ví dụ thật cho mục 2-4", "",
            f"Quy tắc chọn: câu ngắn nhất (theo số từ) mà cả 6 mô hình đều xếp đáp án hạng 1; bằng nhau lấy id nhỏ.",
            "", f"Câu hỏi `{qid}`: **{text}**  ", f"Đáp án: `{answer}`", "",
            "### A1. Chọn term", "",
            f"- Word (PyVi, bỏ stopword): {terms}",
            f"  - ngoài vocabulary (bị bỏ): {[t for t in terms if t not in vocab_w] or 'không có'}",
            f"- Char n-gram 3-5: {len(grams)} n-gram, {len(set(grams))} khác nhau, "
            f"{sum(g in vocab_c for g in set(grams))} có trong vocabulary",
            f"  - 10 n-gram đầu: {[g for g in grams[:10]]}",
            f"- Kích thước vocabulary sau lọc 2 <= DF <= 0,95N: word {len(vocab_w):,}, char {len(vocab_c):,}", ""]

    idx = models.load_index("word")
    doc_ids = json.loads((index.DST / "doc_ids.json").read_text(encoding="utf-8"))
    row = doc_ids.index(answer)
    k1, b = best["word"]["bm25"]["k1"], best["word"]["bm25"]["b"]
    counts = idx["counts"]
    n_docs = counts.shape[0]
    df = np.bincount(counts.indices, minlength=counts.shape[1])
    length = np.asarray(counts.sum(axis=1)).ravel()
    qtf = index.count_matrix([terms], vocab_w)
    weights = models.bm25_weights(counts, k1, b)
    out += ["### A2. BM25 từng term (word, tham số đã chọn trên validation)", "",
            f"k1 = {k1}, b = {b}, N = {n_docs:,}, độ dài tài liệu đáp án = {length[row]:.0f} term, "
            f"độ dài trung bình = {length.mean():.1f}", "",
            "| term | DF | IDF | TF trong tài liệu | đóng góp |", "|---|---:|---:|---:|---:|"]
    total, contrib = 0.0, {}
    for t in dict.fromkeys(t for t in terms if t in vocab_w):  # query đếm mỗi term một lần
        c = vocab_w[t]
        idf = np.log1p((n_docs - df[c] + 0.5) / (df[c] + 0.5))
        tf = counts[row, c]
        s = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length[row] / length.mean())) if tf else 0.0
        contrib[t] = s
        total += s
        out.append(f"| {t} | {df[c]:,} | {idf:.3f} | {tf:.0f} | {s:.3f} |")
    matrix_score = (qtf.sign() @ weights[row].T).toarray()[0, 0]
    assert abs(total - matrix_score) < 1e-3
    out += [f"| **tổng** | | | | **{total:.3f}** |", ""]

    q = qtf.multiply(idx["idf"]).toarray()[0]
    q /= np.linalg.norm(q)
    d = idx["tfidf"][row].toarray()[0]
    out += ["### A3. VSM cùng cặp (cosine của TF-IDF đã chuẩn hóa)", "",
            "| term | trọng số query | trọng số tài liệu | tích |", "|---|---:|---:|---:|"]
    for t in contrib:
        c = vocab_w[t]
        out.append(f"| {t} | {q[c]:.3f} | {d[c]:.3f} | {q[c] * d[c]:.3f} |")
    out += [f"| **cosine** | | | **{q @ d:.3f}** |", ""]

    term = max(contrib, key=contrib.get)
    inverted = counts.T.tocsr()
    c = vocab_w[term]
    postings = list(zip(inverted.indices[inverted.indptr[c]:inverted.indptr[c + 1]],
                        inverted.data[inverted.indptr[c]:inverted.indptr[c + 1]]))
    out += ["### A4. Chỉ mục đảo ngược và xử lý query", "",
            f"Danh sách thẻ (postings) của term `{term}` (đóng góp lớn nhất): DF = {len(postings):,}", "",
            "- 5 thẻ đầu (tài liệu, TF): " + ", ".join(f"(`{doc_ids[i]}`, {tf:.0f})" for i, tf in postings[:5]),
            f"- thẻ của tài liệu đáp án: (`{answer}`, {counts[row, c]:.0f})", "",
            "Xử lý query: với mỗi term của query, duyệt danh sách thẻ, cộng đóng góp vào điểm của tài liệu; "
            "xong thì lấy 100 tài liệu điểm cao nhất, bằng điểm xếp theo id.", ""]
    scores = (qtf.sign() @ weights.T).toarray()[0]
    out += [f"Số tài liệu có điểm > 0: {np.count_nonzero(scores):,} / {n_docs:,}. Top 5 (word BM25):", "",
            "| hạng | tài liệu | điểm |", "|---:|---|---:|"]
    for i, r in enumerate(models.top_k(scores, np.argsort(np.argsort(doc_ids)), 5), 1):
        mark = " (đáp án)" if doc_ids[r] in qrels[qid] else ""
        out.append(f"| {i} | `{doc_ids[r]}`{mark} | {scores[r]:.3f} |")
    out.append("")


def show_case(out, qid, texts, words, ranks, sets, corpus=None, qrels=None):
    out.append(f"**`{qid}`** — sạch: {texts[CLEAN][qid]['text']}  ")
    for s in sets[1:]:
        row = texts[s][qid]
        errors = "; ".join(f"{e[1]}→{e[2]} ({e[3]})" for e in row["errors"])
        lost = [t for t in words[CLEAN][qid]["words"] if t not in words[s][qid]["words"]]
        out.append(f"{s}: {row['text']}  ")
        out.append(f"lỗi: {errors or 'không'}; word term mất: {lost or 'không'}  ")
    out += [""] + rank_table(ranks, qid, sets) + [""]


def cases(out, qids, texts, words, ranks, qrels, corpus):
    out += ["## B. Ca tốt / ca xấu", ""]

    # B1: char cứu được khi word mất
    out += ["### B1. Nhiễu làm word mất đáp án khỏi top 10, char vẫn giữ", "",
            "Quy tắc: cùng mô hình, word sạch hạng <= 10 và word nhiễu > 10; char nhiễu <= 10.", "",
            "| mô hình | " + " | ".join(evaluate.SETS[1:]) + " |", "|---" * len(evaluate.SETS) + "|"]
    rule = lambda m, s, q: (top(ranks[f"word_{m}", CLEAN, q], 10) and not top(ranks[f"word_{m}", s, q], 10)
                            and top(ranks[f"char_{m}", s, q], 10))
    for m in ("vsm", "bm25", "lsi"):
        out.append(f"| {m} | " + " | ".join(str(sum(rule(m, s, q) for q in qids)) for s in evaluate.SETS[1:]) + " |")
    out.append("")
    picked = sorted((q for q in qids if rule("bm25", "v2_mixed_high", q)),
                    key=lambda q: (ranks["char_bm25", "v2_mixed_high", q], q))[:SHOW]
    out += ["Ví dụ (BM25, v2_mixed_high):", ""]
    for q in picked:
        show_case(out, q, texts, words, ranks, [CLEAN, "v2_mixed_high"])

    # B2: viết tắt, char tụt hơn word
    out += ["### B2. Viết tắt: char mất đáp án, word vẫn giữ (ngược với B1)", "",
            "Quy tắc: char sạch <= 10 và char abbrev > 10; word abbrev <= 10.", ""]
    rule2 = lambda m, s, q: (top(ranks[f"char_{m}", CLEAN, q], 10) and not top(ranks[f"char_{m}", s, q], 10)
                             and top(ranks[f"word_{m}", s, q], 10))
    out += ["| mô hình | " + " | ".join(evaluate.SETS[1:]) + " |", "|---" * len(evaluate.SETS) + "|"]
    for m in ("vsm", "bm25", "lsi"):
        out.append(f"| {m} | " + " | ".join(str(sum(rule2(m, s, q) for q in qids)) for s in evaluate.SETS[1:]) + " |")
    out.append("")
    vocab_w, vocab_c = index.load_vocab("word"), index.load_vocab("char")
    idf = np.load(index.DST / "word/idf.npy")
    out += ["Đo cơ chế: so với câu sạch, mỗi bộ nhiễu làm mất / thêm bao nhiêu term (chỉ tính term có trong vocabulary).", "",
            "| bộ | char n-gram mất | char n-gram mới | word term mất | word term mới | IDF TB của word term mất |",
            "|---|---:|---:|---:|---:|---:|"]
    for s in ("v2_abbrev", "v2_typo", "v2_no_diacritics", "v2_telex", "v2_phonetic"):
        stats = []
        for q in qids:
            c0 = {g for g in char_terms(normalize(texts[CLEAN][q]["text"])) if g in vocab_c}
            c1 = {g for g in char_terms(normalize(texts[s][q]["text"])) if g in vocab_c}
            w0 = {t for t in words[CLEAN][q]["words"] if t in vocab_w}
            w1 = {t for t in words[s][q]["words"] if t in vocab_w}
            stats.append((len(c0 - c1) / len(c0), len(c1 - c0) / len(c0),
                          len(w0 - w1) / max(len(w0), 1), len(w1 - w0) / max(len(w0), 1),
                          [idf[vocab_w[t]] for t in w0 - w1]))
        lost_idf = [v for st in stats for v in st[4]]
        out.append(f"| {s} | " + " | ".join(f"{mean(st[i] for st in stats):.1%}" for i in range(4))
                   + f" | {mean(lost_idf):.2f} |")
    out.append("")
    picked = sorted((q for q in qids if rule2("vsm", "v2_abbrev", q)),
                    key=lambda q: (ranks["word_vsm", "v2_abbrev", q], q))[:SHOW]
    out += ["Ví dụ (VSM, v2_abbrev):", ""]
    for q in picked:
        show_case(out, q, texts, words, ranks, [CLEAN, "v2_abbrev"])

    # B3: câu sạch, BM25 xếp tài liệu khác lên đầu
    rule3 = [q for q in qids if ranks["word_bm25", CLEAN, q] is not None and 2 <= ranks["word_bm25", CLEAN, q] <= 10]
    out += ["### B3. Câu sạch, word BM25 đưa tài liệu khác lên hạng 1 (đáp án ở hạng 2-10)", "",
            f"{len(rule3)} / {len(qids)} câu. Tài liệu hạng 1 có thể cũng trả lời được câu hỏi (đáp án bị thiếu) "
            "hoặc thật sự sai: **cần người đọc xác nhận**.", ""]
    for q in sorted(rule3, key=lambda q: (ranks["word_bm25", CLEAN, q], q))[:SHOW + 2]:
        first = ranks["word_bm25", CLEAN, q, "top"][0]
        out += [f"**`{q}`** {texts[CLEAN][q]['text']} (đáp án hạng {ranks['word_bm25', CLEAN, q]})", "",
                f"- hạng 1: {doc_text(corpus, first)}",
                *(f"- đáp án: {doc_text(corpus, a)}" for a in sorted(qrels[q])), ""]

    # B4: mọi mô hình đều thất bại
    fail10 = [q for q in qids if not any(top(ranks[m, CLEAN, q], 10) for m in MODELS)]
    fail100 = [q for q in fail10 if all(ranks[m, CLEAN, q] is None for m in MODELS)]
    out += ["### B4. Câu sạch mà cả 6 mô hình đều thất bại", "",
            f"Không mô hình nào đưa đáp án vào top 10: {len(fail10)} câu; không vào cả top 100: {len(fail100)} câu.", ""]
    for q in sorted(fail100 or fail10)[:SHOW]:
        out += [f"**`{q}`** {texts[CLEAN][q]['text']}", "",
                f"- word BM25 hạng 1: {doc_text(corpus, ranks['word_bm25', CLEAN, q, 'top'][0])}",
                *(f"- đáp án: {doc_text(corpus, a)}" for a in sorted(qrels[q])), ""]

    # B5: LSI so với VSM
    rule5 = [q for q in qids if ranks["word_vsm", CLEAN, q] == 1 and not top(ranks["word_lsi", CLEAN, q], 10)]
    digit = lambda qs: mean(bool(re.search(r"\d", texts[CLEAN][q]["text"])) for q in qs)
    out += ["### B5. Câu sạch: word VSM xếp đáp án hạng 1, word LSI để rơi khỏi top 10", "",
            f"{len(rule5)} / {len(qids)} câu. Tỉ lệ câu có chữ số (số hiệu, năm, mức tiền): "
            f"{digit(rule5):.0%} trong nhóm này, {digit(qids):.0%} trên toàn bộ.", ""]
    for q in sorted(rule5)[:SHOW]:
        out.append(f"- `{q}` {texts[CLEAN][q]['text']} (LSI hạng {fmt(ranks['word_lsi', CLEAN, q])})")
    out.append("")

    # B6: bền với nhiễu nặng
    rule6 = [q for q in qids if all(ranks[m, s, q] == 1 for m in MODELS for s in (CLEAN, "v2_mixed_high"))]
    out += ["### B6. Ca tốt: cả 6 mô hình xếp đáp án hạng 1 ở câu sạch lẫn nhiễu nặng (v2_mixed_high)", "",
            f"{len(rule6)} / {len(qids)} câu.", ""]
    for q in sorted(rule6)[:SHOW]:
        show_case(out, q, texts, words, ranks, [CLEAN, "v2_mixed_high"])


def main():
    qrels, texts, words, ranks = load()
    qids = sorted(qrels)
    corpus = jsonl(DATA / "corpus.jsonl")
    out = ["# Ví dụ và ca tốt / ca xấu (tự sinh bởi src/07_cases.py)", ""]
    all_first = [q for q in qids if all(ranks[m, CLEAN, q] == 1 for m in MODELS)]
    example = min(all_first, key=lambda q: (len(texts[CLEAN][q]["text"].split()), q))
    examples(out, example, texts, words, qrels, ranks)
    cases(out, qids, texts, words, ranks, qrels, corpus)
    (models.OUT / "07_cases.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"Ghi {models.OUT / '07_cases.md'}: {len(out)} dòng")


if __name__ == "__main__":
    assert top(3, 10) and not top(None, 10) and not top(11, 10)
    main()
