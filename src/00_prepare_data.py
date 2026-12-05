"""
00 - Chuẩn bị dữ liệu: từ bản gốc GreenNode ra các file mà các bước sau dùng.
     Chạy trước 00_make_noise.py.

  1. Tải bản gốc vào data/zalo_legal/raw/ nếu chưa có, kiểm tra SHA-256
  2. corpus: đổi khóa "_id" thành "id", nội dung giữ nguyên
  3. queries.jsonl: bỏ dòng lặp (cùng id, cùng câu)
  4. Tách câu hỏi theo qrels: qrels/test -> test, qrels/train -> validation
  5. Bỏ khỏi validation các câu cũng có ở test (24 câu trùng id, đáp án hai bên khác nhau)
     và câu có nội dung trùng câu test, để validation không chứa câu test
  6. Ghi qrels ra TSV: query-id  corpus-id  score

Vào:  data/zalo_legal/raw/{corpus.jsonl, queries.jsonl, qrels/train.jsonl, qrels/test.jsonl}
Ra:   data/zalo_legal/corpus.jsonl
      data/zalo_legal/queries_clean.jsonl, qrels_test.tsv   (test, 788 câu)
      data/zalo_legal/queries_val.jsonl, qrels_val.tsv      (validation, 2.408 câu)
"""
import csv
import hashlib
import json
import unicodedata
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/zalo_legal"
RAW = DATA / "raw"
SOURCE = ("https://huggingface.co/datasets/GreenNode/zalo-ai-legal-text-retrieval-vn"
          "/resolve/12d76d4d04b94ceada970fcfbe7fec20bfa97389/")
SHA256 = {
    "corpus.jsonl": "b5eb3a054bd29561822b996a1c3207a597ede1aa6e286b9c11876de264c48351",
    "queries.jsonl": "7cf566b867fbd5cd6428058dea1115593c08c4b0ce0d7b0b00d6b40ae24ee509",
    "qrels/train.jsonl": "8f21b5bb07a34bd67c6df1c31435feab44986c8be717854f92291faa67329b1f",
    "qrels/test.jsonl": "ba46b40e07f591409a62c2b6a4e67cb5a0357ef27adb0f89bf8ce68ec723a747",
}


def read_raw(name):
    path = RAW / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Tải {name}...")
        urllib.request.urlretrieve(SOURCE + name, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256[name]:
        raise ValueError(f"{path}: SHA-256 không khớp bản gốc, xóa file rồi chạy lại để tải lại")
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def same_text(text):
    """Khóa so trùng nội dung: không phân biệt hoa thường và khoảng trắng thừa."""
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def unique_queries(rows):
    """Bỏ dòng lặp, giữ thứ tự xuất hiện đầu tiên."""
    queries = {}
    for row in rows:
        qid, text = row["_id"], row["text"]
        if queries.get(qid, text) != text:
            raise ValueError(f"Query {qid} có hai nội dung khác nhau")
        queries.setdefault(qid, text)
    return queries


def check_qrels(rows, queries, doc_ids):
    pairs = [(r["query-id"], r["corpus-id"]) for r in rows]
    if len(set(pairs)) != len(pairs):
        raise ValueError("qrels có cặp query/tài liệu bị lặp")
    for row in rows:
        if row["query-id"] not in queries or row["corpus-id"] not in doc_ids or row["score"] != 1:
            raise ValueError(f"qrels sai: {row}")


def split(queries, qrels_train, qrels_test):
    """Trả về (câu test, qrels test, câu validation, qrels validation)."""
    test_ids = {r["query-id"] for r in qrels_test}
    test_texts = {same_text(queries[q]) for q in test_ids}
    val_ids = {r["query-id"] for r in qrels_train
               if r["query-id"] not in test_ids and same_text(queries[r["query-id"]]) not in test_texts}
    pick = lambda ids: {q: t for q, t in queries.items() if q in ids}  # giữ thứ tự gốc
    return (pick(test_ids), qrels_test,
            pick(val_ids), [r for r in qrels_train if r["query-id"] in val_ids])


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def write_queries(path, queries):
    write_jsonl(path, ({"id": q, "text": t} for q, t in queries.items()))


def write_qrels(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["query-id", "corpus-id", "score"])
        writer.writerows([r["query-id"], r["corpus-id"], r["score"]] for r in rows)


def main():
    corpus = [{"id": d["_id"], "title": d["title"], "text": d["text"]} for d in read_raw("corpus.jsonl")]
    doc_ids = {d["id"] for d in corpus}
    if len(doc_ids) != len(corpus):
        raise ValueError("corpus có id bị lặp")
    raw_queries = read_raw("queries.jsonl")
    queries = unique_queries(raw_queries)
    qrels_train, qrels_test = read_raw("qrels/train.jsonl"), read_raw("qrels/test.jsonl")
    for rows in (qrels_train, qrels_test):
        check_qrels(rows, queries, doc_ids)

    test, test_qrels, val, val_qrels = split(queries, qrels_train, qrels_test)
    assert not test.keys() & val.keys()
    assert {r["query-id"] for r in test_qrels} == test.keys()
    assert {r["query-id"] for r in val_qrels} == val.keys()

    write_jsonl(DATA / "corpus.jsonl", corpus)
    write_queries(DATA / "queries_clean.jsonl", test)
    write_qrels(DATA / "qrels_test.tsv", test_qrels)
    write_queries(DATA / "queries_val.jsonl", val)
    write_qrels(DATA / "qrels_val.tsv", val_qrels)

    train_ids = {r["query-id"] for r in qrels_train}
    print(f"corpus      {len(corpus):>6} tài liệu")
    print(f"queries     {len(raw_queries):>6} dòng -> {len(queries)} câu (bỏ {len(raw_queries) - len(queries)} dòng lặp)")
    print(f"test        {len(test):>6} câu, {len(test_qrels)} đáp án")
    print(f"validation  {len(val):>6} câu, {len(val_qrels)} đáp án "
          f"(bỏ {len(train_ids) - len(val)} câu trùng test)")


if __name__ == "__main__":
    # Câu "b" có ở cả hai bên -> chỉ giữ ở test; "c" trùng nội dung "a" -> bỏ khỏi validation
    q = {"a": "Mức phạt?", "b": "Hỏi", "c": " mức  PHẠT? ", "d": "Khác"}
    r = lambda qid: {"query-id": qid, "corpus-id": "x", "score": 1}
    t, _, v, vq = split(q, [r("b"), r("c"), r("d")], [r("a"), r("b")])
    assert list(t) == ["a", "b"] and list(v) == ["d"] and vq == [r("d")]
    assert unique_queries([{"_id": "a", "text": "x"}, {"_id": "a", "text": "x"}]) == {"a": "x"}
    main()
