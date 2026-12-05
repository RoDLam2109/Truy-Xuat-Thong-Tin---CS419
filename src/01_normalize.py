"""
01 - Chuẩn hóa dữ liệu: NFC -> chữ thường -> gộp khoảng trắng.

Vào:  data/zalo_legal/{corpus, queries_clean, queries_val}.jsonl, data/zalo_legal/NoiseV2/{test,val}/*.jsonl
Ra:   out/01_normalized/<cùng tên>.jsonl, mỗi dòng {"id", "text"}
Corpus ghép title + "\\n" + text trước khi chuẩn hóa. Giữ dấu, số, dấu câu.
"""
import json
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/zalo_legal"
DST = ROOT / "out/01_normalized"


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).lower().split())


def main():
    files = [SRC / "corpus.jsonl", SRC / "queries_clean.jsonl", SRC / "queries_val.jsonl",
             *sorted((SRC / "NoiseV2").rglob("*.jsonl"))]
    for src in files:
        dst = DST / src.relative_to(SRC)
        dst.parent.mkdir(parents=True, exist_ok=True)
        n = 0
        with src.open(encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
            for line in fin:
                if not line.strip():
                    continue
                row = json.loads(line)
                raw = row["title"] + "\n" + row["text"] if "title" in row else row["text"]
                fout.write(json.dumps({"id": row["id"], "text": normalize(raw)},
                                      ensure_ascii=False) + "\n")
                n += 1
        print(f"{src.relative_to(SRC)}: {n} dòng")


if __name__ == "__main__":
    # "a" + dấu nặng rời (NFD) phải thành "ạ" liền (NFC)
    assert normalize("  MỨC  Phạt\n") == "mức phạt"
    main()

"""
assert: để test kết quả trước. Khỏi cần đợi chạy full tập dữ liệu rồi mới chấm 
{normalize}: chuẩn hóa:
    - thống nhất UNICODE
    - đưa về chữ thường 
    - gộp khoảng trắng
{main}: áp normalize lên toàn bộ dữ liệu
    - lấy danh sách các file
    - đọc từng dòng mỗi file, bỏ qua khoảng trắng 
    - lấy chữ cần chuẩn hóa:
        + corpus: title, text 
        + query: text 
    - ghi ra out/01_normalized/ 
"""