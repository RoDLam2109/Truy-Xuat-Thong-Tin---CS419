"""02 - Tách term và chọn vocabulary.

Hai cách tách term:
  word : tách từ bằng PyVi (ô tô -> ô_tô), bỏ token chỉ có dấu câu, bỏ 5 stopword
  char : n-gram ký tự dài 3-5 trong từng từ, có dấu cách ở hai biên (" ph", "phạ", ...)
Chọn term: chỉ đếm DF trên corpus, giữ term có 2 <= DF <= 95% số tài liệu.

Vào:  out/01_normalized/*.jsonl
Ra:   out/02_terms/<cùng tên>.jsonl  {"id", "words": [...]}   (char sinh lại khi cần, không lưu)
      out/02_terms/vocab_word.json, vocab_char.json  {term: DF}
"""
import json
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "out/01_normalized"
DST = ROOT / "out/02_terms"
STOPWORDS = {"và", "là", "của", "các", "những"}
NGRAM = (3, 5)
MIN_DF, MAX_DF = 2, 0.95

"""
- DF: độ phổ biến của term trong kho tài liệu
    + quá thiếm < 2 thì có thể là nhiễu 
    + 0.95*61425 tại liệu = max DF: vượt ngưỡng thì quá nhiều không có giá trị

- chưa test độ hiệu quả của 2 và 0.95 
term chỉ có ở một tài liệu thường là lỗi gõ, mã số hoặc tên hiếm. Nó gần như không bao giờ khớp với query, mà vẫn làm vocabulary phình to.
"""


def word_terms(text):
    from pyvi import ViTokenizer
    return [t for t in ViTokenizer.tokenize(text).split()
            if any(c.isalnum() for c in t) and t not in STOPWORDS]


def char_terms(text, ngram=NGRAM):
    for token in text.split():
        padded = f" {token} "
        for n in range(ngram[0], ngram[1] + 1):
            for i in range(len(padded) - n + 1):
                yield padded[i:i + n]

"""
{word_terms}:
- tách từ = PyVi
- bỏ token dấu câu 
- bỏ 5 stopwor4
"xe ô tô của tôi: -> ["xe", "ô_tô", "tôi"]

{char_term}:
- tách câu theo dấu cách 
- thêm dấu cách ở 2 đầu mỗi từ 
- chọn 3 4 5

n=3:  " ph"  "phạ"  "hạt"  "ạt "
n=4:  " phạ" "phạt" "hạt "
n=5:  " phạt" "phạt "
"""

def read(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
"""
đọc một file .jsonl thành danh sách dòng
"""

def main(workers=4):
    df = {"word": Counter(), "char": Counter()}
    with Pool(workers) as pool:
        for src in sorted(SRC.rglob("*.jsonl")):
            rows = read(src)
            words = pool.map(word_terms, [r["text"] for r in rows], chunksize=64)
            dst = DST / src.relative_to(SRC)
            dst.parent.mkdir(parents=True, exist_ok=True)
            with dst.open("w", encoding="utf-8") as out:
                for row, w in zip(rows, words):
                    out.write(json.dumps({"id": row["id"], "words": w}, ensure_ascii=False) + "\n")
            if src.name == "corpus.jsonl":  # vocabulary chỉ lấy từ corpus, không nhìn query
                n_docs = len(rows)
                for row, w in zip(rows, words):
                    df["word"].update(set(w))
                    df["char"].update(set(char_terms(row["text"])))
            print(f"{src.relative_to(SRC)}: {len(rows)} dòng", flush=True)
    for kind, counts in df.items():
        vocab = {t: d for t, d in sorted(counts.items()) if MIN_DF <= d <= MAX_DF * n_docs}
        (DST / f"vocab_{kind}.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
        print(f"vocab_{kind}: {len(counts)} term -> giữ {len(vocab)}")


if __name__ == "__main__":
    assert list(char_terms("phạt", (3, 3))) == [" ph", "phạ", "hạt", "ạt "]
    assert word_terms("xe ô tô của tôi") == ["xe", "ô_tô", "tôi"]
    main()

"""
1. Đọc: dùng read.
2. Tách term: dùng word_terms.
3. Lưu: ghi kết quả tách từ ra out/02_terms/.
4. Lập vocabulary (chỉ với corpus): đếm DF bằng word_terms và char_terms, lọc 2 <= DF <= 0.95 × N, rồi lưu vocab_word.json và vocab_char.json.

char_terms chỉ được dùng ở bước 4 để đếm DF. Kết quả của nó không được lưu ra file.

dùng cả wordterm và charterm:
- wordterm lưu chậm -> cần out 
- charterm không cần vì nhanh 

charterm: 
NGRAM = (3,5): chạy cả 3

Cái gì lưu, cái gì không

┌───────────────────────────────────┬────────────────────────┬──────────────────────┐
│                                   │          Lưu?          │        Ở đâu         │
├───────────────────────────────────┼────────────────────────┼──────────────────────┤
│ Từ của từng tài liệu/query        │ Có                     │ out/02_terms/*.jsonl │
├───────────────────────────────────┼────────────────────────┼──────────────────────┤
│ Mảnh ký tự của từng tài           │ Không (quá lớn, cắt    │                      │
│ liệu/query                        │ lại nhanh)             │                      │
├───────────────────────────────────┼────────────────────────┼──────────────────────┤
│ Term + DF nhánh word              │ Có                     │ vocab_word.json      │
├───────────────────────────────────┼────────────────────────┼──────────────────────┤
│ Term + DF nhánh char              │ Có                     │ vocab_char.json      │
├───────────────────────────────────┼────────────────────────┼──────────────────────┤
│ DF của các term bị loại (DF < 2   │ Không                  │                      │
│ hoặc > 95%)                       │                        │                      │
└───────────────────────────────────┴────────────────────────┴──────────────────────┘

"""