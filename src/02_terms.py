"""02 - Tách term và chọn vocabulary.

Bốn cách tách term:
  word           : tách từ bằng PyVi (ô tô -> ô_tô), bỏ token chỉ có dấu câu, bỏ 5 stopword
  syllable       : mỗi tiếng là một term: tách theo khoảng trắng và dấu câu, bỏ 5 stopword
  word_vncorenlp : tách từ bằng VnCoreNLP, lọc như word. Cần Java; không có Java thì bỏ qua
  char           : n-gram ký tự dài 3-5 trong từng từ, có dấu cách ở hai biên (" ph", "phạ", ...)
Chọn term: chỉ đếm DF trên corpus, giữ term có 2 <= DF <= 95% số tài liệu.

Vào:  out/01_normalized/*.jsonl
Ra:   out/02_terms/<cùng tên>.jsonl  {"id", "words": [...], "syllables": [...], "words_vncorenlp": [...]}
                                        (char sinh lại khi cần, không lưu)
      out/02_terms/vocab_{word,syllable,word_vncorenlp,char}.json  {term: DF}
"""
import hashlib
import json
import re
import shutil
import urllib.request
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "out/01_normalized"
DST = ROOT / "out/02_terms"
STOPWORDS = {"và", "là", "của", "các", "những"}
NGRAM = (3, 5)
MIN_DF, MAX_DF = 2, 0.95
# loại term có lưu ra file -> tên trường trong .jsonl
FIELDS = {"word": "words", "syllable": "syllables", "word_vncorenlp": "words_vncorenlp"}

VNCORENLP = ROOT / "data/vncorenlp"
VNCORENLP_SOURCE = "https://raw.githubusercontent.com/vncorenlp/VnCoreNLP/master/"
# chỉ tải phần tách từ, không cần các mô hình POS, NER, parse
VNCORENLP_SHA256 = {
    "VnCoreNLP-1.2.jar": "9e2811cdbc2ddfc71d04be5dc36e185c88dcd1ad4d5d69e4ff2e1369dccf7793",
    "models/wordsegmenter/vi-vocab": "0a47c5b55bbce163029d37730a67b9479740388695c29c106c112b815613eaa5",
    "models/wordsegmenter/wordsegmenter.rdr": "9e62f96bd93e37a24f364238e8d8ae986fa5dad6dbc9f4eae622ab3651b7fa06",
}

"""
- DF: độ phổ biến của term trong kho tài liệu
    + quá thiếm < 2 thì có thể là nhiễu 
    + 0.95*61425 tại liệu = max DF: vượt ngưỡng thì quá nhiều không có giá trị

- chưa test độ hiệu quả của 2 và 0.95 
term chỉ có ở một tài liệu thường là lỗi gõ, mã số hoặc tên hiếm. Nó gần như không bao giờ khớp với query, mà vẫn làm vocabulary phình to.
"""


def keep(tokens):
    """Bỏ token chỉ có dấu câu và stopword. Dùng chung để so các cách tách cho công bằng."""
    return [t for t in tokens if any(c.isalnum() for c in t) and t not in STOPWORDS]


def word_terms(text):
    from pyvi import ViTokenizer
    return keep(ViTokenizer.tokenize(text).split())


def syllable_terms(text):
    """Đầu vào đã chữ thường và NFC (bước 01). Dấu câu là ranh giới: "nđ-cp" -> "nđ", "cp"."""
    return keep(re.findall(r"\w+", text))


def load_vncorenlp():
    """Tải file nếu chưa có, kiểm tra SHA-256, rồi khởi động JVM."""
    for name, digest in VNCORENLP_SHA256.items():
        path = VNCORENLP / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            print(f"Tải {name}...")
            urllib.request.urlretrieve(VNCORENLP_SOURCE + name, path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{path}: SHA-256 không khớp, xóa file rồi chạy lại để tải lại")
    import py_vncorenlp
    # hàm này đổi thư mục làm việc sang VNCORENLP; các đường dẫn ở đây đều tuyệt đối nên không sao
    return py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=str(VNCORENLP))


def vncorenlp_terms(model, text):
    """word_segment trả về danh sách câu, mỗi câu là chuỗi từ cách nhau bởi dấu cách.
    VnCoreNLP còn tự đổi kiểu đặt dấu (hòa -> hoà, ủy -> uỷ); PyVi giữ nguyên."""
    return keep(" ".join(model.word_segment(text)).split())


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
    df = {}
    with Pool(workers) as pool:
        # JVM khởi động sau khi đã tạo các tiến trình con
        model = load_vncorenlp() if shutil.which("java") else None
        if model is None:
            print("KHÔNG TÌM THẤY JAVA: bỏ qua word_vncorenlp", flush=True)
            (DST / "vocab_word_vncorenlp.json").unlink(missing_ok=True)  # tránh để lại bản cũ
        else:
            assert vncorenlp_terms(model, "xe ô tô của tôi") == ["xe", "ô_tô", "tôi"]
        for src in sorted(SRC.rglob("*.jsonl")):
            rows = read(src)
            texts = [r["text"] for r in rows]
            terms = {"word": pool.map(word_terms, texts, chunksize=64),
                     "syllable": pool.map(syllable_terms, texts, chunksize=64)}
            if model is not None:
                terms["word_vncorenlp"] = [vncorenlp_terms(model, t) for t in texts]
            dst = DST / src.relative_to(SRC)
            dst.parent.mkdir(parents=True, exist_ok=True)
            with dst.open("w", encoding="utf-8") as out:
                for i, row in enumerate(rows):
                    out.write(json.dumps({"id": row["id"], **{FIELDS[k]: v[i] for k, v in terms.items()}},
                                         ensure_ascii=False) + "\n")
            if src.name == "corpus.jsonl":  # vocabulary chỉ lấy từ corpus, không nhìn query
                n_docs = len(rows)
                for kind, docs in terms.items():
                    df[kind] = Counter(t for doc in docs for t in set(doc))
                df["char"] = Counter(t for text in texts for t in set(char_terms(text)))
            print(f"{src.relative_to(SRC)}: {len(rows)} dòng", flush=True)
    for kind, counts in df.items():
        vocab = {t: d for t, d in sorted(counts.items()) if MIN_DF <= d <= MAX_DF * n_docs}
        (DST / f"vocab_{kind}.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
        print(f"vocab_{kind}: {len(counts)} term -> giữ {len(vocab)} ({len(vocab) / len(counts):.1%})")


if __name__ == "__main__":
    assert list(char_terms("phạt", (3, 3))) == [" ph", "phạ", "hạt", "ạt "]
    assert word_terms("xe ô tô của tôi") == ["xe", "ô_tô", "tôi"]
    assert syllable_terms("xe ô tô của tôi, gì?") == ["xe", "ô", "tô", "tôi", "gì"]
    assert syllable_terms("100/2019/nđ-cp") == ["100", "2019", "nđ", "cp"]
    main()

"""
1. Đọc: dùng read.
2. Tách term: dùng word_terms.
3. Lưu: ghi kết quả tách từ ra out/02_terms/.
4. Lập vocabulary (chỉ với corpus): đếm DF bằng word_terms và char_terms, lọc 2 <= DF <= 0.95 × N, rồi lưu vocab_word.json và vocab_char.json.

char_terms chỉ được dùng ở bước 4 để đếm DF. Kết quả của nó không được lưu ra file.

syllable và word_vncorenlp: lưu trong cùng file .jsonl và có vocab riêng, giống word.
Các bước 03-05 chưa dùng hai loại này.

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