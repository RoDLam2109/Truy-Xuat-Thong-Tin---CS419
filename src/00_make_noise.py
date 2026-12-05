"""
00 - Sinh bộ nhiễu NoiseV2 từ query sạch. Chạy sau 00_prepare_data.py.

5 bộ đơn, mỗi bộ một loại lỗi:
  v2_no_diacritics  bỏ dấu cả từ (mức -> muc, đường -> duong)
  v2_telex          lỗi bộ gõ: thiếu phím dấu, thừa phím dấu, hiện nguyên phím (dduwowcj);
                    mỗi câu chỉ dùng Telex HOẶC VNI
  v2_typo           lỗi phím: nhầm phím cạnh, thiếu, đảo, lặp chữ, dính từ
  v2_phonetic       sai chính tả theo phát âm; mỗi câu chỉ theo một giọng Bắc HOẶC Nam
  v2_abbrev         viết tắt theo cụm: "quy định" -> "qđ", "như thế nào" -> "ntn"
3 bộ ghép, trộn telex + typo + phonetic + abbrev:
  v2_mixed_low/medium/high   lỗi của low nằm trong medium, lỗi của medium nằm trong high

Liều lượng: làm sai 20% số từ của câu (ghép: 10%, 20%, 40%), ít nhất một chỗ.
Viết tắt một cụm 3 từ tính là 3 từ. Câu không đủ chỗ để tạo lỗi thì nhận ít hơn.
Giữ nguyên: từ chứa số, từ đứng ngay sau số, tên viết hoa giữa câu (trừ khi viết tắt cả cụm:
"Việt Nam" -> "vn").
Bỏ dấu dùng cùng liều lượng 20% để so được với các loại lỗi khác.
Từ bị làm sai được phép trùng một từ có nghĩa khác (tranh -> chanh, bản -> ban): người viết vẫn
mắc kiểu lỗi này, và nó làm câu hỏi khó tìm hơn.

Vào:  data/zalo_legal/queries_clean.jsonl, queries_val.jsonl
Ra:   data/zalo_legal/NoiseV2/test/v2_*.jsonl  {"id", "text", "errors": [[vị trí từ, gốc, lỗi, loại], ...]}
      data/zalo_legal/NoiseV2/val/v2_*.jsonl   validation, cùng dạng
      data/zalo_legal/NoiseV2/xem_mau.csv      câu test sạch cạnh 8 bản nhiễu, để đọc kiểm tra
"""
import csv
import json
import re
import unicodedata
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/zalo_legal"
OUT = DATA / "NoiseV2"
SPLITS = {"queries_clean.jsonl": "test", "queries_val.jsonl": "val"}
SEED = 42
RATE = 0.2
MIXED = {"low": 0.1, "medium": 0.2, "high": 0.4}
KINDS = ("telex", "typo", "phonetic", "abbrev")  # thành phần của bộ ghép; đổi thì đổi seed của bộ ghép
TELEX_SHARE = 0.8  # giả định: đa số người dùng gõ Telex, còn lại gõ VNI

# Mỗi dạng viết tắt chỉ trỏ tới một cụm. Sau khi đọc câu nhiễu của test, đã bỏ các cụm làm sai nghĩa;
# mọi chỉnh sửa đều xong trước khi chấm điểm.
ABBREV = {
    # từ đơn
    "không": ["ko", "k"], "được": ["đc", "dc"], "với": ["vs"], "trong": ["trg"], "những": ["nhg"],
    "gì": ["j"], "người": ["ng"], "trước": ["trc"], "làm": ["lm"], "cũng": ["cx"], "việc": ["vc"],
    "nước": ["nc"], "nhiều": ["nhìu"], "biết": ["bít"], "phải": ["fải"], "mình": ["mk"], "rồi": ["r"],
    "đang": ["đg"],
    # cụm thường gặp trong câu hỏi
    "như thế nào": ["ntn"], "bao nhiêu": ["bn"], "quy định": ["qđ"], "đối với": ["đv"], "ô tô": ["oto"],
    "xe máy": ["xm"], "xử phạt": ["xp"], "vi phạm": ["vp"], "hành chính": ["hc"], "trách nhiệm": ["tn"],
    "đăng ký": ["đky"], "điều kiện": ["đk"], "trường hợp": ["th"], "thông tin": ["tt"], "sử dụng": ["sd"],
    "cơ quan": ["cq"], "cơ sở": ["cs"], "tổ chức": ["tc"], "thời gian": ["tg"], "nội dung": ["nd"],
    "văn bản": ["vb"], "hướng dẫn": ["hd"], "yêu cầu": ["yc"], "báo cáo": ["bc"], "kiểm tra": ["ktra"],
    "hoạt động": ["hđộng"], "hồ sơ": ["hsơ"], "quyết định": ["qđịnh"], "thông báo": ["tbáo"],
    "nhiệm vụ": ["nvụ"], "thanh toán": ["ttoán"], "điện thoại": ["đthoại"], "phương tiện": ["pt"],
    # lĩnh vực, đối tượng
    "công ty": ["cty"], "doanh nghiệp": ["dn"], "giao thông": ["gt"], "hợp đồng": ["hđ"], "lao động": ["lđ"],
    "nghị định": ["nđ"], "thông tư": ["ttư"], "pháp luật": ["pl"], "giáo dục": ["gd"], "đào tạo": ["đt"],
    "giáo viên": ["gv"], "học sinh": ["hs"], "sinh viên": ["sv"], "nhân viên": ["nv"], "thành viên": ["tv"],
    "cán bộ": ["cb"], "công chức": ["cc"], "khách hàng": ["kh"], "giám đốc": ["gđ"], "bác sĩ": ["bs"],
    "bệnh viện": ["bv"], "ngân hàng": ["nh"], "đại học": ["đh"], "cao đẳng": ["cđ"], "việt nam": ["vn"],
    "kinh doanh": ["kd"], "kinh tế": ["kte"], "quản lý": ["ql"], "sản xuất": ["sx"], "sản phẩm": ["sp"],
    "nhà nước": ["nn"], "chính phủ": ["cp"], "quốc gia": ["qg"], "xã hội": ["xh"], "tài khoản": ["tk"],
    "tài sản": ["ts"], "công an": ["ca"], "thành phố": ["tp"], "bảo hiểm": ["bh"], "xây dựng": ["xd"],
    "công trình": ["ct"], "dịch vụ": ["dv"], "hàng hóa": ["hh"], "xuất khẩu": ["xk"], "nhập khẩu": ["nk"],
    "chứng khoán": ["ck"], "môi trường": ["mt"], "kỹ thuật": ["kt"],
    "hàng không": ["hk"],
    # danh sách rỗng = giữ nguyên cả cụm, vì "không", "trước" ở đây không phải từ phủ định hay chỉ thời gian
    "không khí": [], "không gian": [], "không lưu": [], "không quân": [], "phòng không": [], "trước bạ": [],
    # cụm dài có dạng viết tắt quen thuộc
    "giấy chứng nhận": ["gcn"], "bất động sản": ["bđs"], "hợp tác xã": ["htx"],
    "khu công nghiệp": ["kcn"], "sách giáo khoa": ["sgk"], "người lao động": ["nlđ"],
    "bảo hiểm xã hội": ["bhxh"], "bảo hiểm y tế": ["bhyt"], "bảo hiểm thất nghiệp": ["bhtn"],
    "giấy phép lái xe": ["gplx"], "ủy ban nhân dân": ["ubnd"], "hội đồng nhân dân": ["hđnd"],
    "hội đồng quản trị": ["hđqt"], "tòa án nhân dân": ["tand"], "căn cước công dân": ["cccd"],
    "chứng minh nhân dân": ["cmnd"], "trách nhiệm hữu hạn": ["tnhh"], "phòng cháy chữa cháy": ["pccc"],
    "an toàn giao thông": ["atgt"], "an toàn thực phẩm": ["attp"], "cảnh sát giao thông": ["csgt"],
    "tai nạn giao thông": ["tngt"], "tai nạn lao động": ["tnlđ"], "đăng ký kinh doanh": ["đkkd"],
    "vi phạm hành chính": ["vphc"], "thủ tục hành chính": ["tthc"], "hợp đồng lao động": ["hđlđ"],
    "ngân sách nhà nước": ["nsnn"], "bảo vệ môi trường": ["bvmt"], "công nghệ thông tin": ["cntt"],
    "quyền sử dụng đất": ["qsdđ"], "nghĩa vụ quân sự": ["nvqs"], "trung học cơ sở": ["thcs"],
    "trung học phổ thông": ["thpt"], "người sử dụng lao động": ["nsdlđ"],
}
MAX_PHRASE = max(len(p.split()) for p in ABBREV)
# Lỗi chính tả rất hay gặp theo cụm, thêm vào ngoài các quy tắc phát âm
MISSPELL = {
    "xử lý": "sử lý", "sử dụng": "xử dụng", "bổ sung": "bổ xung", "dành cho": "giành cho",
    "chia sẻ": "chia sẽ", "sáp nhập": "sát nhập", "năng suất": "năng xuất", "lãi suất": "lãi xuất",
    "xuất trình": "suất trình", "kỹ thuật": "kỷ thuật", "kỷ luật": "kỹ luật", "nghỉ phép": "nghĩ phép",
    "giải quyết": "dải quyết", "sơ suất": "sơ xuất",
}

TONES = {"́": "s1", "̀": "f2", "̉": "r3", "̃": "x4", "̣": "j5"}  # dấu -> phím Telex, VNI
SHAPES = {"̂", "̆", "̛"}  # mũ, trăng, móc
RAW_KEYS = ({"â": "aa", "ê": "ee", "ô": "oo", "ă": "aw", "ơ": "ow", "ư": "uw", "đ": "dd"},
            {"â": "a6", "ê": "e6", "ô": "o6", "ă": "a8", "ơ": "o7", "ư": "u7", "đ": "d9"})
ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
NEIGHBORS = {c: [n for n in row[max(0, i - 1):i + 2] if n != c] for row in ROWS for i, c in enumerate(row)}
NORTH = [("tr", "ch"), ("ch", "tr"), ("s", "x"), ("x", "s"), ("l", "n"), ("n", "l"),
         ("gi", "d"), ("d", "gi"), ("r", "d")]
SOUTH_ENDS = [("n", "ng"), ("c", "t"), ("t", "c")]
SOUTH_VOWELS = ("a", "ă", "â", "u", "ư", "uô", "ươ", "iê", "yê")  # các vần giọng Nam đọc lẫn âm cuối
JOIN = "\0"  # đánh dấu từ dính liền với từ sau
WORD = re.compile(r"(\W*)([^\W\d_]+)(\W*)")


def nfd(text):
    return unicodedata.normalize("NFD", text)


def nfc(text):
    return unicodedata.normalize("NFC", text)


def strip_marks(text):
    plain = "".join(c for c in nfd(text) if not unicodedata.combining(c))
    return nfc(plain).replace("đ", "d").replace("Đ", "D")


def drop(text, marks):
    return nfc("".join(c for c in nfd(text) if c not in marks))


# Mỗi hàm dưới đây trả về các nhóm lỗi; chọn đều theo nhóm rồi mới chọn trong nhóm.

def telex(word, method):
    """method: 0 = Telex, 1 = VNI"""
    tone = next((c for c in nfd(word) if c in TONES), None)
    key = TONES[tone][method] if tone else ""
    no_tone = drop(word, TONES)
    raw = "".join(RAW_KEYS[method].get(c, c) for c in no_tone) + key
    shapes = []
    for i, c in enumerate(word):
        plain = "d" if c == "đ" else drop(c, SHAPES)
        if plain != c:
            shapes.append(word[:i] + plain + word[i + 1:])
    return [[no_tone], [no_tone + key], shapes, [raw]]   # được -> đươc, đươcj, đuợc, dduwowcj


def typo(word, rng):
    if len(word) < 3:
        return []
    i, j = rng.randrange(len(word)), rng.randrange(len(word) - 1)
    near = [word[:k] + n + word[k + 1:] for k, c in enumerate(word) for n in NEIGHBORS.get(c, [])]
    missing = word[:i] + word[i + 1:]
    swapped = word[:j] + word[j + 1] + word[j] + word[j + 2:]
    # "aa", "dd" là cách gõ dấu chứ không phải lặp phím
    double = [word[:i] + word[i] + word[i:]] if word[i] in NEIGHBORS and word[i] not in "aeioud" else []
    # Nhầm phím cạnh được tính hai lần vì là lỗi chính của loại này
    groups = [near, near, [missing], [swapped], double, [word + JOIN]]
    return groups


def phonetic(word, north):
    out = []
    if north:
        for a, b in NORTH:
            rest = word[len(a):]
            plain = strip_marks(rest)
            if not word.startswith(a) or not plain or plain[0] not in "aeiouy":
                continue                                        # "n" không áp vào "ng", "nh"
            if b == "gi" and (plain[0] == "i" or re.match("o[ae]|u[yaeo]", plain)):
                continue                                        # không ai viết "gioanh", "giuy"
            out.append(b + rest)
    else:
        for a, b in SOUTH_ENDS:
            vowel = re.search("[aeiouyăâêôơư]*$", drop(word[:-len(a)], TONES))[0]
            if word.endswith(a) and any(vowel == v or vowel in ("o" + v, "u" + v) for v in SOUTH_VOWELS):
                out.append(word[:-len(a)] + b)
        for a, b in (("̉", "̃"), ("̃", "̉")):  # hỏi <-> ngã
            if a in nfd(word):
                out.append(nfc(nfd(word).replace(a, b)))
    return [[w] for w in out]


def candidates(tokens, kind, rng, style):
    """Mọi chỗ làm sai được theo loại lỗi `kind`: [(vị trí đầu, số từ, chữ thay thế)]."""
    parts = [WORD.fullmatch(t) for t in tokens]
    low = [p[2].lower() if p else None for p in parts]
    after_number = [i > 0 and any(c.isdigit() for c in tokens[i - 1]) for i in range(len(tokens))]

    def phrase(i, n):
        """Cụm n từ từ vị trí i, hoặc None nếu bị dấu câu hay số cắt ngang."""
        group = parts[i:i + n]
        if (len(group) < n or not all(group) or after_number[i]
                or any(p[3] for p in group[:-1]) or any(p[1] for p in group[1:])):
            return None
        return " ".join(low[i:i + n])

    out, i = [], 0
    if kind == "abbrev":
        while i < len(tokens):
            size = next((n for n in range(MAX_PHRASE, 0, -1) if phrase(i, n) in ABBREV), 0)
            name = size == 1 and i > 0 and tokens[i] != tokens[i].lower()
            shorts = ABBREV[phrase(i, size)] if size and not name else []
            if shorts:
                short = rng.choice(shorts)
                out.append((i, size, parts[i][1] + short + parts[i + size - 1][3]))
            i += size or 1
        return out
    for i, part in enumerate(parts):
        if not part or after_number[i] or (i > 0 and tokens[i] != tokens[i].lower()):
            continue
        word = low[i]
        if kind == "no_diacritics":
            groups = [[strip_marks(word)]]
        elif kind == "telex":
            groups = telex(word, style["vni"])
        elif kind == "typo":
            groups = typo(word, rng)
        else:
            groups = phonetic(word, style["north"])
            for start, k in ((i, 0), (i - 1, 1)):  # từ này là từ thứ k của một cụm hay viết sai
                wrong = MISSPELL.get(phrase(start, 2)) if start >= 0 else None
                if wrong and wrong.split()[k] != word:
                    groups.append([wrong.split()[k]])
        # Chỉ dính vào từ thường ngay sau, không dính vào dấu câu, số hay tên riêng
        can_join = not part[3] and i + 1 < len(tokens) and low[i + 1] == tokens[i + 1].strip("?,.;:!")
        groups = [[w for w in g if w != word and (can_join or not w.endswith(JOIN))] for g in groups]
        groups = [g for g in groups if g]
        if groups:
            wrong = rng.choice(rng.choice(groups))
            if part[2][0].isupper():
                wrong = wrong[0].upper() + wrong[1:]
            out.append((i, 1, part[1] + wrong + part[3]))
    return out


def add_noise(qid, text, kinds, rate):
    """Làm sai một câu. Mọi lựa chọn chỉ phụ thuộc SEED, loại lỗi và id nên chạy lại ra y hệt."""
    rng = Random(f"{SEED}|{'+'.join(kinds)}|{qid}")
    tokens = text.split()
    style = {"vni": int(rng.random() >= TELEX_SHARE), "north": rng.random() < 0.5}
    spots = {k: candidates(tokens, k, rng, style) for k in kinds}
    if kinds == ("phonetic",) and len(spots["phonetic"]) < round(RATE * len(tokens)):
        other = candidates(tokens, "phonetic", rng, {"north": not style["north"]})
        spots["phonetic"] = max(spots["phonetic"], other, key=len)  # giọng này ít chỗ sai thì đổi giọng
    for found in spots.values():
        rng.shuffle(found)

    # Lấy dần từng lỗi theo một thứ tự cố định: tỉ lệ cao luôn chứa trọn các lỗi của tỉ lệ thấp
    target, covered, used, errors = max(1, round(rate * len(tokens))), 0, set(), []
    while covered < target:
        spots = {k: [s for s in found if not used & set(range(s[0], s[0] + s[1]))] for k, found in spots.items()}
        usable = [k for k in kinds if spots[k]]
        if not usable:
            break
        kind = rng.choice(usable)
        start, size, wrong = spots[kind].pop()
        if covered and covered + size - target > target - covered:
            break                                               # thêm cụm này thì lệch xa mục tiêu hơn
        used.update(range(start, start + size))
        covered += size
        errors.append((start, size, wrong, kind))

    errors.sort()
    out, i = [], 0
    for start, size, wrong, _ in errors:
        out += [*tokens[i:start], wrong]
        i = start + size
    noisy = " ".join(out + tokens[i:]).replace(JOIN + " ", "").replace(JOIN, "")
    return noisy, [[s, " ".join(tokens[s:s + n]), w.replace(JOIN, "_"), k] for s, n, w, k in errors]


def main():
    sets = {k: ((k,), RATE) for k in ("no_diacritics", *KINDS)}
    sets.update({f"mixed_{level}": (KINDS, rate) for level, rate in MIXED.items()})
    for source, name in SPLITS.items():
        with (DATA / source).open(encoding="utf-8") as f:
            queries = [json.loads(line) for line in f]
        out = OUT / name
        out.mkdir(parents=True, exist_ok=True)
        total = sum(len(q["text"].split()) for q in queries)
        table = {"id": [q["id"] for q in queries], "clean": [q["text"] for q in queries]}
        print(f"{source} -> NoiseV2/{name}/")
        for kind, (kinds, rate) in sets.items():
            rows = []
            for q in queries:
                noisy, errors = add_noise(q["id"], q["text"], kinds, rate)
                rows.append({"id": q["id"], "text": noisy, "errors": errors})
            table[kind] = [r["text"] for r in rows]
            with (out / f"v2_{kind}.jsonl").open("w", encoding="utf-8") as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
            changed = sum(bool(r["errors"]) for r in rows)
            wrong = sum(len(e[1].split()) for r in rows for e in r["errors"])
            print(f"  v2_{kind:<14} {changed}/{len(rows)} câu bị đổi, {wrong / total:.1%} số từ bị sai", flush=True)
        if name == "test":
            with (OUT / "xem_mau.csv").open("w", encoding="utf-8-sig", newline="") as f:  # -sig để Excel đọc đúng dấu
                csv.writer(f).writerows([table, *zip(*table.values())])


if __name__ == "__main__":
    shorts = [s for group in ABBREV.values() for s in group]
    assert len(shorts) == len(set(shorts)), "một dạng viết tắt trỏ tới nhiều cụm"
    assert telex("được", 0) == [["đươc"], ["đươcj"], ["dược", "đuợc", "đưọc"], ["dduwowcj"]]
    assert telex("phạt", 1) == [["phat"], ["phat5"], [], ["phat5"]]
    assert ["ohạt"] == [w for w in typo("phạt", Random(0))[0] if w[0] == "o"]
    assert phonetic("trường", True) == [["chường"]]
    assert phonetic("nghĩa", True) == [] and phonetic("nghĩa", False) == [["nghỉa"]]
    assert phonetic("doanh", True) == [] and phonetic("học", False) == []
    assert add_noise("x", "cảng hàng không có không khí", ("abbrev",), 1)[0] == "cảng hk có không khí"
    assert phonetic("toàn", False) == [["toàng"]] and phonetic("biết", False) == [["biếc"]]
    assert add_noise("x", "Quy định 18 tuổi", ("abbrev",), 1) == ("qđ 18 tuổi", [[0, "Quy định", "qđ", "abbrev"]])
    noisy, errors = add_noise("x", "Mức phạt khi quay đầu xe ô tô trên đường cao tốc", ("no_diacritics",), 0.2)
    assert len(errors) == 2 and all(w == strip_marks(a) != a for _, a, w, _ in errors), errors
    assert add_noise("x", "Phạt 500 đồng", ("no_diacritics",), 1)[0] == "Phat 500 đồng"  # sau số: giữ
    for n in range(50):  # lỗi của mức thấp phải nằm trong mức cao
        low, high = (add_noise(str(n), "Mức phạt khi quay đầu xe ô tô trên đường cao tốc như thế nào?",
                               KINDS, r)[1] for r in (0.1, 0.4))
        assert all(e in high for e in low)
    main()
