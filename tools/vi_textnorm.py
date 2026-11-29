#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CHUẨN HÓA VĂN BẢN TIẾNG VIỆT CHO TTS (giữ dấu câu để TTS ngắt nghỉ tự nhiên)
  - Số nguyên -> chữ (tới hàng tỷ): 1967 -> "một nghìn chín trăm sáu mươi bảy"
  - Số có dấu phân cách nghìn: 1.000 / 1,000 -> "một nghìn"
  - Số thập phân: 3,5 -> "ba phẩy năm"
  - Ký hiệu: % -> "phần trăm", $ -> "đô la", & -> "và", + -> "cộng"
Ngoài ra có các hàm làm sạch transcript TED (MuST-C/PhoST):
  - bỏ tên người nói ở đầu câu ("Pat Mitchell: ..."), gộp gạch nối bị tách ("Al - Sakkaf" -> "Al-Sakkaf"),
    bỏ chú thích âm thanh "(Laughter)", "(Vỗ tay)", ký hiệu nhạc "♫".
"""
import re

_UNITS = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]


def _read_two_digits(n, full=False):
    """Đọc 0..99. full=True: đang ở sau hàng trăm (cần 'lẻ' cho 1..9)."""
    if n < 10:
        return ("lẻ " + _UNITS[n]) if full and n > 0 else _UNITS[n]
    if n < 20:
        return "mười" if n == 10 else "mười " + ("lăm" if n % 10 == 5 else _UNITS[n % 10])
    tens, rem = divmod(n, 10)
    s = _UNITS[tens] + " mươi"
    if rem == 0:
        return s
    if rem == 1:
        return s + " mốt"
    if rem == 4:
        return s + " tư"
    if rem == 5:
        return s + " lăm"
    return s + " " + _UNITS[rem]


def _read_three_digits(n, full=False):
    """Đọc 0..999. full=True: nhóm không đứng đầu (phải đọc cả 'không trăm')."""
    hundreds, rem = divmod(n, 100)
    if hundreds == 0 and not full:
        return _read_two_digits(rem)
    s = _UNITS[hundreds] + " trăm"
    if rem == 0:
        return s
    return s + " " + _read_two_digits(rem, full=True)


def int_to_vi(n):
    """Số nguyên (kể cả rất lớn) -> chữ tiếng Việt."""
    n = int(n)
    if n < 0:
        return "âm " + int_to_vi(-n)
    if n == 0:
        return "không"
    groups = []
    while n > 0:
        n, g = divmod(n, 1000)
        groups.append(g)
    scales = ["", "nghìn", "triệu", "tỷ"]
    words = []
    for i in range(len(groups) - 1, -1, -1):
        g = groups[i]
        if g == 0:
            if i % 3 == 0 and i > 0 and words:     # nhóm tỷ trống vẫn cần chữ "tỷ"
                words.append("tỷ")
            continue
        is_first = (i == len(groups) - 1)
        words.append(_read_three_digits(g, full=not is_first))
        scale = scales[i % 3] if i % 3 else ("tỷ" if i >= 3 else "")
        if scale:
            words.append(scale)
    return re.sub(r"\s+", " ", " ".join(words)).strip()


def _digits_to_vi(s):
    return " ".join(_UNITS[int(c)] for c in s)


def normalize_vi_for_tts(text):
    """Chuẩn hóa câu tiếng Việt để đưa vào TTS. GIỮ dấu câu và chữ hoa."""
    t = str(text or "")
    t = t.replace("’", "'").replace("“", '"').replace("”", '"')
    # Ký hiệu đặc biệt
    t = re.sub(r"(\d)\s*%", r"\1 phần trăm", t)
    t = re.sub(r"\$\s*(\d[\d.,]*)", r"\1 đô la", t)
    t = t.replace("&", " và ").replace(" + ", " cộng ")
    # Số có phân cách nghìn: 1.000.000 hoặc 1,000,000
    t = re.sub(r"\b\d{1,3}(?:[.,]\d{3})+\b", lambda m: int_to_vi(re.sub(r"[.,]", "", m.group(0))), t)
    # Số thập phân: 3,5 hoặc 3.5
    t = re.sub(r"\b(\d+)[.,](\d+)\b", lambda m: f"{int_to_vi(m.group(1))} phẩy {_digits_to_vi(m.group(2)) if m.group(2).startswith('0') else int_to_vi(m.group(2))}", t)
    # Số nguyên còn lại
    t = re.sub(r"\b\d+\b", lambda m: int_to_vi(m.group(0)), t)
    t = re.sub(r"\s+([,.!?;:])", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


# ------------------------------------------------------------------------------
# Làm sạch transcript TED (MuST-C / PhoST)
# ------------------------------------------------------------------------------
_SPEAKER_RE = re.compile(r"^\s*((?:[A-ZÀ-Ỹ][\w'.\-]*)(?:\s+(?:[A-ZÀ-Ỹ][\w'.\-]*|de|da|van|von|al|bin|el)){0,4})\s*:\s+")


def join_split_hyphens(text):
    """'Al - Sakkaf' -> 'Al-Sakkaf', 'five - game' -> 'five-game' (MuST-C tách gạch nối thành token riêng)."""
    return re.sub(r"(\w)\s+-\s+(\w)", r"\1-\2", str(text or ""))


def strip_sound_tags(text):
    """Bỏ chú thích âm thanh: (Laughter), (Vỗ tay), [Music]..."""
    t = re.sub(r"\([^)]*\)", " ", str(text or ""))
    t = re.sub(r"\[[^\]]*\]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def clean_ted_pair(en, vi):
    """Làm sạch một cặp câu TED. Trả về (en, vi) hoặc None nếu cặp không dùng được."""
    if "♫" in (en or "") or "♪" in (en or ""):
        return None   # đoạn hát / nhạc
    en = strip_sound_tags(join_split_hyphens(en))
    vi = strip_sound_tags(join_split_hyphens(vi))
    m = _SPEAKER_RE.match(en)
    if m:
        # Tên người nói không được đọc trong audio -> bỏ ở cả 2 phía (tên thường giữ nguyên khi dịch)
        en = en[m.end():]
        mv = _SPEAKER_RE.match(vi)
        if mv:
            vi = vi[mv.end():]
    en, vi = en.strip(), vi.strip()
    if len(en.split()) < 2 or len(vi.split()) < 2:
        return None
    return en, vi


if __name__ == "__main__":
    for x in ["1967", "105", "2021", "1.000.000", "3,5%", "15", "21", "1001", "1000005", "$20"]:
        print(f"{x:>10} -> {normalize_vi_for_tts(x)}")
    print(clean_ted_pair("Nadia Al - Sakkaf: Well, I'm glad to be here. (Laughter)",
                         "Nadia Al - Sakkaf: Tôi rất sung sướng được ở đây. (Tiếng cười)"))


# ------------------------------------------------------------------------------
# CHUẨN HÓA NGƯỢC (ITN): chữ số tiếng Việt -> chữ số Ả Rập, cho lời chép ASR trước khi dịch máy
#   PhoWhisper viết "một nghìn tám trăm tám mươi chín" / "hai không mười một" -> NLLB dịch thành
#   "one thousand eight hundred..." trong khi tham chiếu FLEURS viết "1889" / "2011" (29/11: mất BLEU ở S2TT).
# ------------------------------------------------------------------------------
_ITN_DIGIT = {"không": 0, "một": 1, "mốt": 1, "hai": 2, "ba": 3, "bốn": 4, "tư": 4, "năm": 5, "lăm": 5,
              "sáu": 6, "bảy": 7, "tám": 8, "chín": 9}
_ITN_SCALE = {"nghìn": 1000, "ngàn": 1000, "triệu": 10 ** 6, "tỷ": 10 ** 9, "tỉ": 10 ** 9}
_ITN_WORDS = set(_ITN_DIGIT) | set(_ITN_SCALE) | {"mười", "mươi", "trăm", "lẻ", "linh"}
_ITN_MULT = {"mười", "mươi", "trăm"} | set(_ITN_SCALE)


def _itn_parse(tokens):
    """Đọc một dãy từ số theo cách ghép (hàng tỷ/triệu/nghìn/trăm/chục). None nếu không hợp lệ.
    Chấp nhận cách nói tắt sau 'trăm': 'chín trăm sáu bảy' = 967."""
    total, group, pending, after_hundred = 0, 0, None, False
    for w in tokens:
        if w in _ITN_DIGIT:
            if pending is not None:
                if not after_hundred:
                    return None
                group += pending * 10          # 'trăm sáu bảy' -> 67
                after_hundred = False
            pending = _ITN_DIGIT[w]
        elif w == "mươi":
            if pending is None:
                return None
            group += pending * 10
            pending, after_hundred = None, False
        elif w == "mười":
            if pending is not None:
                return None
            group += 10
            after_hundred = False
        elif w == "trăm":
            if pending is None:
                return None
            group += pending * 100
            pending, after_hundred = None, True
        elif w in ("lẻ", "linh"):
            after_hundred = False
        elif w in _ITN_SCALE:
            group += pending or 0
            if group == 0:
                return None
            total += group * _ITN_SCALE[w]
            group, pending, after_hundred = 0, None, False
        else:
            return None
    return total + group + (pending or 0)


def _itn_digitwise(tokens):
    """Đọc năm theo từng cụm: 'hai không mười một' = 20|11, 'một chín sáu bảy' = 1|9|6|7. Chỉ chữ số/mười/mươi."""
    out, i = "", 0
    while i < len(tokens):
        t = tokens[i]
        if t == "mười":
            unit = tokens[i + 1] if i + 1 < len(tokens) and tokens[i + 1] in _ITN_DIGIT and tokens[i + 1] != "không" else None
            out += str(10 + (_ITN_DIGIT[unit] if unit else 0))
            i += 2 if unit else 1
        elif t in _ITN_DIGIT and i + 1 < len(tokens) and tokens[i + 1] == "mươi":
            unit = tokens[i + 2] if i + 2 < len(tokens) and tokens[i + 2] in _ITN_DIGIT and tokens[i + 2] != "không" else None
            out += str(_ITN_DIGIT[t] * 10 + (_ITN_DIGIT[unit] if unit else 0))
            i += 3 if unit else 2
        elif t in _ITN_DIGIT:
            out += str(_ITN_DIGIT[t])
            i += 1
        else:
            return None
    return out


def _itn_run(tokens):
    """Một dãy từ số -> chuỗi chữ số, hoặc None nếu không nên đổi."""
    if not tokens:
        return None
    v = _itn_parse(tokens)
    if v is not None and any(t in _ITN_MULT for t in tokens):
        return str(v)
    if len(tokens) >= 3:
        s = _itn_digitwise(tokens)
        if s is not None and len(s) == 4 and s[0] in "12":      # chỉ nhận dạng năm 1xxx / 2xxx
            return s
    return None


def vi_words_to_digits(text):
    """ITN cho lời chép ASR tiếng Việt: đổi các dãy từ số có hàng (mươi/trăm/nghìn...) hoặc dạng đọc năm sang chữ số.
    Không đổi từ số đứng một mình ("một số", "bảy tàu") để không làm hỏng nghĩa. Tham lam: lấy đoạn dài nhất hợp lệ."""
    toks = str(text or "").split()
    clean = [t.lower().strip(".,;:!?") for t in toks]
    out, i = [], 0
    while i < len(toks):
        if clean[i] not in _ITN_WORDS:
            out.append(toks[i])
            i += 1
            continue
        j_max = i
        while j_max < len(toks) and clean[j_max] in _ITN_WORDS:
            j_max += 1
            if toks[j_max - 1][-1:] in ".,;:!?":
                break
        done = False
        for j in range(j_max, i, -1):                     # đoạn dài nhất bắt đầu tại i đổi được
            conv = _itn_run(clean[i:j])
            if conv is not None:
                tail = toks[j - 1][-1:] if toks[j - 1][-1:] in ".,;:!?" else ""
                out.append(conv + tail)
                i, done = j, True
                break
        if not done:
            out.append(toks[i])
            i += 1
    return " ".join(out)
