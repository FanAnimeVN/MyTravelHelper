"""Tiền xử lý văn bản và các quy tắc không cần model: tách câu, tách mệnh đề, dò mẫu thực thể."""
from __future__ import annotations

import re
import unicodedata

from . import config


def normalize(text: str) -> str:
    """Chuẩn hoá Unicode (NFC), gộp khoảng trắng thừa nhưng giữ xuống dòng."""
    text = unicodedata.normalize("NFC", text or "")
    lines = [re.sub(r"[ \t\r\f\v]+", " ", line).strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line)


def split_reviews(text: str) -> list[str]:
    """Mỗi dòng không rỗng là một đánh giá."""
    return [line for line in normalize(text).split("\n") if line]


def split_sentences(text: str, max_words: int = 150) -> list[tuple[int, str]]:
    """Tách câu, trả về (vị trí bắt đầu, câu). Câu quá dài được cắt nhỏ để không vượt giới hạn token."""
    result: list[tuple[int, str]] = []
    for match in re.finditer(r"[^.!?\n]+(?:[.!?]+(?!\d)|$)?|(?<=\d)[.,]\d+[^.!?\n]*[.!?]*", text):
        sentence = match.group()
        if not sentence.strip():
            continue
        if result and re.match(r"[.,]\d", sentence):  # dấu chấm của số thập phân: ghép lại câu trước
            start, previous = result.pop()
            result.append((start, text[start:match.end()]))
            continue
        words = list(re.finditer(r"\S+", sentence))
        for i in range(0, len(words), max_words):
            chunk = words[i:i + max_words]
            start, end = chunk[0].start(), chunk[-1].end()
            result.append((match.start() + start, sentence[start:end]))
    return result


def _keyword_pattern(keyword: str) -> re.Pattern[str]:
    return re.compile(rf"(?<!\w){re.escape(keyword)}(?!\w)", re.IGNORECASE)


def contains_any(text: str, keywords: tuple[str, ...]) -> bool:
    """Văn bản có chứa một trong các từ khoá (khớp trọn từ, không phân biệt hoa thường)."""
    text = unicodedata.normalize("NFC", text)
    return any(_keyword_pattern(word).search(text) for word in keywords)


_ASPECT_PATTERNS = {
    key: [_keyword_pattern(word) for word in words] for key, (_, words) in config.ASPECTS.items()
}


def find_aspects(clause: str) -> list[str]:
    """Các khía cạnh được nhắc tới trong mệnh đề, theo từ khoá."""
    cleaned = unicodedata.normalize("NFC", clause)
    for phrase in config.ASPECT_STOP_PHRASES:
        cleaned = _keyword_pattern(phrase).sub(" ", cleaned)
    return [key for key, patterns in _ASPECT_PATTERNS.items() if any(p.search(cleaned) for p in patterns)]


_CONTRAST = re.compile(
    r"(?<!\w)(?:" + "|".join(re.escape(w) for w in config.CONTRAST_WORDS) + r")(?!\w)", re.IGNORECASE
)


def split_clauses(review: str) -> list[str]:
    """Tách đánh giá thành các mệnh đề, mỗi mệnh đề thường chỉ nói một ý.

    Ranh giới: dấu câu, dấu phẩy và từ nối tương phản. Mảnh không nhắc khía cạnh nào được ghép vào
    mảnh đứng trước trong cùng một ý (ví dụ "Phòng rộng, rất thoáng" là một mệnh đề).
    """
    clauses: list[str] = []
    for _, sentence in split_sentences(normalize(review)):
        for part in _CONTRAST.split(sentence):
            group_start = len(clauses)
            for piece in re.split(r"[;]|,(?!\d)", part):
                piece = piece.strip(" .!?-–")
                if not piece:
                    continue
                if len(clauses) > group_start and not find_aspects(piece):
                    clauses[-1] = f"{clauses[-1]}, {piece}"
                else:
                    clauses.append(piece)
    return clauses


# ------------------------------------------------------------------ mẫu thực thể mà model NER không có
_NUMBER_WORD = r"(?:\d+|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười)"
_AMOUNT = r"\d+(?:[.,]\d+)*"
PATTERNS: list[tuple[str, str]] = [
    ("DURATION", rf"{_NUMBER_WORD}\s*ngày(?:\s*{_NUMBER_WORD}\s*đêm)?|{_NUMBER_WORD}\s*đêm"),
    ("DATE", r"(?:ngày\s+)?\d{1,2}/\d{1,2}(?:/\d{2,4})?|ngày\s+\d{1,2}\s+tháng\s+\d{1,2}|tháng\s+\d{1,2}"),
    ("DATE", r"cuối tuần(?:\s+(?:này|sau|tới))?|tuần\s+(?:này|sau|tới)|tháng\s+(?:này|sau|tới)|hôm nay|ngày mai|"
             r"(?:sáng|trưa|chiều|tối)\s+(?:nay|mai)|(?:dịp|kỳ nghỉ)\s+(?:tết|lễ|hè|noel|giáng sinh)"),
    ("PEOPLE", rf"(?:(?:gia đình|nhóm|đoàn)\s+)?{_NUMBER_WORD}\s*(?:người(?:\s+lớn)?|khách|trẻ em|em bé|bé)|"
               r"hai vợ chồng|cặp đôi|một mình"),
    ("BUDGET", rf"(?:(?:dưới|trên|khoảng|tầm|từ|tối đa|không quá)\s+)?{_AMOUNT}(?:\s*(?:-|–|đến|tới)\s*{_AMOUNT})?"
               r"\s*(?:triệu|tr|nghìn|ngàn|k|đồng|vnđ|vnd|đ|usd|đô)(?!\w)(?:\s*(?:/|một|mỗi)\s*(?:đêm|người|ngày|phòng))?"),
]
_COMPILED = [(kind, re.compile(rf"(?<!\w)(?:{pattern})(?!\w)", re.IGNORECASE)) for kind, pattern in PATTERNS]


def match_patterns(text: str) -> list[tuple[str, int, int]]:
    """Dò thời gian, thời lượng, số người, ngân sách. Trả về (loại, bắt đầu, kết thúc), không chồng nhau."""
    found = [(kind, m.start(), m.end()) for kind, regex in _COMPILED for m in regex.finditer(text)]
    found.sort(key=lambda item: (item[1], -(item[2] - item[1])))
    result: list[tuple[str, int, int]] = []
    for item in found:
        if not result or item[1] >= result[-1][2]:
            result.append(item)
    return result
