"""Các phân tích của trợ lý du lịch. Mỗi hàm nhận pipeline làm tham số nên kiểm thử được bằng pipeline giả."""
from __future__ import annotations

from dataclasses import dataclass, field

from . import config, textutils


class InputError(ValueError):
    """Đầu vào không hợp lệ; thông điệp (tiếng Việt) hiển thị trực tiếp cho người dùng."""


def check_text(text: str) -> str:
    cleaned = textutils.normalize(text)
    if not cleaned:
        raise InputError("Hãy nhập nội dung cần phân tích.")
    if len(cleaned) > config.MAX_CHARS:
        raise InputError(f"Mỗi đoạn tối đa {config.MAX_CHARS} ký tự (đang có {len(cleaned)}).")
    return cleaned


def check_reviews(text: str) -> list[str]:
    reviews = textutils.split_reviews(text)
    if not reviews:
        raise InputError("Hãy nhập ít nhất một đánh giá (mỗi dòng một đánh giá).")
    if len(reviews) > config.MAX_REVIEWS:
        raise InputError(f"Mỗi lần phân tích tối đa {config.MAX_REVIEWS} đánh giá.")
    return [check_text(review) for review in reviews]


# =============================================================== cảm xúc (Text Classification)
@dataclass(frozen=True)
class Sentiment:
    label: str                      # POS / NEG / NEU
    score: float
    scores: dict[str, float]

    @property
    def name(self) -> str:
        return config.SENTIMENT_LABELS[self.label]


def classify_sentiment(pipe, texts: list[str]) -> list[Sentiment]:
    if not texts:
        return []
    raw = pipe(list(texts), top_k=None, truncation=True)
    results = []
    for items in raw:
        scores = {item["label"].upper(): float(item["score"]) for item in items}
        label = max(scores, key=scores.get)
        results.append(Sentiment(label, scores[label], scores))
    return results


@dataclass
class AspectResult:
    key: str
    label: str                      # POS / NEG / NEU / MIX
    score: float                    # trung bình P(tích cực) - P(tiêu cực), từ -1 đến 1
    clauses: list[tuple[str, Sentiment]] = field(default_factory=list)

    @property
    def aspect(self) -> str:
        return config.ASPECTS[self.key][0]

    @property
    def name(self) -> str:
        return config.SENTIMENT_LABELS[self.label]


@dataclass
class ReviewResult:
    text: str
    overall: Sentiment
    aspects: list[AspectResult]


def _combine(clauses: list[tuple[str, Sentiment]]) -> tuple[str, float]:
    labels = {s.label for _, s in clauses}
    balance = sum(s.scores.get("POS", 0) - s.scores.get("NEG", 0) for _, s in clauses) / len(clauses)
    if {"POS", "NEG"} <= labels:
        return "MIX", balance
    for label in ("POS", "NEG"):
        if label in labels:
            return label, balance
    return "NEU", balance


def analyze_review(pipe, review: str) -> ReviewResult:
    """Cảm xúc cả đánh giá và theo khía cạnh: tách mệnh đề, dò khía cạnh, phân loại từng mệnh đề."""
    review = check_text(review)
    clauses = [(clause, textutils.find_aspects(clause)) for clause in textutils.split_clauses(review)]
    relevant = [(clause, keys) for clause, keys in clauses if keys]
    overall, *per_clause = classify_sentiment(pipe, [review] + [clause for clause, _ in relevant])
    grouped: dict[str, list[tuple[str, Sentiment]]] = {}
    for (clause, keys), sentiment in zip(relevant, per_clause):
        for key in keys:
            grouped.setdefault(key, []).append((clause, sentiment))
    aspects = [AspectResult(key, *_combine(grouped[key]), grouped[key]) for key in config.ASPECTS if key in grouped]
    return ReviewResult(review, overall, aspects)


# =============================================================== zero-shot: ý định, chủ đề
@dataclass(frozen=True)
class LabelScore:
    name: str                       # tên hiển thị
    score: float                    # điểm của model zero-shot (0 đến 1)
    keyword: bool                   # đoạn văn có từ khoá của nhãn


def _zero_shot(pipe, text: str, labels: dict, template: str, multi_label: bool) -> list[LabelScore]:
    raw = pipe(text, candidate_labels=list(labels), hypothesis_template=template, multi_label=multi_label)
    return [
        LabelScore(labels[label][0], float(score), textutils.contains_any(text, labels[label][1]))
        for label, score in zip(raw["labels"], raw["scores"])
    ]


def intent_rank(item: LabelScore) -> float:
    return item.score + (config.INTENT_KEYWORD_BONUS if item.keyword else 0.0)


def classify_intent(pipe, request: str) -> list[LabelScore]:
    """Xác suất zero-shot giữa các ý định (tổng bằng 1), xếp theo điểm đã cộng thưởng từ khoá."""
    scores = _zero_shot(pipe, check_text(request), config.INTENTS, config.INTENT_TEMPLATE, multi_label=False)
    return sorted(scores, key=intent_rank, reverse=True)


def main_intents(scores: list[LabelScore]) -> list[str]:
    """Ý định chính, kèm các ý định khác cũng có từ khoá trong câu. Danh sách rỗng = chưa rõ nhu cầu."""
    if not scores or not (scores[0].keyword or scores[0].score >= config.INTENT_MIN_SCORE):
        return []
    return [scores[0].name] + [item.name for item in scores[1:] if item.keyword]


def detect_topics(pipe, review: str) -> list[LabelScore]:
    """Chấm độc lập từng chủ đề; chủ đề có từ khoá xếp trước."""
    scores = _zero_shot(pipe, check_text(review), config.TOPICS, config.TOPIC_TEMPLATE, multi_label=True)
    return sorted(scores, key=lambda item: (item.keyword, item.score), reverse=True)


def selected_topics(scores: list[LabelScore], threshold: float = config.TOPIC_THRESHOLD) -> list[str]:
    return [item.name for item in scores if item.keyword or item.score >= threshold]


# =============================================================== thực thể (Token Classification + quy tắc)
ENTITY_TYPES = {
    "LOCATION": "Địa điểm", "PERSON": "Người", "ORGANIZATION": "Tổ chức", "MISCELLANEOUS": "Khác",
    "DATE": "Thời gian", "DURATION": "Thời lượng", "PEOPLE": "Số người", "BUDGET": "Ngân sách",
}


@dataclass(frozen=True)
class Entity:
    kind: str
    text: str
    start: int
    end: int
    score: float | None             # None với thực thể dò bằng quy tắc

    @property
    def type_name(self) -> str:
        return ENTITY_TYPES.get(self.kind, self.kind)

    @property
    def source(self) -> str:
        return "Quy tắc" if self.score is None else "Model NER"


def extract_entities(pipe, text: str) -> list[Entity]:
    """Gộp thực thể của model NER (chạy từng câu) với thời gian, số người, ngân sách dò bằng quy tắc."""
    text = check_text(text)
    rules = [Entity(kind, text[a:b], a, b, None) for kind, a, b in textutils.match_patterns(text)]
    found: list[Entity] = list(rules)
    for offset, sentence in textutils.split_sentences(text):
        for item in pipe(sentence):
            start, end = offset + int(item["start"]), offset + int(item["end"])
            while start < end and not text[start].isalnum():
                start += 1
            while end > start and not text[end - 1].isalnum():
                end -= 1
            if end <= start or any(start < r.end and r.start < end for r in rules):
                continue
            found.append(Entity(item["entity_group"], text[start:end], start, end, float(item["score"])))
    return sorted(found, key=lambda e: e.start)


def summarize_request(intents: list[str], entities: list[Entity]) -> str:
    """Một câu tóm tắt yêu cầu từ ý định và thực thể đã trích xuất."""
    head = ", ".join(intents) if intents else "Chưa rõ nhu cầu"
    parts = []
    for kind in ("LOCATION", "DATE", "DURATION", "PEOPLE", "BUDGET"):
        values = list(dict.fromkeys(e.text for e in entities if e.kind == kind))
        if values:
            parts.append(f"{ENTITY_TYPES[kind].lower()}: {', '.join(values)}")
    return f"{head}" + (f" ({'; '.join(parts)})" if parts else "")
