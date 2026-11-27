"""Cấu hình: model sử dụng, tập nhãn (khía cạnh, ý định, chủ đề) và các ngưỡng."""
from __future__ import annotations

import os

SENTIMENT_MODEL = "5CD-AI/Vietnamese-Sentiment-visobert"
DEFAULT_ZERO_SHOT_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
NER_MODEL = "NlpHUST/ner-vietnamese-electra-base"
ZERO_SHOT_ENV = "ZERO_SHOT_MODEL"  # đặt biến này để đổi sang model nhỏ hơn khi máy ít RAM

MODEL_INFO = [
    {"Model": SENTIMENT_MODEL, "Task": "text-classification", "Ngôn ngữ": "Tiếng Việt",
     "Trọng số": "390 MB", "Dùng cho": "Cảm xúc của đánh giá và của từng khía cạnh"},
    {"Model": DEFAULT_ZERO_SHOT_MODEL, "Task": "zero-shot-classification", "Ngôn ngữ": "Đa ngữ (có tiếng Việt)",
     "Trọng số": "558 MB", "Dùng cho": "Ý định của yêu cầu, chủ đề của đánh giá"},
    {"Model": NER_MODEL, "Task": "token-classification", "Ngôn ngữ": "Tiếng Việt",
     "Trọng số": "532 MB", "Dùng cho": "Trích xuất địa điểm, người, tổ chức"},
]


def zero_shot_model() -> str:
    return os.environ.get(ZERO_SHOT_ENV, "").strip() or DEFAULT_ZERO_SHOT_MODEL


# ------------------------------------------------------------------ giới hạn đầu vào
MAX_CHARS = 2000        # mỗi đánh giá / yêu cầu
MAX_REVIEWS = 30        # mỗi lần phân tích

# ------------------------------------------------------------------ cảm xúc
SENTIMENT_LABELS = {"POS": "Tích cực", "NEG": "Tiêu cực", "NEU": "Trung tính", "MIX": "Trái chiều"}
SENTIMENT_ICONS = {"POS": "🟢", "NEG": "🔴", "NEU": "⚪", "MIX": "🟡"}

# Khía cạnh -> (tên hiển thị, từ khoá nhận diện trong mệnh đề)
ASPECTS: dict[str, tuple[str, tuple[str, ...]]] = {
    "price": ("Giá cả", (
        "giá", "giá cả", "chi phí", "tiền", "đắt", "mắc", "rẻ", "phụ phí", "chặt chém", "hợp túi tiền",
    )),
    "service": ("Dịch vụ", (
        "phục vụ", "nhân viên", "lễ tân", "dịch vụ", "thái độ", "hỗ trợ", "chủ nhà", "chủ quán",
        "hướng dẫn viên", "tài xế", "check-in", "nhận phòng", "trả phòng",
    )),
    "room": ("Phòng ở", (
        "phòng", "giường", "nệm", "chăn", "gối", "nhà tắm", "nhà vệ sinh", "toilet", "điều hoà", "điều hòa",
        "máy lạnh", "wifi", "ban công", "cách âm",
    )),
    "food": ("Ăn uống", (
        "đồ ăn", "thức ăn", "món", "ăn sáng", "bữa sáng", "bữa tối", "buffet", "nhà hàng", "quán ăn",
        "đồ uống", "cà phê", "hải sản", "đặc sản", "ăn uống", "ẩm thực", "ngon miệng",
    )),
    "location": ("Vị trí, cảnh quan", (
        "vị trí", "trung tâm", "đường đi", "view", "cảnh", "phong cảnh", "bãi biển", "gần biển", "gần chợ",
        "xa trung tâm", "đi lại",
    )),
    "cleanliness": ("Vệ sinh", (
        "sạch", "sạch sẽ", "bẩn", "dơ", "vệ sinh", "mùi hôi", "hôi", "ẩm mốc", "gián", "kiến", "bụi",
    )),
}
# Cụm từ chứa từ khoá nhưng mang nghĩa khác, bỏ đi trước khi dò khía cạnh.
ASPECT_STOP_PHRASES = ("đánh giá", "văn phòng", "đề phòng", "phòng khi")
# Từ nối tương phản: ranh giới giữa hai ý có thể khác cảm xúc.
CONTRAST_WORDS = ("nhưng mà", "nhưng", "tuy nhiên", "tuy vậy", "bù lại", "có điều", "mỗi tội", "còn", "mà")

# ------------------------------------------------------------------ ý định (zero-shot + từ khoá)
# Nhãn đưa cho model -> (tên hiển thị, từ khoá gợi ý). Câu mẫu, điểm cộng và ngưỡng được chọn trên một tập
# câu phát triển riêng (xem notebook): kết hợp từ khoá đúng nhiều hơn so với chỉ dùng zero-shot.
INTENTS: dict[str, tuple[str, tuple[str, ...]]] = {
    "đặt phòng hoặc tìm chỗ ở": ("Tìm chỗ ở", (
        "khách sạn", "homestay", "resort", "villa", "nhà nghỉ", "đặt phòng", "chỗ ở", "căn hộ", "lưu trú",
    )),
    "tìm quán ăn hoặc món ngon": ("Tìm chỗ ăn uống", (
        "quán", "nhà hàng", "món", "ăn gì", "chỗ ăn", "đặc sản", "ăn uống", "đói", "bún", "phở", "hải sản",
    )),
    "tìm phương tiện di chuyển hoặc đặt vé": ("Di chuyển, đặt vé", (
        "vé máy bay", "vé xe", "vé tàu", "xe khách", "thuê xe", "xe máy", "taxi", "đi xe", "chuyến bay",
        "sân bay", "tàu hoả", "tàu hỏa", "phương tiện",
    )),
    "đặt tour du lịch": ("Đặt tour", (
        "đặt tour", "mua tour", "đăng ký tour", "đi tour", "tour",
    )),
    "hỏi đường đi, nhờ chỉ đường": ("Hỏi đường", (
        "hỏi đường", "đi từ", "đường tới", "chỉ đường", "đường đến", "đường nào", "đi như thế nào", "đi thế nào", "cách đi", "làm sao để đến",
        "làm sao đến", "đường ra", "đường vào",
    )),
    "tìm địa điểm tham quan, vui chơi": ("Tham quan, vui chơi", (
        "tham quan", "đi chơi", "điểm đến", "check-in", "chỗ chơi", "vui chơi", "điểm du lịch", "chỗ nào đẹp",
        "cảnh đẹp",
    )),
    "lên lịch trình cho chuyến đi": ("Lập lịch trình", (
        "lịch trình", "kế hoạch", "sắp xếp", "thứ tự",
    )),
    "hỏi giá hoặc chi phí": ("Hỏi giá, chi phí", (
        "bao nhiêu", "giá", "chi phí", "hết bao nhiêu", "tốn", "phí",
    )),
    "hỏi về thời tiết": ("Hỏi thời tiết", (
        "thời tiết", "mưa", "nắng", "lạnh", "nóng không", "nhiệt độ", "dự báo", "bão",
    )),
    "phàn nàn hoặc yêu cầu hỗ trợ sự cố": ("Khiếu nại, cần hỗ trợ", (
        "hỏng", "bị mất", "mất hành lý", "khiếu nại", "phàn nàn", "bực", "giải quyết", "hỗ trợ", "sự cố",
        "không chạy", "không hoạt động", "hoàn tiền", "tính tiền hai lần",
    )),
}
INTENT_TEMPLATE = "Câu này nói về {}."
INTENT_KEYWORD_BONUS = 0.5  # cộng vào xác suất zero-shot khi câu có từ khoá của ý định
INTENT_MIN_SCORE = 0.4      # không có từ khoá thì xác suất phải đạt ngưỡng này, nếu không coi là chưa rõ

# ------------------------------------------------------------------ chủ đề (zero-shot + từ khoá)
# Một chủ đề được ghi nhận khi đoạn văn có từ khoá của chủ đề, hoặc điểm zero-shot rất cao.
TOPICS: dict[str, tuple[str, tuple[str, ...]]] = {
    "biển và đảo": ("Biển, đảo", (
        "biển", "đảo", "bãi tắm", "san hô", "cát trắng",
    )),
    "đồ ăn thức uống": ("Ẩm thực", (
        "ăn", "món", "đồ uống", "đặc sản", "hải sản", "bánh", "quán", "nhà hàng", "buffet", "bữa sáng", "mì",
        "phở", "cà phê", "nước chấm",
    )),
    "nơi lưu trú, phòng khách sạn": ("Lưu trú", (
        "phòng", "khách sạn", "homestay", "resort", "nhà nghỉ", "giường", "chăn", "nệm", "lưu trú", "villa",
    )),
    "việc đi lại, phương tiện giao thông": ("Di chuyển", (
        "xe", "tàu", "máy bay", "chuyến bay", "đường đèo", "đường đi", "sân bay", "bến", "taxi", "di chuyển",
        "đi lại",
    )),
    "thiên nhiên, núi rừng, phong cảnh": ("Thiên nhiên, cảnh quan", (
        "rừng", "núi", "thác", "đồi", "suối", "thung lũng", "phong cảnh", "thiên nhiên", "cảnh đẹp",
        "ruộng bậc thang", "hồ",
    )),
    "di tích lịch sử, văn hoá": ("Văn hoá, lịch sử", (
        "chùa", "đền", "di tích", "lịch sử", "bảo tàng", "cổ kính", "phố cổ", "triều", "văn hoá", "văn hóa",
        "kiến trúc", "lễ hội",
    )),
    "trò chơi, hoạt động giải trí": ("Vui chơi giải trí", (
        "trò chơi", "công viên", "giải trí", "vui chơi", "rạp", "show", "bar", "cáp treo",
    )),
    "mua sắm, chợ, quà lưu niệm": ("Mua sắm", (
        "chợ", "mua sắm", "mua", "quà", "lưu niệm", "siêu thị", "trung tâm thương mại",
    )),
    "giá cả, chi phí": ("Giá cả", (
        "giá", "tiền", "đắt", "rẻ", "chi phí", "phí",
    )),
    "thái độ phục vụ của con người": ("Dịch vụ, con người", (
        "nhân viên", "phục vụ", "thái độ", "chủ quán", "cô chủ", "chủ nhà", "lễ tân", "hướng dẫn viên",
        "tài xế", "dịch vụ",
    )),
}
TOPIC_TEMPLATE = "Đoạn văn này nói về {}."
TOPIC_THRESHOLD = 0.98
