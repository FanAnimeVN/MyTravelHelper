"""MyTravelHelper: trợ lý du lịch phân tích văn bản tiếng Việt bằng model Hugging Face chạy trên máy.

Chạy:  streamlit run app.py
Lần đầu dùng mỗi chức năng, model tương ứng được tải về thư mục đệm của Hugging Face (tổng khoảng 1,5 GB).
"""
from __future__ import annotations

import html
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))  # chạy từ thư mục nào cũng import được gói travelhelper
if ROOT.as_posix().startswith("/mount/src"):  # đang chạy trên Streamlit Community Cloud, RAM giới hạn
    os.environ.setdefault("LOW_MEMORY", "1")

import altair as alt
import pandas as pd
import streamlit as st

from travelhelper import analysis, config, models

st.set_page_config(page_title="MyTravelHelper", page_icon="🧳", layout="wide")

REVIEW_EXAMPLE = (
    "Phòng sạch sẽ, rộng rãi nhưng giá hơi đắt.\n"
    "Nhân viên phục vụ nhiệt tình, đồ ăn sáng quá tệ.\n"
    "View biển tuyệt đẹp, hải sản tươi ngon, sẽ quay lại!\n"
    "Xe đưa đón đến trễ, thái độ tài xế khó chịu."
)
REQUEST_EXAMPLES = {
    "Đặt phòng": "Đặt phòng khách sạn ở Đà Nẵng ngày 12/12 cho 2 người, ngân sách dưới 1 triệu/đêm.",
    "Lịch trình": "Lên lịch trình 3 ngày 2 đêm ở Đà Lạt cho gia đình 4 người vào tháng 6.",
    "Hai nhu cầu": "Tôi cần đặt phòng gần biển và thuê xe máy ở Phú Quốc cuối tuần này.",
    "Đặt tour": "Đặt giúp mình tour Cù Lao Chàm ngày mai cho 4 người.",
    "Hỏi đường": "Đi từ chợ Bến Thành đến Dinh Độc Lập đi đường nào nhanh nhất?",
}
TOPIC_EXAMPLE = (
    "Bãi biển Mỹ Khê cát trắng, nước trong xanh.\n"
    "Cao lầu và mì Quảng ở đây ngon khó cưỡng.\n"
    "Đại Nội Huế cổ kính, hướng dẫn viên kể chuyện rất hay.\n"
    "Chợ đêm nhiều quà lưu niệm, giá cả phải chăng."
)
ENTITY_COLORS = {
    "LOCATION": "#cfe8ff", "PERSON": "#ffe0b2", "ORGANIZATION": "#e1d5f5", "MISCELLANEOUS": "#e0e0e0",
    "DATE": "#d5f5d5", "DURATION": "#d5f5ee", "PEOPLE": "#fff3b0", "BUDGET": "#ffd6d6",
}
SENTIMENT_COLORS = {"Tích cực": "#2e9e5b", "Trung tính": "#9aa0a6", "Trái chiều": "#f0b400", "Tiêu cực": "#d62728"}
MODEL_NAMES = {"sentiment": "phân tích cảm xúc", "zero_shot": "phân loại zero-shot", "ner": "nhận dạng thực thể"}


@st.cache_resource(show_spinner=False)
def load_model(kind: str):
    """Mỗi model chỉ nạp một lần cho mọi phiên, dù script chạy lại nhiều lần."""
    return models.LOADERS[kind]()


def get_model(kind: str):
    with st.spinner(f"Đang nạp model {MODEL_NAMES[kind]} (lần đầu cần tải về, có thể mất vài phút)…"):
        try:
            return load_model(kind)
        except Exception as exc:  # mất mạng, hết đĩa, thiếu RAM...
            st.error(f"Không nạp được model {MODEL_NAMES[kind]}: {type(exc).__name__}: {exc}")
            st.stop()


def fill(key: str, text: str) -> None:
    st.session_state[key] = text


def icon_name(label: str) -> str:
    return f"{config.SENTIMENT_ICONS[label]} {config.SENTIMENT_LABELS[label]}"


# ============================================================================ cảm xúc theo khía cạnh
def show_review_results(results: list[analysis.ReviewResult]) -> None:
    counts = pd.Series([r.overall.label for r in results]).value_counts()
    columns = st.columns(4)
    columns[0].metric("Số đánh giá", len(results))
    for column, label in zip(columns[1:], ("POS", "NEU", "NEG")):
        column.metric(icon_name(label), int(counts.get(label, 0)))

    rows = [{"Khía cạnh": a.aspect, "Cảm xúc": a.name} for r in results for a in r.aspects]
    if rows:
        st.subheader("Cảm xúc theo khía cạnh")
        chart = (
            alt.Chart(pd.DataFrame(rows))
            .mark_bar()
            .encode(
                y=alt.Y("Khía cạnh:N", sort="-x", title=None),
                x=alt.X("count():Q", title="Số đánh giá nhắc tới", axis=alt.Axis(tickMinStep=1)),
                color=alt.Color("Cảm xúc:N", scale=alt.Scale(domain=list(SENTIMENT_COLORS),
                                                              range=list(SENTIMENT_COLORS.values()))),
                tooltip=["Khía cạnh:N", "Cảm xúc:N", "count():Q"],
            )
        )
        st.altair_chart(chart, width="stretch")

    st.subheader("Chi tiết từng đánh giá")
    for index, result in enumerate(results, 1):
        title = f"{index}. {icon_name(result.overall.label)} ({result.overall.score:.0%}): {result.text[:90]}"
        with st.expander(title, expanded=index <= 3):
            st.write(result.text)
            if not result.aspects:
                st.caption("Không nhận ra khía cạnh nào (giá cả, dịch vụ, phòng, ăn uống, vị trí, vệ sinh).")
                continue
            frame = pd.DataFrame(
                {
                    "Khía cạnh": [a.aspect for a in result.aspects],
                    "Cảm xúc": [icon_name(a.label) for a in result.aspects],
                    "Cân bằng (-1 đến 1)": [round(a.score, 2) for a in result.aspects],
                    "Mệnh đề liên quan": [" | ".join(c for c, _ in a.clauses) for a in result.aspects],
                }
            )
            st.dataframe(frame, hide_index=True, width="stretch")


def tab_reviews() -> None:
    st.write("Cảm xúc của cả đánh giá và của từng khía cạnh: giá cả, dịch vụ, phòng ở, ăn uống, vị trí, vệ sinh.")
    st.button("Dùng ví dụ", key="example_reviews", on_click=fill, args=("reviews_text", REVIEW_EXAMPLE))
    st.text_area("Đánh giá du lịch (mỗi dòng một đánh giá)", key="reviews_text", height=130)
    if st.button("Phân tích cảm xúc", key="run_reviews", type="primary"):
        st.session_state.pop("review_results", None)
        try:
            reviews = analysis.check_reviews(st.session_state.get("reviews_text", ""))
        except analysis.InputError as exc:
            st.error(str(exc))
        else:
            model = get_model("sentiment")
            with st.spinner("Đang phân tích…"):
                st.session_state["review_results"] = [analysis.analyze_review(model, text) for text in reviews]
    if st.session_state.get("review_results"):
        show_review_results(st.session_state["review_results"])


# ============================================================================ ý định và thực thể
def highlight(text: str, entities: list[analysis.Entity]) -> str:
    """Văn bản đã thoát HTML, mỗi thực thể được tô màu kèm tên loại."""
    parts, last = [], 0
    for e in entities:
        if e.start < last:
            continue
        parts.append(html.escape(text[last:e.start]))
        parts.append(
            f"<span style='background:{ENTITY_COLORS.get(e.kind, '#eee')};color:#111;border-radius:6px;padding:2px 5px'>"
            f"{html.escape(text[e.start:e.end])} <small style='opacity:.65'>{e.type_name}</small></span>"
        )
        last = e.end
    parts.append(html.escape(text[last:]))
    return "<div style='line-height:2.3'>" + "".join(parts).replace("\n", "<br>") + "</div>"


def show_request_result(result: dict) -> None:
    intents, entities, scores = result["intents"], result["entities"], result["scores"]
    if intents:
        st.success(f"**Hiểu yêu cầu:** {analysis.summarize_request(intents, entities)}")
    else:
        st.warning("Chưa rõ nhu cầu. Bạn muốn tìm chỗ ở, đặt tour, hỏi đường, tìm quán ăn hay điểm tham quan?")
    st.subheader("Thực thể trong yêu cầu")
    st.markdown(highlight(result["text"], entities), unsafe_allow_html=True)
    if entities:
        frame = pd.DataFrame(
            {
                "Loại": [e.type_name for e in entities],
                "Nội dung": [e.text for e in entities],
                "Nguồn": [e.source for e in entities],
                "Điểm": [f"{e.score:.0%}" if e.score is not None else "—" for e in entities],
            }
        )
        st.dataframe(frame, hide_index=True, width="stretch")
    else:
        st.caption("Không tìm thấy thực thể nào.")
    st.subheader("Điểm các ý định")
    frame = pd.DataFrame(
        {
            "Ý định": [s.name for s in scores],
            "Xác suất zero-shot": [round(s.score, 3) for s in scores],
            "Có từ khoá": ["✔" if s.keyword else "" for s in scores],
            "Điểm xếp hạng": [round(analysis.intent_rank(s), 3) for s in scores],
        }
    )
    st.dataframe(frame, hide_index=True, width="stretch")
    st.caption(f"Điểm xếp hạng = xác suất zero-shot, cộng {config.INTENT_KEYWORD_BONUS} nếu câu có từ khoá của ý định.")


def tab_request() -> None:
    st.write("Nhận biết **ý định** và trích xuất **địa điểm, người, thời gian, số người, ngân sách** từ yêu cầu.")
    for column, (label, text) in zip(st.columns(len(REQUEST_EXAMPLES)), REQUEST_EXAMPLES.items()):
        column.button(label, key=f"example_request_{label}", on_click=fill, args=("request_text", text))
    st.text_area("Yêu cầu của bạn", key="request_text", height=90)
    if st.button("Phân tích yêu cầu", key="run_request", type="primary"):
        st.session_state.pop("request_result", None)
        try:
            text = analysis.check_text(st.session_state.get("request_text", ""))
        except analysis.InputError as exc:
            st.error(str(exc))
        else:
            zero_shot, ner = get_model("zero_shot"), get_model("ner")
            with st.spinner("Đang phân tích…"):
                scores = analysis.classify_intent(zero_shot, text)
                st.session_state["request_result"] = {
                    "text": text,
                    "scores": scores,
                    "intents": analysis.main_intents(scores),
                    "entities": analysis.extract_entities(ner, text),
                }
    if st.session_state.get("request_result"):
        show_request_result(st.session_state["request_result"])


# ============================================================================ chủ đề
def show_topic_results(results: list[tuple[str, list[analysis.LabelScore]]], threshold: float) -> None:
    chosen = [(text, analysis.selected_topics(scores, threshold), scores) for text, scores in results]
    counts = pd.Series([name for _, names, _ in chosen for name in names], dtype="object").value_counts()
    if not counts.empty:
        st.subheader("Chủ đề được nhắc nhiều nhất")
        frame = counts.rename_axis("Chủ đề").reset_index(name="Số đánh giá")
        chart = alt.Chart(frame).mark_bar(color="#3a6ea5").encode(
            y=alt.Y("Chủ đề:N", sort="-x", title=None),
            x=alt.X("Số đánh giá:Q", axis=alt.Axis(tickMinStep=1)),
            tooltip=["Chủ đề:N", "Số đánh giá:Q"],
        )
        st.altair_chart(chart, width="stretch")
    for index, (text, names, scores) in enumerate(chosen, 1):
        st.markdown(f"**{index}. {html.escape(text)}**")
        st.markdown(" ".join(f":blue-badge[{name}]" for name in names) or "_Không có chủ đề nào đạt ngưỡng._")
        with st.expander("Điểm chi tiết"):
            st.dataframe(
                pd.DataFrame(
                    {
                        "Chủ đề": [s.name for s in scores],
                        "Điểm zero-shot": [round(s.score, 3) for s in scores],
                        "Có từ khoá": ["✔" if s.keyword else "" for s in scores],
                    }
                ),
                hide_index=True,
                width="stretch",
            )


def tab_topics() -> None:
    st.write("Phát hiện các **chủ đề** được nhắc tới trong đánh giá (một đánh giá có thể có nhiều chủ đề).")
    st.button("Dùng ví dụ", key="example_topics", on_click=fill, args=("topics_text", TOPIC_EXAMPLE))
    st.text_area("Đánh giá du lịch (mỗi dòng một đánh giá)", key="topics_text", height=130)
    threshold = st.slider(
        "Ngưỡng điểm zero-shot (chủ đề có từ khoá luôn được ghi nhận)", 0.50, 0.99, config.TOPIC_THRESHOLD, 0.01,
        key="topic_threshold",
    )
    if st.button("Phát hiện chủ đề", key="run_topics", type="primary"):
        st.session_state.pop("topic_results", None)
        try:
            reviews = analysis.check_reviews(st.session_state.get("topics_text", ""))
        except analysis.InputError as exc:
            st.error(str(exc))
        else:
            model = get_model("zero_shot")
            progress = st.progress(0.0, text="Đang phân tích…")
            results = []
            for index, text in enumerate(reviews, 1):
                results.append((text, analysis.detect_topics(model, text)))
                progress.progress(index / len(reviews), text=f"Đã phân tích {index}/{len(reviews)} đánh giá")
            progress.empty()
            st.session_state["topic_results"] = results
    if st.session_state.get("topic_results"):
        show_topic_results(st.session_state["topic_results"], threshold)


def tab_models() -> None:
    st.dataframe(pd.DataFrame(config.MODEL_INFO), hide_index=True, width="stretch")
    st.write(
        "Cả ba model chạy trên CPU của máy đang chạy ứng dụng, không gọi Inference Providers và không cần token. "
        "Model được lưu trong thư mục đệm Hugging Face (đổi bằng biến môi trường `HF_HOME`)."
    )
    st.caption(
        f"Model zero-shot đang dùng: {config.zero_shot_model()}"
        + (" (chế độ tiết kiệm RAM: float16, chậm hơn)" if models.low_memory() else "")
    )


def main() -> None:
    st.title("🧳 MyTravelHelper")
    st.write("Trợ lý du lịch phân tích văn bản tiếng Việt bằng model Hugging Face miễn phí chạy trên máy.")
    tabs = st.tabs(["💬 Cảm xúc đánh giá", "🧭 Hiểu yêu cầu", "🏷️ Chủ đề", "ℹ️ Model"])
    with tabs[0]:
        tab_reviews()
    with tabs[1]:
        tab_request()
    with tabs[2]:
        tab_topics()
    with tabs[3]:
        tab_models()


main()
