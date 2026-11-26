"""ReadQA - Streamlit GUI for extractive question answering."""
import html

import streamlit as st

from qa_engine import QAEngine, MAX_PASSAGE_CHARS

st.set_page_config(page_title="ReadQA - Question Answering", page_icon="🔎", layout="wide")

EXAMPLES = {
    "Space (answerable)": (
        "The Apollo 11 mission landed the first humans on the Moon on July 20, 1969. "
        "Astronauts Neil Armstrong and Buzz Aldrin walked on the lunar surface while "
        "Michael Collins orbited above in the command module. The mission was launched "
        "by a Saturn V rocket from Kennedy Space Center in Florida.",
        "Who orbited the Moon while the others walked on it?",
    ),
    "Science (answerable)": (
        "Photosynthesis is the process by which green plants convert sunlight, water and "
        "carbon dioxide into glucose and oxygen. It takes place mainly in the chloroplasts, "
        "which contain the pigment chlorophyll.",
        "Where does photosynthesis take place?",
    ),
    "Not in passage (unanswerable)": (
        "The Apollo 11 mission landed the first humans on the Moon on July 20, 1969. "
        "Neil Armstrong and Buzz Aldrin walked on the lunar surface.",
        "What is the capital of France?",
    ),
}


@st.cache_resource(show_spinner="Loading the QA model (first run downloads it)...")
def get_engine() -> QAEngine:
    return QAEngine()


def highlight(passage: str, start: int, end: int) -> str:
    if start < 0 or end <= start:
        return html.escape(passage).replace("\n", "<br>")
    # offsets refer to the cleaned passage, which we pass in below
    return (
        html.escape(passage[:start])
        + "<mark style='background:#ffe066;padding:2px 4px;border-radius:4px'>"
        + html.escape(passage[start:end])
        + "</mark>"
        + html.escape(passage[end:])
    ).replace("\n", "<br>")


def main():
    engine = get_engine()

    st.title("🔎 ReadQA - Question Answering System")
    st.caption("Answers come only from the passage you provide, not from general knowledge.")

    with st.sidebar:
        st.header("About")
        if engine.engine_name == "transformer":
            st.success(f"Model: {engine.model_name}")
        else:
            st.warning("Fallback mode (TF-IDF). Install `transformers` + `torch` for full accuracy.")
            if engine.load_error:
                with st.expander("Why?"):
                    st.code(engine.load_error[:800])
        st.markdown(
            "**How it works**\n1. Passage + question are cleaned\n2. Tokenised and split into "
            "overlapping windows\n3. Model predicts the answer span (or *no answer*)\n"
            "4. Best span + confidence shown"
        )
        st.header("Examples")
        choice = st.selectbox("Load an example", ["-"] + list(EXAMPLES))
        if st.button("Load example") and choice != "-":
            st.session_state["passage"], st.session_state["question"] = EXAMPLES[choice]
            st.session_state.pop("result", None)

    st.session_state.setdefault("passage", "")
    st.session_state.setdefault("question", "")

    left, right = st.columns(2)
    with left:
        passage = st.text_area("Passage", key="passage", height=300,
                               placeholder="Paste the passage here...")
        st.caption(f"{len(passage.split())} words (max {MAX_PASSAGE_CHARS:,} characters)")
    with right:
        question = st.text_input("Question", key="question",
                                 placeholder="Ask something answered in the passage...")
        go = st.button("Get Answer", type="primary", use_container_width=True)

        if go:
            with st.spinner("Reading the passage..."):
                st.session_state["result"] = engine.answer(passage, question)

        res = st.session_state.get("result")
        if res is not None:
            if res.answerable:
                st.subheader("Answer")
                st.success(res.answer)
                st.progress(min(max(res.confidence, 0.0), 1.0))
                st.write(f"**Confidence:** {res.confidence:.1%}")
            else:
                st.warning(res.message or "No answer found in the passage.")
            for w in res.warnings:
                st.info(w)

    res = st.session_state.get("result")
    if res is not None and res.answerable and res.start >= 0:
        from qa_engine import clean_text
        st.markdown("##### Answer highlighted in passage")
        st.markdown(highlight(clean_text(passage)[:MAX_PASSAGE_CHARS], res.start, res.end),
                    unsafe_allow_html=True)


if __name__ == "__main__":
    main()
