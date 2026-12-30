import joblib
import streamlit as st

from train import RESULTS, main as train

st.set_page_config(page_title="Review Sentiment Analyzer", page_icon="🎬")
st.title("🎬 Review Sentiment Analyzer")
st.caption("Paste a movie review to see its mood and the words that decided it.")


@st.cache_resource(show_spinner="Training the model for the first time…")
def load_model():
    if not (RESULTS / "model.joblib").exists():
        train()
    return joblib.load(RESULTS / "model.joblib")


def top_words(model, text: str, count: int = 8) -> list[tuple[str, float]]:
    vectorizer, classifier = model[0], model[-1]
    if not hasattr(classifier, "coef_"):
        return []
    row = vectorizer.transform([text]).tocoo()
    names = vectorizer.get_feature_names_out()
    pull = [(names[i], v * classifier.coef_[0][i]) for i, v in zip(row.col, row.data)]
    return sorted(pull, key=lambda item: -abs(item[1]))[:count]


model = load_model()
review = st.text_area("Your review", height=180)
if st.button("Check the mood", type="primary") and review.strip():
    positive = model.predict([review])[0] == 1
    st.subheader("😊 Positive" if positive else "😞 Negative")
    words = top_words(model, review)
    if words:
        st.bar_chart({word: pull for word, pull in words}, horizontal=True)
        st.caption("Bars above zero pull towards positive, below zero towards negative.")
    else:
        st.info("None of these words were in the training data, so treat this as a guess.")
