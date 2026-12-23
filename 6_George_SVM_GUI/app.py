"""Product Review Classifier GUI. Run with: streamlit run app.py"""
import sys
from pathlib import Path

import joblib
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))   # the model needs text_utils.py from the main folder
MODEL_PATH = HERE / "best_model.joblib"
ICONS = {"Negative": "👎", "Neutral": "😐", "Positive": "👍"}
EXAMPLES = {
    "Positive example": "Absolutely love this dress, the fit is perfect and the fabric is so soft!",
    "Neutral example": "It's okay. The color is nice but the fit is a bit off, not sure I will keep it.",
    "Negative example": "Terrible quality, the seams ripped after one wash. I returned it.",
}


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def use_example(text):
    st.session_state.review = text


st.set_page_config(page_title="Product Review Classifier", page_icon="🛍️")
st.title("Product Review Classifier")
st.write("Type a clothing review in English and the model predicts its sentiment.")

bundle = load_model()
for column, (name, text) in zip(st.columns(3), EXAMPLES.items()):
    column.button(name, on_click=use_example, args=(text,), width="stretch")

review = st.text_area("Review", key="review", height=130)

if st.button("Classify", type="primary"):
    if not any(ch.isalpha() for ch in review):
        st.warning("Please write a review first.")
    else:
        probabilities = bundle["pipeline"].predict_proba([review])[0]
        best = probabilities.argmax()
        label = bundle["labels"][best]
        st.subheader(f"{ICONS[label]} {label}")
        for name, p in zip(bundle["labels"], probabilities):
            st.progress(float(p), text=f"{name}: {p:.0%}")

st.caption(f"Model: {bundle['name']}")
