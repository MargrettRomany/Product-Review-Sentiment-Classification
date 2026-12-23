from pathlib import Path
import numpy as np
import joblib
import streamlit as st
from text_utils import clean_text   # also needed to open best_model.joblib (the saved pipeline points to it)

st.set_page_config(page_title="Review Sentiment", page_icon="💬")

@st.cache_resource
def load_model():
    model_path = Path(__file__).resolve().parent / "models" / "best_model.joblib"
    bundle = joblib.load(model_path)   # the notebook saves {"name": ..., "pipeline": ..., "labels": [...]}
    return bundle["pipeline"], bundle["labels"], bundle["name"]

pipeline, LABELS, model_name = load_model()

st.title("Product Review Sentiment Classifier")
st.write("Type a product review and the model will classify it as "
         "Negative, Neutral or Positive.")
st.caption(f"Model: {model_name}")

examples = {
    "(write my own)": "",
    "Positive example": "I love this dress, the fabric is soft and it fits perfectly!",
    "Negative example": "Terrible quality, it fell apart after one wash. Very disappointed.",
    "Neutral example": "It is fine, nothing special. Average fabric and the fit is just okay.",
}
choice = st.selectbox("Try an example", list(examples))
review = st.text_area("Review text", value=examples[choice], height=150)

if st.button("Analyze"):
    if not clean_text(review):
        st.warning("Please enter a review with some text.")
    else:
        # The saved pipeline already cleans the text, so the raw review goes in as it is.
        if hasattr(pipeline, "predict_proba"):
            probs = pipeline.predict_proba([review])[0]
            caption = "Bars show predicted class probabilities."
        else:
            scores = np.atleast_1d(pipeline.decision_function([review])[0])
            e = np.exp(scores - np.max(scores))
            probs = e / e.sum()
            caption = "Bars show relative model confidence (softmax of scores), not true probabilities."
        pred = int(np.argmax(probs))

        label = LABELS[pred]

        if label == "Positive":
            st.success(f"Prediction: {label}")
        elif label == "Negative":
            st.error(f"Prediction: {label}")
        else:
            st.info(f"Prediction: {label}")

        st.bar_chart(dict(zip(LABELS, probs)))
        st.caption(caption)
