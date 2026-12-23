import re

LABELS = ["Negative", "Neutral", "Positive"]   # 0, 1, 2

def clean_text(text):
    if not isinstance(text, str):
        return ""
    t = text.lower()
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)
    t = t.replace("n't", " not")
    t = re.sub(r"[^a-z\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()
