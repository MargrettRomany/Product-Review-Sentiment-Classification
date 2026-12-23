"""Shared text cleaning. The notebook and the app both import this file,
so a review is cleaned the same way in training and in the GUI."""
import re

CONTRACTIONS = [
    (r"\bcan't\b", "can not"), (r"\bwon't\b", "will not"), (r"n't\b", " not"),
    (r"'re\b", " are"), (r"'ll\b", " will"), (r"'ve\b", " have"),
    (r"'m\b", " am"), (r"'s\b", ""),
]


def clean_text(text):
    """Lowercase, expand contractions (so "didn't" keeps its "not"), keep letters only."""
    text = str(text).lower().replace("\u2019", "'")
    for pattern, replacement in CONTRACTIONS:
        text = re.sub(pattern, replacement, text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()
