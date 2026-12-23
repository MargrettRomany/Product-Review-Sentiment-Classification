"""Shared by all model notebooks: data loading, preprocessing pipeline, training and evaluation."""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score

from text_utils import clean_text

SEED = 42
LABELS = ["Negative", "Neutral", "Positive"]   # encoded as 0, 1, 2
DATA = Path(__file__).parent / "data"
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

KEEP = {"no", "not", "nor", "never", "cannot", "none", "nothing",
        "but", "very", "too", "however", "though", "although"}
STOP_WORDS = sorted(ENGLISH_STOP_WORDS - KEEP)


def make_pipeline(model, sampler="passthrough"):
    """Raw review text in, prediction out. Every step is fitted on training data only."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean_text, stop_words=STOP_WORDS,
                                  ngram_range=(1, 2), min_df=2, max_features=10000)),
        ("sampler", sampler),
        ("model", model),
    ])


def load_data():
    """The team's single train/test split, created in Mariam's notebook."""
    train = pd.read_csv(DATA / "Product_Reviews_Train.csv")
    test = pd.read_csv(DATA / "Product_Reviews_Test.csv")
    return train["Review Text"], train["Label"], test["Review Text"], test["Label"]


def train_and_evaluate(name, member, pipeline, param_grid, X_train, y_train, X_test, y_test, n_jobs=-1):
    """Tune with GridSearchCV, evaluate on the test set, and save the model, results and confusion matrix."""
    before = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=n_jobs).mean()
    grid = GridSearchCV(pipeline, param_grid, cv=cv, scoring="f1_macro", n_jobs=n_jobs).fit(X_train, y_train)
    best = grid.best_estimator_
    pred, proba = best.predict(X_test), best.predict_proba(X_test)

    row = {
        "Model": name, "Member": member,
        "CV F1 before tuning": before, "CV F1 after tuning": grid.best_score_,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, average="macro"),
        "Recall": recall_score(y_test, pred, average="macro"),
        "F1": f1_score(y_test, pred, average="macro"),
        "ROC-AUC": roc_auc_score(y_test, proba, multi_class="ovr", average="macro"),
    }
    file_name = name.lower().replace(" ", "_")
    joblib.dump({"name": name, "pipeline": best, "labels": LABELS}, f"{file_name}_model.joblib", compress=3)
    pd.DataFrame([row]).to_csv(f"{file_name}_results.csv", index=False)

    print("Best parameters:", {k.replace("model__", ""): v for k, v in grid.best_params_.items()})
    print(f"CV macro F1: {before:.3f} before tuning, {grid.best_score_:.3f} after tuning\n")
    print("Test set:")
    print(classification_report(y_test, pred, target_names=LABELS))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=LABELS, cmap="Blues", colorbar=False)
    plt.title(f"{name}: confusion matrix")
    plt.tight_layout()
    plt.savefig(f"{file_name}_confusion_matrix.png", dpi=200)
    plt.show()
