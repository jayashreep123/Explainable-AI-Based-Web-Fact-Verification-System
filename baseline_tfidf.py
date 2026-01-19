# fake_news/baseline_tfidf.py

from typing import List
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
import joblib
import os

from .datasets import load_tsv_dummy

MODEL_PATH = os.path.join("models", "baseline_tfidf.pkl")

def train_baseline_liar(path="data/liar/train.tsv"):
    from fake_news.load_liar import load_liar_tsv
    texts, labels = load_liar_tsv(path)

    vec = TfidfVectorizer(max_features=5000)
    X = vec.fit_transform(texts)

    clf = LogisticRegression(max_iter=2000)
    clf.fit(X, labels)

    joblib.dump({
        "vectorizer": vec,
        "model": clf
    }, MODEL_PATH)

    print(f"[Baseline-LIAR] Saved baseline model to {MODEL_PATH}")

def load_baseline_model():
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"Model file not found at {MODEL_PATH}. Train it first.")
    model = joblib.load(MODEL_PATH)
    return model

def predict_baseline(text: str):
    model = load_baseline_model()
    proba = model.predict_proba([text])[0]  # [p_fake, p_real]
    pred_label = int(proba[1] >= 0.5)
    label = "REAL" if pred_label == 1 else "FAKE"
    conf = float(max(proba[0], proba[1]) * 100.0)
    return {
        "label": label,
        "confidence": round(conf, 2)
    }
