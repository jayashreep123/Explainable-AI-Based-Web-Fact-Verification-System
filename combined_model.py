# fake_news/combined_model.py

import os
from typing import List, Tuple

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
import joblib

from .load_liar import load_liar_tsv
from .features_claim_consistency import compute_claim_features, claim_features_to_vector

COMBINED_MODEL_PATH = os.path.join("models", "combined_fake_news.pkl")


class CombinedFakeNewsModel:
    """
    Combines TF-IDF text features with claim-consistency features.
    """

    def __init__(self):
        self.tfidf = None  # TfidfVectorizer
        self.clf = None    # LogisticRegression

    def fit(self, texts: List[str], labels: List[int]):
        """
        Train combined model:
        - texts: article statements (for now, short statements)
        - labels: 0/1 (FAKE/REAL)
        """
        # Train/test split
        X_train_texts, X_test_texts, y_train, y_test = train_test_split(
            texts, labels, test_size=0.25, random_state=42, stratify=labels
        )

        # 1) Fit TF-IDF on training texts
        self.tfidf = TfidfVectorizer(max_features=5000)
        X_train_tfidf = self.tfidf.fit_transform(X_train_texts)
        X_test_tfidf = self.tfidf.transform(X_test_texts)

        # 2) Compute claim features for each text (treat text as title, empty body for now)
        def build_claim_feat_matrix(text_list: List[str]) -> csr_matrix:
            feat_rows = []
            for t in text_list:
                feats = compute_claim_features(title=t, body="")
                vec = claim_features_to_vector(feats)  # shape (9,)
                feat_rows.append(vec)
            feat_arr = np.vstack(feat_rows)  # shape (n_samples, 9)
            return csr_matrix(feat_arr)

        X_train_claim = build_claim_feat_matrix(X_train_texts)
        X_test_claim = build_claim_feat_matrix(X_test_texts)

        # 3) Concatenate TF-IDF and claim features
        X_train_combined = hstack([X_train_tfidf, X_train_claim])
        X_test_combined = hstack([X_test_tfidf, X_test_claim])

        # 4) Train classifier
        self.clf = LogisticRegression(max_iter=1000)
        self.clf.fit(X_train_combined, y_train)

        # 5) Evaluate
        y_pred = self.clf.predict(X_test_combined)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        print(f"[Combined] Accuracy: {acc:.4f}, F1: {f1:.4f}")

    def predict(self, title: str, body: str = "") -> dict:
        """
        Predict REAL/FAKE for a given article (title + body).
        Currently we treat full text as 'title + body', but keep API clean.
        """
        if self.tfidf is None or self.clf is None:
            raise RuntimeError("CombinedFakeNewsModel is not trained or loaded.")

        # For now, join title + body as one text for TF-IDF
        full_text = (title or "") + " " + (body or "")
        X_text = self.tfidf.transform([full_text])

        feats = compute_claim_features(title=title, body=body)
        feat_vec = claim_features_to_vector(feats).reshape(1, -1)
        X_claim = csr_matrix(feat_vec)

        X_combined = hstack([X_text, X_claim])

        proba = self.clf.predict_proba(X_combined)[0]  # [p_fake, p_real]
        pred_label = int(proba[1] >= 0.5)
        label_str = "REAL" if pred_label == 1 else "FAKE"
        confidence = float(max(proba[0], proba[1]) * 100.0)

        # Include feature info for explainability later
        return {
            "label": label_str,
            "confidence": round(confidence, 2),
            "features": feats,
        }


def train_combined_dummy(tsv_path: str = "data/liar/train.tsv"):
    """
    Train combined model on dummy TSV using:
    - statement text as 'text'
    - 0/1 labels from load_tsv_dummy
    """
    texts, labels = load_liar_tsv(tsv_path)

    model = CombinedFakeNewsModel()
    model.fit(texts, labels)

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, COMBINED_MODEL_PATH)
    print(f"Saved combined model to {COMBINED_MODEL_PATH}")


def load_combined_model() -> CombinedFakeNewsModel:
    if not os.path.exists(COMBINED_MODEL_PATH):
        raise RuntimeError(f"Combined model not found at {COMBINED_MODEL_PATH}. Train it first.")
    model: CombinedFakeNewsModel = joblib.load(COMBINED_MODEL_PATH)
    return model
