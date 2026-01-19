# scripts/eval_fake_news.py

import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fake_news.load_liar import load_liar_tsv
from fake_news.baseline_tfidf import load_baseline_model
from fake_news.combined_model import load_combined_model
from sklearn.metrics import accuracy_score, f1_score


def eval_baseline(tsv_path: str):
    texts, labels = load_liar_tsv(tsv_path)
    model = load_baseline_model()
    y_pred = model.predict(texts)
    acc = accuracy_score(labels, y_pred)
    f1 = f1_score(labels, y_pred)
    print(f"[Baseline] Accuracy: {acc:.4f}, F1: {f1:.4f}")


def eval_combined(tsv_path: str):
    texts, labels = load_liar_tsv(tsv_path)
    model = load_combined_model()

    preds = []
    for t in texts:
        res = model.predict(title=t, body="")
        preds.append(1 if res["label"] == "REAL" else 0)

    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds)
    print(f"[Combined] Accuracy: {acc:.4f}, F1: {f1:.4f}")


if __name__ == "__main__":
    path = "data/liar/train.tsv"
    print("Evaluating on:", path)
    eval_baseline(path)
    eval_combined(path)
