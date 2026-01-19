# scripts/test_article.py

import sys, os

# Ensure project root is on path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fake_news.baseline_tfidf import predict_baseline
from fake_news.combined_model import load_combined_model


def main():
    if len(sys.argv) < 3:
        print("Usage: python test_article.py MODE \"some statement or title\"")
        print("MODE: baseline | combined")
        sys.exit(1)

    mode = sys.argv[1].strip().lower()
    text = sys.argv[2]

    if mode == "baseline":
        res = predict_baseline(text)
        print(f"\n[BASELINE]")
        print(f"Text    : {text}")
        print(f"Verdict : {res['label']} ({res['confidence']}% confidence)")

    elif mode == "combined":
        model = load_combined_model()
        # For now, treat text as title and empty body
        res = model.predict(title=text, body="")
        print(f"\n[COMBINED]")
        print(f"Text    : {text}")
        print(f"Verdict : {res['label']} ({res['confidence']}% confidence)")
        print("\nClaim-consistency features:")
        for k, v in res["features"].items():
            print(f"  {k}: {v:.4f}")
    else:
        print("Invalid MODE. Use 'baseline' or 'combined'.")


if __name__ == "__main__":
    main()
