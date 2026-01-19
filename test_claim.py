# scripts/test_claim.py

import os
import sys

# Add project root to sys.path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from claim_verification.verify_claim import verify_claim


def main():
    if len(sys.argv) < 3:
        print("Usage: python test_claim.py MODE \"your claim here\"")
        print("MODE: wiki | web")
        sys.exit(1)

    mode = sys.argv[1].strip().lower()
    claim = sys.argv[2]

    res = verify_claim(claim, k=5, source=mode)

    print(f"\nSource   : {res['source']}")
    print(f"Claim    : {res['claim']}")
    print(f"Verdict  : {res['label']} ({res['confidence']}% confidence)")
    print("\nEvidence Scores:")
    for ev in res["evidences"]:
        print(f"- {ev['evidence']}")
        print(f"  entail={ev['entail']:.3f}  contra={ev['contra']:.3f}  neutral={ev['neutral']:.3f}")


if __name__ == "__main__":
    main()
