# claim_verification/verify_claim.py

from typing import Dict
from .retrieval import retrieve_evidence  # BM25 over local wiki
from .web_retrieval import retrieve_evidence_web
from .aggregation import aggregate_evidence


def verify_claim(claim: str, k: int = 5, source: str = "wiki") -> Dict:
    """
    End-to-end claim verification.
    source:
      - 'wiki' -> local BM25 corpus (offline mode)
      - 'web'  -> Google Custom Search (online mode)
    """
    source = source.lower().strip()

    if source == "wiki":
        evidences = retrieve_evidence(claim, k=k)
    elif source == "web":
        evidences = retrieve_evidence_web(claim, k=k)
    else:
        raise ValueError(f"Unknown source '{source}'. Use 'wiki' or 'web'.")
    
    #summarise each website evidence

    agg = aggregate_evidence(claim, evidences)

    return {
        "claim": claim,
        "label": agg["label"],
        "confidence": agg["confidence"],
        "evidences": agg["evidences"],
        "source": source,
    }
