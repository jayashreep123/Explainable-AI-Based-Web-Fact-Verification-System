# claim_verification/aggregation.py

from typing import List, Dict
import numpy as np

from .nli_model import nli_scores

def aggregate_evidence(
    claim: str,
    evidences: List[str],
    strong_threshold: float = 0.5,
    decision_threshold: float = 0.6,
    alpha: float = 0.5,
) -> Dict:
    """
    Evidence-aware aggregation:
    - For each evidence, run NLI (premise = evidence, hypothesis = claim)
    - Keep only 'strong' evidence where max(entail, contra) >= strong_threshold
    - Aggregate support (entail) and contradiction (contra) across strong evidence
    - Penalize disagreement (variance) when computing confidence
    """

    evidence_results = []

    # 1) Run NLI for each evidence
    for ev in evidences:
        scores = nli_scores(ev, claim)
        entail = scores["ENTAILMENT"]
        contra = scores["CONTRADICTION"]
        neutral = scores["NEUTRAL"]

        evidence_results.append({
            "evidence": ev,
            "entail": entail,
            "contra": contra,
            "neutral": neutral,
        })

    # 2) Filter strong evidence
    strong = [
        e for e in evidence_results
        if max(e["entail"], e["contra"]) >= strong_threshold
    ]

    # If no strong evidence, UNSURE with low-ish confidence
    if not strong:
        return {
            "label": "UNSURE",
            "confidence": 30.0,
            "evidences": evidence_results,
        }

    # 3) Aggregate support / contradiction
    entail_scores = np.array([e["entail"] for e in strong], dtype=float)
    contra_scores = np.array([e["contra"] for e in strong], dtype=float)

    E_support = float(entail_scores.mean())
    E_contra = float(contra_scores.mean())

    var_support = float(entail_scores.var())
    var_contra = float(contra_scores.var())
    disagreement = max(var_support, var_contra)

    # 4) Compute scores
    score_true = E_support
    score_false = E_contra
    score_unknown = 1.0 - max(score_true, score_false)

    # 5) Decide final label
    if score_true > score_false and score_true >= decision_threshold:
        final_label = "TRUE"
        base = score_true
    elif score_false >= decision_threshold:
        final_label = "FALSE"
        base = score_false
    else:
        final_label = "UNSURE"
        base = score_unknown

    # 6) Confidence with disagreement penalty
    penalty = alpha * disagreement
    confidence = max(0.0, min(1.0, base - penalty))
    confidence_percent = round(confidence * 100.0, 2)

    # 7) Sort evidences by relevance for the final label
    if final_label == "TRUE":
        key = "entail"
    elif final_label == "FALSE":
        key = "contra"
    else:
        key = "neutral"

    sorted_evidences = sorted(
        evidence_results,
        key=lambda e: e[key],
        reverse=True,
    )

    return {
        "label": final_label,
        "confidence": confidence_percent,
        "evidences": sorted_evidences,
    }
