# fake_news/features_claim_consistency.py

from typing import List, Dict
import numpy as np
import re

from claim_verification.verify_claim import verify_claim


def _simple_sentence_split(text: str) -> List[str]:
    """
    Very naive sentence splitter: split on '.', '?', '!' and strip.
    Good enough for now.
    """
    parts = re.split(r"[.!?]\s+", text)
    sentences = [p.strip() for p in parts if p.strip()]
    return sentences


def extract_claims(title: str, body: str, max_claims: int = 4) -> List[str]:
    """
    Extract up to max_claims claims from an article.
    Strategy:
    - Claim 1: title (if not empty)
    - Claims 2..: first sentences from body
    """
    claims: List[str] = []

    title = (title or "").strip()
    body = (body or "").strip()

    if title:
        claims.append(title)

    if body and len(claims) < max_claims:
        sentences = _simple_sentence_split(body)
        for s in sentences:
            if len(claims) >= max_claims:
                break
            if s:
                claims.append(s)

    return claims[:max_claims]


def compute_claim_features(title: str, body: str) -> Dict[str, float]:
    """
    For each extracted claim:
    - Run verify_claim()
    - Collect label and confidence
    Build aggregate features:
    - ratio_true, ratio_false, ratio_unsure
    - avg_conf_true, avg_conf_false, avg_conf_unsure
    - max_conf_true, max_conf_false, max_conf_unsure
    """
    claims = extract_claims(title, body, max_claims=4)

    if not claims:
        # No claims -> default features
        return {
            "ratio_true": 0.0,
            "ratio_false": 0.0,
            "ratio_unsure": 1.0,
            "avg_conf_true": 0.0,
            "avg_conf_false": 0.0,
            "avg_conf_unsure": 0.0,
            "max_conf_true": 0.0,
            "max_conf_false": 0.0,
            "max_conf_unsure": 0.0,
        }

    labels = []
    confs = []

    for c in claims:
        res = verify_claim(c, k=5)
        labels.append(res["label"])
        # res["confidence"] is already % → convert to [0,1] for better stats
        confs.append(res["confidence"] / 100.0)

    k = len(labels)

    def _collect(target_label: str):
        vals = [c for l, c in zip(labels, confs) if l == target_label]
        if not vals:
            return [], 0.0, 0.0
        arr = np.array(vals, dtype=float)
        return vals, float(arr.mean()), float(arr.max())

    _, avg_true, max_true = _collect("TRUE")
    _, avg_false, max_false = _collect("FALSE")
    _, avg_unsure, max_unsure = _collect("UNSURE")

    return {
        "ratio_true": labels.count("TRUE") / k,
        "ratio_false": labels.count("FALSE") / k,
        "ratio_unsure": labels.count("UNSURE") / k,
        "avg_conf_true": avg_true,
        "avg_conf_false": avg_false,
        "avg_conf_unsure": avg_unsure,
        "max_conf_true": max_true,
        "max_conf_false": max_false,
        "max_conf_unsure": max_unsure,
    }


def claim_features_to_vector(feats: Dict[str, float]) -> np.ndarray:
    """
    Convert features dict to fixed-order numpy vector (length 9).
    Order must stay consistent across training and prediction.
    """
    keys = [
        "ratio_true",
        "ratio_false",
        "ratio_unsure",
        "avg_conf_true",
        "avg_conf_false",
        "avg_conf_unsure",
        "max_conf_true",
        "max_conf_false",
        "max_conf_unsure",
    ]
    return np.array([feats.get(k, 0.0) for k in keys], dtype=np.float32)

_claim_cache = {}

def cached_verify_claim(claim):
    if claim in _claim_cache:
        return _claim_cache[claim]
    res = verify_claim(claim, k=5)
    _claim_cache[claim] = res
    return res

