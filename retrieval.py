# claim_verification/retrieval.py

from typing import List
import os
import re

from rank_bm25 import BM25Okapi

# Path to your wiki sample file
WIKI_PATH = os.path.join("data", "wiki_sample", "wiki_sample.txt")

_bm25 = None
_corpus_sentences: List[str] = []
_corpus_tokens: List[List[str]] = []


def _load_corpus():
    """
    Load wiki_sample.txt, split into sentences, tokenize.
    This is called lazily when retrieve_evidence() is first used.
    """
    global _bm25, _corpus_sentences, _corpus_tokens

    if _bm25 is not None:
        # already loaded
        return

    if not os.path.exists(WIKI_PATH):
        raise FileNotFoundError(f"Wiki sample file not found at {WIKI_PATH}")

    with open(WIKI_PATH, "r", encoding="utf-8") as f:
        text = f.read()

    # VERY simple sentence split: split on '.', '?', '!' and keep non-empty
    raw_sentences = re.split(r"[.!?]\s+", text)
    sentences = [s.strip() for s in raw_sentences if s.strip()]

    _corpus_sentences = sentences
    _corpus_tokens = [s.lower().split() for s in sentences]

    _bm25 = BM25Okapi(_corpus_tokens)
    print(f"[BM25] Loaded corpus with {len(_corpus_sentences)} sentences from {WIKI_PATH}")


def retrieve_evidence(claim: str, k: int = 5) -> List[str]:
    """
    BM25-based retrieval:
    - load corpus if not loaded
    - tokenize claim
    - return top-k matching sentences
    """
    global _bm25, _corpus_sentences, _corpus_tokens

    if _bm25 is None:
        _load_corpus()

    query_tokens = claim.lower().split()
    scores = _bm25.get_scores(query_tokens)

    # sort indices by score descending
    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

    top_indices = ranked_indices[:k]
    evidences = [_corpus_sentences[i] for i in top_indices]

    return evidences
