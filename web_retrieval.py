# claim_verification/web_retrieval.py

import os
import sys
from typing import List
import requests
import textwrap

# Ensure project root is on sys.path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from utils.config import GOOGLE_API_KEY, GOOGLE_CSE_ID

SEARCH_URL = "https://www.googleapis.com/customsearch/v1"


def _google_custom_search(query: str, num_results: int = 5) -> List[dict]:
    """
    Call Google Custom Search API and return raw items.
    """
    if not GOOGLE_API_KEY or not GOOGLE_CSE_ID:
        raise RuntimeError("Google API key / CSE ID not configured in utils.config.")

    params = {
        "key": GOOGLE_API_KEY,
        "cx": GOOGLE_CSE_ID,
        "q": query,
        "num": num_results,
    }

    resp = requests.get(SEARCH_URL, params=params, timeout=10)
    resp.raise_for_status()
    data = resp.json()

    return data.get("items", [])


def retrieve_evidence_web(claim: str, k: int = 5) -> List[str]:
    """
    Retrieve evidence snippets from the web using Google Custom Search.
    Returns list of short text snippets (title + snippet) to feed into NLI.
    """
    items = _google_custom_search(claim, num_results=k)
    evidences: List[str] = []

    for item in items:
        title = item.get("title", "") or ""
        snippet = item.get("snippet", "") or ""
        text = f"{title}. {snippet}".strip()
        text = " ".join(text.split())
        if len(text) > 400:
            text = textwrap.shorten(text, width=400, placeholder="...")
        if text:
            evidences.append(text)

    return evidences
