# fake_news/datasets.py

import pandas as pd
from typing import List, Tuple

# For real LIAR dataset, labels are like: pants-fire, false, barely-true, half-true, mostly-true, true
# For our tiny dummy file, we'll just use "true"/"false".

LABEL_MAP = {
    "pants-fire": 0,
    "false": 0,
    "barely-true": 0,
    "half-true": 1,
    "mostly-true": 1,
    "true": 1,
    # for dummy file
    "FAKE": 0,
    "REAL": 1,
}

def load_tsv_dummy(path: str) -> Tuple[List[str], List[int]]:
    """
    Load a simple TSV file with columns: id, label, statement.
    For now used with our tiny dummy dataset.
    """
    df = pd.read_csv(path, sep="\t")
    texts = df["statement"].astype(str).tolist()
    labels_str = df["label"].astype(str).tolist()

    labels = []
    for lab in labels_str:
        lab_lower = lab.strip().lower()
        if lab_lower in ["true"]:
            labels.append(1)
        elif lab_lower in ["false"]:
            labels.append(0)
        else:
            # fallback if using LIAR-style labels later
            labels.append(LABEL_MAP.get(lab_lower, 0))
    return texts, labels
