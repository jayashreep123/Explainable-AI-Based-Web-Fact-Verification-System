# fake_news/load_liar.py

import os
import csv

def load_liar_tsv(path: str):
    """
    Load LIAR dataset TSV and return:
    - texts (list of statements)
    - labels (0/1)
    """

    label_map = {
        "pants-fire": 0,
        "false": 0,
        "barely-true": 0,
        "half-true": 1,
        "mostly-true": 1,
        "true": 1,
    }

    texts = []
    labels = []

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter='\t')
        for row in reader:
            if len(row) < 3:
                continue

            label = row[1].strip().lower()
            text = row[2].strip()

            if label not in label_map:
                continue

            labels.append(label_map[label])
            texts.append(text)

    return texts, labels
