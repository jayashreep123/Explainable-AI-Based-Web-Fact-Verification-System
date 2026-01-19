# claim_verification/nli_model.py
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

MODEL_NAME = "roberta-large-mnli"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()

id2label = {
    0: "CONTRADICTION",
    1: "NEUTRAL",
    2: "ENTAILMENT"
}

def nli_scores(premise: str, hypothesis: str):
    """
    Returns probabilities for ENTAILMENT, CONTRADICTION, NEUTRAL
    using RoBERTa-MNLI.
    """
    inputs = tokenizer(
        premise,
        hypothesis,
        return_tensors="pt",
        truncation=True,
        max_length=256
    )

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

    # index 0: contradiction, 1: neutral, 2: entailment
    return {
        "CONTRADICTION": float(probs[0]),
        "NEUTRAL": float(probs[1]),
        "ENTAILMENT": float(probs[2])
    }
