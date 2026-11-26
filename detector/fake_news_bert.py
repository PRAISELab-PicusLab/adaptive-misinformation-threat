from functools import lru_cache

from transformers import pipeline

MODEL_NAME = "jy46604790/Fake-News-Bert-Detect"
LABELS = {"LABEL_1": "REAL", "LABEL_0": "FAKE"}


@lru_cache(maxsize=1)
def _load():
    return pipeline("text-classification", model=MODEL_NAME, tokenizer=MODEL_NAME)


def detect_fake_news_bert(title: str, text: str):
    result = _load()(f"{title} {text}", truncation=True)[0]
    return LABELS.get(result["label"], result["label"]), result["score"]
