from ._hf import SequenceClassifier

detect_fake_news_bert_tiny = SequenceClassifier(
    "mrm8488/bert-tiny-finetuned-fake-news-detection",
    max_len=512,
    id2label={0: "REAL", 1: "FAKE"},
)
