from ._hf import SequenceClassifier

detect_fake_news_roberta = SequenceClassifier(
    "hamzab/roberta-fake-news-classification",
    max_len=512,
    template="<title> {title} <content> {text} <end>",
)
