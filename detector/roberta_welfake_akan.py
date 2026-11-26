from ._hf import SequenceClassifier

detect_fake_news_roberta_welfake_akan = SequenceClassifier(
    "akanbrown/AI-Fake_News_Detection_Roberta",
    max_len=512,
    id2label={0: "FAKE", 1: "REAL"},
)
