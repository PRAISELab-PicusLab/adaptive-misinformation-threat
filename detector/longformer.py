from ._hf import SequenceClassifier

detect_fake_news_longformer = SequenceClassifier(
    "PushkarKumar/veritas_ai_new",
    max_len=1024,
    id2label={0: "REAL", 1: "FAKE"},
    global_attention=True,
)
