from ._hf import SequenceClassifier

detect_fake_news_longformer_awaitinf = SequenceClassifier(
    "Awaitinf/longformer-base-fake_news",
    max_len=1024,
    id2label={0: "FAKE", 1: "REAL"},
    global_attention=True,
)
