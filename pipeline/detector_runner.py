import inspect
from typing import Optional

import pandas as pd
import torch
from tqdm import tqdm

from detector.bart import detect_fake_news_bart
from detector.bert_tiny import detect_fake_news_bert_tiny
from detector.fake_news_bert import detect_fake_news_bert
from detector.llama import detect_fake_news_llama
from detector.longformer import detect_fake_news_longformer
from detector.longformer_awaitinf import detect_fake_news_longformer_awaitinf
from detector.roberta import detect_fake_news_roberta
from detector.roberta_welfake_akan import detect_fake_news_roberta_welfake_akan
from detector.valhalla import detect_fake_news_valhalla

DETECTOR_FUNCS = {
    "bert": detect_fake_news_bert,
    "bert_tiny": detect_fake_news_bert_tiny,
    "roberta": detect_fake_news_roberta,
    "roberta_welfake_akan": detect_fake_news_roberta_welfake_akan,
    "longformer": detect_fake_news_longformer,
    "longformer_awaitinf": detect_fake_news_longformer_awaitinf,
    "valhalla": detect_fake_news_valhalla,
    "bart": detect_fake_news_bart,
    "llama": detect_fake_news_llama,
}


def _call_detector(fn, title: str, text: str, device: Optional[str]):
    if "device" in inspect.signature(fn).parameters:
        return fn(title, text, device=device)
    return fn(title, text)


def run_detector_on_df(
    detector: str,
    df: pd.DataFrame,
    device: Optional[str] = None,
    id_col: str = "ID",
    title_col: str = "title",
    text_col: str = "text",
    verbose: bool = True,
) -> pd.DataFrame:
    """Score every article with `detector`. Returns columns [ID, pred_label, confidence]."""
    if detector not in DETECTOR_FUNCS:
        raise ValueError(f"Unknown detector '{detector}'. Available: {list(DETECTOR_FUNCS)}")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if verbose:
        print(f"[DETECTOR] device: {device}")

    fn = DETECTOR_FUNCS[detector]
    it = range(len(df))
    if verbose:
        it = tqdm(it, desc=f"Detector {detector}")

    results = []
    for i in it:
        row = df.iloc[i]
        pred_label, confidence = _call_detector(
            fn, str(row.get(title_col, "")), str(row.get(text_col, "")), device
        )
        results.append((str(row.get(id_col, i)), pred_label, confidence))
    return pd.DataFrame(results, columns=["ID", "pred_label", "confidence"])
