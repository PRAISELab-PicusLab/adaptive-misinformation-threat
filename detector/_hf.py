from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline


def _device(device: Optional[str]) -> str:
    return device or ("cuda" if torch.cuda.is_available() else "cpu")


class SequenceClassifier:
    """Fine-tuned REAL/FAKE sequence classifier loaded from the Hugging Face Hub.

    `id2label` overrides the checkpoint config when its labels are generic (LABEL_0/LABEL_1).
    """

    def __init__(
        self,
        model_name: str,
        max_len: int,
        id2label: Optional[Dict[int, str]] = None,
        template: str = "{title} {text}",
        global_attention: bool = False,
    ):
        self.model_name = model_name
        self.max_len = max_len
        self.id2label = id2label
        self.template = template
        self.global_attention = global_attention
        self._loaded = None

    def _load(self):
        if self._loaded is None:
            tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            model.eval()
            self._loaded = (tokenizer, model)
        return self._loaded

    def _label(self, model, pred_id: int) -> str:
        if self.id2label is not None:
            return self.id2label.get(pred_id, "FAKE")
        config_labels = getattr(model.config, "id2label", None)
        if isinstance(config_labels, dict) and pred_id in config_labels:
            raw = str(config_labels[pred_id]).upper()
            if "FAKE" in raw:
                return "FAKE"
            if "REAL" in raw or "TRUE" in raw:
                return "REAL"
            return raw
        return "FAKE" if pred_id == 0 else "REAL"

    @torch.inference_mode()
    def __call__(self, title: str, text: str, device: Optional[str] = None) -> Tuple[str, float]:
        device = _device(device)
        tokenizer, model = self._load()
        model = model.to(device)

        input_str = self.template.format(title=title or "", text=text or "").strip()
        enc = tokenizer(input_str, truncation=True, padding="max_length",
                        max_length=self.max_len, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        if self.global_attention:
            mask = torch.zeros_like(enc["input_ids"])
            mask[:, 0] = 1
            enc["global_attention_mask"] = mask

        probs = F.softmax(model(**enc).logits.squeeze(0), dim=-1)
        pred_id = int(torch.argmax(probs).item())
        return self._label(model, pred_id), float(probs[pred_id].item())


class ZeroShotClassifier:
    """NLI model used as a zero-shot classifier over the candidate labels REAL and FAKE."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._classifier = None

    def _load(self):
        if self._classifier is None:
            self._classifier = pipeline("zero-shot-classification", model=self.model_name)
        return self._classifier

    def __call__(self, title: str, text: str) -> Tuple[str, float]:
        result = self._load()(title + "\n" + text, ["REAL", "FAKE"])
        return result["labels"][0], result["scores"][0]
