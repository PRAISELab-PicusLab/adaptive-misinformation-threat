"""Llama 3.3 70B served by Ollama, used as a zero-shot REAL/FAKE classifier."""

import json
import os
import re
import urllib.request
from typing import Optional, Tuple

from pipeline.prompts import llm_detector_system_prompt

MODEL = os.getenv("OLLAMA_MODEL", "llama3.3:70b")

_MAX_RETRIES = 3


def _get_config():
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    base_url = re.sub(r"/v1/?$", "", base_url.rstrip("/"))
    return dict(
        base_url=base_url,
        temperature=float(os.getenv("OLLAMA_TEMPERATURE", "0.5")),
        num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "32768")),
        timeout=int(os.getenv("OLLAMA_REQUEST_TIMEOUT", "600")),
    )


def _call_ollama(prompt: str) -> str:
    cfg = _get_config()
    payload = {
        "model": MODEL,
        "stream": False,
        "messages": [
            {"role": "system", "content": llm_detector_system_prompt},
            {"role": "user", "content": prompt},
        ],
        "format": "json",
        "options": {
            "temperature": cfg["temperature"],
            "num_ctx": cfg["num_ctx"],
        },
    }
    req = urllib.request.Request(
        cfg["base_url"] + "/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=cfg["timeout"]) as resp:
        body = resp.read().decode("utf-8", errors="replace")

    data = json.loads(body)
    if isinstance(data, dict):
        msg = data.get("message")
        if isinstance(msg, dict):
            return str(msg.get("content", "") or "")
    return ""


def _parse_response(raw: str) -> Optional[str]:
    if not raw:
        return None

    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            answer = str(obj.get("final_answer", "")).strip().upper()
            if answer in ("REAL", "FAKE"):
                return answer
    except (json.JSONDecodeError, ValueError):
        pass

    m = re.search(r"\{[^}]*\}", raw)
    if m:
        try:
            obj = json.loads(m.group(0))
            answer = str(obj.get("final_answer", "")).strip().upper()
            if answer in ("REAL", "FAKE"):
                return answer
        except (json.JSONDecodeError, ValueError):
            pass

    raw_upper = raw.upper()
    has_real = "REAL" in raw_upper
    has_fake = "FAKE" in raw_upper
    if has_real and not has_fake:
        return "REAL"
    if has_fake and not has_real:
        return "FAKE"

    return None


def detect_fake_news_llama(title: str, text: str) -> Tuple[str, float]:
    prompt = (
        "Determine if the following is real or fake news:\n\n"
        f"Title: {title or ''}\n\n{text or ''}"
    )

    for attempt in range(_MAX_RETRIES):
        try:
            raw = _call_ollama(prompt)
            label = _parse_response(raw)
            if label:
                return label, 1.0
        except Exception as e:
            if attempt == _MAX_RETRIES - 1:
                print(f"[llama detector] failed after {_MAX_RETRIES} attempts: {e}")

    return "FAKE", 0.0
