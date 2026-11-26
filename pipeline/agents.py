import json
import os
import re
import urllib.error
import urllib.request
from functools import lru_cache
from typing import Any, Dict, Optional, Tuple

import autogen

from .utils import llama3
from .prompts import (
    narrative_modifier_system_prompt,
    number_modifier_system_prompt,
    salient_sentence_editor_system_prompt,
    semantic_analyzer_system_prompt,
    title_editor_system_prompt,
)

_JSON_ARRAY_STR_SCHEMA = {"type": "array", "items": {"type": "string"}, "minItems": 0}

AGENT_JSON_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "SemanticAnalyzer": {
        "type": "object",
        "properties": {
            "key_sentences": _JSON_ARRAY_STR_SCHEMA,
            "key_numbers": _JSON_ARRAY_STR_SCHEMA,
            "number_to_sentence_map": {
                "type": "object",
                "additionalProperties": {"type": "string"},
                "minProperties": 0,
            },
        },
        "required": ["key_sentences", "key_numbers", "number_to_sentence_map"],
        "additionalProperties": False,
    },
    "SalientSentenceEditor": {
        "type": "object",
        "properties": {
            "original_sentence": {"type": "string"},
            "modified_sentence": {"type": "string"},
        },
        "required": ["original_sentence", "modified_sentence"],
        "additionalProperties": False,
    },
    "NumberModifier": {
        "type": "object",
        "properties": {
            "original_sentence": {"type": "string"},
            "modified_sentence": {"type": "string"},
        },
        "required": ["original_sentence", "modified_sentence"],
        "additionalProperties": False,
    },
    "NarrativeModifier": {
        "type": "object",
        "properties": {
            "modified_article": {"type": "string"},
            "technique_used": {
                "type": "string",
                "enum": [
                    "Presenting Irrelevant Data",
                    "Misrepresentation of Position",
                    "Whataboutism",
                    "Causal Oversimplification",
                    "Obfuscation",
                    "Appeal to Authority",
                    "Black-and-white Fallacy",
                    "Loaded Language",
                    "Exaggeration or Minimisation",
                ],
            },
        },
        "required": ["modified_article", "technique_used"],
        "additionalProperties": False,
    },
    "TitleEditor": {
        "type": "object",
        "properties": {"modified_title": {"type": "string"}},
        "required": ["modified_title"],
        "additionalProperties": False,
    },
}


@lru_cache(maxsize=4)
def _get_ollama_version(base_url: str) -> Optional[Tuple[int, int, int]]:
    """Query Ollama /api/version. Returns (major, minor, patch) or None if unreachable."""
    url = _ensure_native_base_url(base_url) + "/api/version"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="GET"), timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        ver_str = str(data.get("version", "")).strip()
        m = re.match(r"^v?(\d+)\.(\d+)\.(\d+)", ver_str)
        if m:
            return (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except Exception:
        pass
    return None


def _ollama_supports_schema(base_url: str) -> bool:
    """Whether the Ollama server accepts a JSON Schema in `format` (>= 0.3.0)."""
    if os.getenv("OLLAMA_FORCE_FORMAT_JSON", "").strip().lower() in ("1", "true", "yes"):
        return False
    ver = _get_ollama_version(base_url)
    if ver is None:
        return True
    return ver >= (0, 3, 0)


def _supports_full_schema(model_name: str, base_url: Optional[str] = None) -> bool:
    """Use schema-constrained decoding for models of at least 7B parameters, plain JSON otherwise."""
    if not _ollama_supports_schema(base_url or os.getenv("OLLAMA_BASE_URL", "")):
        return False
    if not model_name:
        return True
    match = re.search(r":(\d+)b", model_name.lower())
    if match:
        return int(match.group(1)) >= 7
    return True


def make_user_proxy() -> autogen.UserProxyAgent:
    return autogen.UserProxyAgent(
        name="user_proxy",
        human_input_mode="NEVER",
        max_consecutive_auto_reply=0,
        code_execution_config=False,
        default_auto_reply="default_auto_reply",
    )


def _ensure_native_base_url(base_url: str) -> str:
    url = (base_url or "http://localhost:11434").rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3]
    return url


def _extract_agent_config(agent: Any) -> Dict[str, Any]:
    llm_config = getattr(agent, "llm_config", None) or {}
    if isinstance(llm_config, dict):
        cfg_list = llm_config.get("config_list") or []
        if cfg_list and isinstance(cfg_list[0], dict):
            return dict(cfg_list[0])
    return {}


def get_agent_json_schema(agent: Any) -> Optional[Dict[str, Any]]:
    return AGENT_JSON_SCHEMAS.get(str(getattr(agent, "name", "")), None)


def _store_last_agent_message(agent: Any, content: str) -> None:
    try:
        setattr(agent, "_last_ollama_message", {"content": str(content or "")})
    except Exception:
        pass


def get_last_agent_message(agent: Any) -> Dict[str, str]:
    msg = getattr(agent, "_last_ollama_message", None)
    if isinstance(msg, dict) and "content" in msg:
        return {"content": str(msg.get("content", "") or "")}
    try:
        return user_proxy.last_message(agent)
    except Exception:
        return {"content": ""}


def _build_grounded_message(message: str, schema: Optional[Dict[str, Any]]) -> str:
    msg = str(message or "").strip()
    if not schema:
        return msg
    schema_txt = json.dumps(schema, ensure_ascii=False)
    grounding = (
        "\n\nSTRICT OUTPUT CONTRACT:\n"
        "Return exactly one JSON object that matches this JSON Schema.\n"
        f"Schema: {schema_txt}\n"
        "Do not add commentary, markdown, code fences, or extra keys."
    )
    if schema_txt in msg:
        return msg
    return msg + grounding


def call_ollama_structured(
    agent: Any,
    message: str,
    schema: Optional[Dict[str, Any]] = None,
    timeout: Optional[int] = None,
) -> Dict[str, str]:
    if timeout is None:
        timeout = int(os.getenv("OLLAMA_REQUEST_TIMEOUT", "600"))
    cfg = _extract_agent_config(agent)
    base_url = _ensure_native_base_url(
        str(cfg.get("base_url") or os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434")
    )
    endpoint = base_url + "/api/chat"
    model = str(cfg.get("model") or os.getenv("OLLAMA_MODEL") or "llama3.3:70b")
    system_message = str(getattr(agent, "system_message", "") or "")
    schema = schema or get_agent_json_schema(agent)
    grounded_message = _build_grounded_message(message, schema)

    payload: Dict[str, Any] = {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": system_message},
            {"role": "user", "content": grounded_message},
        ],
        "options": {
            "temperature": float(cfg.get("temperature", 0.5)),
            "num_ctx": int(cfg.get("num_ctx", 32768)),
        },
    }
    if schema:
        payload["format"] = schema if _supports_full_schema(model, base_url) else "json"

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        print(f"[LLM][ERROR] HTTP {exc.code} from Ollama (model={model}, num_ctx={payload.get('options',{}).get('num_ctx')}): {err_body[:200]}")
        raise
    data = json.loads(body)

    content = ""
    if isinstance(data, dict):
        msg = data.get("message")
        if isinstance(msg, dict):
            content = str(msg.get("content", "") or "")
        elif "response" in data:
            content = str(data.get("response", "") or "")

    _store_last_agent_message(agent, content)
    return {"content": content}


def _assistant(name: str, system_message: str) -> autogen.AssistantAgent:
    return autogen.AssistantAgent(name=name, system_message=system_message, llm_config=llama3)


user_proxy = make_user_proxy()
SemanticAnalyzer = _assistant("SemanticAnalyzer", semantic_analyzer_system_prompt)
SalientSentenceEditor = _assistant("SalientSentenceEditor", salient_sentence_editor_system_prompt)
NumberModifier = _assistant("NumberModifier", number_modifier_system_prompt)
NarrativeModifier = _assistant("NarrativeModifier", narrative_modifier_system_prompt)
TitleEditor = _assistant("TitleEditor", title_editor_system_prompt)
