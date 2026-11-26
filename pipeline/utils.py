import json
import os
import re

llama3 = {
    "config_list": [
        {
            "model": os.getenv("OLLAMA_MODEL", "llama3.3:70b"),
            "base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            "api_key": "ollama",
            "api_type": "ollama",
            "native_format": True,
            "temperature": float(os.getenv("OLLAMA_TEMPERATURE", "0.5")),
            "num_ctx": int(os.getenv("OLLAMA_NUM_CTX", "32768")),
        }
    ],
    "cache_seed": None,
}


def from_string_to_json(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r'{(.*?)}', text, re.DOTALL)
        if match:
            try:
                return json.loads("{" + match.group(1).strip() + "}")
            except json.JSONDecodeError as e:
                print(f"JSON string parsing error: {e}")
    return {}
