from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass


@dataclass
class Generation:
    text: str
    provider: str


class OpenAICompatibleGenerator:
    """Optional OpenAI-compatible generator.

    It is intentionally opt-in: without all three environment variables the
    service uses the deterministic evidence-first fallback. No secret is stored
    in the repository or database.
    """

    def __init__(self) -> None:
        self.base_url = os.getenv("RAG_LLM_BASE_URL", "").rstrip("/")
        self.api_key = os.getenv("RAG_LLM_API_KEY", "")
        self.model = os.getenv("RAG_LLM_MODEL", "")

    @property
    def configured(self) -> bool:
        return bool(self.base_url and self.api_key and self.model)

    def generate(self, prompt: str) -> Generation | None:
        if not self.configured:
            return None
        payload = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.35,
            "stream": False,
        }).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                body = json.loads(response.read().decode("utf-8"))
            text = body["choices"][0]["message"]["content"].strip()
            if not text:
                return None
            return Generation(text=text, provider=f"openai_compatible:{self.model}")
        except (urllib.error.URLError, urllib.error.HTTPError, KeyError, IndexError, json.JSONDecodeError):
            # A knowledge answer must degrade safely rather than leak a provider
            # exception or return an ungrounded improvised response.
            return None
