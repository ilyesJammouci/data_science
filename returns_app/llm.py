"""AI-written explanation paragraph, configured through the project's .env file.

Groq (default when its key is set) - two lines in .env:
    GROQ_API_KEY=gsk_...
    GROQ_MODEL=llama-3.3-70b-versatile     (any chat model on console.groq.com/docs/models)

OpenAI still works when no Groq key is set:
    OPENAI_API_KEY=sk-...
    OPENAI_MODEL=gpt-4o-mini

Groq serves an OpenAI-compatible API, so the same `openai` client is used with Groq's base URL.
The file is re-read on every call, so editing .env takes effect without restarting the
server. Real environment variables take precedence over the file.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
from dotenv import dotenv_values
from openai import OpenAI, OpenAIError

from .prompts import SYSTEM_PROMPT, build_user_prompt

PLACEHOLDERS = {"", "sk-...", "gsk_...", "your-api-key", "your_openai_api_key", "your_groq_api_key", "changeme"}

PROVIDERS = {
    #          display name, key variable,     model variable, base-URL variable, default base URL
    "groq": ("Groq", "GROQ_API_KEY", "GROQ_MODEL", "GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
    "openai": ("OpenAI", "OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_BASE_URL", None),
}


class LLMNotConfigured(Exception):
    pass


class LLMFailed(Exception):
    pass


@dataclass
class LLMSettings:
    provider: str          # "groq" or "openai"
    api_key: str
    model: str
    base_url: str | None

    @property
    def name(self) -> str:
        return PROVIDERS[self.provider][0]

    @property
    def configured(self) -> bool:
        return self.api_key.strip() not in PLACEHOLDERS and bool(self.model.strip())


class LLMExplainer:
    def __init__(self, env_file: Path, http_client: httpx.Client | None = None, timeout: float = 30.0):
        self.env_file = env_file
        self.http_client = http_client
        self.timeout = timeout

    def settings(self) -> LLMSettings:
        file_values = dotenv_values(self.env_file) if self.env_file.exists() else {}

        def get(name: str) -> str:
            return (os.environ.get(name) or file_values.get(name) or "").strip()

        # Groq when its key is set; otherwise OpenAI if its key is set; otherwise Groq (unconfigured).
        provider = "groq"
        if get("GROQ_API_KEY") in PLACEHOLDERS and get("OPENAI_API_KEY") not in PLACEHOLDERS:
            provider = "openai"
        _, key_var, model_var, url_var, default_url = PROVIDERS[provider]
        return LLMSettings(provider=provider, api_key=get(key_var), model=get(model_var),
                           base_url=get(url_var) or default_url)

    def status(self) -> dict:
        s = self.settings()
        _, key_var, model_var, _, _ = PROVIDERS[s.provider]
        missing = [name for name, ok in ((key_var, s.api_key not in PLACEHOLDERS), (model_var, bool(s.model))) if not ok]
        return {"configured": s.configured, "provider": s.name, "model": s.model or None, "missing": missing,
                "env_file": str(self.env_file)}

    def generate(self, prediction: dict, explanation: dict) -> dict:
        s = self.settings()
        if not s.configured:
            raise LLMNotConfigured("AI explanations are not set up: add GROQ_API_KEY and GROQ_MODEL "
                                   "(or OPENAI_API_KEY and OPENAI_MODEL) to the .env file.")
        user_prompt = build_user_prompt(prediction, explanation)
        client = OpenAI(api_key=s.api_key, base_url=s.base_url, timeout=self.timeout, max_retries=1,
                        http_client=self.http_client)
        start = time.perf_counter()
        try:
            # No temperature / max_tokens: some reasoning models reject them; the prompt bounds the length.
            response = client.chat.completions.create(
                model=s.model,
                messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
            )
        except OpenAIError as exc:
            raise LLMFailed(f"{s.name} request failed: {getattr(exc, 'message', None) or exc}") from exc
        latency_ms = round((time.perf_counter() - start) * 1000, 1)
        text = clean_paragraph(strip_reasoning(response.choices[0].message.content or ""))
        if not text:
            raise LLMFailed("The model returned an empty answer.")
        usage = response.usage
        return {"text": text, "model": response.model or s.model, "latency_ms": latency_ms,
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None)}


def strip_reasoning(text: str) -> str:
    """Drop a <think>...</think> block that some reasoning models on Groq put before the answer."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)


def clean_paragraph(text: str) -> str:
    """One plain paragraph: no markdown emphasis, headings or wrapping quotes."""
    # Keep single underscores: anonymised codes such as Country_E contain them.
    text = re.sub(r"^\s*#+\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\*+|`+|(?<!\w)__|__(?!\w)", "", text)
    text = " ".join(text.split())
    return text.strip().strip('"“”').strip()
