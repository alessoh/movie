"""Anthropic Claude adapter for the language-model passes.

OPERATOR VERIFY: This targets the Anthropic Messages API
(https://docs.anthropic.com/en/api/messages).  Confirm the current endpoint,
the ``anthropic-version`` header value, and your model id (``LLM_MODEL``)
against the live docs.  The request/response shapes used here are the stable
documented ones at time of writing.
"""
from __future__ import annotations

import httpx

from config import settings

from .base import LLMProvider

_API_URL = "https://api.anthropic.com/v1/messages"
_API_VERSION = "2023-06-01"


class AnthropicLLMProvider(LLMProvider):
    def __init__(self, cfg=None) -> None:
        self.cfg = cfg or settings
        if not self.cfg.anthropic_api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        self.model = self.cfg.llm_model

    def complete(self, system: str, prompt: str, max_tokens: int = 4000) -> str:
        headers = {
            "x-api-key": self.cfg.anthropic_api_key,
            "anthropic-version": _API_VERSION,
            "content-type": "application/json",
        }
        body = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
        }
        # A whole draft in, a full bible out: allow well beyond the old 120 s.
        with httpx.Client(timeout=600) as client:
            resp = client.post(_API_URL, headers=headers, json=body)
            if resp.status_code >= 400:
                # Surface Anthropic's own explanation (low credit balance,
                # unknown model, prompt too long, bad key...) instead of a
                # bare status code.
                raise RuntimeError(_error_message(resp, self.model, self.cfg.anthropic_api_key))
            data = resp.json()
        # Response: {"content": [{"type": "text", "text": "..."}], ...}
        parts = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
        text = "".join(parts).strip()
        if not text:
            raise RuntimeError("Anthropic returned an empty completion")
        return text


def _error_message(resp: httpx.Response, model: str, key: str = "") -> str:
    detail = ""
    try:
        err = resp.json().get("error") or {}
        detail = f"{err.get('type', '')}: {err.get('message', '')}".strip(": ")
    except Exception:  # noqa: BLE001 - body was not JSON
        detail = (resp.text or "")[:300]
    which = f" using the key ending {key[-4:]}" if key else ""
    return (
        f"Anthropic API returned {resp.status_code} for model '{model}'{which}: "
        f"{detail or 'no detail given'}"
    )
