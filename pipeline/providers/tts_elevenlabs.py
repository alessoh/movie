"""Narrator voice via ElevenLabs text-to-speech.

OPERATOR VERIFY: Targets the ElevenLabs TTS endpoint
(https://elevenlabs.io/docs/api-reference/text-to-speech).  Confirm:
  * ``TTS_VOICE_ID`` is a real voice id from your account (the default
    "narrator-default" is a placeholder and MUST be replaced).
  * The ``model_id`` below ("eleven_multilingual_v2") still exists.
The endpoint returns raw audio bytes (MP3 by default).
"""
from __future__ import annotations

from pathlib import Path

import httpx

from config import settings

from .base import ProviderAccountError, TTSProvider

_BASE = "https://api.elevenlabs.io/v1/text-to-speech"
_VOICES_URL = "https://api.elevenlabs.io/v2/voices"


class ElevenLabsTTSProvider(TTSProvider):
    def __init__(self, cfg=None) -> None:
        self.cfg = cfg or settings
        if not self.cfg.elevenlabs_api_key:
            raise RuntimeError("ELEVENLABS_API_KEY is not set")
        self.voice_id = self.cfg.tts_voice_id

    def synthesize(self, text: str, out_path: Path, voice_id=None) -> Path:
        url = f"{_BASE}/{voice_id or self.voice_id}"
        headers = {
            "xi-api-key": self.cfg.elevenlabs_api_key,
            "content-type": "application/json",
            "accept": "audio/mpeg",
        }
        body = {
            "text": text,
            "model_id": "eleven_multilingual_v2",
            "voice_settings": {"stability": 0.5, "similarity_boost": 0.75},
        }
        with httpx.Client(timeout=120) as client:
            resp = client.post(url, headers=headers, json=body)
            if resp.status_code >= 400:
                message = f"ElevenLabs refused to record speech ({_explain(resp)})"
                if resp.status_code in (401, 402, 403):
                    # Missing Text to Speech permission, bad key, or no
                    # credits left: every later line would fail the same way.
                    raise ProviderAccountError(message)
                raise RuntimeError(message)
            data = resp.content
        if not data:
            raise RuntimeError("ElevenLabs returned empty audio")
        out_path.write_bytes(data)
        return out_path

    def list_voices(self) -> list:
        """The account's voices (GET /v2/voices, paged), for casting.

        Field names follow ElevenLabs' API reference as of December 2026:
        ``voices[]`` with ``voice_id``, ``name``, ``description``, ``labels``;
        paging with ``has_more`` / ``next_page_token``.
        """
        headers = {"xi-api-key": self.cfg.elevenlabs_api_key}
        params: dict = {"page_size": 100}
        voices: list = []
        with httpx.Client(timeout=60) as client:
            for _ in range(5):
                resp = client.get(_VOICES_URL, headers=headers, params=params)
                if resp.status_code >= 400:
                    # Not fatal: casting falls back to the default voice.
                    raise RuntimeError(f"ElevenLabs would not list voices ({_explain(resp)})")
                data = resp.json()
                for v in data.get("voices", []):
                    labels = v.get("labels") or {}
                    voices.append(
                        {
                            "voice_id": v.get("voice_id"),
                            "name": v.get("name"),
                            "gender": labels.get("gender"),
                            "age": labels.get("age"),
                            "accent": labels.get("accent"),
                            "description": v.get("description") or labels.get("descriptive")
                            or labels.get("description"),
                        }
                    )
                if not data.get("has_more") or not data.get("next_page_token"):
                    break
                params = {"page_size": 100, "next_page_token": data["next_page_token"]}
        return voices


def _explain(resp: httpx.Response) -> str:
    """ElevenLabs' own reason for an error, e.g. a missing key permission."""
    reason = ""
    try:
        detail = resp.json().get("detail")
        if isinstance(detail, dict):
            reason = " ".join(str(detail.get(k, "")) for k in ("status", "message")).strip()
        elif detail:
            reason = str(detail)
    except Exception:  # noqa: BLE001 - body was not JSON
        reason = (resp.text or "")[:200]
    return f"HTTP {resp.status_code}: {reason[:300]}".rstrip(": ")
