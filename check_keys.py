"""Test the Anthropic API key(s) with one tiny live request each.

Run:  python check_keys.py

It tests the key in .env and, if a different one is set in the operating
system, that one too, so you can see exactly which key works.  Only the last
four characters of any key are printed.  Cost: a fraction of a cent.
"""
from __future__ import annotations

import httpx
from dotenv import dotenv_values

from config import BASE_DIR, OS_KEYS, settings

URL = "https://api.anthropic.com/v1/messages"


def test_key(key: str, model: str) -> str:
    try:
        resp = httpx.post(
            URL,
            headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
            json={"model": model, "max_tokens": 5,
                  "messages": [{"role": "user", "content": "Say hi"}]},
            timeout=60,
        )
    except Exception as exc:  # noqa: BLE001
        return f"COULD NOT CONNECT ({exc.__class__.__name__}: {exc})"
    if resp.status_code == 200:
        return "WORKS"
    try:
        err = resp.json().get("error", {})
        return f"FAILS: {resp.status_code} {err.get('type', '')}: {err.get('message', '')}"
    except Exception:  # noqa: BLE001
        return f"FAILS: {resp.status_code} {resp.text[:200]}"


def main() -> None:
    env_file = BASE_DIR / ".env"
    file_key = (dotenv_values(env_file).get("ANTHROPIC_API_KEY") or "").strip()
    os_key = OS_KEYS.get("ANTHROPIC_API_KEY", "")
    model = settings.llm_model

    print(f"Settings file: {env_file}  ({'found' if env_file.exists() else 'MISSING'})")
    print(f"Model: {model}\n")

    if file_key:
        print(f"Key in .env (ends {file_key[-4:]}, {len(file_key)} characters): {test_key(file_key, model)}")
    else:
        print("Key in .env: none (the ANTHROPIC_API_KEY line is blank or missing)")

    if os_key and os_key != file_key:
        print(f"Different key set in Windows (ends {os_key[-4:]}): {test_key(os_key, model)}")
    elif os_key:
        print("Key set in Windows: the same key as .env")
    else:
        print("Key set in Windows: none")

    used = settings.anthropic_api_key
    print(f"\nThe program will use the key ending {used[-4:] if used else '(none)'}.")

    print()
    for line in test_elevenlabs():
        print(line)

    if settings.video_provider == "google":
        print()
        print(test_google(settings.google_api_key, settings.google_video_model))


def test_elevenlabs() -> list:
    """Record two words in the default voice and in each VOICE_MAP voice, and
    try to list the account's voices.  Costs a few characters of credit."""
    import tempfile
    from pathlib import Path

    from pipeline.providers.tts_elevenlabs import ElevenLabsTTSProvider
    from pipeline.steps.step08s_dialogue import parse_voice_map

    key = settings.elevenlabs_api_key
    if not key:
        return ["ElevenLabs key: none (set ELEVENLABS_API_KEY in .env)"]
    out = [f"ElevenLabs key (ends {key[-4:]}):"]
    tts = ElevenLabsTTSProvider(settings)
    tmp = Path(tempfile.mkdtemp())

    def speak(label: str, voice) -> None:
        try:
            tts.synthesize("Voice check.", tmp / "t.mp3", voice_id=voice)
            out.append(f"  Speech in {label}: WORKS")
        except Exception as exc:  # noqa: BLE001
            out.append(f"  Speech in {label}: FAILS: {exc}")

    speak(f"the default voice (TTS_VOICE_ID ends {settings.tts_voice_id[-4:]})", None)
    for cue, voice in parse_voice_map(settings.voice_map).items():
        speak(f"{cue}'s voice (ends {voice[-4:]})", voice)
    try:
        voices = tts.list_voices()
        out.append(f"  Listing voices for automatic casting: WORKS ({len(voices)} voices)")
    except Exception as exc:  # noqa: BLE001
        out.append(f"  Listing voices for automatic casting: FAILS: {exc}")
        out.append("    (Films still work: every character without a VOICE_MAP entry uses the default voice.)")
    return out


def test_google(key: str, model: str) -> str:
    """Free check: list the models this Google key can use and look for the
    configured video model.  No video is generated."""
    if not key:
        return "Google video key: none (set GOOGLE_API_KEY in .env)"
    label = f"Google video key (ends {key[-4:]})"
    names, url = [], "https://generativelanguage.googleapis.com/v1beta/models"
    params = {"pageSize": 1000}
    try:
        for _ in range(5):
            resp = httpx.get(url, headers={"x-goog-api-key": key}, params=params, timeout=60)
            if resp.status_code != 200:
                try:
                    msg = resp.json().get("error", {}).get("message", "")
                except Exception:  # noqa: BLE001
                    msg = resp.text[:200]
                return f"{label}: FAILS: {resp.status_code} {msg}"
            data = resp.json()
            names += [m.get("name", "").split("/")[-1] for m in data.get("models", [])]
            if not data.get("nextPageToken"):
                break
            params = {"pageSize": 1000, "pageToken": data["nextPageToken"]}
    except Exception as exc:  # noqa: BLE001
        return f"{label}: COULD NOT CONNECT ({exc.__class__.__name__}: {exc})"
    if model in names:
        return f"{label}: WORKS, and the video model '{model}' is available to it."
    videoish = sorted(n for n in names if any(w in n for w in ("omni", "veo", "video")))
    return (
        f"{label}: the key works, but the model '{model}' is NOT in its model list.\n"
        f"  Video-capable names it does list: {', '.join(videoish) or '(none found)'}\n"
        f"  Put one of those in .env as GOOGLE_VIDEO_MODEL."
    )


if __name__ == "__main__":
    main()
