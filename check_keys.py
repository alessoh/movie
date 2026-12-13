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


if __name__ == "__main__":
    main()
