"""Shared helpers for LLM passes that must return JSON.

Every planning pass (story bible, beats, shot list) follows the same contract:
ask for JSON only, parse it leniently, validate it, and allow exactly one
repair attempt with the validation error fed back.  A second failure raises,
which the orchestrator turns into a terminal error BEFORE any paid media work.
"""
from __future__ import annotations

import json
from typing import Callable, Optional

from pipeline.providers.base import LLMProvider


def parse_json(raw: str) -> dict:
    """Parse a model reply into a dict, tolerating code fences and stray prose."""
    raw = (raw or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:]
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1:
        raw = raw[start : end + 1]
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("reply is not a JSON object")
    return data


def complete_json(
    llm: LLMProvider,
    system: str,
    prompt: str,
    validate: Optional[Callable[[dict], None]] = None,
    max_tokens: int = 4000,
) -> dict:
    """Call the model, parse + validate, and repair once on failure."""
    raw = llm.complete(system, prompt, max_tokens=max_tokens)
    try:
        data = parse_json(raw)
        if validate:
            validate(data)
        return data
    except Exception as exc:  # noqa: BLE001 - fed back to the model once
        repair = (
            prompt
            + "\n\nYour previous answer was invalid ("
            + str(exc)[:300]
            + "). Return ONLY valid JSON that exactly matches the schema, with "
            "every required field present."
        )
        raw2 = llm.complete(system, repair, max_tokens=max_tokens)
        data = parse_json(raw2)  # may raise -> terminal error upstream
        if validate:
            validate(data)
        return data
