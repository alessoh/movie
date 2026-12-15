"""Step 4a - Story bible.

Read the whole draft and record, as structured data, everything later steps
must keep constant: who the characters are and what they look and sound like,
where the story happens, what actually occurs in the written pages, a handful
of real dialogue lines, and whether the draft is finished.

The bible is the film's memory.  Beats, shots, reference images and clip
prompts all read from it, so identity and continuity live in one place rather
than being re-invented by each prompt.

A draft that fits in one model call is read in a single pass.  A longer draft
is read chapter by chapter (map) and the notes are merged (reduce), so the
middle of the manuscript is never dropped.
"""
from __future__ import annotations

import json
from typing import Callable, List, Optional

from config import settings
from pipeline.llm_json import complete_json
from pipeline.providers.base import LLMProvider
from pipeline.steps.step03_extract import split_chunks

LogFn = Callable[[str], None]

_SYSTEM = (
    "You are a script supervisor building a story bible from a novel draft. "
    "The draft may be unfinished. You record only what the text supports and "
    "never invent plot events. You answer with valid JSON only, no prose, no "
    "markdown fences."
)

_NOTES_SYSTEM = (
    "You are a script supervisor taking chapter notes for a story bible. "
    "You record only what this excerpt supports and never invent plot events. "
    "You answer with valid JSON only, no prose, no markdown fences."
)

_SCHEMA = """{
  "title": "the draft's title if stated, else a short fitting working title",
  "synopsis": "3-5 sentences covering ONLY what happens in the written pages",
  "draft_status": {
    "is_complete": false,
    "last_event": "the last thing that happens in the written pages",
    "open_question": "the central unresolved question a reader is left with"
  },
  "characters": [
    {
      "name": "string",
      "role": "protagonist | antagonist | supporting",
      "appearance": "stable physical description: age, build, face, hair, skin",
      "wardrobe": "what they wear for most of the story",
      "defining_props": ["objects they carry or are identified by"],
      "appearance_inferred": false,
      "voice": "how they sound: age, pitch, texture, accent, pace",
      "speech_style": "how they talk: vocabulary, rhythm, attitude"
    }
  ],
  "locations": [
    {
      "name": "string",
      "description": "what the place looks like",
      "time_of_day": "string",
      "lighting": "string",
      "palette": "dominant colors"
    }
  ],
  "events": [
    {"summary": "one thing that happens, in story order",
     "location": "a location name from above",
     "characters": ["character names from above"]}
  ],
  "key_dialogue": [
    {"character": "a character name from above",
     "line": "a short line quoted exactly from the text",
     "context": "when it is said"}
  ]
}"""


def build_bible(
    llm: LLMProvider, story_text: str, cfg=None, log: Optional[LogFn] = None
) -> dict:
    cfg = cfg or settings
    limit = max(1000, int(cfg.llm_context_chars))
    if len(story_text) <= limit:
        source = f'Draft text:\n"""\n{story_text}\n"""'
    else:
        notes = _chapter_notes(llm, story_text, limit, log)
        source = (
            "The draft was too long to read at once, so these are notes taken "
            "on each part, in order. Merge them into one bible; the same "
            "character or place may appear under slightly different wording.\n"
            f"Part notes:\n{json.dumps(notes, indent=1)}"
        )
    data = complete_json(llm, _SYSTEM, _prompt(source, cfg), _validate, max_tokens=8000)
    return normalize_bible(data, cfg)


def _prompt(source: str, cfg) -> str:
    return f"""Build the story bible for this novel draft.

Rules:
- List at most {cfg.max_characters} characters, most important first, and at
  most {cfg.max_locations} locations, most used first.
- "events" covers the written pages in order, 8-20 entries. Never add an event
  the text does not contain, and never write an ending the draft lacks.
- draft_status.is_complete is true only if the main conflict is resolved in
  the text. A draft that stops mid-story is not complete.
- If the text never describes a character's looks, choose a plausible stable
  appearance that fits the story and set appearance_inferred to true.
- key_dialogue: up to 12 short lines (20 words or fewer) copied exactly from
  the text. Use an empty list if the text has no dialogue.

Return ONLY this JSON shape:
{_SCHEMA}

{source}
"""


def _chapter_notes(
    llm: LLMProvider, story_text: str, limit: int, log: Optional[LogFn]
) -> List[dict]:
    """Map pass: one compact set of notes per chunk of the manuscript."""
    chunks = split_chunks(story_text, limit)
    if log:
        log(f"Long draft: reading it in {len(chunks)} parts")
    notes: List[dict] = []
    for n, chunk in enumerate(chunks, start=1):
        prompt = f"""Take notes on part {n} of {len(chunks)} of a novel draft.

Return ONLY this JSON shape:
{{
  "summary": "what happens in this part, 3-6 sentences",
  "events": ["each thing that happens, in order"],
  "characters": [{{"name": "", "appearance": "", "wardrobe": "", "voice": "", "speech_style": ""}}],
  "locations": [{{"name": "", "description": "", "time_of_day": "", "lighting": "", "palette": ""}}],
  "dialogue": [{{"character": "", "line": "short exact quote", "context": ""}}],
  "ends_unresolved": true
}}

Leave a field empty when this part does not say. Part text:
\"\"\"
{chunk}
\"\"\"
"""
        try:
            part = complete_json(llm, _NOTES_SYSTEM, prompt, max_tokens=3000)
            part["part"] = n
            notes.append(part)
        except Exception as exc:  # noqa: BLE001 - one unreadable part is survivable
            if log:
                log(f"Could not take notes on part {n}; continuing without it ({exc}).")
    if not notes:
        raise RuntimeError("could not read any part of the draft")
    return notes


def _validate(data: dict) -> None:
    for key in ("characters", "locations", "events", "draft_status"):
        if key not in data:
            raise ValueError(f"bible missing key: {key}")
    if not isinstance(data["characters"], list) or not data["characters"]:
        raise ValueError("bible needs at least one character")
    for c in data["characters"]:
        if not isinstance(c, dict) or not str(c.get("name", "")).strip():
            raise ValueError("each character needs a name")
    if not isinstance(data["locations"], list) or not data["locations"]:
        raise ValueError("bible needs at least one location")
    if not isinstance(data["events"], list) or not data["events"]:
        raise ValueError("bible needs at least one event")
    if not isinstance(data["draft_status"], dict):
        raise ValueError("draft_status must be an object")


def normalize_bible(data: dict, cfg=None) -> dict:
    """Assign stable ids, coerce types, and resolve every name reference to an
    id so later steps never match on free text."""
    cfg = cfg or settings

    chars = []
    for i, c in enumerate(data.get("characters", [])[: cfg.max_characters], start=1):
        chars.append(
            {
                "id": f"c{i}",
                "name": _s(c.get("name")) or f"Character {i}",
                "role": _s(c.get("role")) or "supporting",
                "appearance": _s(c.get("appearance")),
                "wardrobe": _s(c.get("wardrobe")),
                "defining_props": [_s(p) for p in (c.get("defining_props") or []) if _s(p)],
                "appearance_inferred": bool(c.get("appearance_inferred", False)),
                "voice": _s(c.get("voice")),
                "speech_style": _s(c.get("speech_style")),
            }
        )
    locs = []
    for i, loc in enumerate(data.get("locations", [])[: cfg.max_locations], start=1):
        locs.append(
            {
                "id": f"loc{i}",
                "name": _s(loc.get("name")) or f"Location {i}",
                "description": _s(loc.get("description")),
                "time_of_day": _s(loc.get("time_of_day")),
                "lighting": _s(loc.get("lighting")),
                "palette": _s(loc.get("palette")),
            }
        )
    char_id = {c["name"].lower(): c["id"] for c in chars}
    loc_id = {loc["name"].lower(): loc["id"] for loc in locs}

    events = []
    for ev in data.get("events", []):
        if isinstance(ev, str):
            ev = {"summary": ev}
        summary = _s(ev.get("summary"))
        if not summary:
            continue
        events.append(
            {
                "order": len(events) + 1,
                "summary": summary,
                "location_id": loc_id.get(_s(ev.get("location")).lower()),
                "character_ids": [
                    char_id[n.lower()]
                    for n in map(_s, ev.get("characters") or [])
                    if n.lower() in char_id
                ],
            }
        )

    dialogue = []
    for d in (data.get("key_dialogue") or [])[:12]:
        cid = char_id.get(_s(d.get("character")).lower()) if isinstance(d, dict) else None
        line = _s(d.get("line")) if isinstance(d, dict) else ""
        if cid and line:
            dialogue.append({"character_id": cid, "line": line, "context": _s(d.get("context"))})

    status = data.get("draft_status") or {}
    return {
        "title": _s(data.get("title")) or "Untitled",
        "synopsis": _s(data.get("synopsis")),
        "draft_status": {
            "is_complete": bool(status.get("is_complete", False)),
            "last_event": _s(status.get("last_event")),
            "open_question": _s(status.get("open_question")),
        },
        "characters": chars,
        "locations": locs,
        "events": events,
        "key_dialogue": dialogue,
    }


def _s(value) -> str:
    return str(value).strip() if value is not None else ""
