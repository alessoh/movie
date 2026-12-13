"""Step 4 - Condensation to a beat sheet with a screen-time budget.

Turn the story bible into the film's beats.  Each beat is one visible moment
with a share of the running time, a location and the characters present, all
referenced by bible id.  The beats cover ONLY what the draft contains; how the
film ends is decided by the ending mode:

  teaser   -> stop on the story's open question (the default, and the only
              honest shape for an unfinished draft)
  resolved -> tell the full arc, used only when the draft is finished and the
              operator chose ENDING_MODE=auto
"""
from __future__ import annotations

import json

from config import settings
from pipeline.llm_json import complete_json, parse_json
from pipeline.providers.base import LLMProvider

# Kept under its old name: other modules imported it from here.
_parse_json = parse_json

_SYSTEM = (
    "You are a film development editor who compresses a novel draft into a "
    "very short film told as story beats. You keep the protagonist, the spine "
    "of the plot and the emotional build, and you drop subplots and detail. "
    "You never invent events the draft does not contain. You always answer "
    "with valid JSON only, no prose, no markdown fences."
)


def resolve_ending(bible: dict, cfg=None) -> str:
    """Return "teaser" or "resolved" for this job."""
    cfg = cfg or settings
    mode = (cfg.ending_mode or "teaser").strip().lower()
    complete = bool((bible.get("draft_status") or {}).get("is_complete"))
    if mode == "auto" and complete:
        return "resolved"
    return "teaser"


def condense(llm: LLMProvider, bible: dict, cfg=None) -> dict:
    cfg = cfg or settings
    count = cfg.shot_count
    total = count * cfg.shot_length_seconds
    ending = resolve_ending(bible, cfg)
    status = bible.get("draft_status") or {}
    guidance = (cfg.style_guidance or "").strip()
    guidance_line = f"- Keep this overall tone in mind: {guidance}\n" if guidance else ""

    if ending == "teaser":
        ending_rule = (
            "- This film is a TEASER. Build tension through the beats and make "
            "the LAST beat a hook that leaves this question open: "
            f"\"{status.get('open_question') or 'what happens next?'}\" "
            "Do not show or imply any resolution, and do not go past the last "
            f"written event: \"{status.get('last_event') or 'the end of the draft'}\"."
        )
    else:
        ending_rule = (
            "- The draft is finished: carry the arc through to its resolution "
            "as written."
        )

    prompt = f"""Compress this story into exactly {count} beats for a film of about {total} seconds.

Each beat is a single moment the audience will SEE, in story order.

Rules:
- Use only events from the bible's "events" list. Never invent plot.
{ending_rule}
- "seconds" is that beat's share of screen time; the beats must total about
  {total} seconds. Give turning points more time and connective beats less
  (between {cfg.video_min_seconds} and {cfg.video_max_seconds} seconds each).
- location_id and character_ids must be ids from the bible.
- Consecutive beats in the same place should share a location_id, so they can
  be filmed as one scene.
{guidance_line}
Return ONLY this JSON shape:
{{
  "title": "short evocative film title",
  "logline": "one sentence that sells the film without spoiling beyond its last beat",
  "beats": [
    {{"index": 1, "moment": "one vivid sentence describing what we see",
      "seconds": {cfg.shot_length_seconds}, "location_id": "loc1", "character_ids": ["c1"]}}
  ]
}}

Story bible:
{json.dumps(bible, indent=1)}
"""
    data = complete_json(llm, _SYSTEM, prompt, _validate, max_tokens=4000)
    return normalize_beats(data, bible, cfg, ending)


def _validate(data: dict) -> None:
    beats = data.get("beats")
    if not isinstance(beats, list) or not beats:
        raise ValueError("condensation returned no beats")
    for b in beats:
        if not isinstance(b, dict) or not str(b.get("moment", "")).strip():
            raise ValueError("each beat needs a moment")


def normalize_beats(data: dict, bible: dict, cfg=None, ending: str = "teaser") -> dict:
    cfg = cfg or settings
    char_ids = {c["id"] for c in bible.get("characters", [])}
    loc_ids = {loc["id"] for loc in bible.get("locations", [])}
    beats = []
    for i, b in enumerate(data["beats"], start=1):
        try:
            secs = float(b.get("seconds") or cfg.shot_length_seconds)
        except (TypeError, ValueError):
            secs = float(cfg.shot_length_seconds)
        loc = b.get("location_id")
        beats.append(
            {
                "index": i,
                "moment": str(b.get("moment", "")).strip(),
                "seconds": secs,
                "location_id": loc if loc in loc_ids else None,
                "character_ids": [c for c in (b.get("character_ids") or []) if c in char_ids],
            }
        )
    # The running time the visitor asked for is the contract, even if the
    # model returned a few more or fewer beats than requested.
    fit_durations(beats, cfg.shot_count * cfg.shot_length_seconds, cfg, key="seconds")
    return {
        "title": str(data.get("title") or bible.get("title") or "Untitled").strip(),
        "logline": str(data.get("logline") or "").strip(),
        "ending": ending,
        "beats": beats,
    }


def fit_durations(items: list, target_total: float, cfg, key: str) -> None:
    """Scale each item's duration so the list totals ``target_total`` seconds,
    as whole seconds within the video model's clip-length bounds.  Mutates in
    place.  Rounding drift is absorbed by the longest items first."""
    lo, hi = int(cfg.video_min_seconds), int(cfg.video_max_seconds)
    if not items:
        return
    raw = [max(0.1, float(it.get(key) or 0)) for it in items]
    scale = float(target_total) / sum(raw)
    vals = [max(lo, min(hi, int(round(r * scale)))) for r in raw]
    drift = int(round(target_total)) - sum(vals)
    order = sorted(range(len(vals)), key=lambda i: -raw[i])
    guard = 0
    while drift != 0 and guard < 10 * len(vals):
        i = order[guard % len(vals)]
        step = 1 if drift > 0 else -1
        if lo <= vals[i] + step <= hi:
            vals[i] += step
            drift -= step
        guard += 1
    for it, v in zip(items, vals):
        it[key] = v
