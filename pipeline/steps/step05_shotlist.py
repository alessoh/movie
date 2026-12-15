"""Step 5 - Shot list with prompts.

Expand the beats into the validated shot-list JSON contract.  The shot list is
the single most important internal contract: every later step reads it.  We
validate against the schema and repair/regenerate once if it is malformed.  If
it still fails, we raise a terminal error BEFORE any paid video work begins, so
money is never spent on a broken plan.

Characters and locations are NOT invented here.  They are copied from the
story bible, so a character's look is defined exactly once for the whole film.
The model only decides how each beat is framed, moved and narrated.
"""
from __future__ import annotations

import json

from config import settings
from pipeline.llm_json import complete_json
from pipeline.providers.base import LLMProvider
from pipeline.steps.step04_condense import fit_durations

SHOT_TYPES = ("establishing", "character", "action")
SHOT_SIZES = ("extreme_wide", "wide", "medium", "close_up", "extreme_close_up")
ANGLES = ("eye_level", "low", "high", "overhead", "over_shoulder")
CAMERA_MOVES = (
    "static", "push_in", "pull_out", "pan", "tilt", "tracking", "handheld", "crane",
)

_SYSTEM = (
    "You are a director of photography turning story beats into a precise shot "
    "list for a short narrated film. You answer with valid JSON only, no "
    "prose, no markdown fences."
)


def build_shot_list(llm: LLMProvider, beats: dict, bible: dict, cfg=None) -> dict:
    cfg = cfg or settings
    data = complete_json(
        llm, _SYSTEM, _prompt(beats, bible, cfg), _validate_reply, max_tokens=8000
    )
    data = _normalize(data, beats, bible, cfg)
    validate_shot_list(data)
    return data


def _prompt(beats: dict, bible: dict, cfg) -> str:
    guidance = cfg.style_direction
    guidance_line = (
        f"- Visual direction for the style_prompt and EVERY shot: {guidance}\n"
        if guidance else ""
    )
    cast = [
        {k: c.get(k) for k in ("id", "name", "appearance", "wardrobe", "defining_props")}
        for c in bible.get("characters", [])
    ]
    teaser_line = (
        "- This film is a teaser: the final narration line must leave the story's "
        "question open, never answer it.\n" if beats.get("ending") == "teaser" else ""
    )
    return f"""Turn these story beats into a shot list. One shot per beat.

Beats:
{json.dumps(beats, indent=1)}

Cast (fixed; refer to them by id, do not redesign them):
{json.dumps(cast, indent=1)}

Locations (fixed; refer to them by id):
{json.dumps(bible.get("locations", []), indent=1)}

Lines the characters actually say in the draft:
{json.dumps(bible.get("key_dialogue", []), indent=1)}

Return ONLY this JSON shape:
{{
  "style_prompt": "the film's look, written as a cinematographer's brief: lighting, lens, palette, texture, era",
  "music_prompt": "the score in a composer's words: instruments, tempo, mood. No visual terms",
  "shots": [
    {{
      "index": 1,
      "location_id": "loc1",
      "character_ids": ["c1"],
      "shot_type": "{' | '.join(SHOT_TYPES)}",
      "shot_size": "{' | '.join(SHOT_SIZES)}",
      "angle": "{' | '.join(ANGLES)}",
      "camera_move": "{' | '.join(CAMERA_MOVES)}",
      "visual_prompt": "what the camera sees: the action and staging only",
      "narration": "one sentence the narrator speaks over this shot",
      "dialogue": {{"character_id": "c1", "line": "an exact line from the list above"}}
    }}
  ]
}}

Rules:
- One shot per beat, in order, index starting at 1. Keep each beat's
  location_id and character_ids.
- visual_prompt describes action and staging. Do NOT restate a character's
  looks or the location's look; those come from the fixed cast and locations.
- shot_type: "establishing" = a wide view of the place where no one character
  fills the frame (leave character_ids empty unless someone is the subject);
  "character" = a close or medium shot centered on a person; "action" =
  characters doing something within the scene.
- Vary the camera: do not give neighbouring shots the same shot_size and
  camera_move. Open a new location with ONE wide shot, then move closer.
- This is an intimate film about people. At least half the shots must be
  medium or closer, on a face or on hands doing something.
- Frame only the characters listed in the shot's character_ids. No crowds and
  no rows of background extras. If a place would have other people, write at
  most two, out of focus, busy with their own work.
- Nobody looks at or speaks to the camera. Characters look at each other, at
  their work, or away in thought.
- A shot set outside in open space or at any exterior shows the place or the
  vessel only: give it empty character_ids.
- Each visual_prompt gives one clear physical action, the emotion on the
  face, and the light in the scene (where it comes from, how hard it is).
- style_prompt describes a live-action feature film shot on real sets. Never
  describe a clean, bright, evenly lit, sterile, glossy, CGI or 3D-rendered
  look unless the visual direction asks for one.
- narration is exactly one spoken sentence, short enough to say in the beat's
  seconds at about 2.5 words per second.
- dialogue is optional: include it on at most 4 "character" shots where that
  character says one of the listed lines on screen; otherwise set it to null.
{teaser_line}{guidance_line}"""


def _validate_reply(data: dict) -> None:
    """Checks on the raw model reply (before bible data is merged in)."""
    if not str(data.get("style_prompt", "")).strip():
        raise ValueError("missing style_prompt")
    shots = data.get("shots")
    if not isinstance(shots, list) or not shots:
        raise ValueError("shots must be a non-empty list")
    for sh in shots:
        if not isinstance(sh, dict):
            raise ValueError("each shot must be an object")
        for key in ("visual_prompt", "narration"):
            if key not in sh:
                raise ValueError(f"shot missing key: {key}")
        if not str(sh["visual_prompt"]).strip():
            raise ValueError("shot has empty visual_prompt")


def validate_shot_list(data: dict) -> None:
    """Raise ValueError if ``data`` does not satisfy the shot-list contract."""
    if not isinstance(data, dict):
        raise ValueError("shot list is not an object")
    for key in ("title", "logline", "style_prompt", "characters", "locations", "shots"):
        if key not in data:
            raise ValueError(f"missing top-level key: {key}")
    if not isinstance(data["characters"], list):
        raise ValueError("characters must be a list")
    char_ids = set()
    for c in data["characters"]:
        if not isinstance(c, dict) or "id" not in c:
            raise ValueError("each character needs an id")
        char_ids.add(c["id"])
    loc_ids = {loc.get("id") for loc in data["locations"] if isinstance(loc, dict)}
    shots = data["shots"]
    if not isinstance(shots, list) or not shots:
        raise ValueError("shots must be a non-empty list")
    for sh in shots:
        if not isinstance(sh, dict):
            raise ValueError("each shot must be an object")
        for key in ("index", "scene", "duration_seconds", "visual_prompt", "narration"):
            if key not in sh:
                raise ValueError(f"shot missing key: {key}")
        if not str(sh["visual_prompt"]).strip():
            raise ValueError("shot has empty visual_prompt")
        if any(c not in char_ids for c in sh.get("character_ids", [])):
            raise ValueError("shot references an unknown character")
        if sh.get("location_id") is not None and sh["location_id"] not in loc_ids:
            raise ValueError("shot references an unknown location")


def _normalize(data: dict, beats: dict, bible: dict, cfg=None) -> dict:
    """Merge in the bible's cast and locations, coerce types, fill defaults,
    fix references, fit durations to the running time and number the scenes."""
    cfg = cfg or settings
    characters = [
        {
            **c,
            # Kept for older code paths: one combined, stable look description.
            "appearance_prompt": ". ".join(
                p for p in (c.get("appearance", ""), c.get("wardrobe", "")) if p
            ),
        }
        for c in bible.get("characters", [])
    ]
    locations = list(bible.get("locations", []))
    char_ids = {c["id"] for c in characters}
    loc_ids = {loc["id"] for loc in locations}
    # Match quotes loosely (case/punctuation) but always store the bible's text.
    quotes = {
        (d["character_id"], _norm(d["line"])): d["line"]
        for d in bible.get("key_dialogue", [])
    }
    beat_by_index = {b["index"]: b for b in beats.get("beats", [])}
    shot_len = cfg.shot_length_seconds

    style = str(data.get("style_prompt", "")).strip()
    guidance = cfg.style_direction
    if guidance:
        # Reinforce the user's style guidance so reference images and clips
        # both pick it up, even if the model under-applied it.
        style = f"{style} | {guidance}".strip(" |")

    shots = data["shots"]
    for i, sh in enumerate(shots, start=1):
        beat = beat_by_index.get(i, {})
        sh["index"] = i
        sh["narration"] = str(sh.get("narration", "")).strip()
        sh["visual_prompt"] = str(sh.get("visual_prompt", "")).strip()
        cids = sh.get("character_ids")
        if cids is None:
            cids = beat.get("character_ids", [])
        sh["character_ids"] = [c for c in cids if c in char_ids]
        # An unknown or missing location falls back to the beat's own.
        loc = sh.get("location_id")
        if loc not in loc_ids:
            loc = beat.get("location_id")
        sh["location_id"] = loc if loc in loc_ids else None

        st = str(sh.get("shot_type", "")).strip().lower()
        if st not in SHOT_TYPES:
            st = "character" if sh["character_ids"] else "establishing"
        sh["shot_type"] = st
        sh["shot_size"] = _choice(
            sh.get("shot_size"), SHOT_SIZES,
            {"establishing": "wide", "character": "close_up", "action": "medium"}[st],
        )
        sh["angle"] = _choice(sh.get("angle"), ANGLES, "eye_level")
        sh["camera_move"] = _choice(sh.get("camera_move"), CAMERA_MOVES, "static")

        # Dialogue is carried for the lip-sync stage.  Only real lines from the
        # draft, spoken by a character who is in the shot, survive.
        dlg = sh.get("dialogue")
        key = (
            (dlg.get("character_id"), _norm(dlg.get("line")))
            if isinstance(dlg, dict) else None
        )
        if key in quotes and key[0] in sh["character_ids"]:
            sh["dialogue"] = {"character_id": key[0], "line": quotes[key]}
        else:
            sh["dialogue"] = None

        # Screen time comes from the beat sheet's budget when there is one.
        sh["duration_seconds"] = beat.get("seconds") or sh.get("duration_seconds") or shot_len

    fit_durations(shots, cfg.planned_seconds, cfg, key="duration_seconds")

    # A scene is a run of consecutive shots in one location.  Shots inside a
    # scene cut hard and may chain frames; scenes are joined with a dissolve.
    scene = 0
    prev_loc = object()
    for sh in shots:
        if sh["location_id"] != prev_loc:
            scene += 1
            prev_loc = sh["location_id"]
        sh["scene"] = scene

    _tighten_framing(shots)

    return {
        "title": beats.get("title") or bible.get("title") or "Untitled",
        "logline": beats.get("logline", ""),
        "ending": beats.get("ending", "teaser"),
        "style_prompt": style,
        "music_prompt": str(data.get("music_prompt") or "").strip(),
        "characters": characters,
        "locations": locations,
        "shots": shots,
    }


_WIDE = ("extreme_wide", "wide")


def _tighten_framing(shots: list) -> None:
    """Keep the film close to its people, whatever the model returned.

    A shot centered on a character is never wide.  Only the first shot of a
    scene may be an establishing wide.  If wides still make up more than half
    the film, later action shots are pulled in to medium until they do not.
    """
    first_of_scene = set()
    seen = set()
    for sh in shots:
        if sh["scene"] not in seen:
            seen.add(sh["scene"])
            first_of_scene.add(sh["index"])

    for sh in shots:
        if sh["shot_type"] == "character" and sh["shot_size"] in _WIDE:
            sh["shot_size"] = "medium"
        if sh["shot_type"] == "establishing" and sh["index"] not in first_of_scene:
            # A second "establishing" shot inside a scene is just a loose shot.
            sh["shot_type"] = "action" if sh["character_ids"] else "establishing"
            if sh["character_ids"]:
                sh["shot_size"] = "medium"

    def wides() -> list:
        return [sh for sh in shots if sh["shot_size"] in _WIDE]

    for sh in reversed(shots):
        if len(wides()) * 2 <= len(shots):
            break
        if sh["shot_size"] in _WIDE and sh["index"] not in first_of_scene and sh["character_ids"]:
            sh["shot_size"] = "medium"


def _choice(value, allowed, default):
    v = str(value or "").strip().lower().replace(" ", "_").replace("-", "_")
    return v if v in allowed else default


def _norm(text) -> str:
    return "".join(ch for ch in str(text or "").lower() if ch.isalnum())
