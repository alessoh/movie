"""Step 4s - Screenplay adaptation (the alternative to steps 4a, 4 and 5).

When the upload is a screenplay, nothing is summarized and no narrator is
invented.  The script has already been parsed exactly (``pipeline.screenplay``);
this step makes two language-model passes over that structure:

  1. Design: for every speaking character and every location, a look and a
     voice description taken from the script's own action lines.
  2. Cut: a shot list for a film shorter than the script.  The model chooses
     which scenes and exchanges to keep and how to film them, and refers to
     dialogue only BY LINE ID.  The words spoken on screen are then copied
     from the parsed script, so they cannot be reworded.

Dialogue shots are staged so the speaker's lips are never the focus (camera on
the listener, over the speaker's shoulder, across the room, or on hands and
objects), because the voices are recorded separately and are not lip-synced.

The result has the same shape as the novel path's story bible and shot list,
so reference images, clip generation and assembly need no special handling.
"""
from __future__ import annotations

import math
from typing import Callable, List, Optional, Tuple

from config import settings
from pipeline.llm_json import complete_json
from pipeline.providers.base import LLMProvider
from pipeline.screenplay import all_lines
from pipeline.steps.step05_shotlist import (
    ANGLES, CAMERA_MOVES, SHOT_SIZES, SHOT_TYPES, _choice, _tighten_framing,
)

LogFn = Callable[[str], None]

COVERAGE = ("listener", "over_shoulder", "wide", "insert")
WORDS_PER_SECOND = 2.4      # unhurried screen delivery
MAX_LINES_PER_SHOT = 3
MAX_WORDS_PER_SHOT = 30     # about 12.5 s of speech, inside a 15 s clip
SPEECH_SHARE = 0.62         # share of the running time given to dialogue

_DESIGN_SYSTEM = (
    "You are a production designer reading a screenplay. You describe each "
    "speaking character and each location for the art and casting departments, "
    "using only what the script says and plausible, clearly consistent choices "
    "where it is silent. You answer with valid JSON only, no prose, no "
    "markdown fences."
)
_CUT_SYSTEM = (
    "You are a film editor cutting a screenplay down to a short film. You "
    "choose which scenes and exchanges to keep and how each shot is framed. "
    "You never rewrite dialogue: you refer to lines only by their id. You "
    "answer with valid JSON only, no prose, no markdown fences."
)


def build_screenplay_plan(
    llm: LLMProvider, script: dict, cfg=None, log: Optional[LogFn] = None
) -> Tuple[dict, dict]:
    """Return ``(bible, shot_list)`` for a parsed screenplay."""
    cfg = cfg or settings
    bible = _design(llm, script, cfg)
    reply = complete_json(
        llm, _CUT_SYSTEM, _cut_prompt(script, bible, cfg),
        lambda d: _validate_cut(d, script), max_tokens=8000,
    )
    shot_list = _normalize_cut(reply, script, bible, cfg)
    if log:
        used = sum(len(s["dialogue_lines"]) for s in shot_list["shots"])
        words = sum(len(l["text"].split()) for s in shot_list["shots"] for l in s["dialogue_lines"])
        log(
            f"Cut: {len(shot_list['shots'])} shots keeping {used} of "
            f"{len(all_lines(script))} lines ({words} of {script['dialogue_words']} words), "
            f"word for word."
        )
    return bible, shot_list


# --------------------------------------------------------------------------- #
# Pass 1: design
# --------------------------------------------------------------------------- #
def _script_text(script: dict, with_ids: bool, limit: int) -> str:
    out: List[str] = []
    for sc in script["scenes"]:
        out.append(f"\nSCENE {sc['number']}: {sc['slug']}")
        for el in sc["elements"]:
            if el["type"] == "action":
                out.append(f"ACTION: {el['text']}")
            else:
                tag = f"[{el['id']}] " if with_ids else ""
                out.append(f"{tag}{el['cue']}: {el['text']}")
    text = "\n".join(out).strip()
    if len(text) > limit:
        # A very long script: keep the opening and the latest pages.
        head = int(limit * 0.6)
        text = text[:head] + "\n\n[... middle of the script omitted ...]\n\n" + text[-(limit - head):]
    return text


def _places(script: dict) -> List[str]:
    seen: List[str] = []
    for sc in script["scenes"]:
        if sc["place"] not in seen:
            seen.append(sc["place"])
    return seen


def _design(llm: LLMProvider, script: dict, cfg) -> dict:
    cues = list(script["cues"])
    places = _places(script)
    prompt = f"""Describe the speaking characters and the locations of this screenplay.

Speaking characters (use these exact cue names, one entry each):
{chr(10).join(f"- {c} ({script['cues'][c]} words)" for c in cues)}

Locations (use these exact place names, one entry each):
{chr(10).join(f"PLACE: {p}" for p in places)}

Rules:
- Take age, build and features from the script's action lines. Where the
  script says nothing, choose something plausible and set appearance_inferred
  to true.
- People who serve in the same organization wear the same uniform unless the
  script says otherwise; describe that uniform identically for each of them.
- "voice" describes how the character sounds, for casting a voice actor.
- Describe each location as a real, lit place: materials, light sources, mood.

Return ONLY this JSON shape:
{{
  "title": "the film's title, from the script if stated",
  "logline": "one sentence",
  "characters": [
    {{"cue": "CUE NAME", "name": "full name and rank", "gender": "male | female | unknown",
      "age": "e.g. early 20s", "appearance": "face, hair, build", "wardrobe": "what they wear",
      "appearance_inferred": false, "voice": "pitch, texture, pace, accent"}}
  ],
  "locations": [
    {{"place": "PLACE NAME", "name": "short readable name", "description": "what it looks like",
      "lighting": "light sources and quality", "palette": "dominant colors"}}
  ]
}}

Screenplay:
{_script_text(script, with_ids=False, limit=cfg.llm_context_chars)}
"""
    data = complete_json(llm, _DESIGN_SYSTEM, prompt, _validate_design, max_tokens=6000)

    by_cue = {str(c.get("cue", "")).strip().upper(): c for c in data.get("characters", []) if isinstance(c, dict)}
    characters = []
    for i, cue in enumerate(cues, start=1):  # most dialogue first -> c1
        c = by_cue.get(cue.upper(), {})
        appearance = ", ".join(p for p in (_s(c.get("age")), _s(c.get("appearance"))) if p)
        characters.append(
            {
                "id": f"c{i}",
                "cue": cue,
                "name": _s(c.get("name")) or cue.title(),
                "role": "protagonist" if i == 1 else "supporting",
                "gender": (_s(c.get("gender")) or "unknown").lower(),
                "appearance": appearance,
                "wardrobe": _s(c.get("wardrobe")),
                "defining_props": [],
                "appearance_inferred": bool(c.get("appearance_inferred", not c)),
                "voice": _s(c.get("voice")),
                "speech_style": "",
                "appearance_prompt": ". ".join(p for p in (appearance, _s(c.get("wardrobe"))) if p),
                "words": script["cues"][cue],
            }
        )

    by_place = {str(l.get("place", "")).strip().upper(): l for l in data.get("locations", []) if isinstance(l, dict)}
    time_of = {sc["place"]: sc["time"] for sc in script["scenes"]}
    locations = []
    for i, place in enumerate(_places(script), start=1):
        loc = by_place.get(place.upper(), {})
        locations.append(
            {
                "id": f"loc{i}",
                "place": place,
                "name": _s(loc.get("name")) or place.title(),
                "description": _s(loc.get("description")),
                "time_of_day": time_of.get(place, "").lower(),
                "lighting": _s(loc.get("lighting")),
                "palette": _s(loc.get("palette")),
            }
        )

    return {
        "source": "screenplay",
        "title": _s(data.get("title")) or "Untitled",
        "synopsis": _s(data.get("logline")),
        "draft_status": {"is_complete": False, "last_event": "", "open_question": ""},
        "characters": characters,
        "locations": locations,
        "events": [],
        "key_dialogue": [],
    }


def _validate_design(data: dict) -> None:
    if not isinstance(data.get("characters"), list) or not isinstance(data.get("locations"), list):
        raise ValueError("design needs 'characters' and 'locations' lists")


# --------------------------------------------------------------------------- #
# Pass 2: the cut
# --------------------------------------------------------------------------- #
def word_budget(cfg) -> int:
    return int(cfg.planned_seconds * SPEECH_SHARE * WORDS_PER_SECOND)


def _cut_prompt(script: dict, bible: dict, cfg) -> str:
    total = cfg.planned_seconds
    guidance = cfg.style_direction
    cast = ", ".join(f"{c['cue']} = {c['name']}" for c in bible["characters"])
    return f"""Cut this screenplay into a film of about {total} seconds, in about {cfg.shot_count} shots.

The script has {script['dialogue_words']} words of dialogue. Keep at most
{word_budget(cfg)} of them, as whole lines, chosen so the story still makes sense.

Cast: {cast}

Return ONLY this JSON shape:
{{
  "style_prompt": "the film's look, written as a cinematographer's brief: lighting, lens, palette, texture",
  "music_prompt": "the score in a composer's words: instruments, tempo, mood. No visual terms",
  "shots": [
    {{
      "scene": 2,
      "lines": ["d1", "d2"],
      "on_screen": ["GALLANT", "CRAIG"],
      "coverage": "{' | '.join(COVERAGE)}",
      "shot_type": "{' | '.join(SHOT_TYPES)}",
      "shot_size": "{' | '.join(SHOT_SIZES)}",
      "angle": "{' | '.join(ANGLES)}",
      "camera_move": "{' | '.join(CAMERA_MOVES)}",
      "visual_prompt": "what the camera sees, taken from the script's action lines",
      "seconds": 5
    }}
  ]
}}

Rules for the story:
- Keep script order. You may drop whole scenes or exchanges, but keep the
  spine: who these people are, what they want, what stands between them, and
  the last significant moment of the script, which ends the film.
- Prefer the exchanges that reveal character and conflict over routine
  procedure. Keep an exchange whole: never keep a question without its answer.
- "lines" lists 0 to {MAX_LINES_PER_SHOT} line ids from that scene, in script order, at most
  {MAX_WORDS_PER_SHOT} words in total. Use each id at most once. Never write dialogue text.
- A shot with no lines shows action from the script; give it "seconds"
  (4 to 8). Use these to open scenes and to let moments land.
- visual_prompt uses only what the script's action lines describe. Invent no
  events, and do not describe anyone's looks or the location's look.

Rules for filming dialogue (voices are recorded separately, with no lip sync):
- The speaker's lips are never the focus. Choose "coverage":
  "listener" = close on the person being spoken to, who listens in silence;
  "over_shoulder" = from behind the speaker, facing the listener;
  "wide" = the people talking are seen from across the room;
  "insert" = hands, a console or an object, with no faces.
- If more than one person speaks in the shot, use "wide" or "insert".
- on_screen lists the cue names of the people visible in the shot.

Rules for the camera:
- Open a new location with ONE wide shot, then move closer. At least half the
  shots must be medium or closer.
- Frame only the people in on_screen. No crowds and no rows of extras.
- A shot of an exterior or of open space has an empty on_screen and no lines.
{f"- Visual direction for style_prompt and every shot: {guidance}" if guidance else ""}

Screenplay (line ids in brackets):
{_script_text(script, with_ids=True, limit=cfg.llm_context_chars)}
"""


def _validate_cut(data: dict, script: dict) -> None:
    shots = data.get("shots")
    if not isinstance(shots, list) or not shots:
        raise ValueError("shots must be a non-empty list")
    lines = all_lines(script)
    scene_numbers = {sc["number"] for sc in script["scenes"]}
    seen: List[str] = []
    for n, sh in enumerate(shots, start=1):
        if not isinstance(sh, dict) or not str(sh.get("visual_prompt", "")).strip():
            raise ValueError(f"shot {n} needs a visual_prompt")
        if sh.get("scene") not in scene_numbers:
            raise ValueError(f"shot {n} names a scene that does not exist: {sh.get('scene')}")
        for lid in sh.get("lines") or []:
            if lid not in lines:
                raise ValueError(f"shot {n} uses an unknown line id: {lid}")
            if lid in seen:
                raise ValueError(f"line {lid} is used more than once")
            seen.append(lid)
    order = [int(l[1:]) for l in seen]
    if order != sorted(order):
        raise ValueError("lines must be used in script order")


def _normalize_cut(data: dict, script: dict, bible: dict, cfg) -> dict:
    lines = all_lines(script)
    scene_by_no = {sc["number"]: sc for sc in script["scenes"]}
    loc_by_place = {l["place"]: l["id"] for l in bible["locations"]}
    char_by_cue = {c["cue"].upper(): c for c in bible["characters"]}
    lo, hi = int(cfg.video_min_seconds), int(cfg.video_max_seconds)

    shots: List[dict] = []
    for raw in data["shots"]:
        sc = scene_by_no[raw["scene"]]

        # Lines: only this scene's, capped by count and by words.  Text and
        # speaker always come from the parsed script, never from the model.
        kept: List[dict] = []
        words = 0
        for lid in (raw.get("lines") or [])[:MAX_LINES_PER_SHOT]:
            ln = lines[lid]
            n = len(ln["text"].split())
            if ln["scene"] != sc["number"] or (kept and words + n > MAX_WORDS_PER_SHOT):
                break
            words += n
            who = char_by_cue.get(ln["cue"].upper())
            kept.append({"id": lid, "cue": ln["cue"], "character_id": who["id"] if who else None,
                         "text": ln["text"]})

        on_screen = [str(c).strip().upper() for c in (raw.get("on_screen") or [])]
        is_exterior = sc["int_ext"].upper().startswith("EXT") and not kept
        cast_ids = [] if is_exterior else [
            char_by_cue[c]["id"] for c in dict.fromkeys(on_screen) if c in char_by_cue
        ][:3]

        speakers = list(dict.fromkeys(l["cue"] for l in kept))
        coverage = _choice(raw.get("coverage"), COVERAGE, "listener") if kept else None
        if kept:
            listeners = [cid for cid in cast_ids
                         if cid not in {l["character_id"] for l in kept}]
            if len(speakers) > 1 and coverage in ("listener", "over_shoulder"):
                coverage = "wide"
            if coverage in ("listener", "over_shoulder") and not listeners:
                coverage = "insert"  # nobody to hold the camera on

        st = _choice(raw.get("shot_type"), SHOT_TYPES, "character" if cast_ids else "establishing")
        default_size = {"establishing": "wide", "character": "close_up", "action": "medium"}[st]
        size = _choice(raw.get("shot_size"), SHOT_SIZES, default_size)
        if coverage == "wide":
            size = "wide" if size not in ("wide", "medium") else size
        elif coverage == "insert":
            size, st = "extreme_close_up", "action"
            cast_ids = []  # hands and objects: no identity references needed
        elif coverage in ("listener", "over_shoulder") and size in ("wide", "extreme_wide"):
            size = "medium"

        if kept:
            seconds = math.ceil(words / WORDS_PER_SECOND + 0.9 + 0.3 * (len(kept) - 1))
        else:
            try:
                seconds = int(round(float(raw.get("seconds") or 5)))
            except (TypeError, ValueError):
                seconds = 5
            seconds = min(seconds, 8)

        shot = {
            "index": len(shots) + 1,
            "script_scene": sc["number"],
            "location_id": loc_by_place.get(sc["place"]),
            "character_ids": cast_ids,
            "shot_type": st,
            "shot_size": size,
            "angle": _choice(raw.get("angle"), ANGLES, "eye_level"),
            "camera_move": _choice(raw.get("camera_move"), CAMERA_MOVES, "static"),
            "visual_prompt": str(raw["visual_prompt"]).strip(),
            "narration": "",              # no narrator in a screenplay film
            "dialogue": None,             # (novel-mode field)
            "dialogue_lines": kept,
            "coverage": coverage,
            "duration_seconds": max(lo, min(hi, seconds)),
        }
        shot["staging_note"] = _staging_note(shot, bible)
        shots.append(shot)

    # A film scene is a run of shots from one script scene.
    number, prev = 0, None
    for sh in shots:
        if sh["script_scene"] != prev:
            number, prev = number + 1, sh["script_scene"]
        sh["scene"] = number
    _tighten_framing(shots)
    for sh in shots:  # a "wide" dialogue shot must stay wide enough to hide lips
        if sh["coverage"] == "wide" and sh["shot_size"] not in ("wide", "medium"):
            sh["shot_size"] = "wide"

    style = str(data.get("style_prompt", "")).strip()
    if cfg.style_direction:
        style = f"{style} | {cfg.style_direction}".strip(" |")
    return {
        "source": "screenplay",
        "title": bible["title"],
        "logline": bible.get("synopsis", ""),
        "ending": "script",
        "style_prompt": style,
        "music_prompt": str(data.get("music_prompt") or "").strip(),
        "characters": bible["characters"],
        "locations": bible["locations"],
        "shots": shots,
    }


def _staging_note(shot: dict, bible: dict) -> str:
    """One sentence telling the video model how a dialogue shot is staged so
    that nobody's lips need to match the separately recorded voice."""
    kept = shot["dialogue_lines"]
    if not kept:
        return ""
    name = {c["id"]: c["name"] for c in bible["characters"]}
    cue_name = {c["cue"]: c["name"] for c in bible["characters"]}
    speakers = list(dict.fromkeys(cue_name.get(l["cue"], l["cue"].title()) for l in kept))
    speaker_ids = {l["character_id"] for l in kept}
    listeners = [name[c] for c in shot["character_ids"] if c not in speaker_ids]
    who = " and ".join(speakers)
    cov = shot["coverage"]
    if cov == "listener":
        return (f"{who} speaks from off screen and is not shown. The camera stays on "
                f"{listeners[0]}, who listens without speaking, mouth closed.")
    if cov == "over_shoulder":
        return (f"Filmed from behind {who}, who is seen only from the back. The camera "
                f"faces {listeners[0]}, who listens without speaking, mouth closed.")
    if cov == "insert":
        return (f"Close on hands and objects only, with no faces in frame, while "
                f"{who} is heard speaking.")
    return (f"{who} {'are' if len(speakers) > 1 else 'is'} talking, seen from across "
            f"the room; faces are small in frame and lips are not readable.")


def _s(value) -> str:
    return str(value).strip() if value is not None else ""
