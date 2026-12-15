"""Screenplay parsing.

Turns a script in standard screenplay layout into structured data, exactly and
without a language model: scenes (from INT./EXT. headings), action paragraphs,
and dialogue lines with their speaker.  Dialogue text is never altered, so
whatever is later spoken on screen is the writer's own words.

Plain-text exports often lose the indentation that separates a speech from the
action line that follows it:

    GALLANT
    Very well, prepare to exit warp.
    Gallant tabs the intercom switch.

The parser therefore decides, for each further line inside a speech, whether it
continues the speech or returns to action.  It is action when it contains a
word in capitals (a sound or a character introduction), or opens with a
character's name or "He/She/They" and has no first- or second-person words.
Scripts that keep a blank line after each speech need none of this.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Set

_SLUG = re.compile(r"^(INT\.?/EXT\.?|EXT\.?/INT\.?|I/E\.?|INT\.?|EXT\.?)[ .]\s*(.+)$")
_TRANSITION = re.compile(r"^(FADE (IN|OUT)[:.]?|[A-Z ]+ TO:|THE END\.?|CONTINUED:?|\(CONTINUED\))$")
_CUE = re.compile(
    r"^([A-Z0-9][A-Z0-9 .'’\-#]{0,38}?)"
    r"((\s*\((CONT['’]D|V\.?O\.?|O\.?S\.?|O\.?C\.?)\))*)$"
)
_PAREN = re.compile(r"^\(.*\)$")
_TIMES = (
    "DAY", "NIGHT", "MORNING", "EVENING", "DAWN", "DUSK", "LATER", "CONTINUOUS",
    "AFTERNOON", "SUNSET", "SUNRISE", "MOMENTS LATER", "SAME",
)
_FIRST_SECOND_PERSON = re.compile(
    r"\b(I|I['’](m|ll|ve|d)|[Mm]e|[Mm]y|[Ww]e|[Ww]e['’](re|ll|ve)|[Oo]ur|[Uu]s|"
    r"[Yy]ou|[Yy]our|[Yy]ou['’](re|ve|ll))\b"
)
_PRONOUN_OPENERS = {"He", "She", "They", "Everyone", "Both", "Nobody"}
_CAPS_WORD = re.compile(r"\b[A-Z]{5,}\b")
_TERMINAL = (".", "!", "?", "…", '"', "”", "--", "—")


def looks_like_screenplay(text: str) -> bool:
    """True when the text has scene headings and a body of cued dialogue."""
    script = parse_screenplay(text)
    lines = sum(1 for sc in script["scenes"] for el in sc["elements"] if el["type"] == "dialogue")
    return script["heading_count"] >= 2 and lines >= 5


def parse_screenplay(text: str) -> dict:
    lines = [ln.strip() for ln in text.replace("\r", "\n").split("\n")]
    names = _name_tokens(lines)

    scenes: List[dict] = []
    headings = 0
    cue_words: Dict[str, int] = {}
    counter = 0

    speaker: Optional[str] = None  # set while inside a speech block
    speech: Optional[dict] = None  # the dialogue element being built
    after_paren = False            # last thing seen was a parenthetical
    expecting_first = False        # the cue has no spoken line yet
    paragraph: Optional[dict] = None  # the action element being built

    def scene() -> dict:
        if not scenes:
            scenes.append(_new_scene(1, "OPENING"))
        return scenes[-1]

    def end_speech() -> None:
        nonlocal speaker, speech, after_paren, expecting_first
        speaker, speech, after_paren, expecting_first = None, None, False, False

    for raw in lines:
        if not raw:
            # A blank line ends action and speech, except straight after a
            # parenthetical such as "(pause)", where the speech carries on.
            paragraph = None
            if speaker and not after_paren:
                end_speech()
            continue

        slug = _SLUG.match(raw)
        if slug and raw == raw.upper():
            end_speech()
            paragraph = None
            headings += 1
            if scenes and not scenes[-1]["elements"] and scenes[-1]["slug"] == "OPENING":
                scenes.pop()
            scenes.append(_new_scene(len(scenes) + 1, raw))
            continue

        if _TRANSITION.match(raw):
            end_speech()
            paragraph = None
            continue

        cue = _CUE.match(raw)
        if cue and _is_cue(raw, cue.group(1)):
            end_speech()
            paragraph = None
            speaker = cue.group(1).strip()
            expecting_first = True
            continue

        if speaker:
            if _PAREN.match(raw):
                after_paren = True
                continue
            is_speech = (
                expecting_first
                or after_paren
                or (speech is not None and not speech["text"].endswith(_TERMINAL))
                or not _looks_like_action(raw, names)
            )
            after_paren = False
            if is_speech:
                expecting_first = False
                if speech is None:
                    counter += 1
                    speech = {"type": "dialogue", "id": f"d{counter}", "cue": speaker, "text": raw}
                    scene()["elements"].append(speech)
                else:
                    speech["text"] += " " + raw
                cue_words[speaker] = cue_words.get(speaker, 0) + len(raw.split())
                continue
            end_speech()  # falls through: this line is action

        if paragraph is None:
            paragraph = {"type": "action", "text": raw}
            scene()["elements"].append(paragraph)
        else:
            paragraph["text"] += " " + raw

    scenes = [sc for sc in scenes if sc["elements"] or sc["slug"] != "OPENING"]
    for n, sc in enumerate(scenes, start=1):
        sc["number"] = n
    return {
        "scenes": scenes,
        "heading_count": headings,
        "cues": dict(sorted(cue_words.items(), key=lambda kv: -kv[1])),
        "dialogue_words": sum(cue_words.values()),
    }


def all_lines(script: dict) -> Dict[str, dict]:
    """Every dialogue line by id, with its scene number added."""
    out: Dict[str, dict] = {}
    for sc in script["scenes"]:
        for el in sc["elements"]:
            if el["type"] == "dialogue":
                out[el["id"]] = {**el, "scene": sc["number"]}
    return out


def _new_scene(number: int, slug: str) -> dict:
    int_ext, place, time = "", slug, ""
    m = _SLUG.match(slug)
    if m:
        int_ext = m.group(1).rstrip(".")
        place = m.group(2).strip()
        parts = [p.strip() for p in re.split(r"\s+[-–—]\s+", place)]
        if len(parts) > 1 and parts[-1].upper() in _TIMES:
            time = parts[-1]
            place = " - ".join(parts[:-1])
    return {"number": number, "slug": slug, "int_ext": int_ext, "place": place,
            "time": time, "elements": []}


def _is_cue(raw: str, name: str) -> bool:
    letters = [c for c in name if c.isalpha()]
    if len(letters) < 2 or raw != raw.upper():
        return False
    if raw.endswith((",", ":", ".")) and not raw.rstrip().endswith(")"):
        # "THE END." / a capitalised action fragment, not a speaker.
        return raw.rstrip(".").replace(" ", "").isalpha() and len(raw.split()) <= 3 and not raw.endswith((",", ":"))
    return True


def _name_tokens(lines: List[str]) -> Set[str]:
    """Title-case forms of every word that appears in capitals as a speaker
    cue or inside a run of capitals in the action (a character's first
    introduction, such as CHIEF BENJAMIN HOWARD)."""
    tokens: Set[str] = set()
    for ln in lines:
        if not ln or _SLUG.match(ln) or _TRANSITION.match(ln):
            continue
        for run in re.findall(r"\b[A-Z][A-Z'’]+(?:\s+[A-Z][A-Z'’]+)*\b", ln):
            for word in run.split():
                if len(word) >= 3:
                    tokens.add(word.capitalize())
    return tokens


def _looks_like_action(line: str, names: Set[str]) -> bool:
    if _CAPS_WORD.search(line):
        return True
    first_raw = line.split()[0]
    first = re.sub(r"['’]s$", "", first_raw.strip(".,;:!?\"'’“”()"))  # "Mara's" -> "Mara"
    vocative = first_raw.endswith(",")  # "Henry, you're late" is speech
    opens_third_person = (first in names and not vocative) or first in _PRONOUN_OPENERS
    return opens_third_person and not _FIRST_SECOND_PERSON.search(line)
