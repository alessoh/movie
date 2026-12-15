"""Step 8s - Character voices (screenplay films).

Each speaking character gets a voice of their own, and every kept line is
spoken exactly as written.  This runs BEFORE the clips are filmed, because the
length of each recorded exchange sets the length of its shot.

Casting, in order of precedence:
  1. ``VOICE_MAP`` in .env (``GALLANT=<voice id>,NEUMANN=<voice id>``)
  2. the language model matches each character's described voice to the
     voices in the operator's ElevenLabs account
  3. a deterministic fallback that spreads the account's voices across the
     cast by gender
If the account's voices cannot be listed, everyone uses ``TTS_VOICE_ID`` and
the log says so.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

from config import settings
from pipeline import ffmpeg_utils as ff
from pipeline.llm_json import complete_json
from pipeline.providers.base import LLMProvider, ProviderAccountError, TTSProvider

LogFn = Callable[[str], None]
ProgressFn = Callable[[int, int, str], None]

LEAD_IN = 0.35   # seconds of quiet before the first line of a shot
GAP = 0.30       # between two lines in the same shot
TAIL = 0.55      # after the last line, before the cut
# A film may lose at most this share of its lines before the job is stopped.
MAX_FAILED_LINES = 0.2


class DialogueFailedError(RuntimeError):
    """Too many lines could not be recorded to make a spoken film."""

_CAST_SYSTEM = (
    "You are a casting director choosing a voice for each character from a "
    "fixed list of available voices. You answer with valid JSON only, no "
    "prose, no markdown fences."
)


def cast_voices(
    tts: TTSProvider, llm: LLMProvider, shot_list: dict, cfg=None, log: Optional[LogFn] = None
) -> Dict[str, str]:
    """Return ``{cue: voice_id}`` for every character who speaks in the cut."""
    cfg = cfg or settings
    speaking = list(dict.fromkeys(
        l["cue"] for sh in shot_list["shots"] for l in sh.get("dialogue_lines", [])
    ))
    by_cue = {c["cue"]: c for c in shot_list["characters"]}
    cast: Dict[str, str] = {}

    fixed = parse_voice_map(cfg.voice_map)
    for cue in speaking:
        if cue.upper() in fixed:
            cast[cue] = fixed[cue.upper()]

    try:
        voices = [v for v in tts.list_voices() if v.get("voice_id")]
    except ProviderAccountError:
        raise
    except Exception as exc:  # noqa: BLE001 - casting degrades, it never fails a job
        voices = []
        if log:
            log(f"Could not list the account's voices ({exc}).")
    if not voices:
        if log:
            log("No voice list available: every character will use the default voice.")
        return {cue: cast.get(cue, cfg.tts_voice_id) for cue in speaking}

    todo = [cue for cue in speaking if cue not in cast]
    valid = {v["voice_id"] for v in voices}
    if todo:
        try:
            picked = _llm_cast(llm, [by_cue[c] for c in todo if c in by_cue], voices)
        except Exception:  # noqa: BLE001 - fall back to the deterministic cast
            picked = {}
        taken = set(cast.values())
        for cue in todo:
            vid = picked.get(cue)
            if vid in valid and vid not in taken:
                cast[cue] = vid
                taken.add(vid)
        _fallback_cast([c for c in todo if c not in cast], by_cue, voices, cast)

    if log:
        name = {v["voice_id"]: v.get("name") or v["voice_id"] for v in voices}
        log("Voices: " + ", ".join(f"{cue.title()} = {name.get(cast[cue], cast[cue])}" for cue in speaking))
    return cast


def parse_voice_map(raw: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for pair in (raw or "").split(","):
        if "=" in pair:
            cue, vid = pair.split("=", 1)
            if cue.strip() and vid.strip():
                out[cue.strip().upper()] = vid.strip()
    return out


def _llm_cast(llm: LLMProvider, characters: List[dict], voices: List[dict]) -> Dict[str, str]:
    people = [
        {"cue": c["cue"], "name": c["name"], "gender": c.get("gender"),
         "age_and_look": c.get("appearance"), "voice": c.get("voice")}
        for c in characters
    ]
    menu = [
        {"voice_id": v["voice_id"], "name": v.get("name"), "gender": v.get("gender"),
         "age": v.get("age"), "accent": v.get("accent"), "description": v.get("description")}
        for v in voices
    ]
    prompt = f"""Choose one voice for each character.

Rules:
- Match gender first, then age, then the described sound.
- Give every character a different voice while voices remain.
- Characters who talk to each other should sound clearly different.

Return ONLY: {{"cast": {{"CUE NAME": "voice_id"}}}}

Characters:
{_json(people)}

Available voices:
{_json(menu)}
"""
    data = complete_json(llm, _CAST_SYSTEM, prompt, max_tokens=1500)
    cast = data.get("cast") or {}
    return {str(k): str(v) for k, v in cast.items()} if isinstance(cast, dict) else {}


def _fallback_cast(cues: List[str], by_cue: dict, voices: List[dict], cast: Dict[str, str]) -> None:
    """Spread voices across the remaining characters: same gender where the
    labels allow, unused voices first, reusing only when the list runs out."""
    for cue in cues:
        gender = (by_cue.get(cue, {}).get("gender") or "").lower()
        pool = [v for v in voices if (v.get("gender") or "").lower() == gender] or voices
        use_count = {v["voice_id"]: list(cast.values()).count(v["voice_id"]) for v in pool}
        cast[cue] = min(pool, key=lambda v: use_count[v["voice_id"]])["voice_id"]


def record_dialogue(
    tts: TTSProvider,
    shot_list: dict,
    cast: Dict[str, str],
    work_dir: Path,
    progress: Optional[ProgressFn] = None,
    cfg=None,
) -> Dict[int, Path]:
    """Record every kept line, build one audio track per dialogue shot, and
    set each such shot's duration from its recording.

    Returns ``{shot index: track path}``.  A line that cannot be recorded is
    left out of its shot's track and logged; the job continues.
    """
    cfg = cfg or settings
    out_dir = work_dir / "dialogue"
    out_dir.mkdir(parents=True, exist_ok=True)
    lo, hi = int(cfg.video_min_seconds), int(cfg.video_max_seconds)
    talking = [sh for sh in shot_list["shots"] if sh.get("dialogue_lines")]
    tracks: Dict[int, Path] = {}
    total_lines = sum(len(sh["dialogue_lines"]) for sh in talking)
    failed: List[str] = []
    last_reason = ""

    for n, shot in enumerate(talking, start=1):
        if progress:
            progress(n, len(talking), f"Recording voices for shot {shot['index']} ({n} of {len(talking)})")
        recorded: List[Path] = []
        for line in shot["dialogue_lines"]:
            path = out_dir / f"{line['id']}.mp3"
            voice = cast.get(line["cue"], cfg.tts_voice_id)
            err = _synthesize(tts, line["text"], path, voice, cfg)
            if err is not None and voice != cfg.tts_voice_id:
                # The cast voice is the problem (not usable on this plan, or
                # removed): say the line in the default voice instead.
                if progress:
                    progress(n, len(talking),
                             f"{line['cue'].title()}'s voice failed ({err}); using the default voice.")
                err = _synthesize(tts, line["text"], path, cfg.tts_voice_id, cfg, account_fatal=True)
            if err is None:
                recorded.append(path)
            else:
                failed.append(line["id"])
                last_reason = err
                if progress:
                    progress(n, len(talking), f"Line {line['id']} ({line['cue'].title()}) could not be recorded: {err}")
                # Stop as soon as the film is beyond saving, before more is spent.
                if len(failed) > MAX_FAILED_LINES * total_lines:
                    raise DialogueFailedError(
                        f"{len(failed)} of the first {sum(len(s2['dialogue_lines']) for s2 in talking[:n])} "
                        f"lines could not be recorded, so the run was stopped before any "
                        f"video was filmed. Reason: {last_reason}"
                    )
        if not recorded:
            continue
        track = out_dir / f"shot_{shot['index']:02d}.mp3"
        length = _join_lines(recorded, track)
        tracks[shot["index"]] = track
        # The shot lasts as long as its exchange, within the model's limits.
        shot["duration_seconds"] = max(lo, min(hi, math.ceil(length)))
    return tracks


def _synthesize(
    tts: TTSProvider, text: str, path: Path, voice: str, cfg, account_fatal: bool = False
) -> Optional[str]:
    """Record one line; return ``None`` on success or a short reason.

    A refusal on a CAST voice is returned as an ordinary failure so the caller
    can retry in the default voice.  A refusal on the default voice
    (``account_fatal``, or the cast voice being the default) means the account
    itself cannot record speech, and stops the job.
    """
    attempts = cfg.max_retries_per_shot + 1
    error = "unknown error"
    for attempt in range(attempts):
        try:
            tts.synthesize(text, path, voice_id=voice)
            if path.exists() and path.stat().st_size > 0:
                return None
            error = "empty audio returned"
        except ProviderAccountError as exc:
            if account_fatal or voice == cfg.tts_voice_id:
                raise
            return str(exc)[:300]
        except Exception as exc:  # noqa: BLE001
            error = f"{exc.__class__.__name__}: {exc}"[:200]
        if attempt < attempts - 1:
            time.sleep(1.5 * (attempt + 1))
    return error


def _join_lines(lines: List[Path], out: Path) -> float:
    """Lay the lines end to end with a lead-in, gaps and a tail; return the
    track's length in seconds."""
    inputs: List[str] = []
    parts: List[str] = []
    for i, path in enumerate(lines):
        inputs += ["-i", str(path)]
        pad = TAIL if i == len(lines) - 1 else GAP
        parts.append(
            f"[{i}:a]aresample={ff.SAMPLE_RATE},aformat=channel_layouts=stereo,"
            f"apad=pad_dur={pad}[a{i}]"
        )
    labels = "".join(f"[a{i}]" for i in range(len(lines)))
    delay = int(LEAD_IN * 1000)
    parts.append(f"{labels}concat=n={len(lines)}:v=0:a=1,adelay={delay}:all=1[out]")
    ff.run_ffmpeg([*inputs, "-filter_complex", ";".join(parts), "-map", "[out]",
                   "-c:a", "libmp3lame", "-q:a", "3", str(out)])
    return ff.probe_duration(out)


def _json(obj) -> str:
    import json

    return json.dumps(obj, indent=1, ensure_ascii=False)
