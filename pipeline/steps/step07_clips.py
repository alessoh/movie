"""Step 7 - Clip generation, the real-video core.

For each shot, call the video adapter with the shot's prompt and its locked
references, retry a failed/empty generation up to the configured maximum, then
apply the fallback (hold_still or drop_shot).

Consistency comes from two mechanisms:
  * multi-reference conditioning: every shot receives the SAME character
    portraits/sheets, location plate and style frame from the reference library
  * frame chaining: within a scene, a shot may start from the previous shot's
    last frame.  This is the fallback for video models that take one image.

Returns a list of per-shot dicts:
    {"index": int, "shot": dict, "clip": Path|None, "degraded": bool, "dropped": bool}
The orchestrator owns timeline alignment from this output.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

from config import settings
from pipeline import ffmpeg_utils as ff
from pipeline.providers.base import (
    CharacterRef, ClipReferences, ProviderAccountError, VideoProvider,
)
from pipeline.steps.step06_anchors import anchor_for_shot

ProgressFn = Callable[[int, int, str], None]  # (current, total, message)

# Give up when this many shots in a row fail before any shot has succeeded:
# the cause is then systemic (wrong model id, rejected request shape), and
# filming the remaining shots would only waste time and money.
_MAX_FAILURES_BEFORE_FIRST_SUCCESS = 3
# A film in which more than this share of shots are stills is not a film.
_MAX_FAILED_FRACTION = 0.5


class ClipsFailedError(RuntimeError):
    """Too few shots could be generated to deliver a film."""

_SIZE_WORDS = {
    "extreme_wide": "Extreme wide shot",
    "wide": "Wide shot",
    "medium": "Medium shot",
    "close_up": "Close-up",
    "extreme_close_up": "Extreme close-up",
}
_ANGLE_WORDS = {
    "eye_level": "eye level",
    "low": "low angle",
    "high": "high angle",
    "overhead": "overhead",
    "over_shoulder": "over the shoulder",
}
_MOVE_WORDS = {
    "static": "locked-off static camera",
    "push_in": "slow push-in",
    "pull_out": "slow pull-out",
    "pan": "slow pan",
    "tilt": "slow tilt",
    "tracking": "tracking shot following the subject",
    "handheld": "subtle handheld",
    "crane": "rising crane move",
}


def generate_clips(
    video: VideoProvider,
    shot_list: dict,
    anchors: Dict[str, object],
    work_dir: Path,
    progress: Optional[ProgressFn] = None,
    cfg=None,
) -> List[dict]:
    cfg = cfg or settings
    clips_dir = work_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    shots = shot_list["shots"]
    total = len(shots)
    results: List[dict] = []

    multi_ref = bool(getattr(video, "supports_references", False))
    chain = _chain_enabled(cfg, multi_ref)
    prev: Optional[dict] = None  # last result, for frame chaining
    last_error: Optional[str] = None

    for n, shot in enumerate(shots, start=1):
        if progress:
            progress(n, total, f"Filming shot {n} of {total}")
        out_path = clips_dir / f"shot_{shot['index']:02d}.mp4"

        start_frame = _chain_frame(prev, shot, clips_dir) if chain else None
        still = anchor_for_shot(shot, anchors)  # also the hold_still source
        references = (
            references_for_shot(shot, shot_list, anchors, cfg, start_frame)
            if multi_ref else None
        )
        # A single-image model can only take one seed: prefer continuity.
        anchor = start_frame or still
        # With references, written looks are left out, except for characters
        # who have no portrait (a large cast only gets portraits for its leads).
        have_portrait = set((anchors.get("characters") or {}))  # type: ignore[arg-type]
        prompt = build_clip_prompt(
            shot_list, shot, describe_looks=not multi_ref,
            always_describe={c for c in shot.get("character_ids", []) if c not in have_portrait},
        )
        clip, error = _generate_with_retry(
            video, prompt, shot, anchor, out_path, references, cfg
        )
        last_error = error or last_error

        if clip is not None:
            result = {"index": shot["index"], "shot": shot, "clip": clip, "degraded": False, "dropped": False}
        else:
            # All retries exhausted -> surface the real reason, then fall back.
            if progress and error:
                progress(n, total, f"Shot {n} clip failed: {error}")
            if cfg.failed_shot_fallback.lower() == "drop_shot":
                if progress:
                    progress(n, total, f"Shot {n} failed; dropping it from the film.")
                result = {"index": shot["index"], "shot": shot, "clip": None, "degraded": False, "dropped": True}
            else:  # hold_still (default)
                held = _hold_still(shot, still, out_path)
                if progress:
                    progress(n, total, f"Shot {n} failed; holding a still frame instead.")
                result = {"index": shot["index"], "shot": shot, "clip": held, "degraded": True, "dropped": held is None}
        results.append(result)
        prev = result

        failed = sum(1 for r in results if r["degraded"] or r["dropped"])
        if failed == len(results) and failed >= _MAX_FAILURES_BEFORE_FIRST_SUCCESS:
            raise ClipsFailedError(
                f"The first {failed} shots all failed, so the run was stopped "
                f"before spending more. Reason given by the video service: {last_error}"
            )

    failed = sum(1 for r in results if r["degraded"] or r["dropped"])
    if failed > _MAX_FAILED_FRACTION * len(results):
        raise ClipsFailedError(
            f"{failed} of {len(results)} shots could not be generated, which is "
            f"too many to call a film. Last reason: {last_error}"
        )
    return results


def _chain_enabled(cfg, multi_ref: bool) -> bool:
    mode = (cfg.video_chain_frames or "auto").strip().lower()
    if mode == "on":
        return True
    if mode == "off":
        return False
    return not multi_ref  # auto: only as the single-image fallback


def _chain_frame(prev: Optional[dict], shot: dict, clips_dir: Path) -> Optional[Path]:
    """Last frame of the previous shot, if it belongs to the same scene and is
    a real generated clip (never chain from a degraded or dropped shot)."""
    if not prev or prev.get("degraded") or prev.get("dropped") or not prev.get("clip"):
        return None
    if prev["shot"].get("scene") != shot.get("scene"):
        return None
    out = clips_dir / f"last_{prev['index']:02d}.png"
    try:
        return ff.extract_last_frame(Path(prev["clip"]), out)
    except Exception:  # noqa: BLE001 - chaining is an enhancement, never fatal
        return None


def references_for_shot(
    shot: dict,
    shot_list: dict,
    anchors: Dict[str, object],
    cfg=None,
    start_frame: Optional[Path] = None,
) -> ClipReferences:
    """Select this shot's references from the locked library, within the
    model's cap.  Priority: start frame, the characters in the shot, the
    location plate, then the style frame."""
    cfg = cfg or settings
    budget = max(1, int(cfg.video_max_references))
    char_map: Dict[str, Path] = anchors.get("characters", {}) or {}  # type: ignore[assignment]
    sheet_map: Dict[str, Path] = anchors.get("sheets", {}) or {}  # type: ignore[assignment]
    loc_map: Dict[str, Path] = anchors.get("locations", {}) or {}  # type: ignore[assignment]
    names = {c.get("id"): c.get("name") or c.get("id") for c in shot_list.get("characters", [])}

    refs = ClipReferences()
    if start_frame is not None:
        refs.start_frame = start_frame
        budget -= 1
    for cid in shot.get("character_ids", []):
        if budget <= 0:
            break
        if cid in char_map:
            extra = [sheet_map[cid]] if cid in sheet_map else []
            refs.characters.append(CharacterRef(cid, str(names.get(cid, cid)), char_map[cid], extra))
            budget -= 1
    plate = loc_map.get(shot.get("location_id"))
    if plate is not None and budget > 0:
        refs.location = plate
        budget -= 1
    style = anchors.get("style")
    if isinstance(style, Path) and budget > 0:
        refs.style = style
    return refs


def build_clip_prompt(
    shot_list: dict, shot: dict, describe_looks: bool = True, always_describe=None
) -> str:
    """Compose the text prompt for one clip.

    Order matters to video models: camera language first, then the action,
    then the setting, then who is in frame, then the global style.

    ``describe_looks`` adds each character's written appearance.  It is on for
    single-image models, where text is the only carrier of identity, and off
    when reference images carry it (the adapter then binds each reference by
    name, and a competing text description only invites drift).
    """
    parts: List[str] = []

    camera = _camera_line(shot)
    if camera:
        parts.append(camera)

    visual = (shot.get("visual_prompt") or "").strip()
    if visual:
        parts.append(visual if visual.endswith((".", "!", "?")) else visual + ".")

    loc = {l.get("id"): l for l in shot_list.get("locations", [])}.get(shot.get("location_id"))
    if loc:
        setting = ", ".join(
            p for p in (
                loc.get("name", ""), loc.get("description", ""),
                loc.get("time_of_day", ""), loc.get("lighting", ""),
            ) if p
        )
        if setting:
            parts.append(f"Setting: {setting}.")

    note = (shot.get("staging_note") or "").strip()
    if note:
        parts.append(note)

    char_by_id = {c.get("id"): c for c in shot_list.get("characters", [])}
    people: List[str] = []
    for cid in shot.get("character_ids", []):
        c = char_by_id.get(cid)
        if not c:
            continue
        name = (c.get("name") or "").strip()
        look = (c.get("appearance_prompt") or "").strip()
        if (describe_looks or cid in (always_describe or ())) and look:
            people.append(f"{name} ({look})" if name else look)
        elif name:
            people.append(name)
    if people:
        parts.append("Featuring " + "; ".join(people) + ".")

    style = (shot_list.get("style_prompt") or "").strip()
    if style:
        parts.append(f"Overall style: {style}.")

    parts.append(staging_line(shot))
    return " ".join(parts)


def staging_line(shot: dict) -> str:
    """Closing instructions that keep a clip looking like a film, not a
    presentation: no audience address, no crowd of extras, no idle talking."""
    people = bool(shot.get("character_ids"))
    bits = ["Photoreal live-action film footage with natural, unposed movement."]
    if shot.get("dialogue_lines"):
        # A screenplay dialogue shot: the staging note above says who is heard
        # and who is seen.  Voices are added later, so lips must not matter.
        if people:
            bits.append(
                "Only the named characters are in frame: no crowd and no rows of "
                "background extras. No one looks at the camera."
            )
        bits.append("No readable lip movement and no one speaking toward the lens.")
    elif people:
        bits.append(
            "Only the named characters are in frame: no crowd and no rows of "
            "background extras."
        )
        bits.append("No one looks at or speaks to the camera.")
        if not shot.get("dialogue"):
            bits.append("Nobody is talking; mouths stay closed.")
    else:
        bits.append("No people in frame.")
    bits.append("No text, no watermark, no subtitles.")
    return " ".join(bits)


def _camera_line(shot: dict) -> str:
    bits = [
        _SIZE_WORDS.get(shot.get("shot_size", ""), ""),
        _ANGLE_WORDS.get(shot.get("angle", ""), ""),
        _MOVE_WORDS.get(shot.get("camera_move", ""), ""),
    ]
    bits = [b for b in bits if b]
    return ", ".join(bits) + "." if bits else ""


def _generate_with_retry(
    video: VideoProvider,
    prompt: str,
    shot: dict,
    anchor: Optional[Path],
    out_path: Path,
    references: Optional[ClipReferences] = None,
    cfg=None,
) -> tuple[Optional[Path], Optional[str]]:
    """Return (clip_path, last_error). ``last_error`` is a short reason string
    when all attempts fail, so the orchestrator can log why."""
    cfg = cfg or settings
    attempts = cfg.max_retries_per_shot + 1
    duration = int(shot["duration_seconds"])
    last_error: Optional[str] = None
    for attempt in range(attempts):
        try:
            video.generate_clip(prompt, anchor, duration, out_path, references=references)
            if out_path.exists() and out_path.stat().st_size > 0 and ff.probe_duration(out_path) > 0.1:
                return out_path, None
            last_error = "provider returned an empty or unreadable clip"
        except ProviderAccountError:
            raise  # no balance / bad key: retrying or continuing cannot help
        except Exception as exc:  # noqa: BLE001 - captured and surfaced, not hidden
            last_error = _short_error(exc)
        if attempt < attempts - 1:
            time.sleep(2 * (attempt + 1))  # short linear backoff
    return None, last_error


def _short_error(exc: Exception) -> str:
    """Compact, human-readable one-liner from an exception (incl. HTTP bodies)."""
    import httpx

    if isinstance(exc, httpx.HTTPStatusError):
        body = ""
        try:
            body = exc.response.text[:300]
        except Exception:
            pass
        return f"HTTP {exc.response.status_code} from provider: {body}"
    msg = str(exc).strip() or exc.__class__.__name__
    return f"{exc.__class__.__name__}: {msg}"[:300]


def _hold_still(shot: dict, anchor: Optional[Path], out_path: Path) -> Optional[Path]:
    """Build a held-still clip preserving the shot's duration so narration
    alignment is unaffected."""
    duration = float(shot["duration_seconds"])
    try:
        if anchor is not None and Path(anchor).exists():
            return ff.still_to_clip(Path(anchor), duration, out_path)
        return ff.color_clip(duration, out_path)
    except Exception:
        try:
            return ff.color_clip(duration, out_path)
        except Exception:
            return None
