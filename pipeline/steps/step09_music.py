"""Step 9 - Music bed.

Generate one background track whose mood matches the logline.  Many music
models cap clip length (Stable Audio ~47s), so we request at most
``settings.music_max_seconds`` and let the assembly step loop the track to fill
the movie.  If the music fails after retries, the film proceeds with no music
(section 9).  Returns a Path or None.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Optional

from config import settings
from pipeline import ffmpeg_utils as ff
from pipeline.providers.base import MusicProvider

# Appended to every music request.  Text-to-audio models take words literally,
# so the request must describe sound and rule out noise explicitly.
_CLEAN = (
    "Clean studio recording, tonal and melodic, gentle dynamics. No vocals, no "
    "speech, no noise, no static, no hiss, no distortion, no harsh drones."
)


def build_music_prompt(shot_list: dict) -> str:
    """The request sent to the music model.

    It must be written in a musician's terms.  The film's VISUAL style is
    deliberately left out: phrases such as "film grain", "deep shadows" or
    "anamorphic lens" mean nothing musically, and a text-to-audio model can
    render "grain" as noise (this produced a harsh, noisy score in a
    December 2026 run).
    """
    brief = str(shot_list.get("music_prompt") or "").strip()
    if not brief:
        logline = str(shot_list.get("logline") or "").strip()
        brief = (
            "Slow, restrained orchestral underscore with soft strings, low piano "
            "and warm synth pads"
            + (f", for a film about this: {logline}" if logline else "")
        )
    return f"Instrumental film score. {brief.rstrip('.')}. {_CLEAN}"


def _prepare_for_looping(track: Path, work_dir: Path) -> Path:
    """Trim silence from both ends and add short fades, so that looping the
    track under a longer film gives a soft breath, not seconds of dead air."""
    try:
        trimmed = work_dir / "music_trimmed.mp3"
        cut = "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.05"
        ff.run_ffmpeg(["-i", str(track), "-af", f"{cut},areverse,{cut},areverse",
                       "-c:a", "libmp3lame", "-q:a", "3", str(trimmed)])
        length = ff.probe_duration(trimmed)
        if length < 5:  # the trim ate the track: keep the original
            return track
        ready = work_dir / "music_ready.mp3"
        ff.run_ffmpeg(["-i", str(trimmed), "-af",
                       f"afade=t=in:d=0.4,afade=t=out:st={length - 0.8:.2f}:d=0.8",
                       "-c:a", "libmp3lame", "-q:a", "3", str(ready)])
        return ready
    except Exception:  # noqa: BLE001 - polishing only; never lose the track
        return track


def generate_music(
    music: MusicProvider,
    shot_list: dict,
    total_duration: float,
    work_dir: Path,
    log: Optional[Callable[[str], None]] = None,
    cfg=None,
) -> Optional[Path]:
    cfg = cfg or settings
    out_path = work_dir / "music.mp3"
    prompt = build_music_prompt(shot_list)
    requested = max(30, int(total_duration) + 4)
    # Cap to the model's max clip length; assembly loops it to cover the film.
    cap = cfg.music_max_seconds
    duration = min(requested, cap) if cap and cap > 0 else requested

    attempts = cfg.max_retries_per_shot + 1
    last_error = None
    for attempt in range(attempts):
        try:
            music.generate_music(prompt, duration, out_path)
            if out_path.exists() and out_path.stat().st_size > 0:
                return _prepare_for_looping(out_path, work_dir)
            last_error = "empty audio returned"
        except Exception as exc:  # noqa: BLE001 - captured and surfaced
            import httpx

            if isinstance(exc, httpx.HTTPStatusError):
                body = ""
                try:
                    body = exc.response.text[:200]
                except Exception:
                    pass
                last_error = f"HTTP {exc.response.status_code}: {body}"
            else:
                last_error = f"{exc.__class__.__name__}: {exc}"[:200]
        if attempt < attempts - 1:
            time.sleep(2 * (attempt + 1))
    if log and last_error:
        log(f"Music failed: {last_error}")
    return None
