"""Orchestrator.

Runs steps 3 through 10 (including 4a, the story bible) in order as a single straight-through sequence,
emitting progress to the state store after each meaningful unit of work, and
owning the section-9 graceful-degradation contract.  The job always finishes
with a movie file or ends with a clear terminal error; it never waits for a
human.

Structured so a real queue (Celery/RQ) could later replace ``run_job``'s
threading without rewriting any step.
"""
from __future__ import annotations

import shutil
import time
import traceback
from dataclasses import replace
from pathlib import Path

from config import RUN_HISTORY_DIR, settings
from pipeline import screenplay as screenplay_format
from pipeline.providers import get_providers
from pipeline.providers.base import ProviderAccountError
from pipeline.steps.step07_clips import ClipsFailedError
from pipeline.state import store
from pipeline.steps import (
    step03_extract,
    step04_condense,
    step04a_bible,
    step04s_screenplay,
    step05_shotlist,
    step06_anchors,
    step07_clips,
    step08_narration,
    step08s_dialogue,
    step09_music,
    step10_assemble,
)


def run_job(token: str) -> None:
    """Entry point for the background task.  Catches everything so a failure
    becomes a clean terminal error rather than a hung job."""
    session = store.get(token)
    if not session:
        return
    work_dir = Path(session.work_dir)
    cfg = _job_settings(session.options or {})
    try:
        _run(token, session.upload_path, work_dir, cfg)
    except _TerminalError as exc:
        store.fail(token, str(exc))
    except ProviderAccountError as exc:
        store.fail(
            token,
            f"{exc} The run was stopped at once, so nothing further was "
            f"generated or charged. Fix the account and run again.",
        )
    except (ClipsFailedError, step08s_dialogue.DialogueFailedError) as exc:
        store.fail(token, str(exc))
    except Exception as exc:  # noqa: BLE001 - last-resort safety net
        store.fail(token, f"Unexpected failure: {exc}")
        # Keep a trace in the message log for the operator.
        store.add_message(token, traceback.format_exc().splitlines()[-1])
    finally:
        _keep_run_record(work_dir, cfg)


def _keep_run_record(work_dir: Path, cfg) -> None:
    """Copy the run's log and planning files (never the manuscript or media)
    to ``run_history/`` so they outlive the session's one-hour cleanup and a
    failed run can still be diagnosed the next day."""
    if not cfg.keep_run_records:
        return
    try:
        dest = RUN_HISTORY_DIR / time.strftime("%Y%m%d-%H%M%S")
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("log.txt", "bible.json", "beats.json", "shot_list.json", "voices.json"):
            src = work_dir / name
            if src.exists():
                shutil.copy2(src, dest / name)
    except OSError:
        pass  # a record is a convenience, never a reason to fail a job


class _TerminalError(Exception):
    """Raised when the job cannot continue and must stop with a clear error."""


def _job_settings(options: dict):
    """Return an effective ``Settings`` for this job: the global settings with
    sanitized, bounded per-job overrides applied.  Unknown/blank options are
    ignored so a job always has safe values."""
    overrides: dict = {}

    def _str(key, max_len=200):
        val = options.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()[:max_len]
        return None

    def _int(key, lo, hi):
        val = options.get(key)
        try:
            return max(lo, min(hi, int(val)))
        except (TypeError, ValueError):
            return None

    def _float(key, lo, hi):
        val = options.get(key)
        try:
            return max(lo, min(hi, float(val)))
        except (TypeError, ValueError):
            return None

    target_duration = _int("target_duration_seconds", 30, 300)
    shot_count = _int("shot_count", 6, 20)
    shot_length = _int("shot_length_seconds", 4, 10)

    # Movie length is the high-level dial: when the visitor sets it but leaves
    # the explicit shot count blank, derive a shot count that fills that length
    # at the chosen (or default) seconds-per-shot. An explicit shot count wins.
    if target_duration is not None and shot_count is None:
        per_shot = shot_length or settings.shot_length_seconds
        shot_count = max(6, min(20, round(target_duration / max(1, per_shot))))
        # A short film cannot hold more shots than fit at the minimum length.
        shot_count = max(1, min(shot_count, target_duration // max(1, settings.video_min_seconds)))
    if target_duration is not None:
        # The chosen length is a promise: the planner fits every shot's
        # duration so the film totals exactly this, whatever the shot count.
        overrides["film_seconds"] = target_duration

    source_mode = (_str("source_mode", 20) or "").lower()
    if source_mode in ("auto", "novel", "screenplay"):
        overrides["source_mode"] = source_mode

    ending_mode = (_str("ending_mode", 20) or "").lower()
    if ending_mode in ("teaser", "auto"):
        overrides["ending_mode"] = ending_mode

    for key, val in (
        ("video_model", _str("video_model")),
        ("music_model", _str("music_model")),
        ("tts_voice_id", _str("tts_voice_id", 120)),
        ("style_guidance", _str("style_guidance", 300)),
        ("target_duration_seconds", target_duration),
        ("shot_count", shot_count),
        ("shot_length_seconds", shot_length),
        ("music_volume", _float("music_volume", 0.0, 1.0)),
    ):
        if val is not None:
            overrides[key] = val

    return replace(settings, **overrides) if overrides else settings


def _run(token: str, upload_path: str, work_dir: Path, cfg) -> None:
    providers = get_providers(cfg)
    _log_chosen_settings(token, cfg)

    # --- Voice check: before anything is paid for --------------------------
    # One two-word recording proves the speech service, its key and the
    # default voice all work.  A film whose voices fail is worthless, and
    # finding that out after filming wastes the whole budget.
    try:
        check = work_dir / "voice_check.mp3"
        providers.tts.synthesize("Voice check.", check)
        if not check.exists() or check.stat().st_size == 0:
            raise RuntimeError("the speech service returned no audio")
    except Exception as exc:
        raise _TerminalError(
            f"The speech service could not record a test line, so nothing was "
            f"generated or charged. {exc}"
        )

    # --- Step 3: text extraction -----------------------------------------
    store.set_phase(token, "reading", "Reading your file", progress=5)
    try:
        story_text = step03_extract.extract_text(upload_path)
    except Exception as exc:
        raise _TerminalError(f"Could not read the uploaded file: {exc}")

    # --- Novel or screenplay? ---------------------------------------------
    mode = cfg.source_mode
    if mode not in ("novel", "screenplay"):
        mode = "screenplay" if screenplay_format.looks_like_screenplay(story_text) else "novel"
    is_screenplay = mode == "screenplay"
    store.add_message(
        token,
        "Source read as a screenplay: scenes are filmed in order and characters "
        "speak their own lines." if is_screenplay else
        "Source read as a novel: the story is condensed and told by a narrator.",
    )

    if is_screenplay:
        shot_list = _plan_screenplay(token, story_text, work_dir, providers, cfg)
    else:
        shot_list = _plan_novel(token, story_text, work_dir, providers, cfg)

    # --- Step 8s: character voices (screenplay films, before any image or video) -----
    # Each exchange is recorded first because its length sets its shot's length.
    dialogue_tracks: dict = {}
    if is_screenplay:
        store.set_phase(token, "narrating", "Casting and recording the voices", progress=26)
        cast = step08s_dialogue.cast_voices(
            providers.tts, providers.llm, shot_list, cfg,
            log=lambda m: store.add_message(token, m),
        )
        _save_json(work_dir / "voices.json", cast)
        dialogue_tracks = step08s_dialogue.record_dialogue(
            providers.tts, shot_list, cast, work_dir,
            progress=lambda cur, total, msg: store.add_message(
                token, msg, progress=26 + int((cur / max(1, total)) * 4)),
            cfg=cfg,
        )
        _save_json(work_dir / "shot_list.json", shot_list)  # durations now final
        planned = sum(sh["duration_seconds"] for sh in shot_list["shots"])
        store.add_message(token, f"Voices recorded; the film will run about {planned} seconds.")

    # --- Step 6: reference library ---------------------------------------
    store.set_phase(token, "designing", "Designing your characters", progress=30)
    anchors = step06_anchors.build_anchors(
        providers.image, shot_list, work_dir,
        progress=lambda m: store.add_message(token, m),
        cfg=cfg,
    )

    # --- Step 7: clips (the real-video core) -----------------------------
    store.set_phase(token, "filming", "Filming the shots", progress=40)
    if getattr(providers.video, "supports_references", False):
        store.add_message(token, "Conditioning every shot on the locked reference library.")
    else:
        store.add_message(
            token,
            "Video model takes one image per shot; chaining frames within scenes instead.",
        )

    def clip_progress(cur: int, total: int, msg: str) -> None:
        # Spread the filming phase across the 40..78 progress band.
        pct = 40 + int((cur / max(1, total)) * 38)
        store.add_message(token, msg, progress=pct)

    clip_results = step07_clips.generate_clips(
        providers.video, shot_list, anchors, work_dir, progress=clip_progress, cfg=cfg
    )
    degraded = sum(1 for r in clip_results if r.get("degraded"))
    dropped = sum(1 for r in clip_results if r.get("dropped"))
    if degraded:
        store.add_message(token, f"{degraded} shot(s) degraded to a held still.")
    if dropped:
        store.add_message(token, f"{dropped} shot(s) dropped after repeated failure.")

    # --- Step 8: narration -----------------------------------------------
    if not is_screenplay:
        store.set_phase(token, "narrating", "Recording the narration", progress=78)

    def narr_progress(cur: int, total: int, msg: str) -> None:
        pct = 78 + int((cur / max(1, total)) * 8)
        store.add_message(token, msg, progress=pct)

    if is_screenplay:
        # The recorded exchanges take the place of narration in the mix.
        for r in clip_results:
            r["narration_audio"] = dialogue_tracks.get(r["index"])
    else:
        step08_narration.generate_narration(
            providers.tts, clip_results, work_dir, progress=narr_progress, cfg=cfg
        )

    # --- Step 9: music ---------------------------------------------------
    store.set_phase(token, "scoring", "Scoring the music", progress=86)
    total_duration = sum(
        float(r["shot"]["duration_seconds"])
        for r in clip_results
        if not r.get("dropped")
    )
    music_path = step09_music.generate_music(
        providers.music, shot_list, total_duration, work_dir,
        log=lambda m: store.add_message(token, m),
        cfg=cfg,
    )
    if music_path is None:
        store.add_message(token, "Music generation failed; the film will play without a score.")

    # --- Step 10: assembly -----------------------------------------------
    store.set_phase(token, "final_cut", "Final cut", progress=92)
    out_path = work_dir / "movie.mp4"
    try:
        step10_assemble.assemble(
            clip_results, music_path, work_dir, out_path, music_gain=cfg.music_volume
        )
    except Exception as exc:
        raise _TerminalError(f"Final assembly failed: {exc}")

    store.finish(token, str(out_path))


def _plan_novel(token: str, story_text: str, work_dir: Path, providers, cfg) -> dict:
    """Steps 4a, 4 and 5: story bible, beat sheet, narrated shot list."""
    # --- Step 4a: story bible (the film's memory) -------------------------
    store.set_phase(token, "studying", "Studying your characters and places", progress=9)
    try:
        bible = step04a_bible.build_bible(
            providers.llm, story_text, cfg, log=lambda m: store.add_message(token, m)
        )
    except Exception as exc:
        # Language-model structure failed: stop before any paid media work.
        raise _TerminalError(f"Could not build the story bible: {exc}")
    _save_json(work_dir / "bible.json", bible)
    status = bible["draft_status"]
    store.add_message(
        token,
        f"Story bible: {len(bible['characters'])} character(s), "
        f"{len(bible['locations'])} location(s), {len(bible['events'])} event(s); "
        f"draft is {'finished' if status['is_complete'] else 'unfinished'}.",
    )

    # --- Step 4: beat sheet ----------------------------------------------
    store.set_phase(token, "shaping", "Shaping the story", progress=15)
    try:
        beats = step04_condense.condense(providers.llm, bible, cfg)
    except Exception as exc:
        raise _TerminalError(f"Could not condense the story: {exc}")
    _save_json(work_dir / "beats.json", beats)
    if beats["ending"] == "teaser":
        store.add_message(
            token,
            "Ending: teaser. The film stops on the open question and adds "
            "nothing beyond the written pages.",
        )

    # --- Step 5: shot list -----------------------------------------------
    store.set_phase(token, "planning", "Planning the shots", progress=22)
    try:
        shot_list = step05_shotlist.build_shot_list(providers.llm, beats, bible, cfg)
    except Exception as exc:
        # Malformed plan after one repair attempt -> terminal, money unspent.
        raise _TerminalError(f"Could not build a valid shot list: {exc}")
    _save_json(work_dir / "shot_list.json", shot_list)
    scenes = len({sh["scene"] for sh in shot_list["shots"]})
    store.add_message(
        token,
        f"Planned {len(shot_list['shots'])} shots in {scenes} scene(s): "
        f"\"{shot_list.get('title','')}\"",
    )
    return shot_list


def _plan_screenplay(token: str, story_text: str, work_dir: Path, providers, cfg) -> dict:
    """Step 4s: parse the script exactly, design the cast and sets, and cut a
    shot list that keeps selected exchanges word for word."""
    store.set_phase(token, "studying", "Reading the screenplay", progress=9)
    script = screenplay_format.parse_screenplay(story_text)
    _save_json(work_dir / "screenplay.json", script)
    lines = len(screenplay_format.all_lines(script))
    if not lines:
        raise _TerminalError(
            "No dialogue could be found in this file. If it is prose, choose "
            "Novel as the source type."
        )
    store.add_message(
        token,
        f"Screenplay: {len(script['scenes'])} scenes, {lines} lines of dialogue "
        f"({script['dialogue_words']} words), {len(script['cues'])} speaking characters.",
    )
    full = round(script["dialogue_words"] / step04s_screenplay.WORDS_PER_SECOND)
    if full > cfg.planned_seconds:
        store.add_message(
            token,
            f"Speaking every line would take about {full} seconds; this "
            f"{cfg.planned_seconds}-second film keeps selected exchanges.",
        )

    store.set_phase(token, "planning", "Cutting the film", progress=15)
    try:
        bible, shot_list = step04s_screenplay.build_screenplay_plan(
            providers.llm, script, cfg, log=lambda m: store.add_message(token, m)
        )
    except Exception as exc:
        # Stop before any paid media work.
        raise _TerminalError(f"Could not plan the film from the screenplay: {exc}")
    _save_json(work_dir / "bible.json", bible)
    _save_json(work_dir / "shot_list.json", shot_list)
    scenes = len({sh["scene"] for sh in shot_list["shots"]})
    store.add_message(
        token,
        f"Planned {len(shot_list['shots'])} shots in {scenes} scene(s): "
        f"\"{shot_list.get('title','')}\"",
    )
    return shot_list


def _log_chosen_settings(token: str, cfg) -> None:
    """Record the effective per-job settings to the message log / log.txt."""
    bits = [
        f"shots={cfg.shot_count}, planned length={cfg.planned_seconds}s",
        "video=" + (
            f"google:{cfg.google_video_model}" if cfg.video_provider == "google"
            else cfg.video_model
        ),
        f"ending={cfg.ending_mode}",
        f"music={cfg.music_model}@{int(cfg.music_volume * 100)}%",
    ]
    if cfg.style_direction:
        bits.append(f"style=\"{cfg.style_direction}\"")
    store.add_message(token, "Settings: " + ", ".join(bits))


def _save_json(path: Path, data: dict) -> None:
    import json

    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
