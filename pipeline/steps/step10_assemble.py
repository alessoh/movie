"""Step 10 - Assembly and final mux.

Concatenate the shot clips in order, place each narration line under its shot,
lay the music underneath at a lower level ducked beneath speech, normalize
loudness, and export one self-contained H.264/AAC MP4.  Fully automatic;
verifies a nonzero-duration output.

Editing grammar: shots inside a scene (one location) are joined with hard
cuts, the way continuous action is cut; a dissolve is used only where the
scene changes.  Uniform crossfades on every shot are what made earlier output
read as a slideshow.

Implemented as three robust stages:
  1. Per-shot segments: normalize each clip to a common format and mix its
     narration over the clip's audio.
  2. Join each scene's segments with hard cuts, then join the scenes with
     brief audio+video crossfades.
  3. Mix the ducked music bed under the narration and loudness-normalize.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from config import settings
from pipeline import ffmpeg_utils as ff
from pipeline.ffmpeg_utils import X264_PRESET

CROSSFADE = 0.5  # seconds at each shot boundary
NARRATION_GAIN = 1.6
# Longest freeze of a clip's last frame to let a spoken line finish.
MAX_HOLD_SECONDS = 4.0
MUSIC_GAIN = 0.28


def assemble(
    clip_results: List[dict],
    music_path: Optional[Path],
    work_dir: Path,
    out_path: Path,
    music_gain: float = MUSIC_GAIN,
) -> Path:
    seg_dir = work_dir / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)

    active = [r for r in clip_results if r.get("clip") and not r.get("dropped") and Path(r["clip"]).exists()]
    if not active:
        raise RuntimeError("No usable clips were produced; cannot assemble a movie.")

    # --- Stage 1: per-shot segments ---------------------------------------
    segments: List[Path] = []
    durations: List[float] = []
    for r in active:
        clip = Path(r["clip"])
        narration = r.get("narration_audio")
        seg = seg_dir / f"seg_{r['index']:02d}.mp4"
        dur = _build_segment(clip, narration, r["shot"], seg)
        segments.append(seg)
        durations.append(dur)

    # --- Stage 2: hard cuts inside scenes, crossfades between them ---------
    scene_files: List[Path] = []
    scene_durations: List[float] = []
    for n, group in enumerate(_group_by_scene(active, segments), start=1):
        if len(group) == 1:
            scene_file = group[0]
        else:
            scene_file = seg_dir / f"scene_{n:02d}.mp4"
            _concat_hard_cuts(group, scene_file)
        scene_files.append(scene_file)
        scene_durations.append(ff.probe_duration(scene_file))

    concat_path = work_dir / "concat.mp4"
    if len(scene_files) == 1:
        # Nothing to crossfade.
        ff.run_ffmpeg(["-i", str(scene_files[0]), "-c", "copy", str(concat_path)])
    else:
        _concat_with_crossfades(scene_files, scene_durations, concat_path)

    # --- Stage 3: music bed + loudness normalization ----------------------
    _mix_music_and_normalize(concat_path, music_path, out_path, music_gain)

    # --- Verify -----------------------------------------------------------
    if not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError("Final mux produced no output file.")
    if ff.probe_duration(out_path) <= 0.1:
        raise RuntimeError("Final movie has zero duration.")
    return out_path


# --------------------------------------------------------------------------- #
def _build_segment(clip: Path, narration: Optional[Path], shot: dict, out: Path) -> float:
    """Normalize one clip to canonical format and mix narration over its audio.

    Returns the segment duration in seconds.
    """
    planned = float(shot.get("duration_seconds") or 0)
    dur = ff.probe_duration(clip)
    if dur <= 0.1:
        dur = planned or 8.0
    elif planned and dur > planned + 0.25:
        # Some video models choose their own clip length.  Trim to the plan so
        # the film keeps the running time the visitor asked for.
        dur = planned

    # Never cut a spoken line short: if the voice track outlasts the clip,
    # hold the clip's last frame until the line is finished.
    hold = 0.0
    if narration is not None and Path(narration).exists():
        spoken = ff.probe_duration(Path(narration))
        if spoken > dur + 0.05:
            hold = min(MAX_HOLD_SECONDS, spoken - dur + 0.2)
            dur += hold

    # A clip's own generated sound is mixed in only when the operator asks.
    clip_volume = float(settings.clip_audio_volume or 0)
    clip_has_audio = clip_volume > 0 and ff.has_audio(clip)

    inputs: List[str] = ["-i", str(clip)]
    next_idx = 1
    narr_idx = None
    if narration is not None and Path(narration).exists():
        inputs += ["-i", str(narration)]
        narr_idx = next_idx
        next_idx += 1
    # Guaranteed silent bed so there is always an audio stream to map.
    inputs += ["-f", "lavfi", "-i", f"anullsrc=channel_layout=stereo:sample_rate={ff.SAMPLE_RATE}"]
    silence_idx = next_idx

    vfilter = (
        f"[0:v]scale={ff.WIDTH}:{ff.HEIGHT}:force_original_aspect_ratio=decrease,"
        f"pad={ff.WIDTH}:{ff.HEIGHT}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={ff.FPS},format=yuv420p"
        + (f",tpad=stop_mode=clone:stop_duration={hold:.2f}" if hold else "")
        + "[v]"
    )

    # Build the audio mix: silence bed + clip audio (if any) + narration (boosted).
    amix_labels = [f"[{silence_idx}:a]"]
    pre_filters = []
    if clip_has_audio:
        pre_filters.append(f"[0:a]volume={clip_volume}[clipa]")
        # Appended, not first: the silent bed must lead so the mix lasts the
        # whole segment even when the clip's own audio is shorter.
        amix_labels.append("[clipa]")
    if narr_idx is not None:
        pre_filters.append(f"[{narr_idx}:a]volume={NARRATION_GAIN},apad[narr]")
        amix_labels.append("[narr]")

    afilter_parts = list(pre_filters)
    afilter_parts.append(
        f"{''.join(amix_labels)}amix=inputs={len(amix_labels)}:duration=first:"
        f"dropout_transition=0,aresample={ff.SAMPLE_RATE}[a]"
    )

    filter_complex = vfilter + ";" + ";".join(afilter_parts)

    ff.run_ffmpeg(
        [
            *inputs,
            "-filter_complex", filter_complex,
            "-map", "[v]", "-map", "[a]",
            "-t", f"{dur:.2f}",
            "-c:v", "libx264", "-preset", X264_PRESET, "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", str(ff.SAMPLE_RATE), "-ac", "2",
            str(out),
        ]
    )
    return ff.probe_duration(out) or dur


def _group_by_scene(active: List[dict], segments: List[Path]) -> List[List[Path]]:
    """Split the ordered segments into runs that share a scene number.  Shots
    without a scene (older shot lists) each form their own group, which
    reproduces the previous crossfade-everywhere behaviour."""
    groups: List[List[Path]] = []
    prev_scene = object()
    for r, seg in zip(active, segments):
        scene = r["shot"].get("scene")
        if scene is not None and scene == prev_scene:
            groups[-1].append(seg)
        else:
            groups.append([seg])
        prev_scene = scene if scene is not None else object()
    return groups


def _concat_hard_cuts(segments: List[Path], out: Path) -> None:
    """Join segments end to end with plain cuts (re-encoded for a clean join)."""
    inputs: List[str] = []
    labels = ""
    for i, seg in enumerate(segments):
        inputs += ["-i", str(seg)]
        labels += f"[{i}:v][{i}:a]"
    ff.run_ffmpeg(
        [
            *inputs,
            "-filter_complex", f"{labels}concat=n={len(segments)}:v=1:a=1[v][a]",
            "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", X264_PRESET, "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", str(ff.SAMPLE_RATE), "-ac", "2",
            str(out),
        ]
    )


def _concat_with_crossfades(segments: List[Path], durations: List[float], out: Path) -> None:
    """Chain xfade (video) and acrossfade (audio) across all segments."""
    # Clamp crossfade so it never exceeds the shortest clip.
    t = min(CROSSFADE, min(durations) / 2 - 0.05)
    t = max(0.1, t)

    inputs: List[str] = []
    for seg in segments:
        inputs += ["-i", str(seg)]

    vparts: List[str] = []
    aparts: List[str] = []
    v_prev = "[0:v]"
    a_prev = "[0:a]"
    cum = durations[0]
    for i in range(1, len(segments)):
        offset = cum - t
        v_out = f"[v{i}]"
        a_out = f"[a{i}]"
        vparts.append(
            f"{v_prev}[{i}:v]xfade=transition=fade:duration={t:.2f}:offset={offset:.2f}{v_out}"
        )
        aparts.append(f"{a_prev}[{i}:a]acrossfade=d={t:.2f}{a_out}")
        v_prev = v_out
        a_prev = a_out
        cum = cum + durations[i] - t

    filter_complex = ";".join(vparts + aparts)
    ff.run_ffmpeg(
        [
            *inputs,
            "-filter_complex", filter_complex,
            "-map", v_prev, "-map", a_prev,
            "-c:v", "libx264", "-preset", X264_PRESET, "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", str(ff.SAMPLE_RATE), "-ac", "2",
            str(out),
        ]
    )


def _mix_music_and_normalize(
    concat_path: Path,
    music_path: Optional[Path],
    out: Path,
    music_gain: float = MUSIC_GAIN,
) -> None:
    """Lay ducked music under the narration track and loudness-normalize."""
    loudnorm = "loudnorm=I=-16:TP=-1.5:LRA=11"

    # A non-positive gain means the visitor turned the music off entirely:
    # treat it exactly like "no music" so we skip the loop+mix work.
    if music_gain <= 0:
        music_path = None

    if music_path is None or not Path(music_path).exists():
        # No music: just normalize loudness.
        ff.run_ffmpeg(
            [
                "-i", str(concat_path),
                "-filter_complex", f"[0:a]{loudnorm}[a]",
                "-map", "0:v", "-map", "[a]",
                "-c:v", "copy", "-c:a", "aac", "-ar", str(ff.SAMPLE_RATE),
                "-movflags", "+faststart",
                str(out),
            ]
        )
        return

    # Duck the music beneath speech via sidechain compression keyed on narration.
    # -stream_loop -1 loops the (possibly short) music track; -shortest then
    # trims the result to the video length so it covers the whole film.
    filter_complex = (
        f"[0:a]asplit=2[na][key];"
        f"[1:a]volume={music_gain},aresample={ff.SAMPLE_RATE}[mus];"
        f"[mus][key]sidechaincompress=threshold=0.03:ratio=8:attack=20:release=300[musd];"
        f"[na][musd]amix=inputs=2:duration=first:dropout_transition=0,{loudnorm}[a]"
    )
    ff.run_ffmpeg(
        [
            "-i", str(concat_path),
            "-stream_loop", "-1", "-i", str(music_path),
            "-filter_complex", filter_complex,
            "-map", "0:v", "-map", "[a]",
            "-c:v", "copy", "-c:a", "aac", "-ar", str(ff.SAMPLE_RATE),
            "-movflags", "+faststart",
            "-shortest",
            str(out),
        ]
    )
