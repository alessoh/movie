"""Tests for the December 2026 quality fixes: exact running time, cinematic
default look, close framing, staging rules, and the Google video adapter.
No network."""
from __future__ import annotations

import base64
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

os.environ["RUN_MODE"] = "mock"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402

from config import settings  # noqa: E402
from pipeline import ffmpeg_utils as ff  # noqa: E402
from pipeline import orchestrator  # noqa: E402
from pipeline.providers import video_google  # noqa: E402
from pipeline.providers.base import CharacterRef, ClipReferences, ProviderAccountError  # noqa: E402
from pipeline.providers.mock import MockLLMProvider, MockVideoProvider  # noqa: E402
from pipeline.steps import (  # noqa: E402
    step04_condense, step04a_bible, step05_shotlist, step07_clips, step10_assemble,
)


def _plan(cfg):
    llm = MockLLMProvider()
    bible = step04a_bible.build_bible(llm, "draft", cfg)
    beats = step04_condense.condense(llm, bible, cfg)
    return bible, beats, step05_shotlist.build_shot_list(llm, beats, bible, cfg)


# --- running time -----------------------------------------------------------
def test_thirty_seconds_means_thirty_seconds():
    """The 13 December run asked for 30 s and got 47 s (6 shots x 8 s)."""
    cfg = orchestrator._job_settings({"target_duration_seconds": 30})
    assert cfg.planned_seconds == 30 and cfg.shot_count == 6
    _, beats, shots = _plan(cfg)
    assert len(shots["shots"]) == 6
    assert sum(b["seconds"] for b in beats["beats"]) == 30
    assert sum(s["duration_seconds"] for s in shots["shots"]) == 30


def test_length_dial_across_its_range():
    for target, count in ((30, 6), (45, 6), (60, 8), (120, 15), (300, 20)):
        cfg = orchestrator._job_settings({"target_duration_seconds": target})
        assert (cfg.planned_seconds, cfg.shot_count) == (target, count)
        items = [{"s": 1} for _ in range(count)]
        step04_condense.fit_durations(items, cfg.planned_seconds, cfg, key="s")
        assert sum(i["s"] for i in items) == target
    # No length chosen: the classic shots x seconds plan.
    assert settings.planned_seconds == settings.shot_count * settings.shot_length_seconds


def test_overlong_clip_is_trimmed_to_its_planned_length(tmp_path):
    clip = MockVideoProvider().generate_clip("x", None, 8, tmp_path / "c.mp4")
    out = tmp_path / "seg.mp4"
    dur = step10_assemble._build_segment(clip, None, {"duration_seconds": 5}, out)
    assert dur == 5 and abs(ff.probe_duration(out) - 5) < 0.2
    # A clip shorter than planned is used as it is.
    short = MockVideoProvider().generate_clip("x", None, 4, tmp_path / "s.mp4")
    dur2 = step10_assemble._build_segment(short, None, {"duration_seconds": 9}, tmp_path / "seg2.mp4")
    assert abs(dur2 - 4) < 0.2


# --- look -------------------------------------------------------------------
def test_house_style_applies_only_without_visitor_guidance():
    assert "low-key" in settings.style_direction
    _, _, shots = _plan(settings)
    assert "shallow depth of field" in shots["style_prompt"]

    noir = replace(settings, style_guidance="bright watercolor storybook")
    assert noir.style_direction == "bright watercolor storybook"
    _, _, shots2 = _plan(noir)
    assert "watercolor" in shots2["style_prompt"] and "low-key" not in shots2["style_prompt"]

    assert replace(settings, house_style="").style_direction == ""


def test_shot_list_prompt_carries_the_staging_rules():
    bible, beats, _ = _plan(settings)
    prompt = step05_shotlist._prompt(beats, bible, settings)
    for rule in (
        "At least half the shots must be",
        "No crowds",
        "Nobody looks at or speaks to the camera",
        "empty character_ids",
        "CGI or 3D-rendered",
    ):
        assert rule in prompt, rule


# --- framing ----------------------------------------------------------------
def test_framing_is_tightened_whatever_the_model_returns():
    bible, beats, _ = _plan(settings)
    reply = MockLLMProvider._shot_list()
    for sh in reply["shots"]:  # a model that shoots everything wide
        sh["shot_size"] = "wide"
        sh["shot_type"] = "action" if sh["character_ids"] else "establishing"
    reply["shots"][3]["shot_type"] = "character"
    reply["shots"][5].update(shot_type="establishing", character_ids=["c1"])
    shots = step05_shotlist._normalize(reply, beats, bible, settings)["shots"]

    wides = [s for s in shots if s["shot_size"] in ("wide", "extreme_wide")]
    assert len(wides) * 2 <= len(shots)
    assert shots[3]["shot_size"] == "medium"            # a character shot is never wide
    assert shots[5]["shot_type"] == "action"            # mid-scene "establishing" is demoted
    assert shots[0]["shot_size"] == "wide" and shots[8]["shot_size"] == "wide"  # scene openers kept


def test_clip_prompt_staging_lines():
    people = {"character_ids": ["c1"], "dialogue": None}
    line = step07_clips.staging_line(people)
    assert "No one looks at or speaks to the camera" in line
    assert "no crowd" in line and "mouths stay closed" in line
    speaking = step07_clips.staging_line({"character_ids": ["c1"], "dialogue": {"line": "x"}})
    assert "mouths stay closed" not in speaking
    empty = step07_clips.staging_line({"character_ids": []})
    assert "No people in frame" in empty and "camera" not in empty
    assert step07_clips.build_clip_prompt({"shots": []}, people).endswith(line)


# --- Google video adapter ---------------------------------------------------
def _refs(tmp_path, sheets=True):
    def f(name):
        p = tmp_path / name
        p.write_bytes(b"img-" + name.encode())
        return p
    return ClipReferences(
        characters=[
            CharacterRef("c1", "Henry Gallant", f("c1.png"), [f("c1s.png")] if sheets else []),
            CharacterRef("c2", "Captain Cooper", f("c2.png"), [f("c2s.png")] if sheets else []),
        ],
        location=f("bridge.png"), style=f("style.png"),
    )


def test_google_body_follows_the_documented_interaction_shape(tmp_path):
    cfg = replace(settings, google_video_model="gemini-omni-1.1-flash")
    enc = lambda p: {"type": "image", "data": Path(p).name, "mime_type": "image/png"}  # noqa: E731
    body = video_google.build_interaction_body("He turns.", None, _refs(tmp_path), 6, cfg, enc)

    assert body["model"] == "gemini-omni-1.1-flash"
    assert body["response_format"] == {
        "type": "video", "aspect_ratio": "16:9", "resolution": "720p", "delivery": "uri"}
    assert body["generation_config"] == {"video_config": {"task": "reference_to_video"}}
    *images, text = body["input"]
    assert [i["data"] for i in images] == [
        "c1.png", "c1s.png", "c2.png", "c2s.png", "bridge.png", "style.png"]
    assert len(images) <= video_google.MAX_IMAGES and text["type"] == "text"
    t = text["text"]
    assert t.startswith("He turns.")
    assert "<IMAGE_REF_0> is Henry Gallant" in t and "<IMAGE_REF_1> shows the same person" in t
    assert "<IMAGE_REF_2> is Captain Cooper" in t
    assert "place shown in <IMAGE_REF_4>" in t and "texture of <IMAGE_REF_5>" in t
    assert "about 6 seconds" in t and "no speech and no music" in t


def test_google_body_drops_sheets_before_core_references(tmp_path):
    refs = _refs(tmp_path)
    for n in range(3, 6):  # five characters: portraits alone nearly fill the cap
        p = tmp_path / f"c{n}.png"
        p.write_bytes(b"x")
        refs.characters.append(CharacterRef(f"c{n}", f"P{n}", p, []))
    enc = lambda p: {"type": "image", "data": Path(p).name, "mime_type": "image/png"}  # noqa: E731
    body = video_google.build_interaction_body("x", None, refs, 5, settings, enc)
    names = [i["data"] for i in body["input"][:-1]]
    assert "bridge.png" in names and "style.png" in names
    assert all(f"c{n}.png" in names for n in range(1, 6))
    assert not any(n.endswith("s.png") for n in names if n != "style.png")


def test_google_body_without_references(tmp_path):
    enc = lambda p: {"type": "image", "data": "A", "mime_type": "image/png"}  # noqa: E731
    img = tmp_path / "a.png"
    img.write_bytes(b"x")
    one = video_google.build_interaction_body("x", img, None, 5, settings, enc)
    assert one["generation_config"]["video_config"]["task"] == "image_to_video"
    assert len(one["input"]) == 2 and "<IMAGE_REF_0>" in one["input"][1]["text"]
    none = video_google.build_interaction_body("x", None, None, 5, settings, enc)
    assert none["generation_config"]["video_config"]["task"] == "text_to_video"
    assert len(none["input"]) == 1


def test_find_video_in_documented_and_wrapped_shapes():
    uri = {"status": "completed", "steps": [{"type": "model_output", "content": [
        {"type": "text", "text": "ok"},
        {"type": "video", "mime_type": "video/mp4", "uri": "https://x/v1beta/files/abc"}]}]}
    assert video_google.find_video(uri)["uri"].endswith("/files/abc")
    inline = {"output_video": {"mime_type": "video/mp4", "data": "QUJD"}}
    assert video_google.find_video(inline)["data"] == "QUJD"
    assert video_google.find_video({"status": "failed", "steps": []}) is None


_REAL_CLIENT = httpx.Client


def _fake_google(monkeypatch, handler):
    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return _REAL_CLIENT(*args, **kwargs)

    monkeypatch.setattr(video_google.httpx, "Client", factory)
    monkeypatch.setattr(video_google, "_FILE_POLL_INTERVAL", 0.0)


def test_google_generate_polls_the_file_and_downloads(tmp_path, monkeypatch):
    seen = {"states": iter(["PROCESSING", "ACTIVE"])}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-goog-api-key"] == "KEY-1234"
        path = request.url.path
        if request.method == "POST" and path.endswith("/interactions"):
            seen["body"] = json.loads(request.content)
            return httpx.Response(200, json={"status": "completed", "steps": [{"content": [
                {"type": "video", "mime_type": "video/mp4",
                 "uri": "https://generativelanguage.googleapis.com/v1beta/files/vid123"}]}]})
        if path.endswith("/files/vid123"):
            return httpx.Response(200, json={"state": next(seen["states"])})
        if path.endswith("/files/vid123:download"):
            assert request.url.params["alt"] == "media"
            return httpx.Response(200, content=b"MP4BYTES")
        return httpx.Response(404)

    _fake_google(monkeypatch, handler)
    cfg = replace(settings, google_api_key="KEY-1234")
    out = video_google.GoogleVideoProvider(cfg).generate_clip(
        "He turns.", None, 6, tmp_path / "shot.mp4", references=_refs(tmp_path))
    assert out.read_bytes() == b"MP4BYTES"
    assert seen["body"]["input"][0]["data"] == base64.b64encode(b"img-c1.png").decode()


def test_google_inline_video_and_error_mapping(tmp_path, monkeypatch):
    def inline(request):
        return httpx.Response(200, json={"steps": [{"content": [
            {"type": "video", "mime_type": "video/mp4", "data": base64.b64encode(b"INLINE").decode()}]}]})

    _fake_google(monkeypatch, inline)
    prov = video_google.GoogleVideoProvider(replace(settings, google_api_key="K"))
    assert prov.generate_clip("x", None, 5, tmp_path / "a.mp4").read_bytes() == b"INLINE"

    def denied(request):
        return httpx.Response(403, json={"error": {"status": "PERMISSION_DENIED", "message": "Billing is not enabled."}})

    _fake_google(monkeypatch, denied)
    try:
        prov.generate_clip("x", None, 5, tmp_path / "b.mp4")
    except ProviderAccountError as exc:
        assert "Billing is not enabled" in str(exc)
    else:
        raise AssertionError("403 must stop the job")

    def blocked(request):
        return httpx.Response(400, json={"error": {"status": "INVALID_ARGUMENT", "message": "Prompt blocked by safety filters."}})

    _fake_google(monkeypatch, blocked)
    try:
        prov.generate_clip("x", None, 5, tmp_path / "c.mp4")
    except ProviderAccountError:
        raise AssertionError("a blocked prompt is one failed shot, not an account error")
    except RuntimeError as exc:
        assert "safety filters" in str(exc)


def test_video_provider_selection():
    from pipeline.providers import get_providers
    from pipeline.providers.video_aggregator import AggregatorVideoProvider

    real = replace(settings, run_mode="real", anthropic_api_key="a", aggregator_api_key="f",
                   elevenlabs_api_key="e", google_api_key="g")
    assert isinstance(get_providers(real).video, AggregatorVideoProvider)
    g = get_providers(replace(real, video_provider="google")).video
    assert isinstance(g, video_google.GoogleVideoProvider) and g.supports_references
    assert "GOOGLE_API_KEY" in replace(real, video_provider="google", google_api_key="").required_keys_present()
    try:
        get_providers(replace(real, video_provider="veo"))
    except RuntimeError as exc:
        assert "Unknown VIDEO_PROVIDER" in str(exc)
    else:
        raise AssertionError("unknown provider must raise")


# --- music ------------------------------------------------------------------
def test_music_prompt_never_carries_the_visual_style():
    """A run on 15 December sent "film grain ... anamorphic lens" to the music
    model and got a harsh, noisy score."""
    from pipeline.steps.step09_music import build_music_prompt

    shots = {"logline": "A young officer reaches a new world.",
             "style_prompt": "low-key lighting, anamorphic lens, subtle film grain"}
    p = build_music_prompt(shots)
    for visual in ("grain", "lens", "lighting", "anamorphic"):
        assert visual not in p, visual
    assert "A young officer reaches a new world" in p
    assert "no noise" in p and "no distortion" in p and "No vocals" in p

    brief = build_music_prompt({**shots, "music_prompt": "Solo cello over slow low brass, uneasy."})
    assert "Solo cello over slow low brass, uneasy" in brief and "soft strings" not in brief
    assert "grain" not in brief and "no noise" in brief

    _, _, planned = _plan(settings)
    assert "music_prompt" in planned


def test_music_is_trimmed_and_faded_for_looping(tmp_path):
    from pipeline.steps import step09_music

    raw = tmp_path / "raw.mp3"
    # 2 s silence + 8 s tone + 3 s silence, like a generated track with dead air
    ff.run_ffmpeg(["-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo", "-f", "lavfi", "-i",
                   "sine=frequency=330:duration=8", "-filter_complex",
                   "[0:a]atrim=0:2[a];[1:a]aformat=channel_layouts=stereo[b];"
                   "[0:a]atrim=0:3[c];[a][b][c]concat=n=3:v=0:a=1[o]",
                   "-map", "[o]", "-c:a", "libmp3lame", str(raw)])
    assert ff.probe_duration(raw) > 12.5
    ready = step09_music._prepare_for_looping(raw, tmp_path)
    assert ready != raw and abs(ff.probe_duration(ready) - 8) < 0.5
