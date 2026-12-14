"""Tests for the locked reference library and multi-reference conditioning.

Media is produced by the mock providers (tiny FFmpeg files); no network.
"""
from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

os.environ["RUN_MODE"] = "mock"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import settings  # noqa: E402
from pipeline import ffmpeg_utils as ff  # noqa: E402
from pipeline.providers import images_aggregator, video_aggregator  # noqa: E402
from pipeline.providers.base import CharacterRef, ClipReferences  # noqa: E402
from pipeline.providers.mock import MockImageProvider, MockLLMProvider, MockVideoProvider  # noqa: E402
from pipeline.steps import (  # noqa: E402
    step04_condense, step04a_bible, step05_shotlist, step06_anchors, step07_clips, step10_assemble,
)

FAST = replace(settings, shot_count=15, shot_length_seconds=3, max_retries_per_shot=0)


def _shot_list(cfg=FAST):
    llm = MockLLMProvider()
    bible = step04a_bible.build_bible(llm, "draft", cfg)
    beats = step04_condense.condense(llm, bible, cfg)
    return step05_shotlist.build_shot_list(llm, beats, bible, cfg)


class SpyImage(MockImageProvider):
    def __init__(self, supports=True):
        self.supports_references = supports
        self.calls = []

    def generate_image(self, prompt, out_path, reference_images=None):
        self.calls.append((Path(out_path).name, prompt, list(reference_images or [])))
        return super().generate_image(prompt, out_path)


class SpyVideo(MockVideoProvider):
    def __init__(self, supports=True, fail_on=()):
        self.supports_references = supports
        self.fail_on = set(fail_on)
        self.calls = []

    def generate_clip(self, prompt, anchor_image, duration_seconds, out_path, references=None):
        self.calls.append(
            {"file": Path(out_path).name, "prompt": prompt, "anchor": anchor_image,
             "duration": duration_seconds, "refs": references}
        )
        if Path(out_path).name in self.fail_on:
            raise RuntimeError("simulated provider failure")
        return super().generate_clip(prompt, anchor_image, duration_seconds, out_path)


# --- reference library ------------------------------------------------------
def test_reference_library_is_built_once_with_sheets_and_plates(tmp_path):
    shot_list = _shot_list()
    img = SpyImage()
    anchors = step06_anchors.build_anchors(img, shot_list, tmp_path, cfg=FAST)

    assert set(anchors["characters"]) == {"c1", "c2"}
    assert set(anchors["sheets"]) == {"c1", "c2"}
    assert set(anchors["locations"]) == {"loc1", "loc2"}
    # style + 2 portraits + 2 sheets + 2 plates, each generated exactly once
    names = [c[0] for c in img.calls]
    assert sorted(names) == sorted(set(names)) and len(names) == 7
    by_name = {c[0]: c for c in img.calls}
    # A sheet is drawn FROM that character's own portrait.
    assert by_name["char_c1_sheet.png"][2] == [anchors["characters"]["c1"]]
    # Portraits carry appearance, wardrobe and props from the bible.
    assert "grey wool cloak" in by_name["char_c1.png"][1] and "brass lantern" in by_name["char_c1.png"][1]
    # Plates are empty of people and tied to the style frame's palette.
    assert "no people" in by_name["loc_loc1.png"][1]
    assert by_name["loc_loc1.png"][2] == [anchors["style"]]
    assert (tmp_path / "anchors" / "refs.json").exists()


def test_no_sheets_when_image_model_cannot_take_references(tmp_path):
    img = SpyImage(supports=False)
    anchors = step06_anchors.build_anchors(img, _shot_list(), tmp_path, cfg=FAST)
    assert anchors["sheets"] == {} and set(anchors["characters"]) == {"c1", "c2"}
    assert all(not refs for _, _, refs in img.calls)


def test_unused_characters_and_locations_cost_nothing(tmp_path):
    shot_list = _shot_list()
    for sh in shot_list["shots"]:
        sh["character_ids"] = [c for c in sh["character_ids"] if c != "c2"]
        sh["location_id"] = "loc1"
    img = SpyImage()
    anchors = step06_anchors.build_anchors(img, shot_list, tmp_path, cfg=FAST)
    assert set(anchors["characters"]) == {"c1"} and set(anchors["locations"]) == {"loc1"}


# --- per-shot reference selection -------------------------------------------
def _fake_anchors(tmp_path):
    def f(name):
        p = tmp_path / name
        p.write_bytes(b"x")
        return p
    return {
        "style": f("style.png"),
        "characters": {"c1": f("c1.png"), "c2": f("c2.png")},
        "sheets": {"c1": f("c1s.png")},
        "locations": {"loc1": f("loc1.png")},
    }


def test_references_for_shot_selects_and_caps(tmp_path):
    shot_list = _shot_list()
    anchors = _fake_anchors(tmp_path)
    shot = {"character_ids": ["c1", "c2"], "location_id": "loc1"}

    refs = step07_clips.references_for_shot(shot, shot_list, anchors, replace(FAST, video_max_references=4))
    assert [c.id for c in refs.characters] == ["c1", "c2"]
    assert refs.characters[0].name == "The Hero"
    assert refs.characters[0].extra == [anchors["sheets"]["c1"]] and refs.characters[1].extra == []
    assert refs.location == anchors["locations"]["loc1"] and refs.style == anchors["style"]
    assert refs.count() == 4

    # Tight cap: characters win over location, location over style.
    tight = step07_clips.references_for_shot(shot, shot_list, anchors, replace(FAST, video_max_references=3))
    assert len(tight.characters) == 2 and tight.location is not None and tight.style is None
    # A start frame takes a slot first.
    start = tmp_path / "last.png"
    chained = step07_clips.references_for_shot(shot, shot_list, anchors, replace(FAST, video_max_references=3), start)
    assert chained.start_frame == start and chained.count() == 3 and chained.location is None


def test_establishing_shot_prefers_location_plate(tmp_path):
    anchors = _fake_anchors(tmp_path)
    est = {"shot_type": "establishing", "character_ids": [], "location_id": "loc1"}
    chr_ = {"shot_type": "character", "character_ids": ["c2"], "location_id": "loc1"}
    assert step06_anchors.anchor_for_shot(est, anchors) == anchors["locations"]["loc1"]
    assert step06_anchors.anchor_for_shot(chr_, anchors) == anchors["characters"]["c2"]


# --- clip generation --------------------------------------------------------
def test_every_shot_gets_the_same_locked_references(tmp_path):
    shot_list = _shot_list()
    anchors = step06_anchors.build_anchors(MockImageProvider(), shot_list, tmp_path, cfg=FAST)
    vid = SpyVideo(supports=True)
    results = step07_clips.generate_clips(vid, shot_list, anchors, tmp_path, cfg=FAST)

    assert len(results) == 15 and not any(r["degraded"] or r["dropped"] for r in results)
    hero_fronts = {
        c.front for call in vid.calls for c in call["refs"].characters if c.id == "c1"
    }
    assert hero_fronts == {anchors["characters"]["c1"]}  # one file, reused everywhere
    for call, shot in zip(vid.calls, shot_list["shots"]):
        assert [c.id for c in call["refs"].characters] == shot["character_ids"]
        assert call["refs"].location == anchors["locations"][shot["location_id"]]
        assert call["refs"].start_frame is None  # chaining is off in multi-ref auto mode
        assert call["duration"] == shot["duration_seconds"]
        # Identity rides on the images, so prose looks are left out.
        assert "grey wool cloak" not in call["prompt"]
    assert vid.calls[0]["prompt"].startswith("Wide shot, eye level, locked-off static camera.")
    assert "Setting: The Harbor" in vid.calls[0]["prompt"]


def test_single_image_model_chains_frames_within_a_scene_only(tmp_path):
    shot_list = _shot_list()
    anchors = step06_anchors.build_anchors(MockImageProvider(), shot_list, tmp_path, cfg=FAST)
    vid = SpyVideo(supports=False, fail_on={"shot_03.mp4"})
    results = step07_clips.generate_clips(vid, shot_list, anchors, tmp_path, cfg=FAST)

    calls = {c["file"]: c for c in vid.calls}
    assert all(c["refs"] is None for c in vid.calls)
    # Shot 1 opens scene 1 from the location plate; shot 2 continues from shot 1.
    assert calls["shot_01.mp4"]["anchor"] == anchors["locations"]["loc1"]
    assert calls["shot_02.mp4"]["anchor"].name == "last_01.png"
    # Shot 3 failed and was held still; shot 4 must NOT chain from a still.
    assert results[2]["degraded"] and calls["shot_04.mp4"]["anchor"].name != "last_03.png"
    # Shot 9 opens scene 2: no chaining across the scene boundary.
    assert calls["shot_09.mp4"]["anchor"] == anchors["locations"]["loc2"]
    assert calls["shot_10.mp4"]["anchor"].name == "last_09.png"
    # Text must carry identity for a single-image model.
    assert "grey wool cloak" in calls["shot_02.mp4"]["prompt"]


# --- adapter request bodies (pure functions, no network) ---------------------
def test_reference_payload_matches_fal_kling_o3_shape(tmp_path):
    a = _fake_anchors(tmp_path)
    refs = ClipReferences(
        characters=[CharacterRef("c1", "Mara", a["characters"]["c1"], [a["sheets"]["c1"]]),
                    CharacterRef("c2", "Idris", a["characters"]["c2"])],
        location=a["locations"]["loc1"], style=a["style"], start_frame=tmp_path / "s.png",
    )
    enc = lambda p: f"enc:{Path(p).name}"  # noqa: E731
    body = video_aggregator.build_reference_payload("She dives.", refs, 22, FAST, enc)

    assert body["elements"] == [
        {"frontal_image_url": "enc:c1.png", "reference_image_urls": ["enc:c1s.png"]},
        {"frontal_image_url": "enc:c2.png"},
    ]
    assert body["image_urls"] == ["enc:loc1.png", "enc:style.png"]
    assert body["start_image_url"] == "enc:s.png"
    assert body["duration"] == "15"  # clamped to the model's maximum, as a string
    assert body["generate_audio"] is False and body["aspect_ratio"] == "16:9"
    p = body["prompt"]
    assert p.startswith("She dives.") and "@Element1 is Mara" in p and "@Element2 is Idris" in p
    assert "shown in @Image1" in p and "of @Image2" in p


def test_reference_mode_selection():
    o3 = replace(settings, video_model="fal-ai/kling-video/o3/standard/reference-to-video")
    i2v = replace(settings, video_model="fal-ai/kling-video/v1/standard/image-to-video")
    assert video_aggregator.uses_references(o3) is True
    assert video_aggregator.uses_references(i2v) is False
    assert video_aggregator.uses_references(replace(i2v, video_reference_mode="elements")) is True
    assert video_aggregator.uses_references(replace(o3, video_reference_mode="single")) is False
    assert video_aggregator.uses_references(replace(o3, aggregator="replicate")) is False


def test_single_payload_keeps_legacy_shape(tmp_path):
    img = tmp_path / "a.png"
    img.write_bytes(b"x")
    body = video_aggregator.build_single_payload("p", img, 8, lambda p: "enc")
    assert body == {"prompt": "p", "image_url": "enc", "duration": "10"}


def test_image_payload_per_model_family():
    nb = images_aggregator.build_payload("fal-ai/nano-banana-pro/edit", "p", ["u1"])
    assert nb == {"prompt": "p", "num_images": 1, "aspect_ratio": "16:9",
                  "output_format": "png", "image_urls": ["u1"]}
    flux = images_aggregator.build_payload("fal-ai/flux/dev", "p", [])
    assert flux == {"prompt": "p", "num_images": 1, "image_size": "landscape_16_9"}


# --- assembly ---------------------------------------------------------------
def test_last_frame_extraction(tmp_path):
    clip = MockVideoProvider().generate_clip("x", None, 2, tmp_path / "c.mp4")
    frame = ff.extract_last_frame(clip, tmp_path / "f.png")
    assert frame.exists() and frame.stat().st_size > 0


def test_assembly_cuts_inside_scenes_and_dissolves_between_them(tmp_path):
    vid = MockVideoProvider()
    results = []
    for i, scene in enumerate([1, 1, 1, 2, 2], start=1):
        clip = vid.generate_clip(f"shot {i}", None, 3, tmp_path / f"s{i}.mp4")
        results.append({"index": i, "shot": {"index": i, "scene": scene, "duration_seconds": 3},
                        "clip": clip, "narration_audio": None})
    groups = step10_assemble._group_by_scene(results, [r["clip"] for r in results])
    assert [len(g) for g in groups] == [3, 2]

    out = step10_assemble.assemble(results, None, tmp_path, tmp_path / "movie.mp4")
    # 15 s of footage, ONE dissolve (between the two scenes) of 0.5 s.
    # Crossfading every shot, as before, would have given 13.0 s.
    assert abs(ff.probe_duration(out) - 14.5) < 0.25


# --- failure handling (replays the December 2026 "Exhausted balance" run) ----
BALANCE = '{"detail":"User is locked. Reason: Exhausted balance. Top up your balance at fal.ai/dashboard/billing."}'


def test_fal_account_refusal_becomes_an_account_error():
    import httpx

    from pipeline.providers import _aggregator_client as agg
    from pipeline.providers.base import ProviderAccountError

    resp = httpx.Response(403, text=BALANCE, request=httpx.Request("POST", "https://queue.fal.run/x"))
    try:
        agg._raise_for_status(resp)
    except ProviderAccountError as exc:
        assert "Exhausted balance" in str(exc) and "403" in str(exc)
    else:
        raise AssertionError("403 must raise ProviderAccountError")
    # A validation error is NOT an account error: it stays a per-shot failure.
    bad = httpx.Response(422, text="{}", request=httpx.Request("POST", "https://queue.fal.run/x"))
    try:
        agg._raise_for_status(bad)
    except ProviderAccountError:
        raise AssertionError("422 must not be treated as an account error")
    except httpx.HTTPStatusError:
        pass


class _Refusing(SpyVideo):
    def __init__(self, exc):
        super().__init__()
        self.exc = exc

    def generate_clip(self, prompt, anchor_image, duration_seconds, out_path, references=None):
        self.calls.append(Path(out_path).name)
        raise self.exc


def test_exhausted_balance_stops_at_the_first_shot(tmp_path):
    from pipeline.providers.base import ProviderAccountError

    shot_list = _shot_list()
    vid = _Refusing(ProviderAccountError("fal.ai refused the request (HTTP 403): Exhausted balance"))
    try:
        step07_clips.generate_clips(vid, shot_list, _fake_anchors(tmp_path), tmp_path, cfg=FAST)
    except ProviderAccountError:
        pass
    else:
        raise AssertionError("must stop")
    assert vid.calls == ["shot_01.mp4"]  # not 15 attempts, and no stills


def test_three_failures_at_the_start_stop_the_run(tmp_path):
    shot_list = _shot_list()
    vid = _Refusing(RuntimeError("422 unknown field elements"))
    try:
        # drop_shot: the placeholder anchors here are not real images to hold.
        cfg = replace(FAST, failed_shot_fallback="drop_shot")
        step07_clips.generate_clips(vid, shot_list, _fake_anchors(tmp_path), tmp_path, cfg=cfg)
    except step07_clips.ClipsFailedError as exc:
        assert "first 3 shots" in str(exc) and "unknown field elements" in str(exc)
    else:
        raise AssertionError("must stop")
    assert len(vid.calls) == 3


def test_a_mostly_failed_film_is_an_error_not_a_slideshow(tmp_path):
    shot_list = _shot_list()
    anchors = step06_anchors.build_anchors(MockImageProvider(), shot_list, tmp_path, cfg=FAST)
    fail = {f"shot_{i:02d}.mp4" for i in range(2, 11)}  # 9 of 15 fail, first succeeds
    try:
        step07_clips.generate_clips(SpyVideo(fail_on=fail), shot_list, anchors, tmp_path, cfg=FAST)
    except step07_clips.ClipsFailedError as exc:
        assert "9 of 15" in str(exc)
    else:
        raise AssertionError("must refuse to deliver")


def test_job_reports_the_account_error_and_keeps_a_record(tmp_path, monkeypatch):
    import shutil as sh

    import config
    from pipeline import orchestrator
    from pipeline.providers import get_providers
    from pipeline.providers.base import ProviderAccountError
    from pipeline.state import store

    bundle = get_providers(settings)
    bundle.video = _Refusing(ProviderAccountError("fal.ai refused the request (HTTP 403): User is locked. Reason: Exhausted balance."))
    monkeypatch.setattr(orchestrator, "get_providers", lambda cfg=None: bundle)
    monkeypatch.setattr(orchestrator, "RUN_HISTORY_DIR", tmp_path / "hist")

    session = store.create()
    upload = Path(session.work_dir) / "upload.txt"
    sh.copy(ROOT / "tests" / "sample_novel.txt", upload)
    session.upload_path = str(upload)
    orchestrator.run_job(session.token)

    s = store.get(session.token)
    assert s.status == "error" and not s.movie_path
    assert "Exhausted balance" in s.error and "stopped at once" in s.error
    kept = list((tmp_path / "hist").glob("*/log.txt"))
    assert len(kept) == 1 and "Exhausted balance" in kept[0].read_text()
    assert (kept[0].parent / "shot_list.json").exists()
    sh.rmtree(session.work_dir, ignore_errors=True)
