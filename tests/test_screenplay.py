"""Tests for screenplay mode: exact parsing, a cut that cannot reword
dialogue, off-lips staging, voice casting, and the end-to-end film.
Mock providers only; no network."""
from __future__ import annotations

import json
import os
import shutil
import sys
from dataclasses import replace
from pathlib import Path

os.environ["RUN_MODE"] = "mock"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import settings  # noqa: E402
from pipeline import ffmpeg_utils as ff  # noqa: E402
from pipeline import orchestrator  # noqa: E402
from pipeline.providers.base import LLMProvider  # noqa: E402
from pipeline.providers.mock import MockLLMProvider, MockTTSProvider  # noqa: E402
from pipeline.screenplay import all_lines, looks_like_screenplay, parse_screenplay  # noqa: E402
from pipeline.state import store  # noqa: E402
from pipeline.steps import step04s_screenplay as s4, step07_clips, step08s_dialogue as s8, step10_assemble  # noqa: E402

SCRIPT_TEXT = (ROOT / "tests" / "sample_screenplay.txt").read_text()
CFG = orchestrator._job_settings({"target_duration_seconds": 60})


def _script():
    return parse_screenplay(SCRIPT_TEXT)


class Scripted(LLMProvider):
    """Mock designer + a hand-written cut, to test normalization precisely."""

    def __init__(self, cut):
        self.cut, self.inner, self.prompts = cut, MockLLMProvider(), {}

    def complete(self, system, prompt, max_tokens=4000):
        if "film editor" in system:
            self.prompts["cut"] = prompt
            return json.dumps(self.cut)
        return self.inner.complete(system, prompt, max_tokens)


# --- parsing ----------------------------------------------------------------
def test_detection_separates_scripts_from_prose():
    assert looks_like_screenplay(SCRIPT_TEXT)
    assert not looks_like_screenplay((ROOT / "tests" / "sample_novel.txt").read_text())
    assert not looks_like_screenplay("INT. ROOM - DAY\nNobody speaks here.\n")


def test_scenes_and_headings():
    sc = _script()["scenes"]
    assert [(s["int_ext"], s["place"], s["time"]) for s in sc] == [
        ("EXT", "HARBOR", "DAWN"), ("INT", "WREN - WHEELHOUSE", "DAWN"),
        ("EXT", "HARBOR MOUTH", "DAWN"), ("INT", "WREN - WHEELHOUSE", "DAY")]


def test_dialogue_is_exact_and_separated_from_action():
    script = _script()
    lines = all_lines(script)
    got = [(l["cue"], l["text"]) for l in lines.values()]
    assert got == [
        ("TOBIAS", "The engine's cold, Captain. She won't turn over."),
        ("MARA", "Then we sail her out."),
        ("TOBIAS", "In this fog? We can't see the breakwater."),   # (CONT'D) stripped
        ("MARA", "I don't need to see it. I need to hear it."),
        ("MARA", "There. Two points to port."),                    # after a parenthetical
        ("TOBIAS", "Where are we going?"),
        ("MARA", "Somewhere your father never dared."),            # "(pause)" + blank line
        ("FINCH", "He dared plenty. He just never came back."),
        ("TOBIAS", "You knew my father?"),
    ]
    # Every spoken word is in the source, in order, unaltered.
    for _, text in got:
        assert text in " ".join(SCRIPT_TEXT.split())
    # Action that directly follows a speech, with no blank line, stays action.
    action = " ".join(e["text"] for s in script["scenes"] for e in s["elements"] if e["type"] == "action")
    for phrase in ("Mara takes the lantern", "A distant bell TOLLS twice", "Tobias looks up from the chart",
                   "Mara's hands tighten on the wheel"):
        assert phrase in action, phrase
    # A cue with no speech (the draft stops mid-page) produces no line.
    assert script["cues"] == {"MARA": 26, "TOBIAS": 24, "FINCH": 8}
    assert script["dialogue_words"] == 58


# --- the cut ----------------------------------------------------------------
GOOD_CUT = {"style_prompt": "fog and brass", "shots": [
    {"scene": 1, "lines": [], "on_screen": [], "shot_size": "wide", "visual_prompt": "Fog over the harbor.", "seconds": 5},
    {"scene": 2, "lines": ["d1", "d2"], "on_screen": ["MARA", "TOBIAS"], "coverage": "listener",
     "shot_size": "close_up", "visual_prompt": "Tobias climbs up with the lantern."},
    {"scene": 2, "lines": ["d4"], "on_screen": ["MARA", "TOBIAS"], "coverage": "over_shoulder",
     "shot_size": "wide", "visual_prompt": "Mara at the wheel."},
    {"scene": 2, "lines": ["d5"], "on_screen": ["MARA"], "coverage": "listener",
     "visual_prompt": "Mara turns the wheel."},
    {"scene": 4, "lines": ["d7", "d8"], "on_screen": ["MARA", "TOBIAS", "FINCH"], "coverage": "listener",
     "visual_prompt": "Tobias looks up from the chart."},
]}


def test_cut_copies_words_from_the_script_never_from_the_model():
    cut = json.loads(json.dumps(GOOD_CUT))
    cut["shots"][2]["text"] = "I can hear the rocks, boy."     # a model trying to reword
    cut["shots"][2]["dialogue"] = "Listen to the sea."
    llm = Scripted(cut)
    bible, shots = s4.build_screenplay_plan(llm, _script(), CFG)
    sh = shots["shots"]

    assert sh[2]["dialogue_lines"] == [{"id": "d4", "cue": "MARA", "character_id": "c1",
                                        "text": "I don't need to see it. I need to hear it."}]
    spoken = [l["text"] for s in sh for l in s["dialogue_lines"]]
    assert "I can hear the rocks, boy." not in json.dumps(shots) and len(spoken) == 6
    assert all(s["narration"] == "" for s in sh)               # no narrator
    assert "Never write dialogue text" in llm.prompts["cut"]
    assert "[d4] MARA: I don't need to see it." in llm.prompts["cut"]
    # Cast is ordered by how much each character says; locations by first use.
    assert [(c["id"], c["cue"]) for c in bible["characters"]] == [("c1", "MARA"), ("c2", "TOBIAS"), ("c3", "FINCH")]
    assert [l["place"] for l in bible["locations"]] == ["HARBOR", "WREN - WHEELHOUSE", "HARBOR MOUTH"]
    assert sh[1]["location_id"] == sh[4]["location_id"] == "loc2"
    assert [s["scene"] for s in sh] == [1, 2, 2, 2, 3]         # runs of script scenes


def test_dialogue_shots_are_staged_away_from_lips():
    _, shots = s4.build_screenplay_plan(Scripted(GOOD_CUT), _script(), CFG)
    sh = shots["shots"]
    # Two speakers in one shot cannot be covered on a single silent listener.
    assert sh[1]["coverage"] == "wide" and sh[1]["shot_size"] in ("wide", "medium")
    assert "seen from across the room" in sh[1]["staging_note"]
    # One speaker, one listener: the camera is on the listener.
    assert sh[2]["coverage"] == "over_shoulder" and sh[2]["shot_size"] == "medium"
    assert sh[2]["staging_note"].startswith("Filmed from behind Mara")
    assert "faces Tobias, who listens without speaking" in sh[2]["staging_note"]
    # A speaker alone in frame would put her lips on screen: go to an insert.
    assert sh[3]["coverage"] == "insert" and sh[3]["character_ids"] == []
    assert "no faces in frame" in sh[3]["staging_note"]
    # Silent shots have no staging note; exteriors have no people.
    assert sh[0]["coverage"] is None and sh[0]["staging_note"] == "" and sh[0]["character_ids"] == []

    prompt = step07_clips.build_clip_prompt(shots, sh[2], describe_looks=False)
    assert "Filmed from behind Mara" in prompt
    assert "No readable lip movement" in prompt and "mouths stay closed" not in prompt
    silent = step07_clips.build_clip_prompt(shots, sh[0], describe_looks=False)
    assert "No people in frame" in silent


def test_invalid_cuts_are_rejected_before_any_spend():
    def bad(mutate):
        cut = json.loads(json.dumps(GOOD_CUT))
        mutate(cut)
        try:
            s4.build_screenplay_plan(Scripted(cut), _script(), CFG)
        except Exception as exc:  # noqa: BLE001
            return str(exc)
        raise AssertionError("cut should have been rejected")

    assert "unknown line id" in bad(lambda c: c["shots"][1].update(lines=["d99"]))
    assert "more than once" in bad(lambda c: c["shots"][2].update(lines=["d1"]))
    assert "script order" in bad(lambda c: c["shots"][1].update(lines=["d6"]))
    assert "does not exist" in bad(lambda c: c["shots"][0].update(scene=9))


def test_shot_caps_on_lines_and_scene_membership():
    cut = {"style_prompt": "x", "shots": [
        {"scene": 2, "lines": ["d1", "d2", "d3", "d4"], "on_screen": ["MARA", "TOBIAS"],
         "coverage": "wide", "visual_prompt": "v"},
        {"scene": 2, "lines": ["d5", "d6"], "on_screen": ["MARA", "TOBIAS"], "coverage": "wide", "visual_prompt": "v"},
    ]}
    _, shots = s4.build_screenplay_plan(Scripted(cut), _script(), CFG)
    assert [l["id"] for l in shots["shots"][0]["dialogue_lines"]] == ["d1", "d2", "d3"]  # max three
    assert [l["id"] for l in shots["shots"][1]["dialogue_lines"]] == ["d5"]              # d6 is scene 4


# --- voices -----------------------------------------------------------------
def _planned():
    return s4.build_screenplay_plan(Scripted(GOOD_CUT), _script(), CFG)[1]


def test_casting_gives_distinct_voices_and_honors_the_voice_map():
    shots = _planned()
    logs = []
    cast = s8.cast_voices(MockTTSProvider(), MockLLMProvider(), shots, CFG, log=logs.append)
    assert set(cast) == {"MARA", "TOBIAS", "FINCH"}
    # The mock designer makes TOBIAS female; gender is respected, voices spread.
    assert cast["TOBIAS"] == "mock-f1"
    assert cast["MARA"] != cast["FINCH"] and {cast["MARA"], cast["FINCH"]} == {"mock-m1", "mock-m2"}
    assert logs and logs[-1].startswith("Voices: ")

    fixed = replace(CFG, voice_map="mara=my-voice-1, FINCH = my-voice-2")
    cast2 = s8.cast_voices(MockTTSProvider(), MockLLMProvider(), shots, fixed)
    assert cast2["MARA"] == "my-voice-1" and cast2["FINCH"] == "my-voice-2"


def test_casting_falls_back_to_the_default_voice_when_voices_cannot_be_listed():
    class NoList(MockTTSProvider):
        def list_voices(self):
            raise RuntimeError("401 missing permission")

    logs = []
    cast = s8.cast_voices(NoList(), MockLLMProvider(), _planned(), CFG, log=logs.append)
    assert set(cast.values()) == {CFG.tts_voice_id}
    assert any("default voice" in m for m in logs)


def test_recorded_exchange_sets_the_shot_length(tmp_path):
    class Spy(MockTTSProvider):
        calls = []

        def synthesize(self, text, out_path, voice_id=None):
            Spy.calls.append((text, voice_id))
            return super().synthesize(text, out_path, voice_id)

    shots = _planned()
    cast = {"MARA": "mock-m1", "TOBIAS": "mock-f1", "FINCH": "mock-m2"}
    tracks = s8.record_dialogue(Spy(), shots, cast, tmp_path, cfg=CFG)

    assert sorted(tracks) == [2, 3, 4, 5]
    assert Spy.calls[0] == ("The engine's cold, Captain. She won't turn over.", "mock-f1")
    assert Spy.calls[1] == ("Then we sail her out.", "mock-m1")
    sh = shots["shots"][1]
    track = ff.probe_duration(tracks[2])
    # two mock lines (3.2 s + 2.0 s) + lead-in + gap + tail
    assert abs(track - (3.2 + 2.0 + s8.LEAD_IN + s8.GAP + s8.TAIL)) < 0.35
    assert sh["duration_seconds"] >= track and sh["duration_seconds"] - track < 1.0
    assert shots["shots"][0]["duration_seconds"] == 5  # silent shot untouched


def test_a_line_that_outlasts_its_clip_is_not_cut_off(tmp_path):
    from pipeline.providers.mock import MockVideoProvider

    clip = MockVideoProvider().generate_clip("x", None, 4, tmp_path / "c.mp4")
    voice = MockTTSProvider().synthesize("word " * 15, tmp_path / "v.mp3")  # 6 s
    out = tmp_path / "seg.mp4"
    dur = step10_assemble._build_segment(clip, voice, {"duration_seconds": 4}, out)
    assert 6.0 <= dur <= 6.5 and abs(ff.probe_duration(out) - dur) < 0.2


# --- end to end -------------------------------------------------------------
def _run(text_file, options):
    session = store.create()
    upload = Path(session.work_dir) / "upload.txt"
    shutil.copy(text_file, upload)
    session.upload_path = str(upload)
    if options:
        session.options = options
    orchestrator.run_job(session.token)
    return store.get(session.token), Path(session.work_dir)


def test_screenplay_film_end_to_end(monkeypatch, tmp_path):
    monkeypatch.setattr(orchestrator, "RUN_HISTORY_DIR", tmp_path / "hist")
    s, work = _run(ROOT / "tests" / "sample_screenplay.txt", None)
    try:
        assert s.status == "ready", f"{s.error}\n" + "\n".join(s.messages)
        log = (work / "log.txt").read_text()
        assert "Source read as a screenplay" in log and "Recording the narration" not in log
        assert "word for word" in log and "Voices: " in log
        shots = json.loads((work / "shot_list.json").read_text())
        assert shots["source"] == "screenplay"
        spoken = [l for sh in shots["shots"] for l in sh["dialogue_lines"]]
        assert spoken and all(l["text"] in " ".join(SCRIPT_TEXT.split()) for l in spoken)
        assert (work / "voices.json").exists() and not (work / "beats.json").exists()
        assert not (work / "narration").exists()
        planned = sum(sh["duration_seconds"] for sh in shots["shots"])
        scenes = len({sh["scene"] for sh in shots["shots"]})
        assert abs(ff.probe_duration(Path(s.movie_path)) - (planned - 0.5 * (scenes - 1))) < 1.5
        # The parsed script (which contains the manuscript) is not kept.
        kept = {p.name for p in (tmp_path / "hist").glob("*/*")}
        assert "voices.json" in kept and "screenplay.json" not in kept
    finally:
        shutil.rmtree(work, ignore_errors=True)


def test_source_mode_can_be_forced():
    assert orchestrator._job_settings({"source_mode": "novel"}).source_mode == "novel"
    assert orchestrator._job_settings({"source_mode": "bogus"}).source_mode == settings.source_mode
