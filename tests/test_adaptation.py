"""Unit tests for the draft-aware adaptation steps (no media, no network)."""
from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

os.environ["RUN_MODE"] = "mock"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import settings  # noqa: E402
from pipeline.providers.base import LLMProvider  # noqa: E402
from pipeline.providers.mock import MockLLMProvider  # noqa: E402
from pipeline.steps import step04_condense, step04a_bible, step05_shotlist  # noqa: E402
from pipeline.steps.step03_extract import _clean, split_chunks  # noqa: E402


class RecordingLLM(LLMProvider):
    """Wraps the mock LLM and records every (system, prompt) it was sent."""

    def __init__(self):
        self.inner = MockLLMProvider()
        self.calls = []

    def complete(self, system, prompt, max_tokens=4000):
        self.calls.append((system, prompt))
        return self.inner.complete(system, prompt, max_tokens)


def _plan(cfg=settings):
    llm = RecordingLLM()
    bible = step04a_bible.build_bible(llm, "A short draft.", cfg)
    beats = step04_condense.condense(llm, bible, cfg)
    shots = step05_shotlist.build_shot_list(llm, beats, bible, cfg)
    return llm, bible, beats, shots


# --- chunking ---------------------------------------------------------------
def test_split_chunks_keeps_every_paragraph_and_respects_limit():
    chapters = []
    for c in range(1, 7):
        paras = [f"Chapter {c}"] + [f"c{c}p{p} " + "word " * 80 for p in range(12)]
        chapters.append("\n\n".join(paras))
    text = _clean("\n\n".join(chapters))
    chunks = split_chunks(text, 6000)

    assert len(chunks) > 1
    assert all(len(ch) <= 6000 for ch in chunks)
    # Nothing dropped, order preserved (the old code cut out the middle).
    assert "\n\n".join(chunks).split("\n\n") == text.split("\n\n")
    # Breaks land on chapter headings when a chapter fits in a chunk.
    assert all(ch.startswith("Chapter ") for ch in chunks)


def test_split_chunks_short_text_is_one_chunk():
    assert split_chunks("hello\n\nworld", 5000) == ["hello\n\nworld"]


# --- story bible ------------------------------------------------------------
def test_bible_assigns_ids_and_resolves_names():
    _, bible, _, _ = _plan()
    assert [c["id"] for c in bible["characters"]] == ["c1", "c2"]
    assert [loc["id"] for loc in bible["locations"]] == ["loc1", "loc2"]
    assert bible["draft_status"]["is_complete"] is False
    assert bible["events"][2]["location_id"] == "loc2"
    assert bible["events"][1]["character_ids"] == ["c1", "c2"]
    assert bible["key_dialogue"] == [
        {"character_id": "c2", "line": "Every gate asks a price.", "context": "at the gate"}
    ]


def test_long_draft_is_read_in_parts_then_merged():
    cfg = replace(settings, llm_context_chars=2000)
    text = "\n\n".join(f"Chapter {i}\n\n" + "word " * 300 for i in range(1, 5))
    llm = RecordingLLM()
    logs = []
    bible = step04a_bible.build_bible(llm, text, cfg, log=logs.append)

    note_calls = [c for c in llm.calls if "chapter notes" in c[0].lower()]
    merge_calls = [c for c in llm.calls if "building a story bible" in c[0].lower()]
    assert len(note_calls) == len(split_chunks(text, 2000)) > 1
    assert len(merge_calls) == 1
    assert "Part notes:" in merge_calls[0][1]
    # The merge call sees the notes, not the raw manuscript.
    assert "word word word" not in merge_calls[0][1]
    assert bible["characters"] and any("parts" in m for m in logs)


def test_bible_repairs_once_then_fails():
    class Broken(LLMProvider):
        def __init__(self):
            self.n = 0

        def complete(self, system, prompt, max_tokens=4000):
            self.n += 1
            return "not json at all"

    llm = Broken()
    try:
        step04a_bible.build_bible(llm, "x", settings)
    except Exception:
        pass
    else:
        raise AssertionError("a bible that never parses must raise")
    assert llm.n == 2  # one attempt + exactly one repair


# --- ending mode ------------------------------------------------------------
def test_unfinished_draft_gets_a_teaser_that_invents_nothing():
    llm, bible, beats, shots = _plan()
    assert beats["ending"] == "teaser" and shots["ending"] == "teaser"
    condense_prompt = next(p for s, p in llm.calls if "development editor" in s)
    assert "TEASER" in condense_prompt
    assert bible["draft_status"]["open_question"] in condense_prompt
    assert "Never invent plot" in condense_prompt


def test_ending_mode_matrix():
    done = {"draft_status": {"is_complete": True}}
    partial = {"draft_status": {"is_complete": False}}
    teaser, auto = replace(settings, ending_mode="teaser"), replace(settings, ending_mode="auto")
    assert step04_condense.resolve_ending(partial, teaser) == "teaser"
    assert step04_condense.resolve_ending(done, teaser) == "teaser"
    assert step04_condense.resolve_ending(partial, auto) == "teaser"
    assert step04_condense.resolve_ending(done, auto) == "resolved"


# --- screen-time budget -----------------------------------------------------
def test_durations_fit_the_running_time_within_model_bounds():
    for count, per in ((15, 8), (6, 5), (20, 10), (10, 6)):
        cfg = replace(settings, shot_count=count, shot_length_seconds=per)
        items = [{"s": 1 + (i % 5) * 3} for i in range(count)]
        step04_condense.fit_durations(items, count * per, cfg, key="s")
        vals = [it["s"] for it in items]
        assert sum(vals) == count * per, (count, per, vals)
        assert all(cfg.video_min_seconds <= v <= cfg.video_max_seconds for v in vals)
        assert len(set(vals)) > 1  # weighting survives the fit


def test_shot_durations_follow_the_beat_budget():
    _, _, beats, shots = _plan()
    assert [s["duration_seconds"] for s in shots["shots"]] == [b["seconds"] for b in beats["beats"]]
    assert sum(s["duration_seconds"] for s in shots["shots"]) == 15 * settings.shot_length_seconds
    assert shots["shots"][0]["duration_seconds"] > shots["shots"][1]["duration_seconds"]


# --- shot list contract -----------------------------------------------------
def test_shot_list_takes_cast_and_locations_from_the_bible():
    _, bible, _, shots = _plan()
    assert [c["id"] for c in shots["characters"]] == [c["id"] for c in bible["characters"]]
    hero = shots["characters"][0]
    assert "grey wool cloak" in hero["appearance_prompt"]  # appearance + wardrobe
    assert shots["locations"] == bible["locations"]
    step05_shotlist.validate_shot_list(shots)


def test_scenes_follow_location_changes():
    _, _, _, shots = _plan()
    scenes = [s["scene"] for s in shots["shots"]]
    assert scenes == [1] * 8 + [2] * 7


def test_dialogue_must_be_a_real_line_by_a_character_in_the_shot():
    _, bible, beats, _ = _plan()
    reply = MockLLMProvider._shot_list()
    # Shot 13: c2 present, loosely-cased real quote -> kept, canonical text.
    # Shot 2: invented line -> removed.  Shot 3: real line, speaker absent -> removed.
    reply["shots"][1]["dialogue"] = {"character_id": "c1", "line": "I made this up."}
    reply["shots"][2]["character_ids"] = ["c1"]
    reply["shots"][2]["dialogue"] = {"character_id": "c2", "line": "Every gate asks a price."}
    out = step05_shotlist._normalize(reply, beats, bible, settings)
    assert out["shots"][12]["dialogue"] == {"character_id": "c2", "line": "Every gate asks a price."}
    assert out["shots"][1]["dialogue"] is None
    assert out["shots"][2]["dialogue"] is None


def test_unknown_enum_values_fall_back_to_defaults():
    _, bible, beats, _ = _plan()
    reply = MockLLMProvider._shot_list()
    reply["shots"][1].update(shot_size="Close Up", camera_move="whip-zoom", angle="", location_id="nowhere")
    sh = step05_shotlist._normalize(reply, beats, bible, settings)["shots"][1]
    assert sh["shot_size"] == "close_up"
    assert sh["camera_move"] == "static"
    assert sh["angle"] == "eye_level"
    assert sh["location_id"] == "loc1"  # falls back to the beat's location


# --- provider errors --------------------------------------------------------
def test_anthropic_errors_carry_the_api_explanation(monkeypatch):
    import httpx

    from pipeline.providers.llm_anthropic import AnthropicLLMProvider

    def fake_post(self, url, **kwargs):
        return httpx.Response(
            400,
            json={"type": "error", "error": {"type": "invalid_request_error",
                                             "message": "Your credit balance is too low."}},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    llm = AnthropicLLMProvider(replace(settings, anthropic_api_key="k", llm_model="m1"))
    try:
        llm.complete("s", "p")
    except RuntimeError as exc:
        msg = str(exc)
    else:
        raise AssertionError("a 400 must raise")
    assert "400" in msg and "m1" in msg and "credit balance is too low" in msg
    assert "k" not in msg.split("model")[0]  # the key is never echoed


def test_env_file_key_beats_a_stale_operating_system_key(tmp_path):
    """A key left in the OS by another tool must not override .env."""
    import shutil
    import subprocess

    for name in ("config.py",):
        shutil.copy(ROOT / name, tmp_path / name)
    (tmp_path / ".env").write_text("ANTHROPIC_API_KEY=new-key-WXYZ\nRUN_MODE=real\n")
    code = (
        "import config;"
        "print(config.settings.anthropic_api_key, config.settings.run_mode,"
        " len(config.KEY_NOTICES), config.OS_KEYS['ANTHROPIC_API_KEY'])"
    )
    env = {**os.environ, "ANTHROPIC_API_KEY": "old-key-SQAA", "RUN_MODE": "mock"}
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    # Key: .env wins.  RUN_MODE: the shell still wins (mock tests rely on it).
    assert out.stdout.split() == ["new-key-WXYZ", "mock", "1", "old-key-SQAA"], out.stderr
