"""Mock implementations of every provider adapter.

Selected by ``RUN_MODE=mock``.  These produce real, valid media files (via
FFmpeg and Pillow-free PPM/PNG generation) so the full pipeline -- including
orchestration, progress reporting, FFmpeg assembly and the UI -- can be
exercised end to end in seconds for free, with no API keys and no cost.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from .base import ImageProvider, LLMProvider, MusicProvider, TTSProvider, VideoProvider

# A deterministic palette so successive shots look visibly different.
_COLORS = [
    "0x1f3a5f", "0x5f1f3a", "0x3a5f1f", "0x5f3a1f", "0x1f5f5f",
    "0x3a1f5f", "0x5f5f1f", "0x2f4f4f", "0x4f2f4f", "0x4f4f2f",
    "0x223344", "0x443322", "0x334422", "0x224433", "0x332244",
    "0x445566",
]


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {' '.join(cmd)}\n{proc.stderr[-800:]}")


class MockLLMProvider(LLMProvider):
    """Returns small fixed payloads, one per planning pass, regardless of input."""

    def complete(self, system: str, prompt: str, max_tokens: int = 4000) -> str:
        # Route on markers the pipeline itself controls (each pass announces
        # itself in its SYSTEM prompt).  Never key on the user's novel text,
        # which is embedded in the prompts; a novel that merely contains the
        # word "shot" must not flip this into a shot-list reply.
        sys_l = system.lower()
        if "production designer reading a screenplay" in sys_l:
            return json.dumps(self._screenplay_design(prompt))
        if "film editor cutting a screenplay" in sys_l:
            return json.dumps(self._screenplay_cut(prompt))
        if "casting director" in sys_l:
            return json.dumps({"cast": {}})  # exercise the deterministic cast
        if "chapter notes" in sys_l:
            return json.dumps(self._notes())
        if "story bible" in sys_l:
            return json.dumps(self._bible())
        # Like a real model, honor the number of beats the pipeline asks for.
        if "shot list" in sys_l:
            return json.dumps(self._shot_list(getattr(self, "_count", 15)))
        asked = re.search(r"exactly (\d+) beats", prompt)
        self._count = int(asked.group(1)) if asked else 15
        return json.dumps(self._beats(self._count))

    @staticmethod
    def _screenplay_design(prompt: str) -> dict:
        cues = re.findall(r"^- (.+?) \(\d+ words\)$", prompt, re.M)
        places = re.findall(r"^PLACE: (.+)$", prompt, re.M)
        return {
            "title": "The Mock Script",
            "logline": "A crew reaches a new world.",
            "characters": [
                {"cue": c, "name": c.title(), "gender": "female" if i == 1 else "male",
                 "age": "30s", "appearance": f"mock look {i}", "wardrobe": "navy uniform",
                 "appearance_inferred": True, "voice": "steady"}
                for i, c in enumerate(cues)
            ],
            "locations": [
                {"place": pl, "name": pl.title(), "description": f"mock set for {pl.lower()}",
                 "lighting": "low key", "palette": "teal"}
                for pl in places
            ],
        }

    @staticmethod
    def _screenplay_cut(prompt: str) -> dict:
        """One opening shot per scene, then one dialogue shot holding the
        scene's first exchange (up to two lines)."""
        script = prompt[prompt.index("Screenplay (line ids in brackets):"):]
        shots = []
        for block in re.split(r"\n(?=SCENE \d+: )", script):
            head = re.match(r"SCENE (\d+): (.+)", block)
            if not head:
                continue
            number = int(head.group(1))
            lines = re.findall(r"^\[(d\d+)\] (.+?): ", block, re.M)
            shots.append({
                "scene": number, "lines": [], "on_screen": [], "shot_type": "establishing",
                "shot_size": "wide", "visual_prompt": f"Mock opening of scene {number}.", "seconds": 4,
            })
            if lines:
                pair = lines[:2]
                speakers = [cue for _, cue in pair]
                others = [cue for _, cue in lines if cue not in speakers]
                shots.append({
                    "scene": number, "lines": [lid for lid, _ in pair],
                    "on_screen": list(dict.fromkeys(speakers + others[:1])),
                    "coverage": "listener", "shot_type": "character", "shot_size": "close_up",
                    "visual_prompt": f"Mock exchange in scene {number}.",
                })
        return {"style_prompt": "mock cinematic style", "shots": shots}

    @staticmethod
    def _notes() -> dict:
        return {
            "summary": "The hero travels and meets a guide.",
            "events": ["The hero sets out.", "The hero meets the guide."],
            "characters": [{"name": "The Hero"}, {"name": "The Guide"}],
            "locations": [{"name": "The Harbor"}],
            "dialogue": [],
            "ends_unresolved": True,
        }

    @staticmethod
    def _bible() -> dict:
        return {
            "title": "The Mock Chronicle",
            "synopsis": "A test hero journeys through a deterministic world.",
            "draft_status": {
                "is_complete": False,
                "last_event": "The hero reaches the sealed gate.",
                "open_question": "What waits behind the gate?",
            },
            "characters": [
                {
                    "name": "The Hero", "role": "protagonist",
                    "appearance": "a weathered traveler in her thirties, short dark hair",
                    "wardrobe": "a grey wool cloak over a blue tunic",
                    "defining_props": ["a brass lantern"],
                    "appearance_inferred": False,
                    "voice": "low, warm, unhurried", "speech_style": "plain and dry",
                },
                {
                    "name": "The Guide", "role": "supporting",
                    "appearance": "a tall old man with a white beard",
                    "wardrobe": "a patched green coat",
                    "defining_props": [], "appearance_inferred": True,
                    "voice": "thin and quick", "speech_style": "riddling",
                },
            ],
            "locations": [
                {"name": "The Harbor", "description": "a foggy stone harbor",
                 "time_of_day": "dawn", "lighting": "soft grey light", "palette": "teal and slate"},
                {"name": "The Gate", "description": "a sealed iron gate in a cliff",
                 "time_of_day": "dusk", "lighting": "amber backlight", "palette": "amber and black"},
            ],
            "events": [
                {"summary": "The hero sets out from the harbor.",
                 "location": "The Harbor", "characters": ["The Hero"]},
                {"summary": "The hero meets the guide.",
                 "location": "The Harbor", "characters": ["The Hero", "The Guide"]},
                {"summary": "They reach the sealed gate.",
                 "location": "The Gate", "characters": ["The Hero", "The Guide"]},
            ],
            "key_dialogue": [
                {"character": "The Guide", "line": "Every gate asks a price.",
                 "context": "at the gate"},
            ],
        }

    @staticmethod
    def _beats(n: int = 15) -> dict:
        split = (n * 8 + 14) // 15  # 8 of 15, scaled
        beats = [
            {
                "index": i + 1,
                "moment": f"Mock story beat number {i + 1}.",
                "seconds": 12 if i in (0, n - 1) else 8,
                "location_id": "loc1" if i < split else "loc2",
                "character_ids": ["c1"] if i % 3 else ["c1", "c2"],
            }
            for i in range(n)
        ]
        return {
            "title": "The Mock Chronicle",
            "logline": "A test hero journeys through a deterministic world to prove the pipeline works.",
            "beats": beats,
        }

    @staticmethod
    def _shot_list(n: int = 15) -> dict:
        shots = []
        split = (n * 8 + 14) // 15
        for i in range(n):
            shots.append(
                {
                    "index": i + 1,
                    "location_id": "loc1" if i < split else "loc2",
                    "character_ids": [] if i in (0, split) else (["c1"] if i % 3 else ["c1", "c2"]),
                    "shot_type": "establishing" if i in (0, split) else "character",
                    "shot_size": "wide" if i in (0, split) else "close_up",
                    "angle": "eye_level",
                    "camera_move": "push_in" if i % 2 else "static",
                    "visual_prompt": f"Mock visual for shot {i + 1}, a wide cinematic frame.",
                    "narration": f"In the {_ordinal(i + 1)} moment, our hero presses onward.",
                    "dialogue": (
                        {"character_id": "c2", "line": "every gate asks a price"}
                        if i == 12 else None
                    ),
                }
            )
        return {
            "style_prompt": "muted teal-and-amber palette, soft cinematic lighting, painterly mood",
            "shots": shots,
        }


def _ordinal(n: int) -> str:
    words = [
        "first", "second", "third", "fourth", "fifth", "sixth", "seventh",
        "eighth", "ninth", "tenth", "eleventh", "twelfth", "thirteenth",
        "fourteenth", "fifteenth", "sixteenth",
    ]
    return words[n - 1] if 1 <= n <= len(words) else f"{n}th"


class MockImageProvider(ImageProvider):
    """Generates a simple solid-color PNG via FFmpeg's color source."""

    # Behaves like a reference-capable model so mock runs exercise the full
    # reference library (turnaround sheets, palette-matched location plates).
    supports_references = True

    def generate_image(self, prompt: str, out_path: Path, reference_images=None) -> Path:
        color = _COLORS[abs(hash(prompt)) % len(_COLORS)]
        _run(
            [
                "ffmpeg", "-y",
                "-f", "lavfi",
                "-i", f"color=c={color}:s=1280x720:d=1",
                "-frames:v", "1",
                str(out_path),
            ]
        )
        return out_path


class MockVideoProvider(VideoProvider):
    """Generates a short solid-color clip of the requested duration."""

    supports_references = True

    def generate_clip(
        self, prompt, anchor_image, duration_seconds, out_path, references=None
    ) -> Path:
        color = _COLORS[abs(hash(prompt)) % len(_COLORS)]
        d = max(1, int(duration_seconds))
        _run(
            [
                "ffmpeg", "-y",
                "-f", "lavfi",
                "-i", f"color=c={color}:s=1280x720:r=24:d={d}",
                "-f", "lavfi",
                "-i", f"anullsrc=channel_layout=stereo:sample_rate=44100",
                "-t", str(d),
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac",
                "-shortest",
                str(out_path),
            ]
        )
        return out_path


class MockTTSProvider(TTSProvider):
    """Generates a short, quiet tone whose length scales with the text."""

    def list_voices(self) -> list:
        return [
            {"voice_id": "mock-m1", "name": "Mock Baritone", "gender": "male"},
            {"voice_id": "mock-m2", "name": "Mock Tenor", "gender": "male"},
            {"voice_id": "mock-f1", "name": "Mock Alto", "gender": "female"},
        ]

    def synthesize(self, text: str, out_path: Path, voice_id=None) -> Path:
        # About 2.5 words a second, clamped to a sensible spoken-line range.
        words = max(1, len(text.split()))
        duration = min(13.0, max(1.5, words * 0.4))
        _run(
            [
                "ffmpeg", "-y",
                "-f", "lavfi",
                "-i", f"sine=frequency={220 + 40 * (sum(map(ord, voice_id or '')) % 5)}:duration={duration:.2f}",
                "-af", "volume=0.15",
                "-c:a", "libmp3lame",  # narration paths use .mp3 (matches ElevenLabs)
                str(out_path),
            ]
        )
        return out_path


class MockMusicProvider(MusicProvider):
    """Generates a quiet silent-ish track of the requested length."""

    def generate_music(self, prompt: str, duration_seconds: int, out_path: Path) -> Path:
        d = max(1, int(duration_seconds))
        _run(
            [
                "ffmpeg", "-y",
                "-f", "lavfi",
                "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
                "-t", str(d),
                "-c:a", "libmp3lame",  # music path uses .mp3
                str(out_path),
            ]
        )
        return out_path
