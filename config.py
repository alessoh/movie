"""Central configuration module.

Every tunable parameter and every secret key is loaded here from the
environment (optionally via a local ``.env`` file).  No other module reads
``os.environ`` for these values; they always go through ``settings`` so that
keys have exactly one ingress point and can never leak to the client.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

BASE_DIR = Path(__file__).resolve().parent

_KEY_NAMES = (
    "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY",
    "AGGREGATOR_API_KEY", "ELEVENLABS_API_KEY", "GOOGLE_API_KEY",
)
# Keys that were already set in the operating system before .env was read.
# Kept so `check_keys.py` can test them and report a mismatch.
OS_KEYS = {k: os.environ.get(k, "").strip() for k in _KEY_NAMES}
# Human-readable notes about where each key came from, printed at startup.
KEY_NOTICES: List[str] = []

try:
    from dotenv import dotenv_values, load_dotenv

    load_dotenv(BASE_DIR / ".env")
    # For API keys, .env is the source of truth.  A key left in the operating
    # system by another tool would otherwise silently win over the one the
    # operator just typed into .env.  Other settings (RUN_MODE, PORT...) keep
    # the usual rule: the shell overrides .env.
    for _name, _value in dotenv_values(BASE_DIR / ".env").items():
        _value = (_value or "").strip()
        if _name in _KEY_NAMES and _value and OS_KEYS.get(_name) and OS_KEYS[_name] != _value:
            os.environ[_name] = _value
            KEY_NOTICES.append(
                f"{_name}: using the .env key (ends {_value[-4:]}), not the "
                f"different key set in the operating system (ends {OS_KEYS[_name][-4:]})"
            )
except Exception:  # pragma: no cover - dotenv is optional at runtime
    pass


def key_hint(value: str) -> str:
    """Last four characters of a key, safe to print."""
    return f"ends {value[-4:]}" if value else "not set"

STORAGE_DIR = BASE_DIR / "storage" / "sessions"
# Logs and planning files of past runs (kept after the session is deleted).
RUN_HISTORY_DIR = BASE_DIR / "run_history"
WEB_DIR = BASE_DIR / "web"


def _get(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _get_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass
class Settings:
    # Keys (server-side only)
    anthropic_api_key: str = field(default_factory=lambda: _get("ANTHROPIC_API_KEY"))
    gemini_api_key: str = field(default_factory=lambda: _get("GEMINI_API_KEY"))
    openai_api_key: str = field(default_factory=lambda: _get("OPENAI_API_KEY"))
    aggregator_api_key: str = field(default_factory=lambda: _get("AGGREGATOR_API_KEY"))
    elevenlabs_api_key: str = field(default_factory=lambda: _get("ELEVENLABS_API_KEY"))

    # Provider selection
    llm_provider: str = field(default_factory=lambda: _get("LLM_PROVIDER", "anthropic"))
    image_provider: str = field(default_factory=lambda: _get("IMAGE_PROVIDER", "aggregator"))
    video_provider: str = field(default_factory=lambda: _get("VIDEO_PROVIDER", "aggregator"))
    tts_provider: str = field(default_factory=lambda: _get("TTS_PROVIDER", "elevenlabs"))
    music_provider: str = field(default_factory=lambda: _get("MUSIC_PROVIDER", "aggregator"))
    aggregator: str = field(default_factory=lambda: _get("AGGREGATOR", "fal"))

    # Model identifiers
    llm_model: str = field(default_factory=lambda: _get("LLM_MODEL", "claude-sonnet-5-5"))
    image_model: str = field(default_factory=lambda: _get("IMAGE_MODEL", "fal-ai/nano-banana-pro"))
    # Image model that accepts reference images (``image_urls``).  Used to draw
    # a character's turnaround sheet FROM their front portrait, and location
    # plates in the film's palette.  Blank = no reference-conditioned images
    # (sheets are skipped; identity then rests on the front portrait alone).
    image_edit_model: str = field(
        default_factory=lambda: _get("IMAGE_EDIT_MODEL", "fal-ai/nano-banana-pro/edit")
    )
    video_model: str = field(
        default_factory=lambda: _get(
            "VIDEO_MODEL", "fal-ai/kling-video/o3/standard/reference-to-video"
        )
    )
    # How clips are conditioned on the reference library:
    #   auto     -> multi-reference when the model id is a reference-to-video
    #               endpoint, otherwise the legacy single ``image_url`` seed
    #   elements -> force the multi-reference payload
    #   single   -> force the legacy single-image payload
    video_reference_mode: str = field(
        default_factory=lambda: _get("VIDEO_REFERENCE_MODE", "auto")
    )
    # Hard cap on references per clip (character elements + location plate +
    # style frame + start frame).  Kling O3 documents 4 in its tightest case.
    video_max_references: int = field(
        default_factory=lambda: _get_int("VIDEO_MAX_REFERENCES", 4)
    )
    # Start each shot from the previous shot's last frame WITHIN a scene:
    #   auto -> only when the model cannot take multiple references (fallback)
    #   on   -> always;  off -> never
    video_chain_frames: str = field(
        default_factory=lambda: _get("VIDEO_CHAIN_FRAMES", "auto")
    )
    # Clip length bounds the video model accepts (Kling O3: 3-15 s).
    # (4, not the model's 3: a 3 s shot loses a sixth of itself to a dissolve.)
    video_min_seconds: int = field(default_factory=lambda: _get_int("VIDEO_MIN_SECONDS", 4))
    video_max_seconds: int = field(default_factory=lambda: _get_int("VIDEO_MAX_SECONDS", 15))
    music_model: str = field(default_factory=lambda: _get("MUSIC_MODEL", "fal-ai/stable-audio"))
    # Many music models cap clip length (Stable Audio ~47s). We request at most
    # this many seconds and loop the track to fill the movie. 0 = no cap.
    music_max_seconds: int = field(default_factory=lambda: _get_int("MUSIC_MAX_SECONDS", 47))
    # Loudness of the ducked music bed under the narration, as a gain multiplier
    # (0.0 = silent, 1.0 = full). The visitor can override this per job.
    music_volume: float = field(default_factory=lambda: _get_float("MUSIC_VOLUME", 0.28))
    tts_voice_id: str = field(default_factory=lambda: _get("TTS_VOICE_ID", "narrator-default"))
    # Per-job only (never from env): extra visual direction appended to prompts.
    style_guidance: str = ""

    # Which service films the shots:
    #   aggregator -> VIDEO_MODEL on fal.ai / Replicate (default)
    #   google     -> GOOGLE_VIDEO_MODEL on the Gemini API
    video_provider: str = field(default_factory=lambda: _get("VIDEO_PROVIDER", "aggregator").lower())
    google_api_key: str = field(
        default_factory=lambda: _get("GOOGLE_API_KEY") or _get("GEMINI_API_KEY")
    )
    google_video_model: str = field(
        default_factory=lambda: _get("GOOGLE_VIDEO_MODEL", "gemini-omni-1.1-flash")
    )
    google_video_resolution: str = field(
        default_factory=lambda: _get("GOOGLE_VIDEO_RESOLUTION", "720p")
    )
    # How loud a clip's own generated sound is in the mix (0 = muted).  Models
    # that always generate audio may add speech or music that fights the
    # narrator, so it is off unless the operator turns it up.
    clip_audio_volume: float = field(
        default_factory=lambda: _get_float("CLIP_AUDIO_VOLUME", 0.0)
    )

    # Look
    # The default visual direction, used when the visitor gives no style
    # guidance of their own.  Blank disables it.
    house_style: str = field(
        default_factory=lambda: _get(
            "HOUSE_STYLE",
            "photoreal live-action cinema, low-key motivated lighting with deep "
            "shadows, shallow depth of field, anamorphic lens, restrained moody "
            "color palette, subtle film grain",
        )
    )

    # Source
    # How the upload is read:
    #   auto       -> screenplay if it has scene headings and cued dialogue,
    #                 otherwise novel
    #   novel      -> summarized into beats and told by a narrator
    #   screenplay -> filmed scene by scene; characters speak their own lines
    source_mode: str = field(default_factory=lambda: _get("SOURCE_MODE", "auto").lower())
    # Fixed voices for screenplay films: "GALLANT=<voice id>,NEUMANN=<voice id>".
    # Characters not listed are cast automatically.
    voice_map: str = field(default_factory=lambda: _get("VOICE_MAP"))

    # Adaptation
    # How the film ends:
    #   teaser -> always stop on the story's open question (right for a partial
    #             draft: nothing beyond the written pages is invented)
    #   auto   -> teaser when the draft is unfinished, full arc when it is done
    ending_mode: str = field(default_factory=lambda: _get("ENDING_MODE", "teaser"))
    # Largest manuscript slice sent to the LLM in one call.  Longer drafts are
    # read chapter by chapter and merged, so the middle is never dropped.
    llm_context_chars: int = field(default_factory=lambda: _get_int("LLM_CONTEXT_CHARS", 150_000))
    max_characters: int = field(default_factory=lambda: _get_int("MAX_CHARACTERS", 4))
    max_locations: int = field(default_factory=lambda: _get_int("MAX_LOCATIONS", 6))

    # Keep each run's log + bible/beats/shot list in run_history/ (no media,
    # no manuscript).  Set to false on a public deployment.
    keep_run_records: bool = field(
        default_factory=lambda: _get("KEEP_RUN_RECORDS", "true").lower() in ("1", "true", "yes")
    )

    # Total running time to plan for.  0 = shot_count x shot_length_seconds.
    # Set per job when the visitor picks a movie length, so that length is
    # honored exactly even when the shot count is clamped.
    film_seconds: int = 0

    # Movie shape
    target_duration_seconds: int = field(
        default_factory=lambda: _get_int("TARGET_DURATION_SECONDS", 120)
    )
    shot_count: int = field(default_factory=lambda: _get_int("SHOT_COUNT", 15))
    shot_length_seconds: int = field(default_factory=lambda: _get_int("SHOT_LENGTH_SECONDS", 8))

    # Guardrails
    max_retries_per_shot: int = field(default_factory=lambda: _get_int("MAX_RETRIES_PER_SHOT", 2))
    max_movies_per_session: int = field(
        default_factory=lambda: _get_int("MAX_MOVIES_PER_SESSION", 1)
    )
    failed_shot_fallback: str = field(
        default_factory=lambda: _get("FAILED_SHOT_FALLBACK", "hold_still")
    )
    session_ttl_minutes: int = field(default_factory=lambda: _get_int("SESSION_TTL_MINUTES", 60))
    max_upload_mb: int = field(default_factory=lambda: _get_int("MAX_UPLOAD_MB", 25))

    # Runtime
    run_mode: str = field(default_factory=lambda: _get("RUN_MODE", "real"))
    port: int = field(default_factory=lambda: _get_int("PORT", 8000))
    host: str = field(default_factory=lambda: _get("HOST", "0.0.0.0"))

    @property
    def is_mock(self) -> bool:
        return self.run_mode.lower() == "mock"

    def required_keys_present(self) -> List[str]:
        """Return a list of human-readable names of missing required keys.

        Only the keys actually needed by the selected providers in REAL mode
        are checked.  In mock mode nothing is required.
        """
        if self.is_mock:
            return []
        missing: List[str] = []
        llm_key_by_provider = {
            "anthropic": ("ANTHROPIC_API_KEY", self.anthropic_api_key),
            "gemini": ("GEMINI_API_KEY", self.gemini_api_key),
            "openai": ("OPENAI_API_KEY", self.openai_api_key),
        }
        if self.llm_provider in llm_key_by_provider:
            key_name, key_value = llm_key_by_provider[self.llm_provider]
            if not key_value:
                missing.append(key_name)
        aggregator_used = any(
            p == "aggregator"
            for p in (self.image_provider, self.video_provider, self.music_provider)
        )
        if aggregator_used and not self.aggregator_api_key:
            missing.append("AGGREGATOR_API_KEY")
        if self.tts_provider == "elevenlabs" and not self.elevenlabs_api_key:
            missing.append("ELEVENLABS_API_KEY")
        if self.video_provider == "google" and not self.google_api_key:
            missing.append("GOOGLE_API_KEY")
        return missing

    @property
    def planned_seconds(self) -> int:
        """The running time the plan must add up to."""
        return int(self.film_seconds or self.shot_count * self.shot_length_seconds)

    @property
    def style_direction(self) -> str:
        """The visitor's style guidance, or the house style when they gave none."""
        return (self.style_guidance or "").strip() or (self.house_style or "").strip()


settings = Settings()

# Ensure storage exists on import so every module can rely on it.
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
