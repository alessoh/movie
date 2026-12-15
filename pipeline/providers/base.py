"""Abstract adapter interfaces for every external generative service.

Concrete adapters (real or mock) implement these.  The pipeline steps only
ever talk to these interfaces, never to a concrete provider, so models and
vendors can be swapped purely through configuration.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence


@dataclass
class CharacterRef:
    """One character's locked reference images for a clip."""

    id: str
    name: str
    front: Path  # frontal portrait: the identity anchor
    extra: List[Path] = field(default_factory=list)  # turnaround sheet etc.


@dataclass
class ClipReferences:
    """Everything a multi-reference video model may be conditioned on for one
    shot.  Vendor-neutral: each adapter maps it onto its own request shape."""

    characters: List[CharacterRef] = field(default_factory=list)
    location: Optional[Path] = None  # empty plate of the scene's location
    style: Optional[Path] = None  # the film's global style frame
    start_frame: Optional[Path] = None  # previous shot's last frame (chaining)

    def count(self) -> int:
        return (
            len(self.characters)
            + sum(1 for p in (self.location, self.style, self.start_frame) if p)
        )


class ProviderAccountError(RuntimeError):
    """The provider refused a request for an account-level reason: no balance,
    a locked account, or a rejected key.  Retrying, or moving on to the next
    shot, cannot help, so the job must stop and say so."""


class LLMProvider(abc.ABC):
    """Large language model used for the bible, beat and shot-list passes."""

    @abc.abstractmethod
    def complete(self, system: str, prompt: str, max_tokens: int = 4000) -> str:
        """Return the model's text completion for a single prompt."""
        raise NotImplementedError


class ImageProvider(abc.ABC):
    """Still-image generator used for the reference library."""

    #: True when ``reference_images`` actually condition the result.  When
    #: False the pipeline skips images that only make sense as "the same
    #: subject again" (a turnaround sheet drawn from text alone would show a
    #: different face, which is worse than no sheet).
    supports_references: bool = False

    @abc.abstractmethod
    def generate_image(
        self,
        prompt: str,
        out_path: Path,
        reference_images: Optional[Sequence[Path]] = None,
    ) -> Path:
        """Generate one image for ``prompt`` and write it to ``out_path``."""
        raise NotImplementedError


class VideoProvider(abc.ABC):
    """Video generator used for each shot clip."""

    #: True when the adapter conditions on a full ``ClipReferences`` set.  When
    #: False only ``anchor_image`` is used (single-image image-to-video).
    supports_references: bool = False

    @abc.abstractmethod
    def generate_clip(
        self,
        prompt: str,
        anchor_image: Path | None,
        duration_seconds: int,
        out_path: Path,
        references: Optional[ClipReferences] = None,
    ) -> Path:
        """Generate one video clip and write it to ``out_path``.

        Implementations must poll the provider's async job until the clip is
        ready (or raise on failure).  ``anchor_image`` may be ``None``.
        """
        raise NotImplementedError


class TTSProvider(abc.ABC):
    """Text-to-speech: the narrator in a novel film, the cast in a screenplay
    film."""

    @abc.abstractmethod
    def synthesize(self, text: str, out_path: Path, voice_id: Optional[str] = None) -> Path:
        """Synthesize ``text`` to an audio file at ``out_path``.  ``voice_id``
        selects a voice; ``None`` means the configured narrator voice."""
        raise NotImplementedError

    def list_voices(self) -> List[dict]:
        """Voices available for casting, each ``{"voice_id", "name", "gender",
        "age", "accent", "description"}``.  Empty when the provider cannot
        list them (every character then shares the default voice)."""
        return []


class MusicProvider(abc.ABC):
    """Background-music generator for the single score track."""

    @abc.abstractmethod
    def generate_music(self, prompt: str, duration_seconds: int, out_path: Path) -> Path:
        """Generate one music track and write it to ``out_path``."""
        raise NotImplementedError
