"""Per-shot clip generation via the aggregator.

Two request shapes are supported, chosen by ``VIDEO_REFERENCE_MODE``:

  * multi-reference ("elements"): the default.  Targets fal.ai Kling O3
    reference-to-video, where each character is an ``element`` (a frontal
    image plus extra angles) and the location plate and style frame are
    ``image_urls``.  The prompt addresses them as @Element1, @Image1, and so
    on.  Schema checked against fal's model page in December 2026:
    ``prompt``, ``start_image_url``, ``image_urls``, ``elements[]`` with
    ``frontal_image_url`` + ``reference_image_urls``, ``duration`` as a string
    "3".."15", ``aspect_ratio``, ``generate_audio``; result ``video.url``.
  * single image: the legacy image-to-video shape (``image_url`` + a "5"/"10"
    duration), kept so older Kling i2v models still work.

OPERATOR VERIFY: fal's page does not publish the reference cap for every
combination (it states 4 in the tightest case), so ``VIDEO_MAX_REFERENCES``
defaults to 4.  Other vendors' reference-to-video models use different field
names; adjust ``build_reference_payload`` for them.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional

from config import settings

from . import _aggregator_client as agg
from .base import ClipReferences, VideoProvider


def uses_references(cfg) -> bool:
    """Whether this job's video model takes the multi-reference payload."""
    if cfg.aggregator == "replicate":
        return False  # only the fal request shape is mapped
    mode = (cfg.video_reference_mode or "auto").strip().lower()
    if mode == "elements":
        return True
    if mode == "single":
        return False
    return "reference-to-video" in (cfg.video_model or "").lower()


class AggregatorVideoProvider(VideoProvider):
    def __init__(self, cfg=None) -> None:
        self.cfg = cfg or settings
        self.model = self.cfg.video_model
        self.supports_references = uses_references(self.cfg)

    def generate_clip(
        self, prompt, anchor_image, duration_seconds, out_path, references=None
    ) -> Path:
        if self.supports_references and references is not None and references.count():
            payload = build_reference_payload(
                prompt, references, duration_seconds, self.cfg, agg.image_reference
            )
        else:
            payload = build_single_payload(
                prompt, anchor_image, duration_seconds, agg.image_reference
            )
        result = agg.submit_and_wait(self.model, payload)
        url = agg.extract_url(result, "video")
        if not url:
            raise RuntimeError(f"no video URL in aggregator result: {result}")
        return agg.download(url, out_path)


def build_single_payload(
    prompt: str,
    anchor_image: Optional[Path],
    duration_seconds: int,
    encode: Callable[[Path], str],
) -> dict:
    """Legacy single-image image-to-video request."""
    payload: dict = {"prompt": prompt}
    if anchor_image is not None and Path(anchor_image).exists():
        payload["image_url"] = encode(Path(anchor_image))
    # Kling i2v accepts "5" or "10"; pick the nearest.
    payload["duration"] = "10" if duration_seconds > 7 else "5"
    return payload


def build_reference_payload(
    prompt: str,
    refs: ClipReferences,
    duration_seconds: int,
    cfg,
    encode: Callable[[Path], str],
) -> dict:
    """Multi-reference request (fal Kling O3 reference-to-video shape).

    The prompt is extended with one sentence binding each reference token to
    what it depicts, because the model only uses a reference it is told about.
    """
    elements: List[dict] = []
    bindings: List[str] = []
    for n, ch in enumerate(refs.characters, start=1):
        element = {"frontal_image_url": encode(ch.front)}
        extra = [encode(p) for p in ch.extra if Path(p).exists()]
        if extra:
            element["reference_image_urls"] = extra
        elements.append(element)
        bindings.append(f"@Element{n} is {ch.name}; keep their face, hair and wardrobe exactly.")

    image_urls: List[str] = []
    if refs.location is not None:
        image_urls.append(encode(refs.location))
        bindings.append(f"The setting is the place shown in @Image{len(image_urls)}.")
    if refs.style is not None:
        image_urls.append(encode(refs.style))
        bindings.append(
            f"Match the color palette and lighting mood of @Image{len(image_urls)}."
        )

    lo, hi = int(cfg.video_min_seconds), int(cfg.video_max_seconds)
    payload: dict = {
        "prompt": " ".join([prompt, *bindings]).strip(),
        "duration": str(max(lo, min(hi, int(round(duration_seconds))))),
        "aspect_ratio": "16:9",
        # Sound is added by the pipeline's own narration/music mix.
        "generate_audio": False,
    }
    if elements:
        payload["elements"] = elements
    if image_urls:
        payload["image_urls"] = image_urls
    if refs.start_frame is not None:
        payload["start_image_url"] = encode(refs.start_frame)
    return payload
