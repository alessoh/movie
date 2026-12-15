"""Reference-library image generation via the aggregator.

Two endpoints are used:
  * ``IMAGE_MODEL``       text-to-image, for the style frame and front portraits
  * ``IMAGE_EDIT_MODEL``  reference-conditioned, for images that must show the
                          SAME subject or palette again (turnaround sheets,
                          location plates)

Defaults are fal.ai Nano Banana Pro and its ``/edit`` endpoint.  Schema checked
against fal's model pages in December 2026: ``prompt``, ``image_urls`` (edit),
``num_images``, ``aspect_ratio``, ``output_format``; result ``images[].url``.

OPERATOR VERIFY: other model families name fields differently.  Flux models
take ``image_size`` instead of ``aspect_ratio`` (handled below).  For anything
else, adjust ``build_payload``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

from config import settings

from . import _aggregator_client as agg
from .base import ImageProvider


class AggregatorImageProvider(ImageProvider):
    def __init__(self, cfg=None) -> None:
        self.cfg = cfg or settings
        self.model = self.cfg.image_model
        self.edit_model = (self.cfg.image_edit_model or "").strip()
        # Reference conditioning needs an edit endpoint; the Replicate path
        # here only maps the plain text-to-image shape.
        self.supports_references = bool(self.edit_model) and self.cfg.aggregator != "replicate"

    def generate_image(
        self,
        prompt: str,
        out_path: Path,
        reference_images: Optional[Sequence[Path]] = None,
    ) -> Path:
        refs = [Path(p) for p in (reference_images or []) if p and Path(p).exists()]
        use_refs = bool(refs) and self.supports_references
        model = self.edit_model if use_refs else self.model
        payload = build_payload(model, prompt, [agg.image_reference(p) for p in refs] if use_refs else [])
        result = agg.submit_and_wait(model, payload)
        url = agg.extract_url(result, "image")
        if not url:
            raise RuntimeError(f"no image URL in aggregator result: {result}")
        return agg.download(url, out_path)


def build_payload(model: str, prompt: str, image_urls: Sequence[str]) -> dict:
    """Request body for one 16:9 image.  Pure function so it can be tested."""
    payload: dict = {"prompt": prompt, "num_images": 1}
    if "flux" in model.lower():
        payload["image_size"] = "landscape_16_9"
    else:
        payload["aspect_ratio"] = "16:9"
        payload["output_format"] = "png"
    if image_urls:
        payload["image_urls"] = list(image_urls)
    return payload
