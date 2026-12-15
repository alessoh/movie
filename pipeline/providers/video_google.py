"""Per-shot clip generation on Google's Gemini API (Gemini Omni Flash).

Selected with ``VIDEO_PROVIDER=google``.  Every shot is conditioned on the
same locked reference images as the fal path: each character's portrait and
turnaround sheet, the location plate and the style frame.

Written against Google's "Gemini Omni" documentation
(https://ai.google.dev/gemini-api/docs/omni) as it read in November 2026:

  * ``POST {BASE}/interactions`` with header ``x-goog-api-key``
  * body: ``model``, ``input`` (a list of ``{"type": "image", "data": <base64>,
    "mime_type": ...}`` items followed by one ``{"type": "text", "text": ...}``),
    ``response_format`` (``type`` "video", ``aspect_ratio``, ``resolution``,
    ``delivery``), and ``generation_config.video_config.task``
  * the prompt refers to the images in order as ``<IMAGE_REF_0>``,
    ``<IMAGE_REF_1>``, ...
  * the result is a video item inside ``steps[].content[]`` carrying either
    inline base64 ``data`` or, with ``delivery: "uri"``, a Files API ``uri``
    that is polled until ``ACTIVE`` and then downloaded

Google's earlier Veo 3.1 preview models were shut down on 22 October 2026, so
this adapter does not target them.

OPERATOR VERIFY: this adapter has NOT been run against the live API from this
repository.  The documentation gives no duration parameter (the model chooses
the clip length; over-long clips are trimmed to the plan during assembly) and
no switch to turn generated audio off (``CLIP_AUDIO_VOLUME`` mutes it in the
mix).  Run ``python check_keys.py`` first: it confirms the key works and that
the configured model is offered to it.
"""
from __future__ import annotations

import base64
import mimetypes
import time
from pathlib import Path
from typing import Any, Callable, List, Optional

import httpx

from config import settings

from .base import ClipReferences, ProviderAccountError, VideoProvider

BASE = "https://generativelanguage.googleapis.com/v1beta"
# The documentation's own subject-reference example attaches six images.
MAX_IMAGES = 6
_GENERATE_TIMEOUT = 900.0  # one synchronous generation
_FILE_POLL_TIMEOUT = 600.0
_FILE_POLL_INTERVAL = 4.0


class GoogleVideoProvider(VideoProvider):
    supports_references = True

    def __init__(self, cfg=None) -> None:
        self.cfg = cfg or settings
        self.model = self.cfg.google_video_model
        self.key = self.cfg.google_api_key

    def generate_clip(
        self, prompt, anchor_image, duration_seconds, out_path, references=None
    ) -> Path:
        if not self.key:
            raise RuntimeError("GOOGLE_API_KEY is not set")
        body = build_interaction_body(
            prompt, anchor_image, references, duration_seconds, self.cfg, _encode
        )
        headers = {"x-goog-api-key": self.key, "Content-Type": "application/json"}
        with httpx.Client(timeout=_GENERATE_TIMEOUT) as client:
            resp = client.post(f"{BASE}/interactions", headers=headers, json=body)
            _raise_for_status(resp)
            video = find_video(resp.json())
            if video is None:
                raise RuntimeError(
                    "Google returned no video for this shot: " + _summary(resp.json())
                )
            if video.get("data"):
                Path(out_path).write_bytes(base64.b64decode(video["data"]))
                return Path(out_path)
            return _download_file(client, video["uri"], self.key, Path(out_path))


# --------------------------------------------------------------------------- #
# Request body (pure, unit-tested)
# --------------------------------------------------------------------------- #
def build_interaction_body(
    prompt: str,
    anchor_image: Optional[Path],
    refs: Optional[ClipReferences],
    duration_seconds: int,
    cfg,
    encode: Callable[[Path], dict],
) -> dict:
    images: List[dict] = []
    bindings: List[str] = []

    def attach(path: Path) -> str:
        images.append(encode(Path(path)))
        return f"<IMAGE_REF_{len(images) - 1}>"

    has_refs = refs is not None and (refs.characters or refs.location or refs.style)
    if has_refs:
        # Budget: every character's portrait, the plate and the style frame
        # come first; turnaround sheets fill whatever room is left.
        fixed = len(refs.characters) + bool(refs.location) + bool(refs.style)
        spare = max(0, MAX_IMAGES - fixed)
        for ch in refs.characters:
            tag = attach(ch.front)
            line = f"{tag} is {ch.name}: keep this exact face, hair and wardrobe."
            sheets = [p for p in ch.extra if Path(p).exists()][: 1 if spare > 0 else 0]
            for sheet in sheets:
                spare -= 1
                line += f" {attach(sheet)} shows the same person from other angles."
            bindings.append(line)
        if refs.location is not None:
            bindings.append(f"The setting is the place shown in {attach(refs.location)}.")
        if refs.style is not None:
            bindings.append(
                f"Match the lighting, color palette and texture of {attach(refs.style)}."
            )
        task = "reference_to_video"
    elif anchor_image is not None and Path(anchor_image).exists():
        bindings.append(f"Begin from the image {attach(anchor_image)} and bring it to life.")
        task = "image_to_video"
    else:
        task = "text_to_video"

    text = " ".join(
        [
            prompt,
            *bindings,
            # No duration or audio fields exist, so both are asked for in words.
            f"The shot lasts about {int(round(duration_seconds))} seconds.",
            "Sound: quiet ambient room tone only, no speech and no music.",
        ]
    ).strip()

    return {
        "model": cfg.google_video_model,
        "input": [*images, {"type": "text", "text": text}],
        "response_format": {
            "type": "video",
            "aspect_ratio": "16:9",
            "resolution": cfg.google_video_resolution,
            # Clips exceed the inline payload size the docs warn about.
            "delivery": "uri",
        },
        "generation_config": {"video_config": {"task": task}},
    }


def _encode(path: Path) -> dict:
    mime = mimetypes.guess_type(str(path))[0] or "image/png"
    return {
        "type": "image",
        "data": base64.b64encode(Path(path).read_bytes()).decode(),
        "mime_type": mime,
    }


# --------------------------------------------------------------------------- #
# Response handling
# --------------------------------------------------------------------------- #
def find_video(obj: Any) -> Optional[dict]:
    """Locate the video item anywhere in an interaction response.

    Documented location: ``steps[].content[]`` with ``type`` "video" and either
    ``data`` or ``uri``.  The search is structural so that a renamed wrapper
    (``output_video``, ``outputs``) does not break it.
    """
    if isinstance(obj, dict):
        is_video = obj.get("type") == "video" or str(obj.get("mime_type", "")).startswith("video/")
        if is_video and (obj.get("data") or obj.get("uri")):
            return obj
        for value in obj.values():
            found = find_video(value)
            if found:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = find_video(value)
            if found:
                return found
    return None


def _download_file(client: httpx.Client, uri: str, key: str, out_path: Path) -> Path:
    """Wait for a Files API video to become ACTIVE, then download it."""
    file_id = uri.rstrip("/").split("/")[-1].split(":")[0].split("?")[0]
    headers = {"x-goog-api-key": key}
    deadline = time.monotonic() + _FILE_POLL_TIMEOUT
    while time.monotonic() < deadline:
        meta = client.get(f"{BASE}/files/{file_id}", headers=headers)
        _raise_for_status(meta)
        state = str(meta.json().get("state", "")).upper()
        if state == "ACTIVE":
            break
        if state == "FAILED":
            raise RuntimeError(f"Google reports the video file failed: {_summary(meta.json())}")
        time.sleep(_FILE_POLL_INTERVAL)
    else:
        raise TimeoutError("timed out waiting for Google to finish the video file")

    with client.stream(
        "GET", f"{BASE}/files/{file_id}:download", params={"alt": "media"},
        headers=headers, follow_redirects=True,
    ) as resp:
        if resp.status_code >= 400:
            resp.read()
            _raise_for_status(resp)
        with open(out_path, "wb") as fh:
            for chunk in resp.iter_bytes():
                fh.write(chunk)
    return out_path


def _raise_for_status(resp: httpx.Response) -> None:
    """Raise with Google's own explanation.  Key, permission and billing
    refusals become ``ProviderAccountError`` so the whole job stops at once."""
    if resp.status_code < 400:
        return
    status, message = "", ""
    try:
        err = resp.json().get("error") or {}
        status, message = str(err.get("status", "")), str(err.get("message", ""))
    except Exception:  # noqa: BLE001 - body was not JSON
        message = (resp.text or "")[:300]
    text = f"Google refused the request (HTTP {resp.status_code} {status}): {message[:300]}".strip()
    account = resp.status_code in (401, 403) or "api key" in message.lower() or "billing" in message.lower()
    if account:
        raise ProviderAccountError(text)
    raise RuntimeError(text)


def _summary(data: Any) -> str:
    """A short, key-free description of an unexpected response."""
    if isinstance(data, dict):
        status = data.get("status") or data.get("state")
        err = data.get("error")
        return f"status={status!r}, error={str(err)[:200]!r}, keys={sorted(data)[:8]}"
    return str(data)[:200]
