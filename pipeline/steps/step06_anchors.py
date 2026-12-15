"""Step 6 - The locked reference library.

Generate, exactly once, every image the film will be conditioned on, and reuse
those same files for every shot:

  * one global style frame
  * per character: a frontal portrait (the identity anchor) and, when the
    image model can be conditioned on references, a turnaround sheet drawn
    FROM that portrait (three-quarter, profile, full body)
  * per location actually used by the shots: an empty plate, no people

Identity then lives in pixels rather than in prose that each clip re-reads
differently.  The portraits also remain the source for the ``hold_still``
fallback in step 7.

Returns a dict:
    {"style": Path|None,
     "characters": {char_id: Path},   # frontal portraits
     "sheets": {char_id: Path},       # turnaround sheets (may be empty)
     "locations": {location_id: Path}}
Generation degrades gracefully: a failed reference is simply omitted.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional

from config import settings
from pipeline.providers.base import ImageProvider, ProviderAccountError

ProgressFn = Callable[[str], None]


def build_anchors(
    image: ImageProvider,
    shot_list: dict,
    work_dir: Path,
    progress: Optional[ProgressFn] = None,
    cfg=None,
) -> Dict[str, object]:
    cfg = cfg or settings
    anchors_dir = work_dir / "anchors"
    anchors_dir.mkdir(parents=True, exist_ok=True)
    style_prompt = shot_list.get("style_prompt", "cinematic, filmic")
    shots = shot_list.get("shots", [])
    can_reference = bool(getattr(image, "supports_references", False))

    def say(msg: str) -> None:
        if progress:
            progress(msg)

    def make(prompt: str, path: Path, label: str, refs: Optional[List[Path]] = None) -> Optional[Path]:
        try:
            image.generate_image(prompt, path, reference_images=refs or None)
            return path
        except ProviderAccountError:
            raise  # no balance / bad key: every later call would fail too
        except Exception as exc:  # noqa: BLE001 - degrade gracefully
            say(f"{label} failed, continuing without it ({exc}).")
            return None

    # --- Style frame -------------------------------------------------------
    say("Designing the overall look")
    style_path = make(
        f"A single frame from a live-action feature film that defines its "
        f"look. {style_prompt}. Shot on real sets, no people, no text, no "
        f"watermark.",
        anchors_dir / "style.png",
        "Style frame",
    )

    # --- Characters: only those who actually appear in a shot ---------------
    # A large cast (a screenplay may have a dozen speakers) gets portraits only
    # for the people seen most; the rest are described in words in each prompt.
    appearances: Dict[str, int] = {}
    for sh in shots:
        for cid in sh.get("character_ids", []):
            appearances[cid] = appearances.get(cid, 0) + 1
    listed = [c for c in shot_list.get("characters", []) if c.get("id") in appearances]
    leads = sorted(listed, key=lambda c: -appearances[c["id"]])[: cfg.max_characters]
    char_map: Dict[str, Path] = {}
    sheet_map: Dict[str, Path] = {}
    for c in leads:
        cid = c.get("id")
        name = c.get("name", cid)
        look = _character_look(c)
        say(f"Designing {name}")
        front = make(
            f"Character reference portrait of {name}: {look}. Facing the camera, "
            f"head and shoulders, neutral expression, plain neutral background, "
            f"even soft light, nothing in the background. {style_prompt}. "
            f"Original costume design: no logos, emblems or insignia from any "
            f"existing film, show or brand. No text.",
            anchors_dir / f"char_{cid}.png",
            f"Portrait for {name}",
        )
        if front is None:
            continue
        char_map[cid] = front
        if can_reference:
            sheet = make(
                f"Character turnaround sheet of the SAME person as the reference "
                f"image, {name}: {look}. Three views side by side on a plain "
                f"neutral background: three-quarter view, side profile, and full "
                f"body standing. Identical face, hair and wardrobe in every view. "
                f"No text, no labels.",
                anchors_dir / f"char_{cid}_sheet.png",
                f"Turnaround sheet for {name}",
                refs=[front],
            )
            if sheet is not None:
                sheet_map[cid] = sheet

    # --- Location plates: most-used locations first -------------------------
    usage: Dict[str, int] = {}
    for sh in shots:
        lid = sh.get("location_id")
        if lid:
            usage[lid] = usage.get(lid, 0) + 1
    loc_by_id = {loc.get("id"): loc for loc in shot_list.get("locations", [])}
    loc_map: Dict[str, Path] = {}
    for lid in sorted(usage, key=lambda k: -usage[k])[: cfg.max_locations]:
        loc = loc_by_id.get(lid)
        if not loc:
            continue
        say(f"Scouting {loc.get('name', lid)}")
        plate = make(
            f"Empty location plate, wide shot, no people: {_location_look(loc)}. "
            f"{style_prompt}. "
            + ("Match the color palette of the reference image. " if can_reference and style_path else "")
            + "No text, no watermark.",
            anchors_dir / f"loc_{lid}.png",
            f"Location plate for {loc.get('name', lid)}",
            refs=[style_path] if (can_reference and style_path) else None,
        )
        if plate is not None:
            loc_map[lid] = plate

    result: Dict[str, object] = {
        "style": style_path,
        "characters": char_map,
        "sheets": sheet_map,
        "locations": loc_map,
    }
    _write_manifest(anchors_dir / "refs.json", result)
    say(
        f"Reference library locked: {len(char_map)} character(s), "
        f"{len(sheet_map)} turnaround sheet(s), {len(loc_map)} location(s)."
    )
    return result


def _character_look(c: dict) -> str:
    parts = [c.get("appearance") or c.get("appearance_prompt") or ""]
    if c.get("appearance") and c.get("wardrobe"):
        parts.append(f"wearing {c['wardrobe']}")
    props = c.get("defining_props") or []
    if props:
        parts.append("with " + ", ".join(props))
    return ", ".join(p.strip().rstrip(".") for p in parts if p and p.strip())


def _location_look(loc: dict) -> str:
    parts = [
        loc.get("description", ""),
        loc.get("time_of_day", ""),
        loc.get("lighting", ""),
        f"palette of {loc['palette']}" if loc.get("palette") else "",
    ]
    return ", ".join(p.strip().rstrip(".") for p in parts if p and p.strip())


def _write_manifest(path: Path, anchors: Dict[str, object]) -> None:
    def name(p) -> Optional[str]:
        return Path(p).name if p else None

    data = {
        "style": name(anchors.get("style")),
        "characters": {k: name(v) for k, v in anchors["characters"].items()},  # type: ignore[union-attr]
        "sheets": {k: name(v) for k, v in anchors["sheets"].items()},  # type: ignore[union-attr]
        "locations": {k: name(v) for k, v in anchors["locations"].items()},  # type: ignore[union-attr]
    }
    try:
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except OSError:
        pass


def anchor_for_shot(shot: dict, anchors: Dict[str, object]) -> Optional[Path]:
    """Pick the best SINGLE seed image for a shot.

    Used by single-image video models and by the ``hold_still`` fallback.  The
    seed frame steers the whole clip, so it must match the framing: a portrait
    makes a person-centric shot coherent, but seeding a wide establishing shot
    from a face makes the model morph that face into the scene.  Establishing
    shots therefore prefer the location plate, then the style frame;
    character/action shots prefer a portrait.
    """
    char_map: Dict[str, Path] = anchors.get("characters", {})  # type: ignore[assignment]
    loc_map: Dict[str, Path] = anchors.get("locations", {}) or {}  # type: ignore[assignment]
    style = anchors.get("style")
    style_path = style if isinstance(style, Path) else None
    plate = loc_map.get(shot.get("location_id"))

    portrait = _first_portrait(shot, char_map)
    if (shot.get("shot_type") or "").lower() == "establishing":
        return plate or style_path or portrait
    return portrait or plate or style_path


def _first_portrait(shot: dict, char_map: Dict[str, Path]) -> Optional[Path]:
    """First available character portrait for the characters in this shot."""
    for cid in shot.get("character_ids", []):
        if cid in char_map:
            return char_map[cid]
    return None
