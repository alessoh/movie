# novel-to-movie — Upgrade Roadmap

*Review + upgrade plan for `alessoh/movie`. Prepared Nov 2026.*

This maps concrete upgrades onto the **current** codebase (as reviewed: `step04_condense.py`
through `step10_assemble.py`, the provider adapters, framing-aware anchors, per-job
settings, `log.txt`). It leads with durable *techniques* and treats specific *model names*
as replaceable — the AI-video market is moving faster than its own documentation, so every
model/price below should be re-confirmed on the provider's live page at build time.

> **Status, December 2026.** Implemented: story bible with chapter-by-chapter
> reading (§B1), beat sheet with a screen-time budget (§B2), bible-driven clip
> prompts (§B4), character sheets and a locked reference library (§A1, §A3),
> multi-reference video (§A2), scene grouping, intra-scene frame chaining as the
> single-image fallback, camera-language fields, variable pacing, and
> cut-versus-dissolve transitions (§C). Also new and not in this document:
> draft-status detection with a teaser ending for unfinished drafts, and a
> `dialogue` field on shots that carries real lines for the lip-sync stage.
> First live run, 13 December 2026: characters and the main set held across
> shots, but the film looked sterile, crowded and presentational, and ran 47 s
> for a 30 s request. Fixed on 15 December: cinematic house style, staging and
> framing rules, exact running time, stop-on-failure, kept run records, and a
> second video service (Google Gemini Omni Flash, not yet run live).
> Screenplay mode added 15 December (not in this document's original plan):
> exact script parsing, a cut that keeps selected exchanges word for word,
> per-character ElevenLabs voices, and dialogue staged away from lips. This
> delivers the character-voice part of §D without lip sync.
> Still open: continuity-critic pass (§B3), color-match pass (§C), ambient
> audio and character voices (§D), storyboard approval (§E), per-shot model
> routing (§F), production hardening (§G).

---

## 1. Where the project stands

**What's genuinely strong (keep it):**

- A clean **straight-through pipeline** with a single source of truth (the shot-list JSON).
- **Provider-adapter** architecture — swapping a model is one config line, not a rewrite.
- **Validate-before-spend**: the plan is checked before any paid video work. This is a named
  industry best practice (failed renders that still bill are a real cost trap).
- **Graceful degradation** (hold_still / drop_shot, optional narration/music).
- **Mock mode** + end-to-end test — rare and valuable for a generative pipeline.
- Recent wins already in: `shot_type` classification, framing-aware anchor seeding,
  per-job controls, persistent `log.txt`.

**The quality ceiling, and why it exists:**

| # | Limitation | Root cause in the code |
|---|------------|------------------------|
| 1 | Characters drift shot-to-shot | Each clip is conditioned on **one** image (portrait *or* style frame) with identity pushed through text; no multi-reference, no character sheet, no locked reference set |
| 2 | Continuity is accidental | `condense()` is a **single flat pass** to ~15 beats; no story bible / world-state (locations, wardrobe, props, time-of-day) carried across shots |
| 3 | "Slideshow" feel | Shots are generated **independently**; no shot-to-shot frame chaining, no camera language, no color match |
| 4 | Emotional range capped | Narration-only (a *correct* default) with no diegetic/ambient audio layer |
| 5 | No human in the loop | You can't preview a storyboard, reject a bad shot, or regenerate before paying for video |
| 6 | Not production-grade | In-memory jobs, single process, no queue/accounts/persistence beyond TTL |
| 7 | Repo hygiene | `your-movie4.mp4` and a novel `.txt` are committed; should be gitignored |

Independent benchmarks agree on the hard truth: **cross-shot character consistency has the
lowest ceiling of any current capability** — every model drifts. So the goal isn't a perfect
model; it's a pipeline that *locks references, tracks state, and culls in the edit.*

---

## 2. The single highest-leverage change

**Multi-reference conditioning + a story bible.** Today identity and continuity live in
free text. Move them into **persistent image references and a structured world-state** that
every shot reads from. This one shift addresses limitations 1–3 at once and is the backbone
everything else hangs on. Details in §3A and §3B.

---

## 3. Upgrade themes

Each theme: *problem → approach → concrete code change → impact/effort.*

### A. Visual consistency (biggest faithfulness win)

- **Problem:** one portrait, single-image i2v, identity-by-text.
- **Approach:**
  1. **Character sheet, not a portrait.** In `step06_anchors.py`, replace the single
     `char_{cid}.png` with a multi-angle sheet (front / three-quarter / profile / full-body)
     generated in one pass. Multi-view references hold identity far better than one front shot.
  2. **Multi-image reference-to-video.** In `video_aggregator.py`, change the payload from a
     single `image_url` to a **list** of references: the character sheet **+** the global style
     frame **+** a per-scene location plate. Switch the default from single-image Kling i2v to a
     reference-to-video endpoint (see §F).
  3. **Locked reference library.** Generate each character/location/prop reference **once** and
     reuse the exact same asset across every shot (fixed seeds where supported).
- **Code:** `step06_anchors.py` (sheet generation), `images_aggregator.py` (multi-image
  output), `video_aggregator.py` (`image_url` → `reference_images[]`), shot schema gains
  `location_id` / `props[]`.
- **Impact: very high. Effort: medium.** *Do this first.*

### B. Smarter adaptation (story bible + decomposed condensation)

- **Problem:** single flat LLM pass; no continuity memory.
- **Approach:**
  1. **Add a `story_bible` to `PipelineState`**, built at condense time and threaded through
     shotlist → anchors → clips:
     ```
     { characters: { c1: { appearance, wardrobe, defining_props } },
       locations:  { loc1: { description, time_of_day, lighting, palette } },
       props:      { p1: {...} },
       continuity: { per-beat deltas: who's present, where, time, wardrobe } }
     ```
     Static memory (who/what/world rules) vs dynamic memory (evolving state per beat) — the
     split used by current long-form-generation research (CoRRPUS / SCORE / ConWriter).
  2. **Decompose condensation.** Insert a stage between extract and condense: build a
     **beat sheet with a screen-time budget** (seconds per beat, not pages), so the fixed
     ~120 s is allocated deliberately (resolution beats get more time). Then expand beats → shots.
  3. **Continuity-critic pass.** Before spending on video, run one LLM diff of each shot's
     implied state against the bible to catch wardrobe/prop/location flips — reuse the exact
     *validate-before-spend* pattern already in `step05`.
  4. `build_clip_prompt` pulls the **scene's** location + **each present character's**
     wardrobe/props from the bible, not just a character `appearance_prompt`.
- **Code:** new `step04b_bible.py` (or extend `step04`), `state.py` (bible field), `step05`
  schema + prompt, a small continuity-critic step before `step07`.
- **Impact: high. Effort: medium-high.**

### C. Anti-slideshow editing & cinematography

- **Group shots into scenes** (same location/time). Chain only *within* a scene; cut *between*.
- **Last-frame → first-frame chaining within a scene.** Extract shot *n*'s final frame (FFmpeg —
  already wrapped) and pass it as shot *n+1*'s start frame. Kills the hard identity/lighting jump
  at cuts. (Combine with §A multi-ref — chaining alone still drifts.)
- **Camera language in the shot list:** add `shot_size` (ECU/CU/MS/WS), `angle`, `camera_move`
  (static/push-in/pan/handheld); render into the clip prompt. Alternate static/moving and
  wide/close so every clip isn't the same slow 5-second drift.
- **Color-consistency pass** in `step10_assemble.py`: a shared LUT / `colormatch` to the
  style-frame palette before loudnorm. ~1% color variance between clips reads as "off."
- **Variable pacing:** relax the fixed 5/10 s; let beat weight (from §B) drive shot length and
  cut rhythm. Don't end clips mid-motion.
- **Transitions:** hard cuts within a scene + crossfade/dissolve between scenes beats uniform
  crossfades everywhere.
- **Code:** new pre-concat chaining step, `step05` camera fields, `step10` color pass.
- **Impact: high. Effort: medium.**

### D. Audio

- **Keep narration-only as the default** — it's the right call for a 2-minute, 100:1 compression,
  no-casting auto-pipeline, and the field agrees (long dialogue clips break shot-chaining).
- **Cheap, high-value add:** layer **native diegetic/ambient audio** (room tone, sea, footsteps)
  from the video model *under* the narration bed. `step10` already ducks music — add a low ambient
  layer for a real production-value bump at near-zero complexity.
- **Optional future:** per-character voices via ElevenLabs v3 Text-to-Dialogue, or native-audio
  video models (Veo/Kling/Seedance now generate lip-synced speech in one pass) — only if you move
  beyond pure narration.
- **Impact: medium. Effort: low (ambient) → high (dialogue).**

### E. Storyboard-first, human-in-the-loop workflow

- **Problem:** you pay for 15 video clips sight-unseen.
- **Approach:** after the shot list + anchors, render **cheap keyframe stills** for all shots and
  show them as a storyboard. Let the user **approve / tweak / regenerate** per shot *before* any
  video spend. Mirrors LTX Studio / Google Flow / Sora storyboard — the dominant pro workflow.
- **Code:** a new phase + endpoints (`/api/storyboard/{token}`, per-shot regenerate), a storyboard
  view in `web/`. Fits your existing SSE/progress model.
- **Impact: high (quality + cost control + UX). Effort: medium-high.**

### F. Model strategy (current landscape — verify at build time)

The big 2025→2026 shift: **leading video models now generate synchronized native audio in one
pass**, and **OpenAI's Sora 2 API was shut down (24 Sep 2026)** — do not depend on it.

- **Route per shot** instead of one model for everything:
  - Character/dialogue, multi-shot scenes → **Kling 3.0** or **ByteDance Seedance 2.5**
    (native audio, multi-shot, best cross-shot consistency; Seedance also has the longest native
    take, ~30 s).
  - Cinematic / establishing / environment → **Google Veo 3.1** (reference-to-video "Ingredients"
    for character carry-over + scene extension; strongest cinematography).
  - Budget bulk coverage / 4K inserts → **Alibaba Wan 2.5** or **Lightricks LTX-2.5** (cheap,
    native audio; LTX is the self-host-friendly open-weight option).
- **Keyframes / character sheets:** **Nano Banana Pro (Gemini 3 Pro Image)** or **Seedream 4.5**
  (multi-character, many refs); **Flux Kontext / Flux 2** for strict identity-lock and self-hosting;
  **Ideogram** for text-in-image (signage, titles, props). Avoid Midjourney as an automated step —
  no public API.
- Your adapter architecture already makes per-shot routing a small change: add a model field per
  shot and pick the endpoint in `video_aggregator`.
- **Verify before coding:** per-second prices (all from secondary sources), Veo reference-image
  cap (3 vs 7), exact fal endpoints for Kling 3.0 / Seedance 2.5, Seedance resolution + any US
  face-generation restrictions, and which models accept first+last vs first-only frames.

### G. Production hardening & housekeeping

- **Housekeeping now (5 min):** gitignore and `git rm --cached` the committed `*.mp4` and stray
  novel `.txt`; keep only `tests/sample_novel.txt`.
- **Job queue:** move the background thread to a real queue (RQ/Celery + Redis, or a managed
  worker) so jobs survive restarts and scale. The orchestrator was deliberately written to allow
  this without rewriting steps.
- **Persistence:** store job state + outputs durably (SQLite/Postgres + object storage) instead of
  in-memory + TTL delete.
- **Accounts & cost controls** (if public): light auth, per-user quotas, a hard per-movie spend cap,
  and a dry-run cost estimate shown before "Make my movie."
- **Deploy:** containerize; split the FastAPI web tier from GPU/worker tier; host behind a CDN.
- **Observability:** the `log.txt` is a good start — add structured per-shot cost/latency logging.

---

## 4. Suggested sequencing

**Phase 0 — Housekeeping & quick wins (hours):** repo cleanup; native ambient-audio layer (§D);
color-match pass (§C). Low risk, immediate polish.

**Phase 1 — Consistency foundation (the core upgrade):** story bible in state (§B1); character
sheets (§A1); multi-reference reference-to-video (§A2) + per-shot model routing (§F). This is
where faithfulness jumps.

**Phase 2 — Cinematic editing:** scene grouping + intra-scene frame chaining; camera-language
fields; variable pacing (§C). Decomposed condensation + screen-time budget + continuity critic (§B2–B4).

**Phase 3 — Workflow:** storyboard-first approval loop with per-shot regenerate (§E). Biggest UX
and cost-control gain; depends on Phase 1 keyframes.

**Phase 4 — Scale & product:** queue, persistence, accounts, spend caps, deploy (§G). Optional
dialogue/voice path (§D).

---

## 5. Durable vs. check-at-build-time

**Treat as durable (won't go stale):** multi-reference conditioning, story-bible/world-state
tracking, decomposed adaptation with a screen-time budget, intra-scene frame chaining, color-match,
camera language, storyboard-first approval, validate-before-spend, graceful degradation.

**Re-confirm at implementation time (moves monthly):** every specific model name, version,
reference-image cap, native-audio support, exact aggregator endpoint, and per-second price in §F.

---

## 6. Risks & honest caveats

- **Identity drift has a hard ceiling** — no current model holds a face across many separate clips
  without curated references + editorial culling (one cited production kept 41 of 164 clips). Plan
  for per-shot QA / regeneration, not model perfection.
- **Cost scales fast** — native-audio models are pricier per second; per-shot routing and the
  storyboard approval gate are your main cost controls.
- **Model churn** — build against the adapter interface (you already do) and keep model ids in
  config so a model swap stays a one-line change.
- **Scope discipline** — even Fable's Showrunner concedes AI can't sustain a story past ~one
  episode. Your aggressive-condensation, single-arc design is *correct*; these upgrades deepen
  faithfulness within that scope rather than chasing feature-length.
