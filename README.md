# novel-to-movie

Upload a novel, or a **draft still in progress**, and get a short film made of
generated video clips with **consistent characters**, a narrator and a music
bed. Free to the visitor, no login. The operator funds and supplies all API
keys, which live only on the server.

Three design choices define it:

- **A story bible is the film's memory.** The whole draft is read (chapter by
  chapter when it is long) into structured data: characters with appearance,
  wardrobe and voice, locations, the events that actually occur, and real
  dialogue lines. Every later step reads from it.
- **Nothing beyond the written pages is invented.** An unfinished draft becomes
  a **teaser** that stops on the story's open question.
- **Identity lives in images, not prose.** Each character and location is drawn
  once into a locked reference library, and every shot is conditioned on those
  same files.

---

## How it works

A single straight-through pipeline runs automatically once a visitor uploads a
file and presses start:

| Step | Stage | What happens |
|------|-------|--------------|
| 3 | Text extraction | Read .txt / .docx / .pdf into clean plain text (the whole draft) |
| 4a | Story bible | LLM → characters, locations, events, dialogue, draft status (`bible.json`) |
| 4 | Beat sheet | LLM → beats with a screen-time budget, by bible id (`beats.json`) |
| 5 | Shot list | LLM → validated shot list with scenes and camera language (`shot_list.json`) |
| 6 | Reference library | Style frame, portrait + turnaround sheet per character, plate per location |
| 7 | Clips | One clip per shot, conditioned on the locked references |
| 8 | Narration | One narrator line per shot (single voice) |
| 9 | Music | One background score for the whole film |
| 10 | Assembly | Hard cuts inside a scene, dissolves between scenes, ducked music, loudnorm → MP4 |

Steps 11–12 (progress reporting and delivery/cleanup) wrap the run.

Every stage **degrades gracefully** so the job always ends with a finished
movie or a clear terminal error, and never waits for a human (see
[Graceful degradation](#graceful-degradation)).

---

## Quick start

### 1. Install

**macOS / Linux**

```bash
# System dependency: FFmpeg must be on PATH.
#   macOS:   brew install ffmpeg
#   Ubuntu:  sudo apt-get install -y ffmpeg

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

**Windows (PowerShell)**

```powershell
# System dependency: FFmpeg must be on PATH. Install it with one of:
#   winget install --id=Gyan.FFmpeg -e
#   choco install ffmpeg
# (or download from https://www.gyan.dev/ffmpeg/builds/ and add the bin\
#  folder to your PATH). Verify with:  ffmpeg -version

py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

> If PowerShell blocks the activation script with a "running scripts is
> disabled" error, run once:
> `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`

**Windows (Command Prompt / cmd.exe)**

```bat
:: Install FFmpeg as above (winget install --id=Gyan.FFmpeg -e), then:
py -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
copy .env.example .env
```

On Windows, set `RUN_MODE` per command instead of the inline `RUN_MODE=mock`
prefix used in the examples below:

```powershell
# PowerShell
$env:RUN_MODE = "mock"; python -m pytest tests/ -s
$env:RUN_MODE = "mock"; python main.py
```

```bat
:: Command Prompt
set RUN_MODE=mock && python -m pytest tests/ -s
set RUN_MODE=mock && python main.py
```

### 2. Run the free mock test first (no keys, no cost)

Mock mode replaces every provider with a local generator that produces real but
trivial media, so the whole pipeline + assembly + UI run end to end in seconds:

```bash
RUN_MODE=mock python -m pytest tests/ -s
```

This asserts a valid, non-empty MP4 with a real duration is produced.

### 3. Start the service — the single command

```bash
RUN_MODE=mock python main.py
```

Open <http://localhost:8000>, upload `tests/sample_novel.txt`, press
**Make my movie**, and watch live progress through to an inline player and a
download button. (Drop the `RUN_MODE=mock` prefix once your real keys are set in
`.env` — `RUN_MODE` defaults to `real` there.)

---

## Mock vs. real mode

- **`RUN_MODE=mock`** — all providers are mocked. No keys required, no API
  calls, no cost. Use it to exercise orchestration, progress, assembly, and the
  UI. The included test runs in this mode.
- **`RUN_MODE=real`** — uses the configured providers. Required keys are checked
  at startup and the server **fails fast** with a readable error if any are
  missing.

### Choosing the language model

The LLM passes (condensation + shot list) sit behind a swappable adapter.
Set `LLM_PROVIDER` and the matching key + model id:

| `LLM_PROVIDER` | Key | Example `LLM_MODEL` |
|----------------|-----|---------------------|
| `anthropic` (default) | `ANTHROPIC_API_KEY` | `claude-sonnet-5-5` |
| `gemini` | `GEMINI_API_KEY` | check Google's current model list |
| `openai` | `OPENAI_API_KEY` | check OpenAI's current model list |

Only the key for the selected provider is required. The OpenAI adapter also
accepts `OPENAI_BASE_URL` for OpenAI-compatible gateways (Azure, OpenRouter, a
local server). Adding another vendor is one new adapter implementing
`LLMProvider` plus one line in `pipeline/providers/__init__.py` — no pipeline
step changes.

Only switch to real mode after the mock test passes.

### Character consistency: how shots are conditioned

| `VIDEO_MODEL` kind | What each shot receives | Fallback mechanism |
|--------------------|-------------------------|--------------------|
| Reference-to-video (default: fal Kling O3) | Up to `VIDEO_MAX_REFERENCES` images: each character in the shot (portrait + turnaround sheet), the location plate, the style frame | none needed |
| Single-image image-to-video | One seed image | Within a scene, each shot starts from the previous shot's last frame (`VIDEO_CHAIN_FRAMES`) |

`VIDEO_REFERENCE_MODE=auto` picks the first row when the model id contains
`reference-to-video`; set `elements` or `single` to force either.

**Cost at the defaults** (list prices on fal's model pages, December 2026;
re-check before a run): Kling O3 standard reference-to-video is $0.084 per
second without audio, so a 120-second film is about $10 of video. Nano Banana
Pro is $0.15 per image, and a film needs at most 15 reference images (1 style
frame, 2 per character for up to 4 characters, up to 6 location plates), about
$2.25. Unused characters and locations are never drawn.

### Unfinished drafts and the ending

`ENDING_MODE=teaser` (default) always ends on the story's open question.
`ENDING_MODE=auto` tells the full arc when the bible judges the draft finished
and falls back to a teaser when it does not. In both modes the beat sheet may
use only events recorded in the bible.

---

## Environment variables

All configuration lives in `.env` (copy from `.env.example`). Keys are read
**only** through `config.py` and are never sent to the browser.

| Variable | Meaning |
|----------|---------|
| `ANTHROPIC_API_KEY` | Claude key for the LLM passes |
| `AGGREGATOR_API_KEY` | Key for the image/video/music aggregator (fal.ai or Replicate) |
| `ELEVENLABS_API_KEY` | ElevenLabs key for narration |
| `LLM_PROVIDER` / `IMAGE_PROVIDER` / `VIDEO_PROVIDER` / `TTS_PROVIDER` / `MUSIC_PROVIDER` | Adapter selection |
| `AGGREGATOR` | `fal` (default) or `replicate` |
| `LLM_MODEL` / `IMAGE_MODEL` / `IMAGE_EDIT_MODEL` / `VIDEO_MODEL` / `MUSIC_MODEL` / `TTS_VOICE_ID` | Model identifiers (configurable, not hardcoded) |
| `VIDEO_REFERENCE_MODE` / `VIDEO_MAX_REFERENCES` / `VIDEO_CHAIN_FRAMES` | How clips are conditioned on the reference library |
| `VIDEO_MIN_SECONDS` / `VIDEO_MAX_SECONDS` | Clip-length bounds the video model accepts |
| `ENDING_MODE` | `teaser` (default) or `auto` |
| `LLM_CONTEXT_CHARS` | Largest manuscript slice per LLM call; longer drafts are read in parts |
| `MAX_CHARACTERS` / `MAX_LOCATIONS` | Size of the cast and location list |
| `TARGET_DURATION_SECONDS` / `SHOT_COUNT` / `SHOT_LENGTH_SECONDS` | Movie shape (`SHOT_LENGTH_SECONDS` is the average; beats are budgeted individually) |
| `MAX_RETRIES_PER_SHOT` | Retries per provider call before fallback |
| `MAX_MOVIES_PER_SESSION` | Per-session quota (default 1) |
| `FAILED_SHOT_FALLBACK` | `hold_still` (default) or `drop_shot` |
| `SESSION_TTL_MINUTES` | How long session files live before the sweep deletes them |
| `MAX_UPLOAD_MB` | Upload size cap |
| `RUN_MODE` | `real` or `mock` |
| `PORT` / `HOST` | Where the server listens |

These are the operator-wide **defaults**. A visitor can override several of
them per movie via the **Advanced settings** panel (below).

---

## Per-job controls (Advanced settings)

Before pressing **Make my movie**, the visitor can open **Advanced settings**
to tune one movie without touching `.env`:

- **Movie length** (30 s – 5 min) — a slider that sets how long the finished
  film runs. Leave **Number of shots** blank and the server auto-fits the shot
  count to this length at the chosen seconds-per-shot.
- **Number of shots** (6–20) and **seconds per shot** (4–10) — the movie shape.
  An explicit shot count overrides the length-based auto-fit.
- **Ending** — teaser, or auto (full arc only if the draft is finished).
- **Visual style** — free-text direction woven into the style + every shot
  prompt (e.g. "moody noir, neon-lit, watercolor").
- **Background music volume** (0–100%) — a slider for how loud the ducked score
  sits under the narration. 0% drops the music entirely.
- **Narrator voice ID** — override `TTS_VOICE_ID` for this movie.
- **Music model** and **video model** — swap models per movie.

Blanks fall back to the operator defaults, and the server bounds the numeric
values. No keys are ever involved — the UI pre-fills only non-secret defaults
from `GET /api/config`, and overrides ride along with `POST /api/start`.

Every run also writes a timestamped **`storage/sessions/<token>/log.txt`** with
the chosen settings and every progress/degradation message, so you have a
persistent record after the movie finishes (it's deleted with the session on
the TTL sweep).

---

## Graceful degradation

The job always reaches a finished movie or a clear terminal error:

- Every provider call retries a bounded number of times with short backoff.
- A **shot** that still fails → `hold_still` substitutes a held still from its
  anchor image (preserving narration alignment), or `drop_shot` removes the shot.
- A **narration** line that fails → that shot plays with no narration.
- The **music** track that fails → the film plays with no score.
- A **reference image** that fails → it is omitted and the shot uses the rest.
- One unreadable **part of a long draft** → skipped with a log line.
- A **malformed LLM plan** (bible, beats or shot list) → one repair attempt; if it still fails, the job
  stops with a terminal error **before any paid video work**, so money is never
  spent on a broken plan.

Every degradation is recorded in the session message log.

---

## Security & cost guardrails

- No login, no account — each visit is an anonymous random token.
- API keys are server-side environment variables only; they never appear in
  client code or responses.
- A per-session quota caps each visit to one movie and bounds retries, so a
  public free page cannot run up an unbounded bill.
- Session working folders (uploads + intermediate assets) are deleted on a timer
  (`SESSION_TTL_MINUTES`), since there is no account to keep them in.

---

## Project layout

```
novel-to-movie/
  main.py                 FastAPI app: routes, SSE progress, static, delivery, cleanup
  config.py               Single ingress for all keys + tunables
  pipeline/
    orchestrator.py       Runs steps 3–10, emits progress, owns fallbacks
    state.py              In-memory session store (+ optional SQLite mirror)
    ffmpeg_utils.py       FFmpeg/FFprobe wrappers
    llm_json.py           Parse + validate + one-repair helper for JSON LLM passes
    steps/                step03_extract, step04a_bible, step04_condense … step10_assemble
    providers/            base interfaces + anthropic / aggregator / elevenlabs / mock
  web/                    index.html, style.css, app.js (single light-mode page)
  storage/sessions/       per-session working folders (gitignored)
  tests/                  sample_novel.txt, end-to-end mock test, adaptation + reference unit tests
```

---

## Operator: verify before going live

The real provider adapters are written against each service's documented
interface, but the exact model ids and a few request/response field names shift
over time. Each real adapter carries an `OPERATOR VERIFY` note describing what to
confirm against current docs:

- `providers/llm_anthropic.py` — endpoint, `anthropic-version`, `LLM_MODEL`.
- `providers/_aggregator_client.py` — base URLs, auth header, and whether your
  models accept base64 `data:` URIs for image inputs (`image_reference`). fal's
  pages for the default models document those fields only as URLs.
- `providers/images_aggregator.py`, `video_aggregator.py` — request bodies were
  written against fal's published schemas for Nano Banana Pro and Kling O3
  reference-to-video (December 2026) and are covered by unit tests, but they
  have **not been run against the live API from this repository**. Do one
  short real run (set **Movie length** to 30 s) before a full film.
- `providers/music_aggregator.py` — the model's input schema.
- `providers/tts_elevenlabs.py` — **replace `TTS_VOICE_ID`** with a real voice id
  and confirm the TTS `model_id`.

Until those are confirmed, the entire system remains fully exercisable through
mock mode.
