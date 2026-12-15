# novel-to-movie

Upload a novel, a **draft still in progress**, or a **screenplay**, and get a
short film made of generated video clips with **consistent characters** and a
music bed. Free to the visitor, no login. The operator funds and supplies all
API keys, which live only on the server.

There are two ways a source is filmed, chosen automatically or under
**Advanced settings → Source type**:

| Source type | How the story is told | Sound |
|-------------|-----------------------|-------|
| **Novel** | The draft is condensed into beats; nothing beyond the written pages is invented | One narrator |
| **Screenplay** | Scenes are filmed in script order; selected exchanges are kept **word for word** | Each character speaks in their own voice; no narrator |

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

The server prints `http://0.0.0.0:8000`; on Windows that address does not open
in a browser, so use `localhost`.

Open <http://localhost:8000>, upload `tests/sample_novel.txt`, press
**Make my movie**, and watch live progress through to an inline player and a
download button. (Drop the `RUN_MODE=mock` prefix once your real keys are set in
`.env` — `RUN_MODE` defaults to `real` there.)

Reload the browser tab every time you restart `python main.py`. Sessions live in
memory, so a tab left open from before a restart refers to a session that no
longer exists (the page now says so instead of waiting at 0%).

### 4. Check your keys before the first real run

```bash
python check_keys.py
```

It records two words with ElevenLabs in the default voice and in every
`VOICE_MAP` voice, and tries to list the account's voices, so a key that lacks
Text to Speech or Voices access is caught before a film is started.
It also sends one tiny request with the Anthropic key in `.env` (and with any
different key found in the operating system), prints `WORKS` or Anthropic's own
reason, and shows only the last four characters of each key. With
`VIDEO_PROVIDER=google` it also confirms, free of charge, that the Google key
works and that `GOOGLE_VIDEO_MODEL` is offered to it.

Three key problems this catches, all met in practice:

- **A stale key in the operating system.** Other tools often leave an
  `ANTHROPIC_API_KEY` in Windows or the shell. API keys in `.env` now take
  precedence over those, and startup prints which key is in use.
- **A key from the wrong organization.** Credit belongs to the organization a
  key was created in; "credit balance is too low" with money on the account
  means the key is from somewhere else.
- **An organization-scoped key.** In the Claude Console's Create API key form,
  choose **Scope: Default workspace**. A key scoped to "Organization" is refused
  with "not scoped to a workspace".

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

### Choosing the video service

| `VIDEO_PROVIDER` | Model setting | Key | Status |
|------------------|---------------|-----|--------|
| `aggregator` (default) | `VIDEO_MODEL` (fal Kling O3 reference-to-video) | `AGGREGATOR_API_KEY` | Run live on 13 December 2026 |
| `google` | `GOOGLE_VIDEO_MODEL` (`gemini-omni-1.1-flash`) | `GOOGLE_API_KEY` (falls back to `GEMINI_API_KEY`) | Written from Google's documentation; **not yet run live** |

Both receive the same locked reference images. The Google adapter targets the
Gemini API's Interactions endpoint and Gemini Omni Flash, because Google shut
down the Veo 3.1 preview models on 22 October 2026. Google's documentation gives
that model no duration setting and no switch for generated sound, so clips
longer than planned are trimmed during assembly, and a clip's own sound is
muted unless you raise `CLIP_AUDIO_VOLUME`. Reference images are still drawn by
`IMAGE_MODEL` on fal, so `AGGREGATOR_API_KEY` is needed either way.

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

### The look, the staging and the running time

The first live film was consistent but looked like a bright corporate render,
filled the bridge with rows of identical extras, and had characters speaking to
the camera. Three things now prevent that:

- **House style.** When the visitor gives no style guidance, `HOUSE_STYLE`
  supplies a cinematic default (low-key lighting, shallow focus, restrained
  palette, film grain). The visitor's own guidance replaces it; a blank
  `HOUSE_STYLE` disables it.
- **Staging rules.** The shot list must keep at least half its shots medium or
  closer, frame only the named characters, keep people out of exterior shots,
  and never have anyone address the camera. The planner then enforces the
  framing itself: a character shot is never wide, only a scene's first shot may
  be an establishing wide, and surplus wides are pulled in to medium. Every clip
  prompt ends with the same rules, including closed mouths unless the shot
  carries a line of dialogue.
- **Exact length.** The movie length the visitor picks is the total the shots
  are fitted to (30 seconds is six shots averaging five seconds). Clips that
  come back longer than planned are trimmed.

### Screenplay mode

A file is read as a screenplay when it has scene headings (`INT.` / `EXT.`) and
cued dialogue; `SOURCE_MODE` or the **Source type** control can force either
reading. In this mode steps 4a, 4, 5 and 8 are replaced:

| Step | Stage | What happens |
|------|-------|--------------|
| 4s | Parse | Scenes, action and dialogue are read exactly, with no language model. Each line gets an id |
| 4s | Design | LLM describes every speaking character and each location from the script's action lines |
| 4s | Cut | LLM picks scenes and exchanges to fit the running time and frames each shot, naming dialogue **only by line id** |
| 8s | Voices | Each character is cast to a voice; kept lines are recorded before filming, and each exchange's length sets its shot's length |

Three properties follow from that design:

- **The words are the writer's.** The spoken text is copied from the parsed
  script by id, so the model can choose and omit lines but cannot reword one. A
  cut that names an unknown line, repeats one, or goes out of order is rejected
  before any money is spent.
- **Lips are never the focus.** Voices are recorded separately and are not
  lip-synced, so every dialogue shot is staged on the listener, over the
  speaker's shoulder, across the room, or on hands and objects. The planner
  enforces this: two speakers in one shot become a wide, and a speaker alone in
  frame becomes an insert.
- **A shorter film is a selection, not a summary.** At about 2.4 words a second
  the log reports how long every line would take, and the cut keeps roughly 60%
  of the chosen running time for speech.

**Voices.** Casting uses the voices in your ElevenLabs account
(`GET /v2/voices`), matched to each character's described voice by the language
model, with a deterministic fallback by gender. Pin any character with
`VOICE_MAP=GALLANT=<voice id>,NEUMANN=<voice id>`. If the account's voices
cannot be listed, every character uses `TTS_VOICE_ID` and the log says so. The
cast is saved as `voices.json`.

**Portraits.** A script may have a dozen speakers. Reference portraits go to the
`MAX_CHARACTERS` people seen most in the cut; the others are described in words
in each prompt.

**Plain-text exports.** Scripts exported without indentation run a speech
straight into the next action line. The parser separates them (see
`pipeline/screenplay.py`); scripts with a blank line after each speech need no
such handling. `.txt` gives the most reliable result.

Not built yet: lip-synced close-ups, subtitles, and ambient sound.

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
| `GOOGLE_API_KEY` | Google key, only for `VIDEO_PROVIDER=google` |
| `VIDEO_PROVIDER` | `aggregator` (default) or `google` |
| `GOOGLE_VIDEO_MODEL` / `GOOGLE_VIDEO_RESOLUTION` | Google video model id and `360p`/`720p`/`1080p`/`4k` |
| `HOUSE_STYLE` | Default visual direction when the visitor gives none |
| `CLIP_AUDIO_VOLUME` | 0 to 1; how loud a clip's own generated sound is (default 0, muted) |
| `KEEP_RUN_RECORDS` | Keep each run's log and planning files in `run_history/` (default true) |
| `LLM_PROVIDER` | `anthropic` (default), `gemini` or `openai` |
| `AGGREGATOR` | `fal` (default) or `replicate` |
| `LLM_MODEL` / `IMAGE_MODEL` / `IMAGE_EDIT_MODEL` / `VIDEO_MODEL` / `MUSIC_MODEL` / `TTS_VOICE_ID` | Model identifiers (configurable, not hardcoded) |
| `VIDEO_REFERENCE_MODE` / `VIDEO_MAX_REFERENCES` / `VIDEO_CHAIN_FRAMES` | How clips are conditioned on the reference library |
| `VIDEO_MIN_SECONDS` / `VIDEO_MAX_SECONDS` | Clip-length bounds the video model accepts |
| `SOURCE_MODE` | `auto` (default), `novel` or `screenplay` |
| `VOICE_MAP` | Fixed voices for screenplay films: `CUE=<voice id>,CUE=<voice id>` |
| `ENDING_MODE` | `teaser` (default) or `auto`; novels only |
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
- **Source type** — auto-detect, novel (narrated) or screenplay (characters speak).
- **Ending** — teaser, or auto (full arc only if the draft is finished). Novels only.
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

## Graceful degradation, and when the job stops instead

The job always reaches a finished movie or a clear terminal error. It stops at
once, with the service's own explanation on the page, when continuing could
only waste money:

- **An account refusal** from fal or Google (no balance, locked account,
  rejected key, billing not enabled) ends the job on that call.
- **The first three shots all failing**, or **more than half the shots
  failing**, ends the job. A film of held stills is never presented as finished.

- **The speech service failing its voice check.** Every job begins by recording
  two words, before the language model or anything else is called. If
  ElevenLabs refuses (a key without Text to Speech access, no credits, an
  invalid default voice), the job ends there and nothing is charged.
- **Lines that cannot be recorded** in a screenplay film. Voices are recorded
  before any image or video is made; if more than a fifth of the lines fail,
  the job ends with the reason. A cast voice that fails is retried in the
  default voice first.

Short of that, single failures degrade gracefully:

- Every provider call retries a bounded number of times with short backoff.
- A **shot** that still fails → `hold_still` substitutes a held still from its
  anchor image (preserving narration alignment), or `drop_shot` removes the shot.
- A **narration** line that fails → that shot plays with no narration.
- A **dialogue line** that cannot be recorded → it is left out of its shot and logged.
- A spoken line that **outlasts its clip** → the clip's last frame is held (up to
  4 s) so the line is never cut off.
- The **music** track that fails → the film plays with no score.

**Music.** The score request is written in musical terms only: the planner
supplies a composer's brief (`music_prompt`), and the film's visual style is
never sent to the music model, because words such as "film grain" can come back
as noise. Silence is trimmed from the ends of the track and short fades are
added, so looping it under a longer film leaves no dead air.

- A **reference image** that fails → it is omitted and the shot uses the rest.
- One unreadable **part of a long draft** → skipped with a log line.
- A **malformed LLM plan** (bible, beats or shot list) → one repair attempt; if it still fails, the job
  stops with a terminal error **before any paid video work**, so money is never
  spent on a broken plan.

Every degradation is recorded in the session message log. The log, the story
bible, the beat sheet and the shot list of each run are also copied to
`run_history/<date-time>/`, where they outlive the session's one-hour cleanup.
No manuscript text or media is kept there.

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
    screenplay.py         Exact screenplay parser (scenes, action, dialogue by line id)
    steps/                step03_extract, step04a_bible, step04_condense … step10_assemble;
                          step04s_screenplay and step08s_dialogue for screenplay films
    providers/            base interfaces + anthropic / aggregator / elevenlabs / mock
  web/                    index.html, style.css, app.js (single light-mode page)
  storage/sessions/       per-session working folders (gitignored)
  tests/                  sample_novel.txt, sample_screenplay.txt, end-to-end mock tests, and unit
                          tests for adaptation, references, film quality and screenplay mode
  check_keys.py           One-command live test of the API keys
  run_history/            Logs and planning files of past runs (not in git)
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
- `providers/images_aggregator.py`, `video_aggregator.py` — Nano Banana Pro and
  Kling O3 reference-to-video on fal. These ran live on 13 December 2026 and
  produced reference images and clips, with images sent as base64 `data:` URIs.
- `providers/video_google.py` — written from Google's Gemini Omni documentation
  (November 2026) and covered by unit tests against a simulated API, but **not
  yet run against the live service**. Run `python check_keys.py`, then one
  30-second film, before a long one.
- `providers/music_aggregator.py` — the model's input schema.
- `pipeline/steps/step04s_screenplay.py`, `step08s_dialogue.py` — screenplay
  mode is covered by tests against mock providers and was checked against a
  real 10-scene script for parsing, but it has **not been run live**. The voice
  listing call follows ElevenLabs' API reference (December 2026).
- `providers/tts_elevenlabs.py` — **replace `TTS_VOICE_ID`** with a real voice id
  and confirm the TTS `model_id`.

Until those are confirmed, the entire system remains fully exercisable through
mock mode.
