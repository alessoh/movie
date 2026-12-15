// Single-page client: upload -> start -> live progress (SSE w/ polling
// fallback) -> inline player + download. No API keys ever touch the client.
"use strict";

const $ = (id) => document.getElementById(id);

const dropzone = $("dropzone");
const fileInput = $("file-input");
const browseBtn = $("browse-btn");
const startBtn = $("start-btn");
const fileNameEl = $("file-name");
const uploadError = $("uploadError") || $("upload-error");

const uploadView = $("upload-view");
const progressView = $("progress-view");
const resultView = $("result-view");
const errorView = $("error-view");

let selectedFile = null;
let token = null;

// Format seconds as m:ss for the movie-length badge.
function fmtDuration(secs) {
  const m = Math.floor(secs / 60);
  const s = secs % 60;
  return `${m}:${String(s).padStart(2, "0")}`;
}

// Live readouts for the range sliders.
const durationSlider = $("opt-duration");
const musicVolSlider = $("opt-music-vol");
if (durationSlider) {
  const sync = () => ($("out-duration").textContent = fmtDuration(parseInt(durationSlider.value, 10)));
  durationSlider.addEventListener("input", sync);
  sync();
}
if (musicVolSlider) {
  const sync = () => ($("out-music-vol").textContent = `${musicVolSlider.value}%`);
  musicVolSlider.addEventListener("input", sync);
  sync();
}

// --- Prefill advanced settings from the server's non-secret defaults ------
(async function loadDefaults() {
  try {
    const cfg = await (await fetch("/api/config")).json();
    if ($("opt-shot-count")) $("opt-shot-count").placeholder = cfg.shot_count;
    if ($("opt-shot-length")) $("opt-shot-length").placeholder = cfg.shot_length_seconds;
    if ($("opt-music")) $("opt-music").placeholder = cfg.music_model;
    if ($("opt-video")) $("opt-video").placeholder = cfg.video_model;
    if ($("opt-voice") && cfg.tts_voice_id && cfg.tts_voice_id !== "narrator-default") {
      $("opt-voice").placeholder = cfg.tts_voice_id;
    }
    if ($("opt-ending") && cfg.ending_mode) $("opt-ending").value = cfg.ending_mode;
    if ($("opt-source") && cfg.source_mode) $("opt-source").value = cfg.source_mode;
    if (durationSlider && cfg.target_duration_seconds) {
      durationSlider.value = cfg.target_duration_seconds;
      durationSlider.dispatchEvent(new Event("input"));
    }
    if (musicVolSlider && typeof cfg.music_volume === "number") {
      musicVolSlider.value = Math.round(cfg.music_volume * 100);
      musicVolSlider.dispatchEvent(new Event("input"));
    }
  } catch (_) {}
})();

// Collect only the fields the user actually filled in.
function collectOptions() {
  const opts = {};
  const style = $("opt-style").value.trim();
  const voice = $("opt-voice").value.trim();
  const music = $("opt-music").value.trim();
  const video = $("opt-video").value.trim();
  const count = parseInt($("opt-shot-count").value, 10);
  const length = parseInt($("opt-shot-length").value, 10);
  if (style) opts.style_guidance = style;
  if (voice) opts.tts_voice_id = voice;
  if (music) opts.music_model = music;
  if (video) opts.video_model = video;
  if (!Number.isNaN(count)) opts.shot_count = count;
  if (!Number.isNaN(length)) opts.shot_length_seconds = length;
  if ($("opt-ending")) opts.ending_mode = $("opt-ending").value;
  if ($("opt-source")) opts.source_mode = $("opt-source").value;
  if (durationSlider) opts.target_duration_seconds = parseInt(durationSlider.value, 10);
  if (musicVolSlider) opts.music_volume = parseInt(musicVolSlider.value, 10) / 100;
  return opts;
}

// --- File selection -------------------------------------------------------
browseBtn.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("click", (e) => {
  if (e.target === browseBtn) return;
  fileInput.click();
});
fileInput.addEventListener("change", () => {
  if (fileInput.files.length) setFile(fileInput.files[0]);
});

["dragenter", "dragover"].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropzone.classList.add("drag");
  })
);
["dragleave", "drop"].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropzone.classList.remove("drag");
  })
);
dropzone.addEventListener("drop", (e) => {
  const f = e.dataTransfer.files[0];
  if (f) setFile(f);
});

function setFile(f) {
  selectedFile = f;
  fileNameEl.textContent = f.name;
  startBtn.disabled = false;
  uploadError.textContent = "";
}

// --- Start ----------------------------------------------------------------
startBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  startBtn.disabled = true;
  uploadError.textContent = "";

  try {
    const fd = new FormData();
    fd.append("file", selectedFile);
    const up = await fetch("/api/upload", { method: "POST", body: fd });
    if (!up.ok) throw new Error((await up.json()).detail || "Upload failed.");
    token = (await up.json()).token;

    const st = await fetch(`/api/start/${token}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(collectOptions()),
    });
    if (!st.ok) throw new Error((await st.json()).detail || "Could not start.");

    show(progressView);
    subscribe();
  } catch (err) {
    uploadError.textContent = err.message;
    startBtn.disabled = false;
  }
});

// --- Progress subscription (SSE with polling fallback) --------------------
function subscribe() {
  let usingPoll = false;

  try {
    const es = new EventSource(`/api/stream/${token}`);
    es.onmessage = (e) => {
      const data = JSON.parse(e.data);
      render(data);
      if (data.ready || data.error) es.close();
    };
    es.onerror = () => {
      es.close();
      if (!usingPoll) {
        usingPoll = true;
        poll();
      }
    };
  } catch (_) {
    poll();
  }
}

let pollFailures = 0;

async function poll() {
  try {
    const r = await fetch(`/api/status/${token}`);
    if (r.status === 404) {
      // The program no longer knows this session: it was restarted (sessions
      // live in memory) or the session expired. Waiting will never help.
      return showError(
        "This session no longer exists. The program was restarted or the " +
        "session expired, so nothing is being generated. Press Start over " +
        "and upload your draft again."
      );
    }
    const data = await r.json();
    pollFailures = 0;
    render(data);
    if (data.ready || data.error) return;
  } catch (_) {
    // No answer at all: the program is stopped or its window is paused.
    pollFailures += 1;
    if (pollFailures >= 4) {
      $("phase-label").textContent = "Lost contact with the program";
      const log = $("log");
      log.innerHTML = "";
      const li = document.createElement("li");
      li.textContent =
        "No reply from the program. Check that the window running " +
        "\"python main.py\" is still open, and press Enter in it in case " +
        "it is paused. This page will reconnect by itself.";
      log.appendChild(li);
    }
  }
  setTimeout(poll, 1500);
}

// --- Rendering ------------------------------------------------------------
function render(data) {
  if (data.error) return showError(data.error);
  if (data.ready) return showResult();

  show(progressView);
  $("phase-label").textContent = data.phase_label || "Working…";
  $("bar-fill").style.width = (data.progress || 0) + "%";
  $("progress-pct").textContent = (data.progress || 0) + "%";

  const log = $("log");
  log.innerHTML = "";
  (data.messages || []).slice().reverse().forEach((m) => {
    const li = document.createElement("li");
    li.textContent = m;
    log.appendChild(li);
  });
}

function showResult() {
  show(resultView);
  const url = `/api/movie/${token}`;
  $("player").src = url;
  $("download-btn").href = url;
}

function showError(msg) {
  show(errorView);
  $("error-message").textContent = msg;
}

function show(view) {
  [uploadView, progressView, resultView, errorView].forEach((v) =>
    v.classList.add("hidden")
  );
  view.classList.remove("hidden");
}
