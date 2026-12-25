/* Deepfake Study — Face Swap front end.
 *
 * The UI is served from GitHub Pages; inference runs on a temporary GitHub
 * Actions server exposed through a Cloudflare quick tunnel. The current
 * endpoint lives in backend.json, published by the temporary-model-server
 * workflow. The backend is a Gradio 5 API, so the call sequence is:
 *
 *   1. POST /gradio_api/upload            (multipart, field "files")
 *   2. POST /api/probe                    {path} -> fps/frames (time estimate)
 *   3. POST /api/submit                   {job_id, image_path, video_path, quality,
 *                                          sampling, names} -> queued on the server
 *                                          scheduler (older backends: legacy
 *                                          /gradio_api/call/predict fallback)
 *   4. GET  /api/job/{job_id}             (polled: queue position, live progress,
 *                                          ETA, final payload incl. H.264+AAC result)
 *   5. GET  /gradio_api/file={path}       (fetched with the password header,
 *                                          because a <video> tag cannot send one)
 *
 * Password: when the server was started with the `security` secret set, every
 * API call must carry it as the X-FaceSwap-Token header. The UI asks once per
 * browser session (sessionStorage) and re-asks whenever a call returns 401.
 * The site stays hidden behind the login window until login succeeds.
 *
 * Session jobs: the server keeps every job of the 6-hour session. The most
 * recently submitted ("featured") job is shown automatically after any
 * login, on any device, and stays until cleared; all finished videos remain
 * listed and downloadable in the history panel. The server scheduler runs
 * jobs one at a time by default (serial), or two in parallel when the
 * Processing mode setting is switched.
 */

const CONFIG_URL = "./backend.json";
const MAX_IMAGE_BYTES = 15 * 1024 * 1024;
const MAX_VIDEO_BYTES = 90 * 1024 * 1024;
const MAX_FRAMES_UI = 3600;
const IMAGE_EXT = ["jpg", "jpeg", "png", "webp"];
const VIDEO_EXT = ["mp4", "avi", "mov"];
const TOKEN_KEY = "faceswap-token";
const JOB_KEY = "faceswap-active-job-v1";
const SERVER_WINDOW_MS = 359 * 60 * 1000; // workflow publishes expires = start + 359 min
// Rough per-frame cost on the 4-core runner (same numbers the UI has always shown).
const PER_FRAME_S = { Best: 1.0, Balanced: 0.4, Fastest: 0.25 };
const STEP_MAP = { "All frames": 1, "Every 2nd frame": 2, "Every 3rd frame": 3 };

const swapButton = document.querySelector("#swap");
const clearButton = document.querySelector("#clear");
const qualitySelect = document.querySelector("#quality");
const samplingSelect = document.querySelector("#sampling");
const imageInput = document.querySelector("#source-image");
const videoInput = document.querySelector("#target-video");
const imagePicker = document.querySelector("#image-picker");
const videoPicker = document.querySelector("#video-picker");
const imagePreview = document.querySelector("#image-preview");
const videoPreview = document.querySelector("#video-preview");
const videoEstimate = document.querySelector("#video-estimate");
const emptyState = document.querySelector("#empty-state");
const loadingState = document.querySelector("#loading-state");
const loadingText = document.querySelector("#loading-text");
const loadingMeta = document.querySelector("#loading-meta");
const progressFill = document.querySelector("#progress-fill");
const errorState = document.querySelector("#error-state");
const resultState = document.querySelector("#result-state");
const resultVideo = document.querySelector("#result-video");
const resultMeta = document.querySelector("#result-meta");
const resultLatency = document.querySelector("#result-latency");
const downloadLink = document.querySelector("#download");
const backendStatus = document.querySelector("#backend-status");
const backendStatusText = document.querySelector("#backend-status-text");
const serverWindow = document.querySelector("#server-window");
const serverWindowCount = document.querySelector("#server-window-count");
const serverWindowFill = document.querySelector("#server-window-fill");
const gate = document.querySelector("#gate");
const gateForm = document.querySelector("#gate-form");
const gatePassword = document.querySelector("#gate-password");
const gateError = document.querySelector("#gate-error");
const concurrencySelect = document.querySelector("#concurrency");
const cancelJobButton = document.querySelector("#cancel-job");
const jobHistory = document.querySelector("#job-history");
const historyCount = document.querySelector("#history-count");
const clearFeaturedButton = document.querySelector("#clear-featured");

let imageFile = null;
let videoFile = null;
let elapsedTimer = null;
let windowTimer = null;
let lastProgressPaint = 0;
let lastBackend = null;
let lastResultUrl = null;
let pollGeneration = 0;
let pollMetaText = "";
let videoMeta = {}; // from the browser <video> element: {durationS, width, height}
let probeMeta = null; // exact {fps, frames, duration_s, ...} from the server probe
let passwordRequired = false;
let accessToken = sessionGet(TOKEN_KEY);
let serverExpiresAt = null;
let viewedJobId = null; // job currently shown in loading/result area
let featuredJobId = null; // server's featured (last-made) job
let jobsCache = []; // last /api/jobs snapshot, newest first
let watcherTimer = null;
let swapInFlight = false; // true while this tab is submitting/watching its own swap

function escapeHtml(text) {
  return String(text ?? "").replace(/[&<>"']/g, (ch) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]
  ));
}

function sessionGet(key) {
  try { return sessionStorage.getItem(key) || ""; } catch (_) { return ""; }
}
function sessionSet(key, value) {
  try { if (value) sessionStorage.setItem(key, value); else sessionStorage.removeItem(key); } catch (_) { /* private mode */ }
}
function localGet(key) {
  try { return localStorage.getItem(key) || ""; } catch (_) { return ""; }
}
function localSet(key, value) {
  try { if (value) localStorage.setItem(key, value); else localStorage.removeItem(key); } catch (_) { /* private mode */ }
}

function extOf(file) {
  return String(file?.name || "").split(".").pop().toLowerCase();
}

function fmtBytes(bytes) {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

function fmtClock(seconds) {
  const s = Math.max(0, Math.floor(seconds || 0));
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

function fmtHMS(ms) {
  const total = Math.max(0, Math.floor(ms / 1000));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  return `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function fmtDuration(seconds) {
  const s = Math.max(0, Math.round(seconds || 0));
  if (s < 60) return `${s} s`;
  if (s < 3600) return `${Math.round(s / 60)} min`;
  const h = Math.floor(s / 3600);
  const m = Math.round((s % 3600) / 60);
  return m ? `${h} h ${m} min` : `${h} h`;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function unauthorizedError() {
  const error = new Error("unauthorized");
  error.status = 401;
  error.isUnauthorized = true;
  return error;
}

function authHeaders(extra = {}) {
  const headers = { ...extra };
  if (accessToken) headers["X-FaceSwap-Token"] = accessToken;
  return headers;
}

/* ------------------------------------------------------------------ backend */

async function getBackend({ quiet = false } = {}) {
  const setStatus = (mode, text) => {
    backendStatus.classList.remove("online", "offline");
    if (mode) backendStatus.classList.add(mode);
    backendStatusText.textContent = text;
  };

  let config = null;
  try {
    const response = await fetch(`${CONFIG_URL}?v=${Date.now()}`, { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    config = await response.json();
  } catch (_) {
    setStatus("offline", "Temporary backend not configured — start the model-server workflow");
    if (!quiet) throw new Error("The GitHub Actions backend is not configured. Start the Temporary 6-hour model server workflow from the Actions tab.");
    return null;
  }

  if (config?.mode !== "actions" || !config.backend_url) {
    setStatus("offline", "Temporary backend offline — start the model-server workflow");
    if (!quiet) throw new Error("The temporary GitHub Actions server is offline. Start its workflow from the Actions tab.");
    return null;
  }

  const expiresAt = Date.parse(config.expires_at || "");
  if (!Number.isFinite(expiresAt) || Date.now() >= expiresAt) {
    setStatus("offline", "Temporary backend expired — start the model-server workflow");
    if (!quiet) throw new Error("The temporary GitHub Actions server has expired (it lives for 6 hours). Start its workflow again.");
    return null;
  }

  serverExpiresAt = expiresAt;
  startServerWindow(expiresAt);
  const minutesLeft = Math.round((expiresAt - Date.now()) / 60000);
  setStatus("online", `Temporary backend online · restarts every 6 h · expires in ${minutesLeft} min`);
  return config.backend_url.replace(/\/+$/, "");
}

function startServerWindow(expiresAt) {
  if (windowTimer) clearInterval(windowTimer);
  serverWindow.hidden = false;
  const tick = () => {
    const now = Date.now();
    const remaining = expiresAt - now;
    const startedAt = expiresAt - SERVER_WINDOW_MS;
    const elapsed = Math.min(SERVER_WINDOW_MS, Math.max(0, now - startedAt));
    serverWindowCount.textContent = remaining > 0 ? `ends in ${fmtHMS(remaining)}` : "ending…";
    serverWindowFill.style.width = `${((elapsed / SERVER_WINDOW_MS) * 100).toFixed(2)}%`;
    serverWindowFill.style.background = remaining < 15 * 60 * 1000 ? "var(--danger)" : "";
  };
  tick();
  windowTimer = setInterval(tick, 1000);
}

async function fetchServerStatus(base) {
  try {
    const response = await fetch(`${base}/api/deepfake-status`, { cache: "no-store" });
    if (!response.ok) return null;
    return await response.json();
  } catch (_) {
    return null;
  }
}

/* true = password accepted, false = rejected, null = server unreachable */
async function verifyToken(base, token) {
  try {
    const response = await fetch(`${base}/gradio_api/login_check`, {
      headers: { "X-FaceSwap-Token": token },
      cache: "no-store",
    });
    return response.ok;
  } catch (_) {
    return null;
  }
}

/* ------------------------------------------------------------------ password gate */

function showGate(message) {
  document.body.classList.add("locked"); // login window only; site stays hidden
  gate.hidden = false;
  if (message) {
    gateError.textContent = message;
    gateError.hidden = false;
  }
  setTimeout(() => gatePassword.focus(), 50);
}

function hideGate() {
  gate.hidden = true;
  gateError.hidden = true;
  gateError.textContent = "";
  document.body.classList.remove("locked"); // logged in: reveal the site
}

function handleUnauthorized() {
  accessToken = "";
  sessionSet(TOKEN_KEY, "");
  passwordRequired = true;
  showGate("This server needs its access password — enter it to continue.");
}

gateForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const candidate = gatePassword.value;
  if (!candidate) return;
  gateError.hidden = true;

  let base = lastBackend;
  if (!base) {
    try { base = await getBackend(); lastBackend = base; } catch (_) { base = null; }
  }
  if (!base) {
    gateError.textContent = "The backend is not online yet — start the model-server workflow, then try again.";
    gateError.hidden = false;
    return;
  }

  const verdict = await verifyToken(base, candidate);
  if (verdict === null) {
    gateError.textContent = "Could not reach the temporary server. Check that its workflow is running, then try again.";
    gateError.hidden = false;
    return;
  }
  if (!verdict) {
    gateError.textContent = "Incorrect password. Try again.";
    gateError.hidden = false;
    gatePassword.select();
    return;
  }

  accessToken = candidate;
  passwordRequired = true;
  sessionSet(TOKEN_KEY, candidate);
  gatePassword.value = "";
  hideGate();
  bootSessionView();
});

/* ------------------------------------------------------------------ progress UI */

function setBusy(isBusy) {
  swapButton.disabled = isBusy;
  swapButton.querySelector(".button-label").textContent = isBusy ? "Swapping…" : "Swap faces";
  clearButton.disabled = isBusy;
}

function resetProgress() {
  progressFill.style.width = "0%";
}

function setCancelVisible(visible) {
  cancelJobButton.hidden = !visible;
}

function setProgress(fraction, label) {
  const pct = Math.min(99, Math.max(0, fraction * 100));
  progressFill.style.width = `${pct.toFixed(1)}%`;
  if (label) loadingText.textContent = label;
}

function showError(message) {
  loadingState.hidden = true;
  emptyState.hidden = true;
  resultState.hidden = true;
  errorState.textContent = message;
  errorState.hidden = false;
  setBusy(false);
}

function startElapsedTimer() {
  stopElapsedTimer();
  pollMetaText = "";
  const startedAt = performance.now();
  const render = () => {
    const elapsed = fmtClock((performance.now() - startedAt) / 1000);
    loadingMeta.textContent = pollMetaText
      ? `elapsed ${elapsed} · ${pollMetaText}`
      : `elapsed ${elapsed} · this can take a few minutes — roughly 0.3–0.5 s per frame on the runner`;
  };
  render();
  elapsedTimer = setInterval(render, 1000);
}

function stopElapsedTimer() {
  if (elapsedTimer) clearInterval(elapsedTimer);
  elapsedTimer = null;
}

/* ------------------------------------------------------------------ time estimate */

function currentEstimate() {
  const step = STEP_MAP[samplingSelect.value] || 1;
  const perFrame = PER_FRAME_S[qualitySelect.value] || 0.4;
  let frames = null;
  let fps = null;
  let durationS = null;
  let assumed = false;

  if (probeMeta && probeMeta.frames > 0) {
    frames = probeMeta.frames;
    fps = probeMeta.fps || null;
    durationS = probeMeta.duration_s || null;
  } else if (videoMeta.durationS) {
    fps = 30;
    frames = Math.round(videoMeta.durationS * fps);
    durationS = videoMeta.durationS;
    assumed = true;
  }
  if (!frames) return null;

  const effective = Math.min(frames, MAX_FRAMES_UI);
  return {
    frames,
    fps,
    durationS,
    assumed,
    effective,
    seconds: (effective * perFrame) / step,
    capped: frames > MAX_FRAMES_UI,
  };
}

function updateEstimate() {
  const estimate = videoFile ? currentEstimate() : null;
  if (!estimate) {
    videoEstimate.hidden = true;
    videoEstimate.textContent = "";
    return;
  }
  const parts = [`≈ ${estimate.frames.toLocaleString()} frames`];
  if (estimate.fps) parts.push(`@ ${Number(estimate.fps).toFixed(estimate.fps % 1 ? 1 : 0)} fps`);
  if (estimate.durationS) parts.push(fmtClock(estimate.durationS));
  parts.push(`~${fmtDuration(estimate.seconds)} at ${qualitySelect.value}${samplingSelect.value !== "All frames" ? ` / ${samplingSelect.value}` : ""}`);
  let text = `Estimated swap time: ${parts.join(" · ")}`;
  if (estimate.assumed) text += " (fps assumed to be 30 until the upload is checked)";
  if (estimate.capped) text += " · only the first 3,600 frames are processed";
  text += " · plus model load on the first run of a fresh server";
  videoEstimate.textContent = text;
  videoEstimate.hidden = false;
}

qualitySelect.addEventListener("change", updateEstimate);
samplingSelect.addEventListener("change", updateEstimate);
videoPreview.addEventListener("loadedmetadata", () => {
  videoMeta = {
    durationS: Number.isFinite(videoPreview.duration) ? videoPreview.duration : null,
    width: videoPreview.videoWidth || null,
    height: videoPreview.videoHeight || null,
  };
  updateEstimate();
});

/* ------------------------------------------------------------------ saved job (resume) */

function readSavedJob() {
  try {
    const raw = localGet(JOB_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch (_) {
    return null;
  }
}

function saveJob(jobId) {
  localSet(JOB_KEY, JSON.stringify({
    job_id: jobId,
    quality: qualitySelect.value,
    sampling: samplingSelect.value,
    video_name: videoFile?.name || "",
    saved_at: Date.now(),
  }));
}

function clearSavedJob() {
  localSet(JOB_KEY, "");
}

function newJobId() {
  if (window.crypto?.randomUUID) return crypto.randomUUID();
  return `job-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

/* ------------------------------------------------------------------ API calls */

function xhrUpload(url, formData, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url);
    if (accessToken) xhr.setRequestHeader("X-FaceSwap-Token", accessToken);
    xhr.responseType = "json";
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && onProgress) onProgress(event.loaded, event.total);
    };
    xhr.onload = () => {
      if (xhr.status === 401) reject(unauthorizedError());
      else if (xhr.status >= 200 && xhr.status < 300) resolve(xhr.response);
      else reject(new Error(`The backend rejected the upload (HTTP ${xhr.status}).`));
    };
    xhr.onerror = () => reject(new Error("Network error while uploading to the temporary server."));
    xhr.send(formData);
  });
}

function xhrDownloadBlob(url, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("GET", url);
    if (accessToken) xhr.setRequestHeader("X-FaceSwap-Token", accessToken);
    xhr.responseType = "blob";
    xhr.onprogress = (event) => {
      if (event.lengthComputable && onProgress) onProgress(event.loaded, event.total);
    };
    xhr.onload = () => {
      if (xhr.status === 401) reject(unauthorizedError());
      else if (xhr.status >= 200 && xhr.status < 300) resolve(xhr.response);
      else reject(new Error(`Could not fetch the finished video (HTTP ${xhr.status}).`));
    };
    xhr.onerror = () => reject(new Error("Network error while downloading the finished video."));
    xhr.send();
  });
}

async function uploadFiles(base) {
  const formData = new FormData();
  formData.append("files", imageFile, imageFile.name);
  formData.append("files", videoFile, videoFile.name);
  const paths = await xhrUpload(`${base}/gradio_api/upload`, formData, (loaded, total) => {
    const now = performance.now();
    if (now - lastProgressPaint > 200) {
      lastProgressPaint = now;
      setProgress((loaded / total) * 0.25, `Uploading files… ${fmtBytes(loaded)} of ${fmtBytes(total)}`);
    }
  });
  if (!Array.isArray(paths) || paths.length < 2) {
    throw new Error("The backend did not accept the uploads. Restart the model-server workflow and try again.");
  }
  return paths;
}

async function probeVideo(base, videoPath) {
  const response = await fetch(`${base}/api/probe`, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ path: videoPath }),
    cache: "no-store",
  });
  if (response.status === 401) throw unauthorizedError();
  if (!response.ok) return null;
  return response.json();
}

async function startJob(base, paths, jobId) {
  // gr.Image accepts a bare FileData; gr.Video wraps it as {video: FileData}
  // in Gradio 5's API schema. The 5th value is our resumable job id.
  const data = [
    {
      path: paths[0],
      meta: { _type: "gradio.FileData" },
      orig_name: imageFile.name,
      size: imageFile.size,
    },
    {
      video: {
        path: paths[1],
        meta: { _type: "gradio.FileData" },
        orig_name: videoFile.name,
        size: videoFile.size,
      },
    },
    qualitySelect.value,
    samplingSelect.value,
    jobId,
  ];
  const response = await fetch(`${base}/gradio_api/call/predict`, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ data }),
  });
  if (response.status === 401) throw unauthorizedError();
  if (!response.ok) {
    throw new Error(`The Actions backend could not start the swap (HTTP ${response.status}).`);
  }
  const { event_id: eventId } = await response.json();
  if (!eventId) throw new Error("The Actions backend did not return a job ID.");
  return eventId;
}

/* Queue a job on the server scheduler (/api/submit). Returns the job summary,
 * or null when the running backend predates the queue endpoints (404) — the
 * caller then falls back to the legacy direct Gradio call + polling. */
async function submitJob(base, jobId, paths) {
  const response = await fetch(`${base}/api/submit`, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({
      job_id: jobId,
      image_path: paths[0],
      video_path: paths[1],
      quality: qualitySelect.value,
      sampling: samplingSelect.value,
      image_name: imageFile.name,
      video_name: videoFile.name,
    }),
  });
  if (response.status === 401) throw unauthorizedError();
  if (response.status === 404) return null;
  if (!response.ok) {
    throw new Error(`The Actions backend could not queue the swap (HTTP ${response.status}).`);
  }
  return response.json();
}

function jobLostError() {
  const error = new Error("That job is no longer on the server — the temporary server likely restarted (it rotates every 6 hours). Please upload your files again and start fresh.");
  error.isJobLost = true;
  return error;
}

/* Poll /api/job/{id} until done/error. A fresh job may 404 briefly while it
 * sits in Gradio's queue behind another swap; a resumed job 404s immediately
 * if the server rotated while the tab was away. */
function pollJob(base, jobId, { resumed = false } = {}) {
  const generation = ++pollGeneration;
  return (async () => {
    let failures = 0;
    let notFoundSince = null;

    for (;;) {
      if (generation !== pollGeneration) throw new Error("__cancelled__");

      try {
        const response = await fetch(`${base}/api/job/${encodeURIComponent(jobId)}`, {
          headers: authHeaders(),
          cache: "no-store",
        });
        if (response.status === 401) throw unauthorizedError();

        if (response.status === 404) {
          if (resumed) throw jobLostError();
          if (!notFoundSince) notFoundSince = Date.now();
          if (Date.now() - notFoundSince > 30 * 60 * 1000) throw jobLostError();
          pollMetaText = "queued — waiting for the runner";
          setProgress(0.25, "Queued on the runner — waiting for it to start…");
        } else if (!response.ok) {
          throw new Error(`Job status check failed (HTTP ${response.status}).`);
        } else {
          failures = 0;
          notFoundSince = null;
          const job = await response.json();

          if (job.status === "done") {
            setProgress(1, "Complete — preparing your video…");
            return job;
          }
          if (job.status === "cancelled") {
            const error = new Error("This job was cancelled.");
            error.isCancelled = true;
            throw error;
          }
          if (job.status === "error") {
            const error = new Error(job.error || "The swap failed on the temporary server.");
            error.isJobError = true;
            throw error;
          }
          setCancelVisible(true);
          if (job.status === "queued") {
            const position = job.queue_position || 1;
            const startsIn = job.starts_in_s || 0;
            setProgress(
              0.25,
              `Queued #${position} on the runner${startsIn > 3 ? ` — starts in ~${fmtDuration(startsIn)}` : " — waiting for a free slot"}…`,
            );
            pollMetaText = typeof job.eta_s === "number" && job.eta_s > 0
              ? `~${fmtDuration(job.eta_s)} until finished, including waiting`
              : "waiting for the jobs ahead of this one";
          }

          if (job.status === "running") {
            const fraction = typeof job.progress === "number" ? job.progress : 0;
            const pct = Math.round(fraction * 100);
            const frameText = job.frames_done != null && job.frames_total
              ? ` — frame ${job.frames_done} / ${job.frames_total}`
              : "";
            setProgress(0.25 + fraction * 0.75, `Swapping faces${frameText} (${pct}%)`);

            if (typeof job.eta_s === "number" && job.eta_s > 0) {
              pollMetaText = `~${fmtDuration(job.eta_s)} left`;
            } else if (job.started_at && fraction > 0.03) {
              const elapsedJobS = Date.now() / 1000 - job.started_at;
              const remainingS = (elapsedJobS * (1 - fraction)) / fraction;
              pollMetaText = `~${fmtDuration(remainingS)} left`;
            } else {
              const estimate = currentEstimate();
              pollMetaText = estimate ? `estimated total ~${fmtDuration(estimate.seconds)}` : "";
            }
          }
        }
      } catch (error) {
        if (error?.isUnauthorized || error?.isJobLost || error?.isJobError || error?.isCancelled || error?.message === "__cancelled__") {
          throw error;
        }
        failures += 1;
        if (failures >= 10) {
          throw new Error("Lost connection to the temporary server while waiting. Your job may still finish there — reload this page in a bit and it will pick the progress back up.");
        }
        pollMetaText = "connection hiccup — retrying…";
      }

      await sleep(2000);
    }
  })();
}

/* ------------------------------------------------------------------ result */

function renderResult(status, videoUrl) {
  if (lastResultUrl && lastResultUrl !== videoUrl) URL.revokeObjectURL(lastResultUrl);
  lastResultUrl = videoUrl;
  resultVideo.src = videoUrl;
  downloadLink.href = videoUrl;
  resultLatency.textContent = typeof status?.process_s === "number" ? `${status.process_s} s on the runner` : "";

  const pills = [];
  if (status) {
    pills.push(`<span class="pill">faces swapped <strong>${status.swapped_faces}</strong> across <strong>${status.frames}</strong> frames</span>`);
    const qualityLabel = { 1: "Best", 8: "Balanced", 16: "Fastest" }[status.det_every] || `detect /${status.det_every}`;
    const stepLabel = status.frame_step > 1 ? ` · sampled 1/${status.frame_step}` : "";
    pills.push(`<span class="pill">quality <strong>${qualityLabel}</strong>${stepLabel}</span>`);
    pills.push(`<span class="pill"><strong>${status.width}×${status.height}</strong> · ${status.fps} fps output${status.source_fps && status.source_fps !== status.fps ? ` (source ${status.source_fps})` : ""} · ${status.duration_s} s</span>`);
    if (typeof status.input_mb === "number") pills.push(`<span class="pill">input <strong>${status.input_mb} MB</strong></span>`);
    if (status.encoder) pills.push(`<span class="pill">encoder <strong>${String(status.encoder).replace(/</g, "&lt;")}</strong></span>`);
  } else {
    pills.push('<span class="pill">older backend — no status payload</span>');
  }
  resultMeta.replaceChildren();
  const wrap = document.createElement("div");
  wrap.style.display = "contents";
  wrap.innerHTML = pills.join("");
  resultMeta.append(wrap);

  loadingState.hidden = true;
  emptyState.hidden = true;
  errorState.hidden = true;
  resultState.hidden = false;
  setBusy(false);
}

async function finishJob(job, base) {
  stopElapsedTimer();
  const fileUrl = job.video_path
    ? (String(job.video_path).startsWith("http") ? job.video_path : `${base}/gradio_api/file=${job.video_path}`)
    : null;
  if (!fileUrl) throw new Error("The backend finished without returning a video path.");

  setProgress(0.99, "Downloading your finished video…");
  const blob = await xhrDownloadBlob(fileUrl, (loaded, total) => {
    setProgress(0.99, `Downloading your finished video… ${fmtBytes(loaded)}${total ? ` of ${fmtBytes(total)}` : ""}`);
  });
  const objectUrl = URL.createObjectURL(blob);
  clearSavedJob();
  setCancelVisible(false);
  renderResult(job.payload || null, objectUrl);
  refreshJobsView().catch(() => { /* watcher will refresh shortly */ });
}

/* Shared failure path for the swap button and for a resumed job. */
function handleJobFailure(error) {
  stopElapsedTimer();
  setCancelVisible(false);
  if (error?.message === "__cancelled__") return;
  pollGeneration += 1;

  if (error?.isCancelled) {
    clearSavedJob();
    showError("This job was cancelled. It stays in the session history below; finished jobs remain downloadable there.");
    return;
  }
  if (error?.isUnauthorized) {
    loadingState.hidden = true;
    emptyState.hidden = false;
    setBusy(false);
    handleUnauthorized();
    return;
  }
  if (error?.isJobLost || error?.isJobError) clearSavedJob();

  let message = error?.message || "Something went wrong while contacting the model.";
  if (!error?.isJobLost && !error?.isJobError && readSavedJob()) {
    message += " Your job may still be running on the server — reload this page later and it will resume showing its progress.";
  }
  showError(message);
}

/* ------------------------------------------------------------------ session view: featured job, history, watcher */

async function loadJobView(jobId, { resumed = true } = {}) {
  viewedJobId = jobId;
  emptyState.hidden = true;
  errorState.hidden = true;
  resultState.hidden = true;
  loadingState.hidden = false;
  setBusy(true);
  setCancelVisible(true);
  if (resumed) {
    resetProgress();
    startElapsedTimer();
    setProgress(0.25, "Loading your last swap from the server…");
  }
  const job = await pollJob(lastBackend, jobId, { resumed });
  await finishJob(job, lastBackend);
}

async function resumeActiveJob() {
  // Legacy fallback (backend without /api/jobs): localStorage job id only.
  const saved = readSavedJob();
  if (!saved?.job_id || !lastBackend) return;
  if (passwordRequired && !accessToken) return; // gate first; login handler re-calls boot
  try {
    await loadJobView(saved.job_id);
  } catch (error) {
    handleJobFailure(error);
  }
}

async function fetchJobs() {
  if (!lastBackend) return null;
  const response = await fetch(`${lastBackend}/api/jobs`, {
    headers: authHeaders(),
    cache: "no-store",
  });
  if (response.status === 401) throw unauthorizedError();
  if (!response.ok) return null;
  return response.json();
}

function syncConcurrencySelect(value) {
  if (typeof value !== "number") return;
  if (document.activeElement !== concurrencySelect) {
    concurrencySelect.value = String(value);
  }
}

async function refreshJobsView() {
  const data = await fetchJobs();
  if (!data) return null;
  featuredJobId = data.featured_job_id ?? null;
  jobsCache = Array.isArray(data.jobs) ? data.jobs : [];
  syncConcurrencySelect(data.concurrency);
  renderHistory();
  return data;
}

function jobStatusLabel(job) {
  switch (job.status) {
    case "queued": return `Queued #${job.queue_position || 1}`;
    case "running": return `Running ${Math.round((job.progress || 0) * 100)}%`;
    case "done": return "Finished";
    case "cancelled": return "Cancelled";
    case "error": return "Failed";
    default: return job.status || "";
  }
}

function renderHistory() {
  historyCount.textContent = jobsCache.length
    ? `${jobsCache.length} job${jobsCache.length === 1 ? "" : "s"}`
    : "";
  if (!jobsCache.length) {
    jobHistory.innerHTML = '<p class="history-empty">No swaps yet on this server. Finished videos stay here — downloadable any time until the server rotates.</p>';
    return;
  }
  jobHistory.replaceChildren();
  for (const job of jobsCache) {
    const item = document.createElement("div");
    item.className = "job-item" + (job.job_id === featuredJobId ? " featured" : "");
    const when = job.created_at
      ? new Date(job.created_at * 1000).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" })
      : "";
    const name = job.video_name || job.image_name || job.job_id;
    const etaTxt = (job.status === "queued" || job.status === "running") && typeof job.eta_s === "number" && job.eta_s > 0
      ? ` · ~${fmtDuration(job.eta_s)} to finish`
      : "";
    const isActive = job.status === "running" || job.status === "queued";
    const pct = Math.min(100, Math.max(0, Math.round((job.progress || 0) * 100)));
    const bar = isActive
      ? `<div class="job-mini-track"><div class="job-mini-fill" style="width:${pct}%"></div></div>`
      : "";
    item.innerHTML = `
      <div class="job-item-top"><span class="job-name" title="${escapeHtml(name)}">${escapeHtml(name)}</span><span class="job-status ${escapeHtml(job.status || "")}">${escapeHtml(jobStatusLabel(job))}</span></div>
      <div class="job-meta">${escapeHtml(when)} · ${escapeHtml(job.quality || "")} / ${escapeHtml(job.sampling || "")}${escapeHtml(etaTxt)}</div>
      ${bar}
      <div class="job-actions">
        <button type="button" class="button button-secondary job-btn" data-action="show" data-job-id="${escapeHtml(job.job_id)}">Show</button>
        ${job.has_video ? `<button type="button" class="button button-secondary job-btn" data-action="download" data-job-id="${escapeHtml(job.job_id)}">Download</button>` : ""}
        ${isActive ? `<button type="button" class="button button-secondary job-btn" data-action="cancel" data-job-id="${escapeHtml(job.job_id)}">Cancel</button>` : ""}
      </div>`;
    jobHistory.append(item);
  }
}

function startSessionWatcher() {
  if (watcherTimer) return;
  watcherTimer = setInterval(async () => {
    if (document.body.classList.contains("locked") || !lastBackend) return;
    let data;
    try {
      data = await refreshJobsView();
    } catch (error) {
      if (error?.isUnauthorized) handleUnauthorized();
      return;
    }
    if (!data || swapInFlight) return; // this tab is busy with its own submission
    const featured = data.featured_job_id ?? null;
    if (featured && featured !== viewedJobId) {
      // Last-made swap changed (e.g. submitted from another device/login):
      // show it here too — progress if running, result if finished.
      loadJobView(featured).catch(handleJobFailure);
    } else if (!featured && viewedJobId) {
      viewedJobId = null;
      pollGeneration += 1;
      stopElapsedTimer();
      setCancelVisible(false);
      setBusy(false);
      loadingState.hidden = true;
      resultState.hidden = true;
      errorState.hidden = true;
      emptyState.hidden = false;
    }
  }, 5000);
}

async function bootSessionView() {
  if (!lastBackend) return;
  let data = null;
  try {
    data = await refreshJobsView();
  } catch (error) {
    if (error?.isUnauthorized) handleUnauthorized();
    return;
  }
  if (!data) {
    await resumeActiveJob(); // older backend without /api/jobs
    return;
  }
  startSessionWatcher();
  if (data.featured_job_id) {
    try {
      await loadJobView(data.featured_job_id);
    } catch (error) {
      handleJobFailure(error);
    }
  }
}

async function cancelJobById(jobId) {
  if (!lastBackend || !jobId) return;
  try {
    const response = await fetch(`${lastBackend}/api/job/${encodeURIComponent(jobId)}/cancel`, {
      method: "POST",
      headers: authHeaders({ "Content-Type": "application/json" }),
      body: "{}",
    });
    if (response.status === 401) {
      handleUnauthorized();
      return;
    }
    await refreshJobsView().catch(() => {});
  } catch (_) {
    /* the poll/watcher will reconcile shortly */
  }
}

cancelJobButton.addEventListener("click", () => cancelJobById(viewedJobId));

async function clearFeatured() {
  try {
    if (lastBackend) {
      const response = await fetch(`${lastBackend}/api/featured/clear`, {
        method: "POST",
        headers: authHeaders({ "Content-Type": "application/json" }),
        body: "{}",
      });
      if (response.status === 401) {
        handleUnauthorized();
        return;
      }
    }
  } catch (_) {
    /* offline: the local clear below still applies */
  }
  featuredJobId = null;
  viewedJobId = null;
  pollGeneration += 1;
  stopElapsedTimer();
  setCancelVisible(false);
  setBusy(false);
  loadingState.hidden = true;
  resultState.hidden = true;
  errorState.hidden = true;
  emptyState.hidden = false;
  renderHistory();
}

clearFeaturedButton.addEventListener("click", clearFeatured);

async function downloadJobById(jobId, btn) {
  const job = jobsCache.find((candidate) => candidate.job_id === jobId);
  if (!job?.video_path || !lastBackend) return;
  const original = btn?.textContent;
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Preparing…";
  }
  try {
    const blob = await xhrDownloadBlob(`${lastBackend}/gradio_api/file=${job.video_path}`, null);
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    const baseName = (job.video_name || "swapped-video").replace(/\.[^.]+$/, "");
    anchor.href = url;
    anchor.download = `${baseName}-swapped.mp4`;
    document.body.append(anchor);
    anchor.click();
    anchor.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
  } catch (error) {
    if (error?.isUnauthorized) handleUnauthorized();
  } finally {
    if (btn && btn.isConnected) {
      btn.disabled = false;
      btn.textContent = original;
    }
  }
}

jobHistory.addEventListener("click", async (event) => {
  const btn = event.target.closest("[data-action]");
  if (!btn) return;
  const jobId = btn.dataset.jobId;
  if (btn.dataset.action === "cancel") {
    cancelJobById(jobId);
  } else if (btn.dataset.action === "download") {
    downloadJobById(jobId, btn);
  } else if (btn.dataset.action === "show") {
    try {
      await fetch(`${lastBackend}/api/featured`, {
        method: "POST",
        headers: authHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({ job_id: jobId }),
      });
    } catch (_) { /* featured pin is best-effort; viewing works regardless */ }
    loadJobView(jobId).catch(handleJobFailure);
  }
});

concurrencySelect.addEventListener("change", async () => {
  if (!lastBackend || document.body.classList.contains("locked")) return;
  try {
    const response = await fetch(`${lastBackend}/api/settings`, {
      method: "POST",
      headers: authHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ concurrency: Number(concurrencySelect.value) }),
    });
    if (response.status === 401) {
      handleUnauthorized();
      return;
    }
    if (response.ok) {
      const data = await response.json();
      concurrencySelect.value = String(data.concurrency);
    }
  } catch (_) {
    /* watcher resyncs the select from the server */
  }
});

/* ------------------------------------------------------------------ swap button */

swapButton.addEventListener("click", async () => {
  errorState.textContent = "";
  errorState.hidden = true;
  resultState.hidden = true;

  if (!imageFile || !videoFile) {
    showError("Add both a source image and a target video first.");
    return;
  }
  if (imageFile.size > MAX_IMAGE_BYTES) {
    showError(`The source image is ${fmtBytes(imageFile.size)}; the limit is 15 MB.`);
    return;
  }
  if (videoFile.size > MAX_VIDEO_BYTES) {
    showError(`The video is ${fmtBytes(videoFile.size)}; the Cloudflare tunnel caps uploads at 90 MB.`);
    return;
  }

  swapInFlight = true; // watcher must not switch the view mid-submission
  pollGeneration += 1; // stop any resumed polling loop
  setBusy(true);
  emptyState.hidden = true;
  loadingState.hidden = false;
  resetProgress();
  setProgress(0.02, "Contacting the temporary backend…");
  startElapsedTimer();

  try {
    const base = await getBackend();
    lastBackend = base;

    if (passwordRequired && !accessToken) {
      stopElapsedTimer();
      loadingState.hidden = true;
      emptyState.hidden = false;
      setBusy(false);
      showGate("Enter the server password to start a swap.");
      return;
    }

    const paths = await uploadFiles(base);

    // Exact duration/fps/frames from the uploaded file -> estimate line.
    try {
      probeMeta = await probeVideo(base, paths[1]);
      if (probeMeta) updateEstimate();
    } catch (error) {
      if (error?.isUnauthorized) throw error;
      probeMeta = null;
    }

    const estimate = currentEstimate();
    pollMetaText = estimate ? `estimated total ~${fmtDuration(estimate.seconds)}` : "";
    setProgress(0.3, "Starting the swap on the runner…");

    const jobId = newJobId();
    saveJob(jobId);
    const summary = await submitJob(base, jobId, paths);
    if (summary) {
      // Queued on the server scheduler (position/ETA come from the poll).
      refreshJobsView().catch(() => {});
    } else {
      // Older backend without the queue endpoints: direct Gradio call.
      await startJob(base, paths, jobId);
    }
    await loadJobView(jobId, { resumed: false });
  } catch (error) {
    handleJobFailure(error);
  } finally {
    swapInFlight = false;
  }
});

/* ------------------------------------------------------------------ pickers & clear */

function clearAll() {
  pollGeneration += 1;
  clearSavedJob();
  // Clear also unpins the featured (last-made) result on the server, so it
  // no longer appears automatically after logins on any device. Finished
  // jobs themselves are NOT deleted — they stay downloadable in history.
  featuredJobId = null;
  viewedJobId = null;
  setCancelVisible(false);
  if (lastBackend) {
    fetch(`${lastBackend}/api/featured/clear`, {
      method: "POST",
      headers: authHeaders({ "Content-Type": "application/json" }),
      body: "{}",
    }).then((response) => {
      if (response.status === 401) handleUnauthorized();
    }).catch(() => {});
  }
  stopElapsedTimer();
  imageFile = null;
  videoFile = null;
  videoMeta = {};
  probeMeta = null;
  imageInput.value = "";
  videoInput.value = "";
  qualitySelect.value = "Balanced";
  samplingSelect.value = "All frames";
  updateEstimate();
  imagePicker.classList.remove("has-file");
  videoPicker.classList.remove("has-file");
  imagePicker.querySelector('[data-for="image"].picker-empty').hidden = false;
  imagePicker.querySelector('[data-for="image"].picker-preview').hidden = true;
  imagePicker.querySelector(".picker-change").hidden = true;
  videoPicker.querySelector('[data-for="video"].picker-empty').hidden = false;
  videoPicker.querySelector('[data-for="video"].picker-preview').hidden = true;
  videoPicker.querySelector(".picker-change").hidden = true;
  imagePreview.removeAttribute("src");
  videoPreview.removeAttribute("src");
  resultVideo.removeAttribute("src");
  resultMeta.replaceChildren();
  resultState.hidden = true;
  errorState.hidden = true;
  errorState.textContent = "";
  loadingState.hidden = true;
  emptyState.hidden = false;
  setBusy(false);
  swapButton.querySelector(".button-label").textContent = "Swap faces";
}

clearButton.addEventListener("click", clearAll);

function wirePicker(picker, input, previewEmpty, previewWrap, previewEl, kind, onFile) {
  picker.addEventListener("click", (event) => {
    if (event.target.closest(".picker-change")) return;
    input.click();
  });
  input.addEventListener("change", () => {
    const file = input.files?.[0];
    if (!file) return;
    const ext = extOf(file);
    if (kind === "image" && !IMAGE_EXT.includes(ext)) {
      showError("The source image must be a JPG, PNG or WebP file.");
      input.value = "";
      return;
    }
    if (kind === "video" && !VIDEO_EXT.includes(ext)) {
      showError("The target video must be an MP4, AVI or MOV file.");
      input.value = "";
      return;
    }
    const sizeLimit = kind === "image" ? MAX_IMAGE_BYTES : MAX_VIDEO_BYTES;
    if (file.size > sizeLimit) {
      showError(`${file.name} is ${fmtBytes(file.size)}; the limit for ${kind === "image" ? "images" : "videos"} is ${fmtBytes(sizeLimit)}.`);
      input.value = "";
      return;
    }
    onFile(file);
    previewEmpty.hidden = true;
    previewWrap.hidden = false;
    picker.classList.add("has-file");
    picker.querySelector(".picker-change").hidden = false;
    errorState.hidden = true;
    errorState.textContent = "";
  });
}

wirePicker(
  imagePicker,
  imageInput,
  imagePicker.querySelector('[data-for="image"].picker-empty'),
  imagePicker.querySelector('[data-for="image"].picker-preview'),
  imagePreview,
  "image",
  (file) => {
    imageFile = file;
    imagePreview.src = URL.createObjectURL(file);
  },
);

wirePicker(
  videoPicker,
  videoInput,
  videoPicker.querySelector('[data-for="video"].picker-empty'),
  videoPicker.querySelector('[data-for="video"].picker-preview'),
  videoPreview,
  "video",
  (file) => {
    videoFile = file;
    videoMeta = {};
    probeMeta = null;
    updateEstimate();
    videoPreview.src = URL.createObjectURL(file);
  },
);

/* ------------------------------------------------------------------ boot */

async function init() {
  try {
    const base = await getBackend({ quiet: true });
    if (!base) {
      // No live server (offline/expired/not started): there is nothing to
      // log in to — reveal the site so its status pill can explain that the
      // workflow needs to be started.
      hideGate();
      return;
    }
    lastBackend = base;

    const status = await fetchServerStatus(base);
    if (!status || typeof status.password_required !== "boolean") {
      // A backend is configured but its status check failed (server down
      // mid-restart, tunnel not answering yet, or a pre-gate old backend).
      // FAIL CLOSED: stay on the login window instead of opening the site.
      // The login form verifies against the live server, so once the
      // workflow finishes publishing, login works from here without a
      // reload; its error message explains the server isn't answering yet.
      showGate("The temporary server is not answering yet. If the model-server workflow is (re)starting, give it a minute, then try logging in again — the site only opens after login.");
      return;
    }
    passwordRequired = status.password_required;
    syncConcurrencySelect(status.concurrency);

    if (passwordRequired) {
      if (accessToken && (await verifyToken(base, accessToken)) === true) {
        hideGate();
      } else {
        accessToken = "";
        sessionSet(TOKEN_KEY, "");
        showGate(); // stay on the login window; body keeps .locked
        return; // resumeActiveJob runs after a successful login
      }
    } else {
      // Server explicitly reports no password required (secret not set on
      // the runner): go straight in, as designed for open deployments.
      hideGate();
    }

    await bootSessionView();
  } catch (_) {
    // Quiet boot failure: don't leave the visitor stuck on the login window.
    hideGate();
  }
}

init();
