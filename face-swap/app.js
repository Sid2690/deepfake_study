/* Deepfake Study — Face Swap front end.
 *
 * The UI is served from GitHub Pages; inference runs on a temporary GitHub
 * Actions server exposed through a Cloudflare quick tunnel. The current
 * endpoint lives in backend.json, published by the temporary-model-server
 * workflow. The backend is a Gradio API, so the call sequence is:
 *
 *   1. POST /gradio_api/upload            (multipart, field "files")
 *   2. POST /gradio_api/call/predict      {data: [image, video]}
 *   3. GET  /gradio_api/call/predict/{id} (SSE: progress… complete|error)
 */

const CONFIG_URL = "./backend.json";
const MAX_IMAGE_BYTES = 15 * 1024 * 1024;
const MAX_VIDEO_BYTES = 90 * 1024 * 1024;
const IMAGE_EXT = ["jpg", "jpeg", "png", "webp"];
const VIDEO_EXT = ["mp4", "avi", "mov"];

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

let imageFile = null;
let videoFile = null;
let elapsedTimer = null;
let lastProgressPaint = 0;

function extOf(file) {
  return String(file?.name || "").split(".").pop().toLowerCase();
}

function fmtBytes(bytes) {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

function fmtClock(seconds) {
  const s = Math.max(0, Math.floor(seconds));
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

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

  const minutesLeft = Math.round((expiresAt - Date.now()) / 60000);
  setStatus("online", `Temporary backend online · restarts every 6 h · expires in ${minutesLeft} min`);
  return config.backend_url.replace(/\/+$/, "");
}

function setBusy(isBusy) {
  swapButton.disabled = isBusy;
  swapButton.querySelector(".button-label").textContent = isBusy ? "Swapping…" : "Swap faces";
  clearButton.disabled = isBusy;
}

function resetProgress() {
  progressFill.style.width = "0%";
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
  const startedAt = performance.now();
  loadingMeta.textContent = "elapsed 00:00 · this can take a few minutes — roughly 0.3–0.5 s per frame on the runner";
  elapsedTimer = setInterval(() => {
    loadingMeta.textContent = `elapsed ${fmtClock((performance.now() - startedAt) / 1000)} · this can take a few minutes — roughly 0.3–0.5 s per frame on the runner`;
  }, 1000);
}

function stopElapsedTimer() {
  if (elapsedTimer) clearInterval(elapsedTimer);
  elapsedTimer = null;
}

function xhrUpload(url, formData, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url);
    xhr.responseType = "json";
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && onProgress) onProgress(event.loaded, event.total);
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) resolve(xhr.response);
      else reject(new Error(`The backend rejected the upload (HTTP ${xhr.status}).`));
    };
    xhr.onerror = () => reject(new Error("Network error while uploading to the temporary server."));
    xhr.send(formData);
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

async function startJob(base, paths) {
  // gr.Image accepts a bare FileData; gr.Video wraps it as {video: FileData}
  // in Gradio 5's API schema.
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
  ];
  const response = await fetch(`${base}/gradio_api/call/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ data }),
  });
  if (!response.ok) {
    throw new Error(`The Actions backend could not start the swap (HTTP ${response.status}).`);
  }
  const { event_id: eventId } = await response.json();
  if (!eventId) throw new Error("The Actions backend did not return a job ID.");
  return eventId;
}

async function streamJob(base, eventId, onProgress) {
  const response = await fetch(`${base}/gradio_api/call/predict/${encodeURIComponent(eventId)}`, {
    headers: { Accept: "text/event-stream" },
  });
  if (!response.ok || !response.body) {
    throw new Error(`The Actions backend lost the job stream (HTTP ${response.status}).`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const handleBlock = (block) => {
    if (!block.trim()) return null;
    const lines = block.split(/\r?\n/);
    let event = "message";
    const dataLines = [];
    for (const line of lines) {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
    }
    if (!dataLines.length) return null;
    let payload;
    try {
      payload = JSON.parse(dataLines.join("\n"));
    } catch (_) {
      payload = dataLines.join("\n");
    }
    if (event === "error") {
      const message = typeof payload === "string" ? payload : payload?.message;
      throw new Error(message || "The swap failed on the temporary server.");
    }
    if (event === "complete") return payload;
    if (event === "progress") onProgress(payload);
    return null;
  };

  for (;;) {
    const { done, value } = await reader.read();
    if (value) buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split(/\r?\n\r?\n/);
    buffer = parts.pop();
    for (const block of parts) {
      const result = handleBlock(block);
      if (result) return result;
    }
    if (done) {
      const result = handleBlock(buffer);
      if (result) return result;
      throw new Error("The model response ended before a result was returned. Please try again.");
    }
  }
}

function renderResult(outputs, elapsedMs) {
  const values = Array.isArray(outputs) ? outputs : [outputs];
  const videoOutput = values.find(
    (value) => value && typeof value === "object" && (value.url || value.path),
  );
  const status = values.find(
    (value) => value && typeof value === "object" && value.kind === "face-swap-status",
  );
  if (!videoOutput) throw new Error("The backend returned no video. Restart the workflow and try again.");

  const base = lastBackend || "";
  resultVideo.src = videoOutput.url || `${base}/gradio_api/file=${videoOutput.path}`;
  downloadLink.href = resultVideo.src;
  resultLatency.textContent =
    typeof status?.process_s === "number" ? `${status.process_s} s on the runner` : `${Math.round(elapsedMs / 1000)} s round trip`;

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

let lastBackend = null;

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

  setBusy(true);
  emptyState.hidden = true;
  loadingState.hidden = false;
  resetProgress();
  setProgress(0.02, "Contacting the temporary backend…");
  startElapsedTimer();

  try {
    const base = await getBackend();
    lastBackend = base;
    const paths = await uploadFiles(base);
    setProgress(0.3, "Job accepted — waiting for the first frames…");
    const eventId = await startJob(base, paths);
    const outputs = await streamJob(base, eventId, (payload) => {
      const now = performance.now();
      if (now - lastProgressPaint < 300) return;
      lastProgressPaint = now;
      let fraction = null;
      if (typeof payload?.progress === "number") fraction = payload.progress;
      else if (payload?.length) fraction = (Number(payload.index) || 0) / payload.length;
      if (fraction !== null) {
        setProgress(0.3 + fraction * 0.7, payload?.desc || "Swapping faces…");
      }
    });
    stopElapsedTimer();
    renderResult(outputs, 0);
  } catch (error) {
    stopElapsedTimer();
    showError(error?.message || "Something went wrong while contacting the model.");
  }
});

function clearAll() {
  imageFile = null;
  videoFile = null;
  imageInput.value = "";
  videoInput.value = "";
  qualitySelect.value = "Balanced";
  samplingSelect.value = "All frames";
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
    videoPreview.src = URL.createObjectURL(file);
  },
);

getBackend({ quiet: true });
